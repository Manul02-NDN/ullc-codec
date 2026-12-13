#pragma once

// ==============================================================================
// Gate M5 `ullc_d3d11_receiver` — Direct3D 11 HLSL CS 5.0 Zero-Copy Receiver Engine
//   - Optional WIN32 target in `ullc-codec` linked directly by `obs-lanvid` and
//     `LanVid Monitor` (keeps `lanvid_core` 100% free of D3D11/DXGI/qWave deps!).
//   - Selects discrete GPU via `DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE` (or explicit
//     OBS `AdapterLuid`), runs 3 UAV-barriered integer HLSL CS 5.0 dispatches on a
//     private `ID3D11Device`, synchronizes via `D3D11_QUERY_EVENT`, and publishes a
//     lock-free 3-slot `D3D11_RESOURCE_MISC_SHARED` (`BGRA8`) KMT handle ring in SHM.
// ==============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "ullc/gf256_ew_rlc.hpp"
#include "ullc/rans4.hpp"
#include "ullc/shm_coordinator.hpp"
#include "ullc/types.hpp"

namespace ullc {

// Optional 20-byte (or 30-byte V2 with tx_slot_hash16[5]) sender beacon ("ULHI")
inline constexpr uint32_t kUllcSenderHelloMagic = 0x49484C55u;

// Deterministic non-zero 16-bit causal slot generation tag computed identically on TX and RX (0 GPU readback cost).
inline constexpr uint16_t compute_causal_slot_tag16(uint32_t frame_id,
                                                    uint8_t  dst_slot,
                                                    uint8_t  epoch_id) noexcept {
    uint32_t h = 2166136261u;
    h = (h ^ frame_id) * 16777619u;
    h = (h ^ (uint32_t(dst_slot & 7u) | (uint32_t(epoch_id) << 8u))) * 16777619u;
    const uint16_t h16 = static_cast<uint16_t>((h >> 16u) ^ (h & 0xFFFFu));
    return (h16 != 0u) ? h16 : 1u;
}

inline constexpr uint16_t compute_causal_slot_tag16(uint32_t frame_id,
                                                    uint8_t  dst_slot,
                                                    uint16_t /*delta_q4*/,
                                                    uint8_t  epoch_id) noexcept {
    return compute_causal_slot_tag16(frame_id, dst_slot, epoch_id);
}

// Canonical 48-byte Gate M5 Duplex `C(t)` Feedback Datagram (`PC -> Phone`, `QoS2 CS6 / AC_VO`)
// + Gate M9.9 backward-compatible 12-byte V2 tail (`kBytesV2 = 60`: `ack_slot_mask` + `rx_slot_hash16[5]`).
// Legacy M7.1 receivers/transmitters read the first 48 bytes and ignore the 12-byte tail.
struct UllcCtrlFeedbackWire {
    static constexpr uint32_t kMagic   = 0x35434C55u; // "ULC5"
    static constexpr size_t   kBytes   = 48u;
    static constexpr size_t   kBytesV2 = 60u;

    uint32_t magic            = kMagic;
    uint32_t acked_frame_id   = 0u;
    uint16_t stream_id        = 0u;
    uint8_t  acked_slot       = 0u;
    uint8_t  tally_on_air     = 1u; // 1 = ProgramOnAir (`tx_hold_delay_us == 0` strictly!), 0 = PreviewOffAir
    uint16_t clean_sb_count   = 0u; // [0..4080]
    uint16_t lost_l2_pkts     = 0u; // Triggers `RefExcludesL2Hysteresis` on transmitter if > 0
    uint32_t tx_hold_delay_us = 0u; // 0 for ProgramOnAir; [0..5000] for colliding PreviewOffAir
    uint64_t echo_tx_ns       = 0ull;
    uint64_t rx_slot_fnv1a64  = 0ull; // Optional live closed-loop slot hash audit
    uint32_t rx_frames_total  = 0u;
    uint32_t fec_recovered    = 0u;
    uint32_t reserved         = 0u;

    // Gate M9.9 V2 causal slot hash extension (bytes 48..59)
    uint8_t                 ack_slot_mask         = 0u; // Bitmask [0..4] of clean valid slots in RX VRAM
    bool                    has_v2_slot_hashes    = false;
    bool                    is_tally_or_idle_ping = false; // True on urgent Tally / idle ULHI echo (never a frame loss)
    std::array<uint16_t, 5> rx_slot_hash16{};           // Causal tag16 of each clean RX slot (0 if dirty)
};

inline void serialize_ctrl_feedback(const UllcCtrlFeedbackWire& fb, uint8_t out[48]) noexcept {
    auto w16 = [](uint8_t* p, uint16_t v) { p[0] = uint8_t(v); p[1] = uint8_t(v >> 8u); };
    auto w32 = [](uint8_t* p, uint32_t v) {
        p[0] = uint8_t(v); p[1] = uint8_t(v >> 8u); p[2] = uint8_t(v >> 16u); p[3] = uint8_t(v >> 24u);
    };
    auto w64 = [&](uint8_t* p, uint64_t v) { w32(p, uint32_t(v)); w32(p + 4u, uint32_t(v >> 32u)); };

    w32(out +  0u, fb.magic);
    w32(out +  4u, fb.acked_frame_id);
    w16(out +  8u, fb.stream_id);
    out[10] = fb.acked_slot;
    out[11] = fb.tally_on_air;
    w16(out + 12u, fb.clean_sb_count);
    w16(out + 14u, fb.lost_l2_pkts);
    w32(out + 16u, fb.tx_hold_delay_us);
    w64(out + 20u, fb.echo_tx_ns);
    w64(out + 28u, fb.rx_slot_fnv1a64);
    w32(out + 36u, fb.rx_frames_total);
    w32(out + 40u, fb.fec_recovered);
    w32(out + 44u, fb.reserved);
}

inline void serialize_ctrl_feedback_v2(const UllcCtrlFeedbackWire& fb, uint8_t out[60]) noexcept {
    serialize_ctrl_feedback(fb, out);
    out[48] = static_cast<uint8_t>(fb.ack_slot_mask & 0x1Fu);
    out[49] = static_cast<uint8_t>(0x01u | (fb.is_tally_or_idle_ping ? 0x02u : 0u)); // bit0=V2 hashes, bit1=tally/idle ping
    for (size_t s = 0u; s < 5u; ++s) {
        const uint16_t h16 = ((fb.ack_slot_mask & (1u << s)) != 0u) ? fb.rx_slot_hash16[s] : 0u;
        out[50u + s * 2u + 0u] = static_cast<uint8_t>(h16 & 0xFFu);
        out[50u + s * 2u + 1u] = static_cast<uint8_t>((h16 >> 8u) & 0xFFu);
    }
}

inline bool parse_ctrl_feedback(const uint8_t* b, size_t len, UllcCtrlFeedbackWire& out) noexcept {
    if (!b || len < UllcCtrlFeedbackWire::kBytes) return false;
    auto r16 = [](const uint8_t* p) -> uint16_t { return uint16_t(p[0]) | (uint16_t(p[1]) << 8u); };
    auto r32 = [](const uint8_t* p) -> uint32_t {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
    };
    auto r64 = [&](const uint8_t* p) -> uint64_t { return uint64_t(r32(p)) | (uint64_t(r32(p + 4u)) << 32u); };

    const uint32_t mg = r32(b + 0u);
    if (mg != UllcCtrlFeedbackWire::kMagic) return false;
    out.magic            = mg;
    out.acked_frame_id   = r32(b +  4u);
    out.stream_id        = r16(b +  8u);
    out.acked_slot       = b[10];
    out.tally_on_air     = b[11];
    out.clean_sb_count   = r16(b + 12u);
    out.lost_l2_pkts     = r16(b + 14u);
    out.tx_hold_delay_us = r32(b + 16u);
    out.echo_tx_ns       = r64(b + 20u);
    out.rx_slot_fnv1a64  = r64(b + 28u);
    out.rx_frames_total  = r32(b + 36u);
    out.fec_recovered    = r32(b + 40u);
    out.reserved         = r32(b + 44u);
    if (len >= UllcCtrlFeedbackWire::kBytesV2 && (b[49] & 0x01u) != 0u) {
        out.has_v2_slot_hashes    = true;
        out.is_tally_or_idle_ping = ((b[49] & 0x02u) != 0u);
        out.ack_slot_mask         = static_cast<uint8_t>(b[48] & 0x1Fu);
        for (size_t s = 0u; s < 5u; ++s) {
            out.rx_slot_hash16[s] = r16(b + 50u + s * 2u);
        }
    } else {
        out.has_v2_slot_hashes    = false;
        out.is_tally_or_idle_ping = false;
        out.ack_slot_mask         = (out.clean_sb_count > 0u && out.acked_slot < 5u)
                                        ? static_cast<uint8_t>(1u << out.acked_slot)
                                        : 0u;
        out.rx_slot_hash16        = {0u, 0u, 0u, 0u, 0u};
    }
    return true;
}

#if defined(_WIN32)

struct UllcD3d11ReceiverConfig {
    uint16_t    listen_port          = 0u;     // 0 = Auto-allocate free port from Windows Firewall pool `51220..51235`!
    uint16_t    stream_id            = 1u;
    uint32_t    width                = 1920u;
    uint32_t    visible_height       = 1080u;
    uint64_t    obs_required_luid    = 0ull;   // Set by `obs-lanvid` from `gs_get_device_obj()` AdapterLuid!
    bool        is_obs_host          = false;  // True when running inside `obs64.exe`
    uint32_t    rans_worker_threads  = 4u;
    bool        compute_slot_hash    = false;  // Readback 64-bit FNV-1a for live audit mode
    std::string shm_tag_suffix{};
};

struct UllcD3d11ReceiverStats {
    bool     is_primary                    = false;
    uint16_t bound_udp_port                = 0u;
    uint32_t active_consumers              = 0u;
    uint32_t ring_generation               = 1u;
    uint32_t frame_width                   = 1920u;
    uint32_t frame_height                  = 1080u;
    uint8_t  epoch_id                      = 0u;
    uint8_t  thermal_level                 = 0u;
    uint8_t  battery_pct                   = 255u; // 0..100, 255 = unknown
    bool     battery_charging              = false;
    uint8_t  obs_tally_state               = 0u;   // 0=Standby, 1=Preview, 2=Program
    uint8_t  wifi_rate_scale_pct           = 100u; // Closed-loop Wi-Fi adaptive rate scale (35..100%)
    uint8_t  wifi_link_grade               = 0u;   // 0=Clean, 1=FEC Active, 2=Adaptive Trim
    float    audio_peak_dbfs               = -120.0f;
    float    audio_rms_dbfs                = -120.0f;
    bool     firewall_or_isolation_blocked = false;
    bool     gpu_is_integrated_with_discrete = false;
    bool     qwave_service_stopped         = false;
    uint32_t takeover_events               = 0u;
    double   last_takeover_ms              = 0.0;
    uint64_t adapter_luid                  = 0ull;
    uint64_t rx_packets                    = 0ull;
    uint64_t fec_recovered_pkts            = 0ull;
    uint64_t frames_reconstructed          = 0ull;
    uint64_t frames_partial                = 0ull; // published with dirty SBs (clean_sbs < total_sbs): loss beyond FEC
    uint64_t anchors_received              = 0ull;
    uint64_t ctrl_cs6_sent                 = 0ull;
    uint64_t urgent_tally_c_sent           = 0ull;
    bool     qos2_cs6_active               = false;
    double   measured_fps                  = 0.0;
    double   wire_mbps                     = 0.0;
    double   qdel_p99_ms                   = 0.0;
    double   cam_t_hal_p50_ms              = 42.86;
    double   estimated_photon_to_obs_ms    = 73.6;
    double   last_gpu_recon_us             = 0.0;
    double   last_rans_dec_us              = 0.0;
    uint32_t last_clean_sbs                = 0u;
    uint32_t total_sbs                     = 4080u;
    uint32_t active_tdma_hold_us           = 0u;
    uint8_t  effective_tally               = 0u; // 0=PreviewOffAir, 1=ProgramOnAir
    uint64_t last_slot_fnv1a64             = 0ull;
    uint64_t frame_event_signals           = 0ull;
    // Diagnostics: where a frame's SBs go missing inside the receiver (all cumulative)
    uint64_t alf_rx_pkts                   = 0ull; // ALF source datagrams reaped from the socket
    uint64_t alf_late_drops                = 0ull; // ALF of an already-finalized frame (arrived after its finalize)
    uint64_t alf_epoch_drops               = 0ull; // ALF of an older epoch
    uint64_t alf_decode_fail               = 0ull; // rANS decode rejected the datagram
    uint64_t fin_complete                  = 0ull; // finalized on the frame's last SB (zero-wait)
    uint64_t fin_next_frame                = 0ull; // finalized because the next frame's first packet arrived
    uint64_t fin_quiet_gap                 = 0ull; // finalized after batch-7 tails + silence (4 ms when L0 is complete)
    uint64_t fin_deadline                  = 0ull; // finalized by the partial-frame deadline
    uint64_t dirty_sb_no_l0                = 0ull; // dirty SBs missing L0 / L1 / L2 (summed over frames)
    uint64_t dirty_sb_no_l1                = 0ull;
    uint64_t dirty_sb_no_l2                = 0ull;
    double   max_recon_wall_us             = 0.0;  // max RX-thread time spent submitting one frame to the GPU
    uint64_t gpu_overload_drops            = 0ull; // frames not reconstructed: kMaxGpuInFlight already on the GPU
    uint64_t frames_poison_rejected        = 0ull; // Inter frames rejected before KMT due to invalid/unclean ref_slot
    uint32_t gpu_inflight_max              = 0u;   // deepest GPU queue seen
    double   shader_init_ms                = 0.0;  // wall time to get the 3 compute shaders (cache read or D3DCompile)
    uint32_t shader_cache_hits             = 0u;   // of those 3, how many came from %LOCALAPPDATA%\LanVid\hlsl_cache
};

class UllcD3d11ReceiverEngine {
public:
    UllcD3d11ReceiverEngine();
    ~UllcD3d11ReceiverEngine();

    UllcD3d11ReceiverEngine(const UllcD3d11ReceiverEngine&) = delete;
    UllcD3d11ReceiverEngine& operator=(const UllcD3d11ReceiverEngine&) = delete;

    // Standalone GPU init for deterministic `T25` silicon tests or manual reconstruction
    bool init_gpu_only(uint32_t width = 1920u,
                       uint32_t visible_height = 1080u,
                       uint64_t required_luid = 0ull);

    // Uploads an iniciales/seed YUV420 planar frame into VRAM `slot` (for closed-loop tests)
    bool upload_seed_slot_yuv(uint32_t slot,
                              const uint8_t* y_plane,
                              const uint8_t* cb_plane,
                              const uint8_t* cr_plane);

    // Executes the 3 UAV-barriered HLSL CS 5.0 dispatches on GPU, waits on `D3D11_QUERY_EVENT`,
    // and outputs exact hardware timestamp duration (`out_gpu_us`) & shared KMT handle (`out_shared_handle`).
    bool reconstruct_frame_gpu(std::span<const QuantizedSuperblock> frame_sbs,
                               const ReferenceSlotBank* slot_bank,
                               uint32_t cur_slot,
                               uint32_t fallback_slot,
                               uint16_t frame_delta_q4,
                               int32_t  batch_height_px,
                               int32_t  eff_y_clean,
                               bool     ref_excludes_l2,
                               bool     gmc_identity,
                               bool     use_single_step,
                               double&  out_gpu_us,
                               uint64_t& out_shared_handle,
                               bool     high_efficiency = false);

    // Reads back VRAM reference `slot` to CPU memory (used strictly by `T25` silicon bit-exact test!)
    bool readback_slot_yuv(uint32_t slot,
                           std::vector<uint8_t>& out_y,
                           std::vector<uint8_t>& out_cb,
                           std::vector<uint8_t>& out_cr);

    // Starts live coordinated Primary/Secondary UDP + EW-RLC + 4T rANS + D3D11 + SHM session
    bool start(const UllcD3d11ReceiverConfig& cfg);
    void stop();

    // Stops receiver and returns `true` STRICTLY if this process was the LAST remaining local consumer
    // in `consumer_pids[4]` (caller should send `LVSP_ULLC_STOP` to the camera ONLY when `true`!).
    bool stop_and_check_last_consumer();

    // Updates OBS Program/Preview Tally state in shared `Local\LanVidTdmaTable` (`obs_level`: 0=Standby, 1=Preview, 2=Program).
    // When `obs_level == 2` (`Preview -> Program`), wakes Primary immediately to emit out-of-band `QoS2 CS6 C(t)` in `< 1 ms`!
    void set_obs_tally_state(uint8_t obs_level) noexcept;

    // Called on out-of-band `LVSP_ULLC_EPOCH_INFO` from camera (lens switch, thermal status, t_hal update, or resolution change)
    void notify_epoch_info(uint8_t epoch_id, uint32_t width, uint32_t height,
                           uint8_t thermal_level = 0u, uint32_t cam_t_hal_p50_us = 0u) noexcept;

    // Updates camera's confirmed transmitted frame count from LVSP control channel for Firewall / AP-Isolation detection
    void notify_lvsp_camera_tx_frames(uint64_t tx_frames_sent) noexcept;

    // Gate M9: Updates camera battery state (0..100, 255=unknown), live LVSP mic Peak/RMS dBFS,
    // and LVSP control-channel connection state (starts 1.5 s UDP-blocked timer even before first epoch).
    void notify_battery_status(uint8_t battery_pct, bool charging) noexcept;
    void notify_audio_levels(float peak_dbfs, float rms_dbfs) noexcept;
    void notify_lvsp_connected(bool connected) noexcept;

    // Gate M6 §2.3: Pins reverse `QoS2 CS6 C(t)` routing to the camera's canonical control port (`LVSP_ULLC_START_ACK`)
    // so 4-socket Darwin `FixedDscpSocketBank` U2 (CS0) / U1 (CS1) source ports can never hijack `ctrl_peer`!
    void notify_camera_ctrl_port(uint16_t canonical_ctrl_port) noexcept;

    bool is_primary() const noexcept;
    uint16_t bound_udp_port() const noexcept;
    uint32_t ring_generation() const noexcept;
    uint32_t active_consumer_count() noexcept;

    // Zero-copy consumer query (works identically whether this instance is Primary OR Secondary!):
    // Returns true if a newer frame (`frame_seq > min_seq_exclusive`) is ready in the 3-slot DXGI shared ring.
    bool acquire_latest_shared_frame(uint64_t min_seq_exclusive, UllcSharedGpuSlot& out_slot) const noexcept;
    // Gate M6.1: same as above but returns the frame published `delay_frames` (0..4 @ 60 fps = 0..66.7 ms) before
    // the newest one, for aligning faster cameras (e.g. iOS ~42 ms) to slower ones (Android ~74 ms) in the mixer.
    // Index-only read from the 8-slot KMT ring: no extra copies or allocations.
    bool acquire_shared_frame_delayed(uint64_t min_seq_exclusive, uint32_t delay_frames,
                                      UllcSharedGpuSlot& out_slot) const noexcept;

    // Event-driven presenter wakeup (`Local\LanVidUllcFrameEvent_<stream_id>`):
    // Returns immediately if `published_seq > min_seq_exclusive`, else sleeps in `WaitForSingleObject(..., timeout_ms)`
    // and wakes in ~3 us the instant `D3D11_QUERY_EVENT` + `publish_gpu_frame` complete.
    bool wait_for_shared_frame(uint64_t min_seq_exclusive, uint32_t timeout_ms = 16u) const noexcept;

    uint64_t adapter_luid() const noexcept;
    std::string adapter_description() const;
    UllcD3d11ReceiverStats stats() const noexcept;

    // Helper: extracts packed 64-bit `AdapterLuid` from any existing `ID3D11Device*` (e.g. OBS `gs_get_device_obj()`)
    static uint64_t query_device_luid(void* id3d11_device_ptr) noexcept;

    // Gate M9 auto-diagnostics helpers (safe to call from OBS or Monitor before/without an active stream):
    // 1) Returns true if the specified adapter LUID is an integrated GPU while a discrete GPU (>= 2 GB VRAM) exists.
    static bool check_gpu_is_integrated_with_discrete(uint64_t adapter_luid) noexcept;
    // 2) Returns true if the Windows QWAVE service is installed/present but not in SERVICE_RUNNING state.
    static bool check_qwave_service_stopped() noexcept;

private:
    // Async halves of `reconstruct_frame_gpu`: the live RX thread submits a frame, keeps receiving, and publishes the
    // shared slot once `poll_frame_gpu` reports the GPU finished (the network thread never waits on D3D11).
    bool submit_frame_gpu(std::span<const QuantizedSuperblock> frame_sbs, const ReferenceSlotBank* slot_bank,
                          uint32_t cur_slot, uint32_t fallback_slot, uint16_t frame_delta_q4, int32_t batch_height_px,
                          int32_t eff_y_clean, bool ref_excludes_l2, bool gmc_identity, bool use_single_step,
                          uint32_t& out_ring, bool skip_slot_writeback = false,
                          const bool* clean_slot_mask = nullptr,
                          bool high_efficiency = false);
    bool poll_frame_gpu(uint32_t ring, bool block, double& out_gpu_us) noexcept;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // defined(_WIN32)

} // namespace ullc
