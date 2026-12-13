#pragma once

// ==============================================================================
// Gate M6 §3 — `ullc_ios_tx`: Live Production iOS / Apple Metal ULLC v12.2 Transmitter
//   - Zero-copy `AVCaptureVideoDataOutput` `'420f'` (`CVPixelBufferRef` IOSurface)
//     1-slot drop-oldest mailbox (`t_queue_ms < 0.5 ms`).
//   - Nanosecond `CMClockGetHostTimeClock()` `t_hal_ms` & `t_queue_ms` telemetry
//     aligned with Gate M1 iPhone 13 mini (`iPhone14,4`) PTS convention (`+1.70 ms`).
//   - 100 Hz `CMMotionManager` gyro ring + 8-batch rolling-shutter (`tau_rs = 7.80 ms`)
//     Hermitian integration + 4-DOF `VirtualOisObserver` + `WhipAnchorDelayGate` (15f).
//   - Live Apple Metal (MSL 2.4) dual-CB subframe encoder (`cb1a` Batch 0 -> 3T NEON
//     `rans4` + `EwRlc` + `CapacityPacedTxQueue` while `cb1b` runs Batches 1..7 + Recon).
//   - Normative AWDL Clean Slot Pinning (`T31`) + 4-socket Darwin paired WMM
//     (`SO_NET_SERVICE_TYPE` + `IP_TOS`) + dual-socket (`fd_cs6`/`fd_cs4`) `C(t)` Rx.
// ==============================================================================

#include <cstdint>
#include <memory>
#include <string>

namespace ullc {

struct IosLiveTxConfig {
    std::string dst_ipv4             = "127.0.0.1";
    uint16_t    dst_port             = 51220u;
    uint16_t    stream_id            = 1u;
    uint32_t    width                = 1920u;  // 1920 or 1280
    uint32_t    height               = 1080u;  // 1080 or 720
    uint32_t    target_fps           = 60u;    // 24, 25, 30, 50, or 60 fps
    uint32_t    on_air_kbps          = 35000u; // ProgramOnAir target kbps
    uint32_t    preview_kbps         = 12000u; // PreviewOffAir target kbps when auto_tally_bitrate == true
    bool        auto_tally_bitrate   = true;
    uint8_t     initial_tally_on_air = 1u;     // 1 = ProgramOnAir, 0 = PreviewOffAir
    uint8_t     initial_epoch_id     = 1u;     // 1..255
    bool        enable_warm_standby  = false;
    bool        enable_core_motion   = true;   // 100 Hz CMMotionManager on iOS device
    bool        audit_slot_hash      = false;  // Closed-loop 64-bit FNV-1a verification against PC C(t)
    // Gate M7 Preview cadence saver: while PreviewOffAir, encode every 2nd camera frame (30 fps) at the 60 fps
    // per-frame budget; the first ProgramOnAir frame is encoded at once. TX scheduling only, v12.2 unchanged.
    bool        preview_half_cadence = true;
};

struct IosLiveTxStats {
    uint64_t frames_captured         = 0ull;
    uint64_t frames_encoded          = 0ull;
    uint64_t frames_dropped_busy     = 0ull;
    uint64_t frames_cadence_skipped  = 0ull;   // Preview half cadence: camera frames intentionally not encoded
    uint64_t pkts_sent               = 0ull;
    uint64_t fec_repair_sent         = 0ull;
    uint64_t ctrl_cs6_rx             = 0ull;
    uint64_t ctrl_dscp48_rx          = 0ull;
    uint64_t hash_checks             = 0ull;
    uint64_t hash_matches            = 0ull;
    uint64_t hash_mismatches         = 0ull;
    uint64_t idr_frames_sent         = 0ull;   // Strictly 0 steady-state / AWDL recovery (only epoch/tally promotion anchors)
    uint64_t awdl_excursions_observed= 0ull;   // Count of radio/C(t) silence gaps >= 28 ms survived via pinned clean slot
    uint64_t imu_samples_rx          = 0ull;
    uint64_t ois_4dof_accepted       = 0ull;
    uint32_t whip_holdoff_remaining  = 0u;
    uint32_t last_rx_fec_healed      = 0u;
    uint32_t last_delta_q4           = 0u;
    uint32_t last_hold_delay_us      = 0u;
    uint16_t canonical_ctrl_port     = 0u;
    uint16_t cs4_video_port          = 0u;
    uint32_t active_width            = 1920u;
    uint32_t active_height           = 1080u;
    uint32_t active_fps              = 60u;
    uint32_t target_kbps             = 35000u;
    uint8_t  last_tally_on_air       = 1u;
    uint8_t  active_epoch_id         = 1u;
    uint8_t  clean_slot_count        = 0u;     // [0..5] CleanConfirmed slots (`5/5` in steady state, `>= 1` pinned under AWDL!)
    int8_t   pinned_slot_idx         = -1;
    uint8_t  thermal_state           = 0u;     // NSProcessInfoThermalState (0=nominal, 1=fair, 2=serious, 3=critical)
    uint8_t  probe_sub_shift         = 2u;     // 2 = 1/4 (1020 WG), 3 = 1/8 (510 WG thermal), 0 = full (720p)
    bool     warm_standby            = false;
    bool     ref_excludes_l2_active  = true;
    bool     metal_active            = false;
    double   avg_metal_gpu_ms        = 0.0;    // Hardware `GPUEndTime - GPUStartTime`
    double   last_metal_gpu_ms       = 0.0;
    double   gpu_crit_p50_ms         = 0.0;    // cb0 + cb1a (TX critical path), last 240 frames
    double   gpu_crit_p95_ms         = 0.0;
    double   gpu_total_p50_ms        = 0.0;    // cb0 + cb1a + cb1b, last 240 frames
    double   gpu_total_p95_ms        = 0.0;
    double   gpu_span_p50_ms         = 0.0;    // cb1b.GPUEnd - cb0.GPUStart (frame GPU occupancy incl. preemption)
    double   avg_b0_ready_ms         = 0.0;    // Subframe `cb1a` Batch 0 ready latency
    double   avg_rans_ms             = 0.0;
    double   avg_total_enc_ms        = 0.0;
    double   inst_bitrate_mbps       = 0.0;
    double   avg_bitrate_mbps        = 0.0;
    double   rtt_p50_ms              = 0.0;
    double   rtt_p95_ms              = 0.0;
    double   max_awdl_gap_ms         = 0.0;
    // AVFoundation PTS convention (calibrated in Gate M1 on iPhone 13 mini `iPhone14,4`, `+1.70 ms` mid-readout offset):
    //   `CMSampleBufferGetPresentationTimeStamp` records row-0 mid-exposure (`t_sof + 0.5 * t_exposure`), so row-0 end-of-exposure
    //   is `t_eof_row0 = t_pts + 0.5 * t_exposure`, yielding pure ISP + IOSurface delivery delay `t_hal_ms = t_cb - t_eof_row0` (~9..14 ms).
    double   t_hal_p50_ms            = 0.0;
    double   t_hal_p95_ms            = 0.0;
    double   t_hal_max_ms            = 0.0;
    double   t_queue_p50_ms          = 0.0;    // `t_metal_start - t_didOutputSampleBuffer` (< 0.5 ms via 1-slot drop-oldest!)
    double   t_queue_p95_ms          = 0.0;
    double   t_queue_max_ms          = 0.0;
    double   sensor_fps              = 0.0;
    double   last_exposure_ms        = 0.0;
    double   last_iso                = 0.0;
    double   last_omega_deg_s        = 0.0;
    std::string gpu_name{};
};

#if defined(__APPLE__)

class UllcIosLiveTransmitter {
public:
    UllcIosLiveTransmitter();
    ~UllcIosLiveTransmitter();

    UllcIosLiveTransmitter(const UllcIosLiveTransmitter&) = delete;
    UllcIosLiveTransmitter& operator=(const UllcIosLiveTransmitter&) = delete;

    bool start(const IosLiveTxConfig& cfg);
    void stop();
    bool is_running() const noexcept;

    uint16_t canonical_ctrl_port() const noexcept;
    uint16_t cs4_video_port() const noexcept;

    // Hot LVSP_ULLC_RECONFIG without restarting sockets or Metal device
    uint8_t reconfigure(uint32_t on_air_kbps,
                        uint32_t preview_kbps,
                        bool     auto_tally_bitrate,
                        uint32_t width,
                        uint32_t height,
                        uint32_t target_fps = 0u) noexcept;

    // Hot physical camera switch (`Back Wide <-> Ultra-Wide <-> Front`): increments `epoch_id` (1..255),
    // clears reference slots, updates intrinsics/mirror state, and forces 1 clean `S_anchor` frame!
    uint8_t bump_epoch_for_lens_switch(float fx_px = 0.0f,
                                       float fy_px = 0.0f,
                                       float cx_px = 0.0f,
                                       float cy_px = 0.0f,
                                       bool  is_front_camera = false) noexcept;

    // `NSProcessInfoThermalStateDidChangeNotification` hook (`0..3`; `>= 2` `.serious`/`.critical` -> `1/8` 510 WG probe + soft bitrate step-down)
    void set_thermal_state(int ns_process_info_thermal_state) noexcept;

    void notify_lvsp_keepalive() noexcept;

    // Zero-copy `AVCaptureVideoDataOutput` `'420f'` `CMSampleBufferRef` ingress (1-slot drop-oldest, 0 memcpy!).
    // If `fx_px <= 0`, automatically extracts `kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix` from `cm_sample_buffer`.
    bool push_sample_buffer(void*   cm_sample_buffer,
                            void*   session_sync_clock,
                            int64_t did_output_host_ns = 0,
                            int64_t exposure_ns = 8'333'333,
                            float   iso = 100.0f,
                            float   fx_px = 0.0f,
                            float   fy_px = 0.0f,
                            float   cx_px = 0.0f,
                            float   cy_px = 0.0f,
                            bool    is_front_camera = false) noexcept;

    // Optional raw planar YUV420 ingress (for headless tests / synthetic Topology A radio stress on iPhone via `devicectl`)
    bool push_planar_yuv420(const uint8_t* y_plane, int y_stride,
                            const uint8_t* cb_plane, const uint8_t* cr_plane, int uv_stride,
                            int width, int height,
                            int64_t pts_host_ns,
                            int64_t exposure_ns = 8'333'333) noexcept;

    // External IMU sample injection (used when CoreMotion is shared or replayed in tests)
    void push_imu_sample(int64_t host_ts_ns, float wx_rad_s, float wy_rad_s, float wz_rad_s) noexcept;

    IosLiveTxStats stats() const;
    std::string    format_summary() const;

private:
    bool skip_for_preview_cadence() noexcept;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Executes both `T30` (Metal == CPU 0 LSB + A15 stage profile) AND `T31` (60f & 100f AWDL Clean Slot Pinning
// + Darwin 4-socket `SO_NET_SERVICE_TYPE` + `IP_TOS` + dual-socket `C(t)` audit) directly on iOS / macOS hardware!
bool run_ios_m6_on_device_selftest(const char* pair_combo_bin_path, std::string& out_report);

#endif // defined(__APPLE__)

} // namespace ullc
