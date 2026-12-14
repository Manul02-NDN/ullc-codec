#pragma once

// ==============================================================================
// Gate M5.2 `ullc_android_tx` — Live Production Mobile ULLC v12.2 Transmitter
//   Stitches Camera2 YUV_420_888 (1080p60 / 720p60) + 400 Hz Gyro + OIS + IspPreIgnition ->
//   Vulkan Compute (E-DCT + 1/4 or 1/8 Thermal-Safe Probe + Delta* Solver) ->
//   3-Thread Parallel rANS4 (cpu5..7) -> Cauchy GF(256) EW-RLC ->
//   ConnectedDscpTransport (cpu4, SCM_IP_TOS CS4/CS1/CS0) + QoS2 CS6 C(t) Rx,
//   1-Frame Tally Promotion (Preview 12M <-> OnAir 35-65M), Hot Epoch Lens/Res
//   Switching, Warm Standby (< 100 ms resume), & Thermal Safeguard.
// ==============================================================================

#include <cstdint>
#include <memory>
#include <string>

namespace ullc {

struct AndroidLiveTxConfig {
    std::string dst_ipv4             = "127.0.0.1";
    uint16_t    dst_port             = 51220u;
    uint16_t    stream_id            = 1u;
    uint32_t    width                = 1920u;  // 1920 or 1280
    uint32_t    height               = 1080u;  // 1080 or 720
    uint32_t    target_fps           = 60u;    // 24, 25, 30, 50, or 60 fps
    uint32_t    target_mbps          = 35u;    // Legacy fallback if on_air_kbps == 0
    uint32_t    on_air_kbps          = 0u;     // ProgramOnAir target kbps (0 => target_mbps * 1000)
    uint32_t    preview_kbps         = 12000u; // PreviewOffAir target kbps when auto_tally_bitrate == true
    bool        auto_tally_bitrate   = true;   // Auto switch on_air_kbps <-> preview_kbps via C(t) Tally
    uint8_t     initial_tally_on_air = 1u;     // 1 = ProgramOnAir, 0 = PreviewOffAir (from LVSP_ULLC_START)
    uint8_t     initial_epoch_id     = 1u;     // 1..255 (0 reserved for legacy unstamped packets)
    bool        enable_warm_standby  = false;  // Pause Vulkan/UDP if C(t) & LVSP absent > 1.5 s, resume < 100 ms
    uint32_t    loss_inject_pct      = 0u;     // Optional mid-run loss injection (%) for keyframe-free recovery test
    uint32_t    loss_start_sec       = 25u;
    uint32_t    loss_end_sec         = 30u;
    bool        audit_slot_hash      = false;  // Compute normative 64-bit FNV-1a Y-slot hash to compare vs RX570 C(t)
    // Gate M7 Preview cadence saver: while PreviewOffAir, encode 30 fps (every 2nd frame of a 60 fps sensor, every
    // frame of a 30 fps one) with the 60 fps per-frame budget (half the radio airtime, GPU time and heat). The first
    // frame after ProgramOnAir is encoded at once. Purely a TX scheduling choice: the v12.2 bitstream and decoder are
    // unchanged.
    bool        preview_half_cadence = true;
    uint32_t    gpu_device_index     = 0u;      // Vulkan physical GPU index (0..N-1) for multi-GPU desktop hosts
};

struct AndroidLiveTxStats {
    uint64_t frames_captured        = 0ull;
    uint64_t frames_encoded         = 0ull;
    uint64_t frames_dropped_busy    = 0ull;
    uint64_t pkts_sent              = 0ull;
    uint64_t pkts_injected_loss     = 0ull;
    uint64_t fec_repair_sent        = 0ull;
    uint64_t ctrl_cs6_rx            = 0ull;
    uint64_t ctrl_dscp48_rx         = 0ull;
    uint64_t hash_checks            = 0ull;
    uint64_t hash_matches           = 0ull;
    uint64_t hash_mismatches        = 0ull;
    uint64_t idr_frames_sent        = 0ull; // Strictly 0 (rolling Intra wave + explicit epoch/tally anchors)
    uint64_t frames_cadence_skipped = 0ull; // Preview / thermal cadence: camera frames intentionally not encoded
    uint64_t imu_samples_rx         = 0ull;
    uint64_t ois_samples_rx         = 0ull;
    uint32_t last_rx_fec_healed     = 0u;
    uint32_t last_delta_q4          = 0u;
    uint32_t last_hold_delay_us     = 0u;
    uint16_t canonical_ctrl_port    = 0u;
    uint32_t active_width           = 1920u;
    uint32_t active_height          = 1080u;
    uint32_t active_fps             = 60u;
    uint32_t target_kbps            = 35000u;
    uint8_t  last_tally_on_air      = 0u;
    uint8_t  active_epoch_id        = 1u;
    uint8_t  clean_slot_count       = 0u;   // [0..5] confirmed clean reference slots
    uint8_t  thermal_status         = 0u;   // Android PowerManager THERMAL_STATUS_* (3 = SEVERE)
    bool     warm_standby           = false;
    bool     ref_excludes_l2_active = true;
    double   avg_gpu_ms             = 0.0;
    double   ema_prep_ms            = 0.0; // EMA: CPU upload of the camera planes (Vulkan) / residual prep (CPU path)
    double   ema_flush_ms           = 0.0; // EMA: recording + submitting the three command buffers
    double   ema_vk_run_ms          = 0.0; // EMA: GPU time to batch 0 (residual, E-DCT, probe, delta*, k6a)
    double   ema_quant_ms           = 0.0; // EMA: GPU quantization of batches 1..7 (CPU path: CPU quantization)
    double   ema_total_ms           = 0.0; // EMA: encoder thread CPU time per frame
    double   avg_rans_ms            = 0.0;
    double   avg_total_enc_ms       = 0.0;
    double   avg_bitrate_mbps       = 0.0;
    double   inst_bitrate_mbps      = 0.0;  // Rolling 0.5 s live wire bitrate for HUD
    double   gpu_freq_mhz           = 0.0;  // Estimated/observed GPU clock f_hat
    double   rtt_p50_ms             = 0.0;
    double   rtt_p95_ms             = 0.0;
    double   t_hal_p50_ms           = 0.0;  // t_onImageAvailable - (t_sensor_sof + t_exposure)
    double   t_hal_p95_ms           = 0.0;
    double   t_hal_max_ms           = 0.0;
    double   t_queue_p50_ms         = 0.0;  // t_vulkan_start - t_onImageAvailable
    double   t_queue_p95_ms         = 0.0;
    double   t_queue_max_ms         = 0.0;
    double   sensor_fps             = 0.0;  // Measured hardware sensor delivery rate from delta(t_sensor_sof)
    double   last_exposure_ms       = 0.0;
    bool     vulkan_active          = false;
    bool     ahb_zero_copy_active   = false;
    std::string gpu_name{};
};

class UllcAndroidLiveTransmitter {
public:
    UllcAndroidLiveTransmitter();
    ~UllcAndroidLiveTransmitter();

    UllcAndroidLiveTransmitter(const UllcAndroidLiveTransmitter&) = delete;
    UllcAndroidLiveTransmitter& operator=(const UllcAndroidLiveTransmitter&) = delete;

    bool start(const AndroidLiveTxConfig& cfg);
    void stop();
    bool is_running() const noexcept;

    uint16_t canonical_ctrl_port() const noexcept;

    // Hot LVSP_ULLC_RECONFIG: updates bitrates & target_fps immediately; if resolution changes (1080p <-> 720p),
    // bumps epoch_id, resets slots, and switches pipeline on the next frame without restarting sockets!
    uint8_t reconfigure(uint32_t on_air_kbps,
                        uint32_t preview_kbps,
                        bool     auto_tally_bitrate,
                        uint32_t width,
                        uint32_t height,
                        uint32_t target_fps = 0u) noexcept;

    // Hot lens switch (0.5x / 1x / 5x / Front): increments epoch_id (1..255), updates IMU-GMC intrinsics,
    // resets reference slots, and forces S_anchor on the very next frame without stopping Vulkan/UDP!
    uint8_t bump_epoch_for_lens_switch(float fx_px = 0.0f, float fy_px = 0.0f) noexcept;

    // PowerManager.OnThermalStatusChangedListener hook: >= 3 (SEVERE) -> 1/8 (510 WG) probe + -30% bitrate.
    void set_thermal_status(int android_thermal_status) noexcept;

    // Refreshes LVSP control keepalive and instantly wakes encoder from Warm Standby (< 5 ms).
    void notify_lvsp_keepalive() noexcept;

    // Non-blocking Camera2 YUV_420_888 ingress (drop-oldest 3-slot mailbox; auto-downscales 1080p -> 720p if needed)
    bool push_camera_yuv420(const uint8_t* y_src, int y_stride,
                            const uint8_t* u_src, const uint8_t* v_src,
                            int uv_row_stride, int uv_pixel_stride,
                            int src_w, int src_h,
                            int64_t frame_ts_ns,
                            int64_t exposure_ns,
                            int64_t t_hal_ns = -1,
                            int64_t on_avail_mono_ns = 0);

    // Gate M8-B: Zero-copy Camera2 PRIVATE AHardwareBuffer -> Vulkan k0_ahb_to_planar ingress.
    // Takes ownership of `acquire_fence_fd` (>= 0) and invokes `release_cb(release_ctx)` once k0 finishes or on drop.
    bool push_camera_ahb(void* ahb,
                         int acquire_fence_fd,
                         int src_w, int src_h,
                         int64_t frame_ts_ns,
                         int64_t exposure_ns,
                         int64_t t_hal_ns,
                         int64_t on_avail_mono_ns,
                         void (*release_cb)(void*),
                         void* release_ctx);

    // True when the active Vulkan device supports VK_ANDROID_external_memory_android_hardware_buffer + YCbCr conversion.
    bool ahb_zero_copy_supported() const noexcept;
    // Static probe (usable before start() so Camera2Streamer can choose AImageReader PRIVATE vs YUV_420_888).
    static bool probe_ahb_zero_copy_supported() noexcept;
    // Enumerates Vulkan 1.1 physical GPUs available to the live transmitter (0 when CPU fallback is used).
    static uint32_t vulkan_device_count() noexcept;
    static std::string vulkan_device_name(uint32_t device_index);
    // Asynchronously pre-compiles & caches the persistent VulkanTxEncoder pipelines in Standby so start() takes < 10 ms!
    void prewarm_vulkan_async() noexcept;
    // Requests clearing the cached VkImage/VkDeviceMemory AHB pool (async).
    void clear_ahb_cache() noexcept;
    // Synchronously drains any queued AHB frame, waits on enc_thread for all in-flight Vulkan k0 fences to finish,
    // invokes all AImage release callbacks, and clears the Vulkan AHB cache BEFORE AImageReader_delete() runs!
    void flush_and_clear_ahb() noexcept;

    void push_ois_shift(int64_t ts_ns, float shift_x_px, float shift_y_px);

    AndroidLiveTxStats stats() const;
    std::string format_summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ullc
