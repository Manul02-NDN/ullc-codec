#pragma once

// ==============================================================================
// Gate M5.4 `ullc_android_tx` — Live Android Mobile ULLC v12.2 1080p60 Transmitter
//   Stitches Camera2 YUV_420_888 + 400 Hz Gyro + OIS + IspPreIgnitionTracker ->
//   Vulkan Compute (E-DCT + 6-pt Probe + Delta* Solver + Quant) ->
//   3-Thread Parallel rANS4 (cpu5..7) -> Cauchy GF(256) EW-RLC ->
//   ConnectedDscpTransport (cpu4, SCM_IP_TOS CS4/CS1/CS0) + QoS2 CS6 C(t) Rx.
// ==============================================================================

#include <cstdint>
#include <memory>
#include <string>

namespace ullc {

struct AndroidLiveTxConfig {
    std::string dst_ipv4         = "127.0.0.1";
    uint16_t    dst_port         = 51480u;
    uint16_t    stream_id        = 1u;
    uint32_t    width            = 1920u;
    uint32_t    height           = 1080u;
    uint32_t    target_mbps      = 35u;
    uint32_t    loss_inject_pct  = 0u;   // Optional mid-run loss injection (%) for keyframe-free recovery test
    uint32_t    loss_start_sec   = 25u;
    uint32_t    loss_end_sec     = 30u;
    bool        audit_slot_hash  = false; // Compute normative 64-bit FNV-1a Y-slot hash to compare vs RX570 C(t)
};

struct AndroidLiveTxStats {
    uint64_t frames_captured      = 0ull;
    uint64_t frames_encoded       = 0ull;
    uint64_t frames_dropped_busy  = 0ull;
    uint64_t pkts_sent            = 0ull;
    uint64_t pkts_injected_loss   = 0ull;
    uint64_t fec_repair_sent      = 0ull;
    uint64_t ctrl_cs6_rx          = 0ull;
    uint64_t ctrl_dscp48_rx       = 0ull;
    uint64_t hash_checks          = 0ull;
    uint64_t hash_matches         = 0ull;
    uint64_t hash_mismatches      = 0ull;
    uint64_t idr_frames_sent      = 0ull; // Strictly 0 (rolling Intra wave only!)
    uint64_t imu_samples_rx       = 0ull;
    uint64_t ois_samples_rx       = 0ull;
    uint32_t last_rx_fec_healed   = 0u;
    uint32_t last_delta_q4        = 0u;
    uint32_t last_hold_delay_us   = 0u;
    uint8_t  last_tally_on_air    = 0u;
    double   avg_gpu_ms           = 0.0;
    double   avg_rans_ms          = 0.0;
    double   avg_total_enc_ms     = 0.0;
    double   avg_bitrate_mbps     = 0.0;
    double   rtt_p50_ms           = 0.0;
    double   t_hal_p50_ms         = 0.0; // t_onImageAvailable - (t_sensor_sof + t_exposure)
    double   t_hal_p95_ms         = 0.0;
    double   t_hal_max_ms         = 0.0;
    double   t_queue_p50_ms       = 0.0; // t_vulkan_start - t_onImageAvailable
    double   t_queue_p95_ms       = 0.0;
    double   t_queue_max_ms       = 0.0;
    double   sensor_fps           = 0.0; // Measured hardware sensor delivery rate from delta(t_sensor_sof)
    double   last_exposure_ms     = 0.0;
    bool     vulkan_active        = false;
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

    // Non-blocking Camera2 YUV_420_888 ingress (drop-oldest single-slot mailbox; never builds standing backlog!)
    bool push_camera_yuv420(const uint8_t* y_src, int y_stride,
                            const uint8_t* u_src, const uint8_t* v_src,
                            int uv_row_stride, int uv_pixel_stride,
                            int src_w, int src_h,
                            int64_t frame_ts_ns,
                            int64_t exposure_ns,
                            int64_t t_hal_ns = -1,
                            int64_t on_avail_mono_ns = 0);

    void push_ois_shift(int64_t ts_ns, float shift_x_px, float shift_y_px);

    AndroidLiveTxStats stats() const;
    std::string format_summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ullc
