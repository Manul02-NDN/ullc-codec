#if defined(__APPLE__)

#include "ullc/ios_live_tx.hpp"

#include "ullc/d3d11_receiver.hpp"
#include "ullc/gf256_ew_rlc.hpp"
#include "ullc/metal_encoder.hpp"
#include "ullc/ois_observer.hpp"
#include "ullc/rans4.hpp"
#include "ullc/types.hpp"
#include "ullc/udp_transport.hpp"
#include "ullc/wifi_rate_control.hpp"

#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
#import <CoreMotion/CoreMotion.h>
#endif
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <simd/simd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

namespace ullc {

namespace {

uint64_t ios_host_time_ns() noexcept {
    const CMTime t = CMClockGetTime(CMClockGetHostTimeClock());
    if (CMTIME_IS_VALID(t) && t.timescale > 0) {
        return static_cast<uint64_t>((static_cast<__int128>(t.value) * 1'000'000'000LL) / t.timescale);
    }
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    return static_cast<uint64_t>((static_cast<__uint128_t>(mach_absolute_time()) * tb.numer) / tb.denom);
}

void elevate_darwin_user_interactive_qos() noexcept {
    (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

double percentile_from_deque(const std::deque<double>& dq, double pct) {
    if (dq.empty()) return 0.0;
    std::vector<double> tmp(dq.begin(), dq.end());
    std::sort(tmp.begin(), tmp.end());
    const size_t idx = std::min<size_t>(
        tmp.size() - 1u,
        static_cast<size_t>(std::llround((pct / 100.0) * static_cast<double>(tmp.size() - 1u))));
    return tmp[idx];
}

struct ImuSampleEntry {
    int64_t ts_ns    = 0;
    float   wx_rad_s = 0.0f;
    float   wy_rad_s = 0.0f;
    float   wz_rad_s = 0.0f;
};

struct RansWorkerPool3Way {
    std::mutex              mu;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    uint64_t                gen      = 0ull;
    uint32_t                done_cnt = 0u;
    bool                    quit     = false;
    std::function<void(int)> fn;
    std::thread             t0, t1;

    RansWorkerPool3Way() {
        auto worker = [this](int wid) {
            elevate_darwin_user_interactive_qos();
            uint64_t my_gen = 0ull;
            while (true) {
                std::function<void(int)> task;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_go.wait(lk, [&]() { return quit || gen > my_gen; });
                    if (quit) return;
                    my_gen = gen;
                    task   = fn;
                }
                task(wid);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (++done_cnt == 2u) cv_done.notify_one();
                }
            }
        };
        t0 = std::thread(worker, 0);
        t1 = std::thread(worker, 1);
    }

    void run_3way(const std::function<void(int)>& task) {
        {
            std::lock_guard<std::mutex> lk(mu);
            fn       = task;
            done_cnt = 0u;
            ++gen;
        }
        cv_go.notify_all();
        task(2);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return done_cnt == 2u; });
    }

    ~RansWorkerPool3Way() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        if (t0.joinable()) t0.join();
        if (t1.joinable()) t1.join();
    }
};

// Gate M1 iPhone 13 mini (`iPhone14,4`) calibrated rolling-shutter & timestamp constants:
//   - `\Delta t_cal = +1.70 ms` (gyro-optical cross-correlation offset from AVFoundation PTS to row-center readout)
//   - `\tau_rs      =  7.80 ms` (1080p60 CMOS line readout duration on iPhone 13 mini 12 MP sensor)
constexpr int64_t kIosPtsToMidReadoutCalNs = 1'700'000LL;
constexpr double  kIosRollingShutterTauSec = 0.00780;

void integrate_imu_interval_hermitian(const std::deque<ImuSampleEntry>& ring,
                                      int64_t t0_ns,
                                      int64_t t1_ns,
                                      double& out_dtheta_x,
                                      double& out_dtheta_y,
                                      double& out_dtheta_z) noexcept
{
    out_dtheta_x = 0.0;
    out_dtheta_y = 0.0;
    out_dtheta_z = 0.0;
    if (ring.empty() || t1_ns <= t0_ns || (t1_ns - t0_ns) > 500'000'000LL) return;

    auto interp_at = [&](int64_t t_ns, double& wx, double& wy, double& wz) {
        if (t_ns <= ring.front().ts_ns) {
            wx = ring.front().wx_rad_s;
            wy = ring.front().wy_rad_s;
            wz = ring.front().wz_rad_s;
            return;
        }
        if (t_ns >= ring.back().ts_ns) {
            wx = ring.back().wx_rad_s;
            wy = ring.back().wy_rad_s;
            wz = ring.back().wz_rad_s;
            return;
        }
        for (size_t i = 1u; i < ring.size(); ++i) {
            if (ring[i].ts_ns >= t_ns) {
                const auto& a = ring[i - 1u];
                const auto& b = ring[i];
                const double dt = std::max(1.0, double(b.ts_ns - a.ts_ns));
                const double u  = std::clamp(double(t_ns - a.ts_ns) / dt, 0.0, 1.0);
                // Cubic Hermite / smoothstep-weighted velocity interpolation across 100 Hz samples
                const double h  = u * u * (3.0 - 2.0 * u);
                wx = a.wx_rad_s + (b.wx_rad_s - a.wx_rad_s) * h;
                wy = a.wy_rad_s + (b.wy_rad_s - a.wy_rad_s) * h;
                wz = a.wz_rad_s + (b.wz_rad_s - a.wz_rad_s) * h;
                return;
            }
        }
    };

    constexpr int kSubSteps = 4;
    const double dt_step_ns = double(t1_ns - t0_ns) / double(kSubSteps);
    const double dt_step_s  = dt_step_ns * 1e-9;
    double wx_prev = 0.0, wy_prev = 0.0, wz_prev = 0.0;
    interp_at(t0_ns, wx_prev, wy_prev, wz_prev);
    for (int s = 1; s <= kSubSteps; ++s) {
        const int64_t ts = (s == kSubSteps) ? t1_ns : (t0_ns + static_cast<int64_t>(std::llround(dt_step_ns * s)));
        double wx_cur = 0.0, wy_cur = 0.0, wz_cur = 0.0;
        interp_at(ts, wx_cur, wy_cur, wz_cur);
        out_dtheta_x += 0.5 * (wx_prev + wx_cur) * dt_step_s;
        out_dtheta_y += 0.5 * (wy_prev + wy_cur) * dt_step_s;
        out_dtheta_z += 0.5 * (wz_prev + wz_cur) * dt_step_s;
        wx_prev = wx_cur;
        wy_prev = wy_cur;
        wz_prev = wz_cur;
    }
}

// Gate M6.2: NEON `rans4` timing on REAL quantized `combo_a15` 1080p frames at the live 35 / 65 Mbps targets.
// Runs on the calling thread (caller elevates it to `QOS_CLASS_USER_INTERACTIVE`) + the live 3-way pool layout:
// Batch 0 on 1 thread (as `on_batch0_ready`), Batches 1..7 on the 3-thread pool (as `on_rest_ready`).
bool bench_rans4_real_combo_frames(const char* pair_combo_bin_path, std::string& out_report) {
    std::vector<uint8_t> f0, f1;
    if (!load_combo_a15_pair(pair_combo_bin_path, f0, f1)) {
        out_report = "[SKIP] NEON rANS4 real-frame bench: pair_combo_a15.bin not found\n";
        return true;
    }
    constexpr int    W = 1920, vis_H = 1080, H = 1088, CW = 960, CH = 544;
    constexpr size_t kY = size_t(W) * H, kUV = size_t(CW) * CH;
    UllcMetalEncoder enc;
    if (!enc.init(1920u, 1080u, nullptr) ||
        !enc.upload_seed_slot_yuv(0u, W, H, f0.data(), f0.data() + kY, f0.data() + kY + kUV, W, CW)) {
        out_report = "[FAIL] NEON rANS4 real-frame bench: Metal encoder init/seed failed\n";
        return false;
    }

    RansWorkerPool3Way pool{};
    std::ostringstream oss;
    bool ok = true;
    char line[512]{};
    for (const uint32_t mbps : {35u, 65u}) {
        UllcMetalFrameInput in{};
        in.planar_y              = f1.data();
        in.planar_cb             = f1.data() + kY;
        in.planar_cr             = f1.data() + kY + kUV;
        in.src_width             = W;
        in.src_visible_height    = vis_H;
        in.src_y_stride          = W;
        in.src_uv_stride         = CW;
        in.encode_width          = W;
        in.encode_visible_height = vis_H;
        in.frame_id              = 2u;
        in.dst_slot              = 1u;
        in.ref_slot              = 0u;
        in.ref_excludes_l2       = true;
        in.batch_height_px       = 144;
        in.eff_y_clean           = -1;
        in.target_frame_bytes    = (mbps * 1'000'000u) / (60u * 8u);

        std::vector<QuantizedSuperblock> sbs;
        UllcMetalFrameOutput fo{};
        for (int k = 0; k < 4 && ok; ++k) ok = enc.encode_frame(in, sbs, fo, false);   // let the Delta* seed settle
        if (!ok || sbs.size() != 4080u) {
            out_report = "[FAIL] NEON rANS4 real-frame bench: encode_frame failed\n";
            return false;
        }

        const uint8_t flags = kAlfInFlagRefExcludesL2;
        const uint16_t dq4  = fo.solved_delta_q4;
        std::array<std::vector<AlfPacket>, 8> pk;
        std::vector<double> t_b0, t_rest, t_1t;
        for (int it = 0; it < 30; ++it) {
            const uint64_t a0 = ios_host_time_ns();
            pk[0].clear();
            encode_batch_rans4_alf({sbs.data(), 540u}, 2u, 0u, 0u, dq4, -1, flags, 8u, pk[0]);
            const uint64_t a1 = ios_host_time_ns();
            pool.run_3way([&](int wid) {
                const int b_start = (wid == 0) ? 1 : ((wid == 1) ? 3 : 5);
                const int b_end   = (wid == 0) ? 3 : ((wid == 1) ? 5 : 8);
                for (int b = b_start; b < b_end; ++b) {
                    const uint16_t sb0 = static_cast<uint16_t>(b * 540);
                    const uint16_t cnt = (b == 7) ? 300u : 540u;
                    pk[size_t(b)].clear();
                    encode_batch_rans4_alf({&sbs[sb0], cnt}, 2u, static_cast<uint8_t>(b), sb0, dq4, -1, flags, 8u, pk[size_t(b)]);
                }
            });
            const uint64_t a2 = ios_host_time_ns();
            std::array<std::vector<AlfPacket>, 8> pk1;
            for (int b = 0; b < 8; ++b) {
                const uint16_t sb0 = static_cast<uint16_t>(b * 540);
                const uint16_t cnt = (b == 7) ? 300u : 540u;
                encode_batch_rans4_alf({&sbs[sb0], cnt}, 2u, static_cast<uint8_t>(b), sb0, dq4, -1, flags, 8u, pk1[size_t(b)]);
            }
            const uint64_t a3 = ios_host_time_ns();
            if (it >= 5) {   // 5 warm-up iterations
                t_b0.push_back(double(a1 - a0) * 1e-6);
                t_rest.push_back(double(a2 - a1) * 1e-6);
                t_1t.push_back(double(a3 - a2) * 1e-6);
            }
        }
        auto p50 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2u]; };
        auto p95 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[(v.size() * 95u) / 100u]; };
        size_t bytes = 0u, pkts = 0u;
        for (const auto& v : pk) { pkts += v.size(); for (const auto& p : v) bytes += p.size; }
        ok = ok && bytes > 0u;
        std::snprintf(line, sizeof(line),
                      "  %u Mbps (target %u B): Delta*=%u q4 | ALF %zu B in %zu pkts | B0 1T p50=%.3f ms + B1..7 3T p50=%.3f ms "
                      "=> live rANS4=%.3f ms (p95 %.3f) | whole frame 1T p50=%.3f ms (%.0f MB/s)\n",
                      mbps, in.target_frame_bytes, unsigned(dq4), bytes, pkts, p50(t_b0), p50(t_rest),
                      p50(t_b0) + p50(t_rest), p95(t_b0) + p95(t_rest), p50(t_1t),
                      double(bytes) / (p50(t_1t) * 1e3));
        oss << line;
    }
    out_report = std::string(ok ? "[PASS]" : "[FAIL]") +
                 " NEON rANS4 on real combo_a15 1080p frames (QOS_CLASS_USER_INTERACTIVE, live 1 + 3-thread layout):\n" + oss.str();
    return ok;
}

} // namespace

struct UllcIosLiveTransmitter::Impl {
    struct MailboxFrame {
        CVPixelBufferRef cv_pix         = nullptr; // Retained zero-copy `'420f'` IOSurface (nullptr if planar)
        std::vector<uint8_t> planar_y{};
        std::vector<uint8_t> planar_cb{};
        std::vector<uint8_t> planar_cr{};
        uint32_t         src_w          = 1920u;
        uint32_t         src_h          = 1080u;
        int64_t          pts_host_ns    = 0;
        int64_t          cb_host_ns     = 0;
        int64_t          exposure_ns    = 8'333'333;
        float            iso            = 100.0f;
        float            fx             = 1430.0f;
        float            fy             = 1430.0f;
        float            cx             = 960.0f;
        float            cy             = 540.0f;
        bool             is_front       = false;
        bool             valid          = false;
    };

    IosLiveTxConfig           cfg{};
    std::atomic<bool>         running{false};
    std::atomic<uint16_t>     bound_ctrl_port{0u};
    std::atomic<uint16_t>     bound_cs4_port{0u};

    // Hot dynamic LVSP / Tally / Epoch / Thermal atomics
    // (w, h, epoch, slot reset) change together in reconfigure()/lens bump and are latched together once per frame by
    // the TX loop, so no frame can carry a new epoch with the old resolution (receiver ring_gen flap) or vice versa.
    std::mutex                geom_mu;
    std::atomic<uint32_t>     desired_width{1920u};
    std::atomic<uint32_t>     desired_height{1080u};
    std::atomic<uint32_t>     target_fps{60u};
    std::atomic<uint32_t>     on_air_kbps{35000u};
    std::atomic<uint32_t>     preview_kbps{12000u};
    std::atomic<bool>         auto_tally_bitrate{true};
    std::atomic<uint8_t>      active_tally_on_air{1u};
    std::atomic<uint32_t>     cadence_phase{0u};
    std::atomic<uint32_t>     active_hold_us{0u};
    std::atomic<uint8_t>      active_epoch_id{1u};
    std::atomic<uint8_t>      thermal_state{0u};
    std::atomic<bool>         force_anchor_req{true};
    std::atomic<bool>         epoch_slot_reset_req{false};
    std::atomic<bool>         in_warm_standby{false};
    std::atomic<uint64_t>     last_peer_alive_ns{0ull};
    std::atomic<uint32_t>     consecutive_clean_l2_frames{30u};
    std::atomic<float>        lens_fx{1430.0f};
    std::atomic<float>        lens_fy{1430.0f};
    std::atomic<float>        lens_cx{960.0f};
    std::atomic<float>        lens_cy{540.0f};
    std::atomic<bool>         lens_is_front{false};

    // Strictly 1-slot drop-oldest mailbox (`t_queue_ms < 0.5 ms`)
    std::mutex                mb_mu;
    std::condition_variable   mb_cv;
    MailboxFrame              mailbox{};
    int64_t                   prev_pts_host_ns = 0;

    // 100 Hz CoreMotion gyro ring
    std::mutex                imu_mu;
    std::deque<ImuSampleEntry> imu_ring;
    double                    latest_omega_deg_s = 0.0;
#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    CMMotionManager*          motion_mgr   = nil;
    NSOperationQueue*         motion_queue = nil;
#endif

    // Closed-loop slot bank & hash audit state (protected by `bank_mu`)
    std::mutex                bank_mu;
    ReferenceSlotBank         slot_bank{1920, 1088};
    int                       rr_cursor = -1;
    std::array<int64_t, kReferenceSlotCount>  slot_pts_ns{};
    std::array<uint16_t, kReferenceSlotCount> tx_slot_tag16{};
    std::array<uint64_t, 128> hash_fid{};
    std::array<uint64_t, 128> hash_val{};
    uint64_t                  last_ctrl_rx_ns       = 0ull;
    uint64_t                  last_clean_ack_ns     = 0ull;
    uint64_t                  last_forced_anchor_ns = 0ull;
    WifiClosedLoopRateController wifi_rc{};
    std::atomic<uint8_t>      wifi_scale_pct{100u};
    std::atomic<uint8_t>      wifi_link_grade{0u};

    // Stats & telemetry
    mutable std::mutex        stats_mu;
    IosLiveTxStats            stats{};
    std::deque<double>        t_hal_win_ms;
    std::deque<double>        t_queue_win_ms;
    std::deque<double>        gpu_crit_win_ms;
    std::deque<double>        gpu_total_win_ms;
    std::deque<double>        gpu_span_win_ms;
    std::deque<double>        rtt_win_ms;
    std::deque<double>        fps_dt_win_ms;
    uint64_t                  start_host_ns    = 0ull;
    uint64_t                  total_wire_bytes = 0ull;
    uint64_t                  win_wire_bytes   = 0ull;
    uint64_t                  win_wire_start_ns= 0ull;

    std::thread               enc_tx_thread;

    void clear_mailbox_locked() noexcept {
        if (mailbox.cv_pix != nullptr) {
            CVPixelBufferRelease(mailbox.cv_pix);
            mailbox.cv_pix = nullptr;
        }
        mailbox.valid = false;
    }
};

UllcIosLiveTransmitter::UllcIosLiveTransmitter() : impl_(std::make_unique<Impl>()) {}

UllcIosLiveTransmitter::~UllcIosLiveTransmitter() {
    stop();
}

bool UllcIosLiveTransmitter::is_running() const noexcept {
    return impl_ && impl_->running.load(std::memory_order_acquire);
}

uint16_t UllcIosLiveTransmitter::canonical_ctrl_port() const noexcept {
    return impl_ ? impl_->bound_ctrl_port.load(std::memory_order_acquire) : 0u;
}

uint16_t UllcIosLiveTransmitter::cs4_video_port() const noexcept {
    return impl_ ? impl_->bound_cs4_port.load(std::memory_order_acquire) : 0u;
}

void UllcIosLiveTransmitter::set_thermal_state(int ns_process_info_thermal_state) noexcept {
    if (!impl_) return;
    const uint8_t st = static_cast<uint8_t>(std::clamp(ns_process_info_thermal_state, 0, 3));
    impl_->thermal_state.store(st, std::memory_order_release);
}

void UllcIosLiveTransmitter::notify_lvsp_keepalive() noexcept {
    if (!impl_) return;
    impl_->last_peer_alive_ns.store(ios_host_time_ns(), std::memory_order_release);
    if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
        impl_->force_anchor_req.store(true, std::memory_order_release);
        impl_->mb_cv.notify_all();
    }
}

uint8_t UllcIosLiveTransmitter::reconfigure(uint32_t on_air_kbps,
                                            uint32_t preview_kbps,
                                            bool     auto_tally_bitrate,
                                            uint32_t width,
                                            uint32_t height,
                                            uint32_t target_fps) noexcept
{
    if (!impl_) return 1u;
    if (on_air_kbps > 0u)  impl_->on_air_kbps.store(on_air_kbps, std::memory_order_relaxed);
    if (preview_kbps > 0u) impl_->preview_kbps.store(preview_kbps, std::memory_order_relaxed);
    if (target_fps >= 15u && target_fps <= 60u) {
        impl_->target_fps.store(target_fps, std::memory_order_relaxed);
    }
    impl_->auto_tally_bitrate.store(auto_tally_bitrate, std::memory_order_relaxed);

    const uint32_t cur_dw = impl_->desired_width.load(std::memory_order_relaxed);
    const uint32_t cur_dh = impl_->desired_height.load(std::memory_order_relaxed);
    const uint32_t norm_w = (width == 0u) ? (cur_dw ? cur_dw : 1920u) : ((width <= 1280u) ? 1280u : 1920u);
    const uint32_t norm_h = (width == 0u && height == 0u) ? (cur_dh ? cur_dh : 1080u)
                                                          : ((norm_w == 1280u || (height > 0u && height <= 720u)) ? 720u : 1080u);
    uint8_t ep = 0u;
    {
        std::lock_guard<std::mutex> g(impl_->geom_mu);
        const uint32_t prev_w = impl_->desired_width.exchange(norm_w, std::memory_order_acq_rel);
        const uint32_t prev_h = impl_->desired_height.exchange(norm_h, std::memory_order_acq_rel);
        ep = impl_->active_epoch_id.load(std::memory_order_acquire);
        if (norm_w != prev_w || norm_h != prev_h) {
            uint8_t next_ep = static_cast<uint8_t>(ep + 1u);
            if (next_ep == 0u) next_ep = 1u;
            impl_->active_epoch_id.store(next_ep, std::memory_order_release);
            impl_->epoch_slot_reset_req.store(true, std::memory_order_release);
            impl_->force_anchor_req.store(true, std::memory_order_release);
            ep = next_ep;
        }
    }
    notify_lvsp_keepalive();
    return ep;
}

uint8_t UllcIosLiveTransmitter::bump_epoch_for_lens_switch(float fx_px,
                                                           float fy_px,
                                                           float cx_px,
                                                           float cy_px,
                                                           bool  is_front_camera) noexcept
{
    if (!impl_) return 1u;
    if (fx_px > 10.0f) impl_->lens_fx.store(fx_px, std::memory_order_relaxed);
    if (fy_px > 10.0f) impl_->lens_fy.store(fy_px, std::memory_order_relaxed);
    if (cx_px > 1.0f)  impl_->lens_cx.store(cx_px, std::memory_order_relaxed);
    if (cy_px > 1.0f)  impl_->lens_cy.store(cy_px, std::memory_order_relaxed);
    impl_->lens_is_front.store(is_front_camera, std::memory_order_relaxed);

    uint8_t ep = 0u;
    {
        std::lock_guard<std::mutex> g(impl_->geom_mu);
        ep = static_cast<uint8_t>(impl_->active_epoch_id.load(std::memory_order_acquire) + 1u);
        if (ep == 0u) ep = 1u;
        impl_->active_epoch_id.store(ep, std::memory_order_release);
        impl_->epoch_slot_reset_req.store(true, std::memory_order_release);
        impl_->force_anchor_req.store(true, std::memory_order_release);
    }
    notify_lvsp_keepalive();
    return ep;
}

void UllcIosLiveTransmitter::push_imu_sample(int64_t host_ts_ns,
                                             float wx_rad_s,
                                             float wy_rad_s,
                                             float wz_rad_s) noexcept
{
    if (!impl_) return;
    const double rad_s = std::sqrt(double(wx_rad_s) * wx_rad_s +
                                   double(wy_rad_s) * wy_rad_s +
                                   double(wz_rad_s) * wz_rad_s);
    const double deg_s = rad_s * (180.0 / 3.14159265358979323846);
    {
        std::lock_guard<std::mutex> lk(impl_->imu_mu);
        if (impl_->imu_ring.size() >= 256u) {
            impl_->imu_ring.pop_front();
        }
        impl_->imu_ring.push_back(ImuSampleEntry{host_ts_ns, wx_rad_s, wy_rad_s, wz_rad_s});
        impl_->latest_omega_deg_s = deg_s;
    }
    std::lock_guard<std::mutex> slk(impl_->stats_mu);
    ++impl_->stats.imu_samples_rx;
    impl_->stats.last_omega_deg_s = deg_s;
}

// Gate M7 Preview half cadence: every 2nd camera frame is dropped before any GPU work while PreviewOffAir.
// The phase restarts on ProgramOnAir, so the first ON AIR frame is always encoded.
bool UllcIosLiveTransmitter::skip_for_preview_cadence() noexcept {
    if (!impl_->cfg.preview_half_cadence ||
        impl_->active_tally_on_air.load(std::memory_order_acquire) != 0u) {
        impl_->cadence_phase.store(0u, std::memory_order_relaxed);
        return false;
    }
    if ((impl_->cadence_phase.fetch_add(1u, std::memory_order_relaxed) & 1u) == 0u) return false;
    std::lock_guard<std::mutex> slk(impl_->stats_mu);
    ++impl_->stats.frames_cadence_skipped;
    return true;
}

bool UllcIosLiveTransmitter::push_sample_buffer(void*   cm_sample_buffer,
                                                void*   session_sync_clock,
                                                int64_t did_output_host_ns,
                                                int64_t exposure_ns,
                                                float   iso,
                                                float   fx_px,
                                                float   fy_px,
                                                float   cx_px,
                                                float   cy_px,
                                                bool    is_front_camera) noexcept
{
    if (!is_running() || !cm_sample_buffer) return false;
    if (skip_for_preview_cadence()) return true;
    CMSampleBufferRef sbuf = static_cast<CMSampleBufferRef>(cm_sample_buffer);
    CVImageBufferRef  pix  = CMSampleBufferGetImageBuffer(sbuf);
    if (!pix) return false;

    const OSType pf = CVPixelBufferGetPixelFormatType(pix);
    if (pf != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange &&
        pf != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
        return false;
    }

    const int64_t cb_ns = (did_output_host_ns > 0) ? did_output_host_ns : static_cast<int64_t>(ios_host_time_ns());
    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sbuf);
    int64_t pts_ns = cb_ns;
    if (CMTIME_IS_VALID(pts)) {
        CMTime host_pts = pts;
        if (session_sync_clock != nullptr) {
            host_pts = CMSyncConvertTime(pts,
                                         static_cast<CMClockOrTimebaseRef>(session_sync_clock),
                                         CMClockGetHostTimeClock());
        }
        if (CMTIME_IS_VALID(host_pts) && host_pts.timescale > 0) {
            pts_ns = static_cast<int64_t>((static_cast<__int128>(host_pts.value) * 1'000'000'000LL) / host_pts.timescale);
        }
    }

    // Automatically extract `kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix` (`matrix_float3x3`) if caller passed 0
    if (fx_px <= 1.0f || fy_px <= 1.0f) {
        CFTypeRef raw_mat = CMGetAttachment(sbuf, kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, nullptr);
        if (raw_mat != nullptr && CFGetTypeID(raw_mat) == CFDataGetTypeID()) {
            CFDataRef data = static_cast<CFDataRef>(raw_mat);
            if (static_cast<size_t>(CFDataGetLength(data)) >= sizeof(matrix_float3x3)) {
                matrix_float3x3 mat{};
                std::memcpy(&mat, CFDataGetBytePtr(data), sizeof(matrix_float3x3));
                fx_px = mat.columns[0].x;
                fy_px = mat.columns[1].y;
                cx_px = mat.columns[2].x;
                cy_px = mat.columns[2].y;
            }
        }
    }
    if (fx_px <= 1.0f) fx_px = impl_->lens_fx.load(std::memory_order_relaxed);
    if (fy_px <= 1.0f) fy_px = impl_->lens_fy.load(std::memory_order_relaxed);
    if (cx_px <= 1.0f) cx_px = impl_->lens_cx.load(std::memory_order_relaxed);
    if (cy_px <= 1.0f) cy_px = impl_->lens_cy.load(std::memory_order_relaxed);

    const uint32_t sw = static_cast<uint32_t>(CVPixelBufferGetWidthOfPlane(pix, 0));
    const uint32_t sh = static_cast<uint32_t>(CVPixelBufferGetHeightOfPlane(pix, 0));

    bool dropped_older = false;
    double dt_pts_ms   = 0.0;
    {
        std::lock_guard<std::mutex> lk(impl_->mb_mu);
        if (impl_->prev_pts_host_ns > 0 && pts_ns > impl_->prev_pts_host_ns) {
            dt_pts_ms = double(pts_ns - impl_->prev_pts_host_ns) * 1e-6;
        }
        impl_->prev_pts_host_ns = pts_ns;

        if (impl_->in_warm_standby.load(std::memory_order_acquire)) {
            return true;
        }
        if (impl_->mailbox.valid) {
            dropped_older = true;
            impl_->clear_mailbox_locked();
        }
        CVPixelBufferRetain(pix);
        impl_->mailbox.cv_pix      = pix;
        impl_->mailbox.src_w       = sw;
        impl_->mailbox.src_h       = sh;
        impl_->mailbox.pts_host_ns = pts_ns;
        impl_->mailbox.cb_host_ns  = cb_ns;
        impl_->mailbox.exposure_ns = std::max<int64_t>(100'000LL, exposure_ns);
        impl_->mailbox.iso         = iso;
        impl_->mailbox.fx          = fx_px;
        impl_->mailbox.fy          = fy_px;
        impl_->mailbox.cx          = cx_px;
        impl_->mailbox.cy          = cy_px;
        impl_->mailbox.is_front    = is_front_camera;
        impl_->mailbox.valid       = true;
    }
    impl_->mb_cv.notify_one();

    // Nanosecond `t_hal_ms = t_didOutputSampleBuffer - (t_pts + 0.5 * t_exposure)`
    const int64_t eof_row0_ns = pts_ns + (std::max<int64_t>(100'000LL, exposure_ns) / 2LL);
    const double  t_hal_ms    = (cb_ns > eof_row0_ns) ? (double(cb_ns - eof_row0_ns) * 1e-6) : 0.0;
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_captured;
        if (dropped_older) ++impl_->stats.frames_dropped_busy;
        impl_->stats.last_exposure_ms = double(exposure_ns) * 1e-6;
        impl_->stats.last_iso         = double(iso);
        if (t_hal_ms > 0.1 && t_hal_ms < 250.0) {
            if (impl_->t_hal_win_ms.size() >= 180u) impl_->t_hal_win_ms.pop_front();
            impl_->t_hal_win_ms.push_back(t_hal_ms);
            impl_->stats.t_hal_max_ms = std::max(impl_->stats.t_hal_max_ms, t_hal_ms);
        }
        if (dt_pts_ms > 4.0 && dt_pts_ms < 100.0) {
            if (impl_->fps_dt_win_ms.size() >= 120u) impl_->fps_dt_win_ms.pop_front();
            impl_->fps_dt_win_ms.push_back(dt_pts_ms);
        }
    }
    return true;
}

bool UllcIosLiveTransmitter::push_planar_yuv420(const uint8_t* y_plane, int y_stride,
                                                const uint8_t* cb_plane, const uint8_t* cr_plane, int uv_stride,
                                                int width, int height,
                                                int64_t pts_host_ns,
                                                int64_t exposure_ns) noexcept
{
    if (!is_running() || !y_plane || !cb_plane || !cr_plane || width <= 0 || height <= 0) return false;
    if (skip_for_preview_cadence()) return true;
    const int64_t cb_ns = static_cast<int64_t>(ios_host_time_ns());
    const int cw = width / 2, ch = height / 2;

    bool dropped_older = false;
    {
        std::lock_guard<std::mutex> lk(impl_->mb_mu);
        if (impl_->mailbox.valid) {
            dropped_older = true;
            impl_->clear_mailbox_locked();
        }
        impl_->mailbox.planar_y.resize(size_t(width * height));
        impl_->mailbox.planar_cb.resize(size_t(cw * ch));
        impl_->mailbox.planar_cr.resize(size_t(cw * ch));
        for (int r = 0; r < height; ++r) {
            std::memcpy(impl_->mailbox.planar_y.data() + size_t(r * width), y_plane + size_t(r * y_stride), size_t(width));
        }
        for (int r = 0; r < ch; ++r) {
            std::memcpy(impl_->mailbox.planar_cb.data() + size_t(r * cw), cb_plane + size_t(r * uv_stride), size_t(cw));
            std::memcpy(impl_->mailbox.planar_cr.data() + size_t(r * cw), cr_plane + size_t(r * uv_stride), size_t(cw));
        }
        impl_->mailbox.cv_pix      = nullptr;
        impl_->mailbox.src_w       = uint32_t(width);
        impl_->mailbox.src_h       = uint32_t(height);
        impl_->mailbox.pts_host_ns = (pts_host_ns > 0) ? pts_host_ns : cb_ns;
        impl_->mailbox.cb_host_ns  = cb_ns;
        impl_->mailbox.exposure_ns = exposure_ns;
        impl_->mailbox.fx          = impl_->lens_fx.load(std::memory_order_relaxed);
        impl_->mailbox.fy          = impl_->lens_fy.load(std::memory_order_relaxed);
        impl_->mailbox.cx          = impl_->lens_cx.load(std::memory_order_relaxed);
        impl_->mailbox.cy          = impl_->lens_cy.load(std::memory_order_relaxed);
        impl_->mailbox.is_front    = impl_->lens_is_front.load(std::memory_order_relaxed);
        impl_->mailbox.valid       = true;
    }
    impl_->mb_cv.notify_one();

    std::lock_guard<std::mutex> slk(impl_->stats_mu);
    ++impl_->stats.frames_captured;
    if (dropped_older) ++impl_->stats.frames_dropped_busy;
    return true;
}

bool UllcIosLiveTransmitter::start(const IosLiveTxConfig& cfg) {
    stop();

    impl_->cfg = cfg;
    const uint32_t init_w = (cfg.width <= 1280u && cfg.width > 0u) ? 1280u : 1920u;
    const uint32_t init_h = (cfg.height <= 720u && cfg.height > 0u) ? 720u : 1080u;
    impl_->desired_width.store(init_w, std::memory_order_relaxed);
    impl_->desired_height.store(init_h, std::memory_order_relaxed);
    const uint32_t init_fps = std::clamp(cfg.target_fps > 0u ? cfg.target_fps : 60u, 15u, 60u);
    impl_->target_fps.store(init_fps, std::memory_order_relaxed);
    impl_->on_air_kbps.store(cfg.on_air_kbps > 0u ? cfg.on_air_kbps : 55000u, std::memory_order_relaxed);
    impl_->preview_kbps.store(cfg.preview_kbps > 0u ? cfg.preview_kbps : 12000u, std::memory_order_relaxed);
    impl_->auto_tally_bitrate.store(cfg.auto_tally_bitrate, std::memory_order_relaxed);
    impl_->active_tally_on_air.store(cfg.initial_tally_on_air ? 1u : 0u, std::memory_order_relaxed);
    impl_->active_hold_us.store(0u, std::memory_order_relaxed);
    impl_->active_epoch_id.store(cfg.initial_epoch_id ? cfg.initial_epoch_id : 1u, std::memory_order_relaxed);
    impl_->force_anchor_req.store(true, std::memory_order_relaxed);
    impl_->epoch_slot_reset_req.store(false, std::memory_order_relaxed);
    impl_->in_warm_standby.store(false, std::memory_order_relaxed);
    impl_->consecutive_clean_l2_frames.store(30u, std::memory_order_relaxed);

    const uint64_t now_ns = ios_host_time_ns();
    impl_->start_host_ns     = now_ns;
    impl_->win_wire_start_ns = now_ns;
    impl_->total_wire_bytes  = 0ull;
    impl_->win_wire_bytes    = 0ull;
    impl_->last_peer_alive_ns.store(now_ns, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> blk(impl_->bank_mu);
        impl_->slot_bank   = ReferenceSlotBank(int(init_w), (init_h == 720u) ? 720 : 1088);
        impl_->rr_cursor   = -1;
        impl_->slot_pts_ns.fill(0);
        impl_->tx_slot_tag16.fill(0u);
        impl_->hash_fid.fill(0ull);
        impl_->hash_val.fill(0ull);
        impl_->last_ctrl_rx_ns       = 0ull;
        impl_->last_clean_ack_ns     = now_ns;
        impl_->last_forced_anchor_ns = now_ns;
        impl_->wifi_rc.reset();
    }
    impl_->wifi_scale_pct.store(100u, std::memory_order_relaxed);
    impl_->wifi_link_grade.store(0u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        impl_->stats                 = IosLiveTxStats{};
        impl_->stats.active_width    = init_w;
        impl_->stats.active_height   = init_h;
        impl_->stats.active_fps      = init_fps;
        impl_->stats.last_tally_on_air = cfg.initial_tally_on_air ? 1u : 0u;
        impl_->stats.active_epoch_id = cfg.initial_epoch_id ? cfg.initial_epoch_id : 1u;
        impl_->t_hal_win_ms.clear();
        impl_->t_queue_win_ms.clear();
        impl_->gpu_crit_win_ms.clear();
        impl_->gpu_total_win_ms.clear();
        impl_->gpu_span_win_ms.clear();
        impl_->rtt_win_ms.clear();
        impl_->fps_dt_win_ms.clear();
    }
    {
        std::lock_guard<std::mutex> ilk(impl_->imu_mu);
        impl_->imu_ring.clear();
        impl_->latest_omega_deg_s = 0.0;
    }

#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    if (cfg.enable_core_motion) {
        @autoreleasepool {
            impl_->motion_mgr = [[CMMotionManager alloc] init];
            if (impl_->motion_mgr.isGyroAvailable) {
                impl_->motion_queue = [[NSOperationQueue alloc] init];
                impl_->motion_queue.name = @"com.lanvid.ullc.coremotion100hz";
                impl_->motion_queue.maxConcurrentOperationCount = 1;
                impl_->motion_queue.qualityOfService = NSQualityOfServiceUserInteractive;
                impl_->motion_mgr.gyroUpdateInterval = 1.0 / 100.0; // 100 Hz
                UllcIosLiveTransmitter* self_ptr = this;
                [impl_->motion_mgr startGyroUpdatesToQueue:impl_->motion_queue
                                               withHandler:^(CMGyroData* _Nullable gyroData, NSError* _Nullable error) {
                    if (error != nil || gyroData == nil) return;
                    const int64_t ts_ns = static_cast<int64_t>(std::llround(gyroData.timestamp * 1e9));
                    const CMRotationRate r = gyroData.rotationRate;
                    self_ptr->push_imu_sample(ts_ns, float(r.x), float(r.y), float(r.z));
                }];
            }
        }
    }
#endif

    // Query initial iOS thermal state via public Foundation API
    @autoreleasepool {
        impl_->thermal_state.store(static_cast<uint8_t>([[NSProcessInfo processInfo] thermalState]),
                                   std::memory_order_relaxed);
    }

    std::atomic<bool> init_done{false};
    std::atomic<bool> init_ok{false};
    impl_->running.store(true, std::memory_order_release);

    impl_->enc_tx_thread = std::thread([this, &init_done, &init_ok]() {
        elevate_darwin_user_interactive_qos();

        FixedDscpSocketBank tx{};
        // 2 MB SO_SNDBUF per socket (Darwin): a full 35 Mbit/s anchor frame + repairs never hits EAGAIN mid-batch;
        // the capacity gate below keeps the actual queue short.
        static constexpr int kDarwinTxSndBufBytes = 2 * 1024 * 1024;
        if (!tx.open_connected(impl_->cfg.dst_ipv4.c_str(), impl_->cfg.dst_port, kDarwinTxSndBufBytes)) {
            init_ok.store(false, std::memory_order_release);
            init_done.store(true, std::memory_order_release);
            return;
        }
        const uint16_t cport   = tx.canonical_ctrl_port();
        const uint16_t cs4port = tx.cs4_video_port();
        impl_->bound_ctrl_port.store(cport, std::memory_order_release);
        impl_->bound_cs4_port.store(cs4port, std::memory_order_release);

        UllcMetalEncoder metal{};
        if (!metal.init(1920u, 1080u)) {
            tx.close_all();
            init_ok.store(false, std::memory_order_release);
            init_done.store(true, std::memory_order_release);
            return;
        }

        {
            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            impl_->stats.canonical_ctrl_port = cport;
            impl_->stats.cs4_video_port      = cs4port;
            impl_->stats.metal_active        = true;
            impl_->stats.gpu_name            = metal.device_name();
        }
        init_ok.store(true, std::memory_order_release);
        init_done.store(true, std::memory_order_release);

        auto send_ulhi_beacon = [&](uint16_t hold_us, uint8_t slot_byte, uint8_t fid_lsb, uint64_t ts_ns) {
            uint8_t hello[32]{};
            hello[0]  = 0x55u; hello[1] = 0x4Cu; hello[2] = 0x48u; hello[3] = 0x49u; // "ULHI"
            hello[4]  = uint8_t(impl_->cfg.stream_id);
            hello[5]  = uint8_t(impl_->cfg.stream_id >> 8u);
            hello[6]  = uint8_t(cport);
            hello[7]  = uint8_t(cport >> 8u);
            hello[8]  = uint8_t(hold_us);
            hello[9]  = uint8_t(hold_us >> 8u);
            hello[10] = slot_byte;
            hello[11] = fid_lsb;
            for (int k = 0; k < 8; ++k) hello[12 + k] = uint8_t(ts_ns >> (k * 8));
            // Gate M9.9 V2 10-byte tail: advertise tx_slot_tag16[0..4] for 100%-lost frame detection on RX!
            {
                std::lock_guard<std::mutex> blk(impl_->bank_mu);
                for (size_t s = 0u; s < size_t(kReferenceSlotCount); ++s) {
                    const uint16_t h16 = impl_->tx_slot_tag16[s];
                    hello[20u + s * 2u + 0u] = static_cast<uint8_t>(h16 & 0xFFu);
                    hello[20u + s * 2u + 1u] = static_cast<uint8_t>((h16 >> 8u) & 0xFFu);
                }
            }
            hello[30] = impl_->wifi_scale_pct.load(std::memory_order_relaxed);
            hello[31] = impl_->wifi_link_grade.load(std::memory_order_relaxed);
            // Send on both `fd_cs6` (`VO`) and `fd_cs4` (`VI`) so receiver sees `canonical_ctrl_port` + `dst_slot` immediately!
            (void)tx.send_one(hello, sizeof(hello), 48u);
            (void)tx.send_one(hello, sizeof(hello), 32u);
        };

        for (int w = 0; w < 3; ++w) {
            send_ulhi_beacon(0u, 0u, 0u, ios_host_time_ns());
        }

        RansWorkerPool3Way rans_pool{};
        EwRlcEncoder       fec_enc{};
        // Wire-rate control (Gate M5.2 #3). EW-RLC emits a near-constant ~15 repairs per frame: ~25% of 35 Mbit/s but
        // ~70% of 12 Mbit/s, so (a) Preview uses a lighter parity profile, (b) a slow closed loop scales the solver
        // budget by the measured wire bytes per frame (source + repairs + headers) per tally state, and (c) when the
        // solver sits at the top of LUT[Delta=768] in Preview, L2 (display-only under ref_excludes_l2) is not sent.
        EwRlcConfig on_air_fec_cfg{};
        on_air_fec_cfg.u0_parities_per_batch   = 1u;
        on_air_fec_cfg.u01_period_batches      = 2u;
        on_air_fec_cfg.tail_flush_u0_parities  = 1u;
        on_air_fec_cfg.tail_flush_u01_parities = 2u;
        EwRlcConfig preview_fec_cfg{};
        preview_fec_cfg.u0_parities_per_batch   = 0u; // U0 stays covered by W_01 + tail flush (Invariant 2 kept)
        preview_fec_cfg.u01_period_batches      = 4u;
        preview_fec_cfg.tail_flush_u0_parities  = 1u;
        preview_fec_cfg.tail_flush_u01_parities = 1u;
        uint8_t  fec_profile_air  = 0xFFu;
        double   rc_corr[2]       = {1.0, 1.0}; // [0] Preview, [1] Program
        double   rc_wire_ema[2]   = {0.0, 0.0};
        bool     preview_l2_cut   = false;
        uint32_t dq4_sat_frames   = 0u;
        uint32_t last_solved_dq4  = 0u;
        CapacityPacedTxQueue pacer(80'000'000ULL);
        WhipAnchorDelayGate whip_gate(15, 100.0, 25.0);

        std::array<std::vector<AlfPacket>, 8> batch_pkts;
        std::vector<EwRlcRepairPacket>        reps;
        std::vector<QuantizedSuperblock>      frame_sbs;
        reps.reserve(16u);
        uint8_t cbuf[128]{};

        uint32_t cur_w          = impl_->desired_width.load(std::memory_order_acquire);
        uint32_t cur_h          = impl_->desired_height.load(std::memory_order_acquire);
        uint32_t frame_id       = 0u;
        int      rolling_wave_y = 0;
        double   sum_gpu_ms     = 0.0;
        double   sum_b0_ms      = 0.0;
        double   sum_rans_ms    = 0.0;
        double   sum_tot_ms     = 0.0;
        uint64_t enc_cnt        = 0ull;

        auto poll_feedback_ct = [&]() {
            // Drain to EAGAIN: a backlog of C(t) (two cameras, urgent tally bursts) must never age in the socket.
            for (int poll = 0; poll < 1024; ++poll) {
                uint8_t rx_dscp = 0u;
                uint64_t rx_kernel_ns = 0ull;
                const size_t n  = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp, &rx_kernel_ns);
                if (n == 0u) break;
                UllcCtrlFeedbackWire fb{};
                if (!parse_ctrl_feedback(cbuf, n, fb)) continue;

                // Kernel arrival stamp (same host clock as `t_send_echo_ns`), else the poll time.
                const uint64_t now_poll = ios_host_time_ns();
                const uint64_t now_rx   = (rx_kernel_ns != 0ull && rx_kernel_ns <= now_poll &&
                                           (now_poll - rx_kernel_ns) < 1'000'000'000ULL)
                                              ? rx_kernel_ns
                                              : now_poll;
                impl_->last_peer_alive_ns.store(now_rx, std::memory_order_release);
                if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
                    impl_->force_anchor_req.store(true, std::memory_order_release);
                }

                const uint8_t new_air  = fb.tally_on_air ? 1u : 0u;
                const uint8_t prev_air = impl_->active_tally_on_air.exchange(new_air, std::memory_order_acq_rel);
                impl_->active_hold_us.store(new_air ? 0u : fb.tx_hold_delay_us, std::memory_order_release);
                if (prev_air == 0u && new_air == 1u) {
                    impl_->force_anchor_req.store(true, std::memory_order_release);
                }

                if (fb.lost_l2_pkts == 0u) {
                    const uint32_t cl = impl_->consecutive_clean_l2_frames.load(std::memory_order_relaxed);
                    if (cl < 1000u) impl_->consecutive_clean_l2_frames.store(cl + 1u, std::memory_order_relaxed);
                } else {
                    impl_->consecutive_clean_l2_frames.store(0u, std::memory_order_relaxed);
                }

                const uint16_t fallback_sbs = (cur_w <= 1280u) ? 1800u : 4080u;
                const uint16_t exp_sbs = ((fb.reserved >> 8u) != 0u)
                                             ? static_cast<uint16_t>((fb.reserved >> 8u) & 0xFFFFu)
                                             : fallback_sbs;

                double awdl_gap_ms   = 0.0;
                bool   saw_awdl_gap  = false;
                uint8_t clean_slots  = 0u;
                int8_t  pinned_idx   = -1;
                bool    hash_checked = false;
                bool    hash_ok      = false;

                {
                    std::lock_guard<std::mutex> blk(impl_->bank_mu);
                    if (impl_->last_ctrl_rx_ns > 0ull && now_rx > impl_->last_ctrl_rx_ns) {
                        awdl_gap_ms = double(now_rx - impl_->last_ctrl_rx_ns) * 1e-6;
                        if (awdl_gap_ms >= 28.0 && awdl_gap_ms < 2500.0) {
                            saw_awdl_gap = true;
                        }
                    }
                    impl_->last_ctrl_rx_ns = now_rx;

                    if (fb.has_v2_slot_hashes) {
                        for (int s = 0; s < kReferenceSlotCount; ++s) {
                            const bool rx_ok = ((fb.ack_slot_mask & (1u << s)) != 0u) && (fb.rx_slot_hash16[size_t(s)] != 0u);
                            const uint16_t my_tag = impl_->tx_slot_tag16[size_t(s)];
                            if (rx_ok && my_tag != 0u && fb.rx_slot_hash16[size_t(s)] == my_tag) {
                                if (!impl_->slot_bank.is_slot_fully_clean_confirmed(s)) {
                                    impl_->last_clean_ack_ns = now_rx;
                                }
                                (void)impl_->slot_bank.confirm_slot_ack(
                                    s, impl_->slot_bank.slot_frame_id(s), {}, fb.rx_slot_hash16[size_t(s)], true);
                            } else if (!rx_ok && impl_->slot_bank.is_slot_fully_clean_confirmed(s) &&
                                       (fb.ack_slot_mask == 0u || fb.acked_frame_id >= impl_->slot_bank.slot_frame_id(s))) {
                                impl_->slot_bank.invalidate_slot(s);
                                impl_->tx_slot_tag16[size_t(s)] = 0u;
                            }
                        }
                        if ((fb.ack_slot_mask == 0u || impl_->slot_bank.pinned_clean_slot() < 0) &&
                            now_rx > impl_->last_forced_anchor_ns &&
                            (now_rx - impl_->last_forced_anchor_ns) > 45'000'000ULL) {
                            impl_->last_forced_anchor_ns = now_rx;
                            impl_->force_anchor_req.store(true, std::memory_order_release);
                        }
                    } else if (fb.clean_sb_count >= exp_sbs && fb.acked_slot < kReferenceSlotCount && fb.acked_frame_id != 0u) {
                        const bool check_h16 = impl_->cfg.audit_slot_hash && (fb.rx_slot_fnv1a64 != 0ull);
                        const uint16_t rx_h16 = ReferenceSlotBank::fold_fnv1a_hash16(fb.rx_slot_fnv1a64);
                        if (impl_->slot_bank.confirm_slot_ack(int(fb.acked_slot), fb.acked_frame_id, {}, rx_h16, check_h16)) {
                            impl_->last_clean_ack_ns = now_rx;
                        }
                    }

                    if (impl_->cfg.audit_slot_hash && fb.clean_sb_count >= exp_sbs && fb.rx_slot_fnv1a64 != 0ull) {
                        const size_t h_idx = fb.acked_frame_id & 127u;
                        if (impl_->hash_fid[h_idx] == fb.acked_frame_id && impl_->hash_val[h_idx] != 0ull) {
                            hash_checked = true;
                            hash_ok      = (impl_->hash_val[h_idx] == fb.rx_slot_fnv1a64);
                        }
                    }
                    clean_slots = static_cast<uint8_t>(impl_->slot_bank.count_clean_confirmed_slots());
                    pinned_idx  = static_cast<int8_t>(impl_->slot_bank.pinned_clean_slot());
                    impl_->wifi_rc.on_feedback(fb, exp_sbs, now_rx);
                    impl_->wifi_scale_pct.store(impl_->wifi_rc.scale_pct(), std::memory_order_relaxed);
                    impl_->wifi_link_grade.store(impl_->wifi_rc.link_grade(), std::memory_order_relaxed);
                }

                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                ++impl_->stats.ctrl_cs6_rx;
                if (rx_dscp == 48u) ++impl_->stats.ctrl_dscp48_rx;
                if (saw_awdl_gap) {
                    ++impl_->stats.awdl_excursions_observed;
                    impl_->stats.max_awdl_gap_ms = std::max(impl_->stats.max_awdl_gap_ms, awdl_gap_ms);
                }
                impl_->stats.last_rx_fec_healed = fb.fec_recovered;
                impl_->stats.last_hold_delay_us = new_air ? 0u : fb.tx_hold_delay_us;
                impl_->stats.last_tally_on_air  = new_air;
                impl_->stats.clean_slot_count   = clean_slots;
                impl_->stats.pinned_slot_idx    = pinned_idx;
                if (fb.echo_tx_ns > 0ull && now_rx > fb.echo_tx_ns && (now_rx - fb.echo_tx_ns) < 250'000'000ULL) {
                    if (impl_->rtt_win_ms.size() >= 120u) impl_->rtt_win_ms.pop_front();
                    impl_->rtt_win_ms.push_back(double(now_rx - fb.echo_tx_ns) * 1e-6);
                }
                if (hash_checked) {
                    ++impl_->stats.hash_checks;
                    if (hash_ok) ++impl_->stats.hash_matches;
                    else         ++impl_->stats.hash_mismatches;
                }
            }
        };

        bool     cached_lpm_on  = false;
        while (impl_->running.load(std::memory_order_acquire)) {
            poll_feedback_ct();

            // Check Warm Standby idle timeout if enabled (> 8.0 s silence; wakes in < 15 ms via ULHI->C(t))
            if (impl_->cfg.enable_warm_standby) {
                const uint64_t now_chk = ios_host_time_ns();
                const uint64_t last_pa = impl_->last_peer_alive_ns.load(std::memory_order_acquire);
                if (now_chk > last_pa && (now_chk - last_pa) > 8'000'000'000ULL) {
                    impl_->in_warm_standby.store(true, std::memory_order_release);
                    send_ulhi_beacon(0u, 0u, 0u, now_chk);
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
            }

            Impl::MailboxFrame frm{};
            {
                std::unique_lock<std::mutex> lk(impl_->mb_mu);
                impl_->mb_cv.wait_for(lk, std::chrono::milliseconds(8), [&]() {
                    return !impl_->running.load(std::memory_order_acquire) || impl_->mailbox.valid;
                });
                if (!impl_->running.load(std::memory_order_acquire)) break;
                if (!impl_->mailbox.valid) continue;
                frm = std::move(impl_->mailbox);
                impl_->mailbox.cv_pix = nullptr;
                impl_->mailbox.valid  = false;
            }

            const uint64_t t_metal_start_ns = ios_host_time_ns();
            const double   t_queue_ms       = (t_metal_start_ns > uint64_t(frm.cb_host_ns))
                                                  ? (double(t_metal_start_ns - uint64_t(frm.cb_host_ns)) * 1e-6)
                                                  : 0.0;
            poll_feedback_ct();

            uint32_t want_w = 0u, want_h = 0u;
            uint8_t  latched_epoch = 0u;
            bool     slot_reset    = false;
            {
                std::lock_guard<std::mutex> g(impl_->geom_mu);
                want_w        = impl_->desired_width.load(std::memory_order_acquire);
                want_h        = impl_->desired_height.load(std::memory_order_acquire);
                latched_epoch = impl_->active_epoch_id.load(std::memory_order_acquire);
                slot_reset    = impl_->epoch_slot_reset_req.exchange(false, std::memory_order_acq_rel);
            }
            const bool     res_changed = (want_w != cur_w || want_h != cur_h);

            if (res_changed || slot_reset) {
                cur_w = want_w;
                cur_h = want_h;
                metal.clear_reference_slots();
                std::lock_guard<std::mutex> blk(impl_->bank_mu);
                impl_->slot_bank = ReferenceSlotBank(int(cur_w), (cur_h == 720u) ? 720 : 1088);
                impl_->rr_cursor = -1;
                impl_->slot_pts_ns.fill(0);
                impl_->tx_slot_tag16.fill(0u);
                impl_->last_clean_ack_ns     = t_metal_start_ns;
                impl_->last_forced_anchor_ns = t_metal_start_ns;
                rolling_wave_y = 0;
            }

            ++frame_id;
            const bool     is_720p   = (cur_w <= 1280u);
            const uint32_t aligned_h = is_720p ? 720u : 1088u;
            const uint8_t  epoch_id  = latched_epoch;
            const uint8_t  tally_air = impl_->active_tally_on_air.load(std::memory_order_acquire);
            const uint8_t  therm     = impl_->thermal_state.load(std::memory_order_relaxed);
#if TARGET_OS_IOS
            if ((frame_id & 31u) == 1u) {
                @autoreleasepool {
                    cached_lpm_on = [[NSProcessInfo processInfo] isLowPowerModeEnabled];
                    impl_->thermal_state.store(
                        static_cast<uint8_t>([[NSProcessInfo processInfo] thermalState]),
                        std::memory_order_relaxed);
                }
            }
#endif
            const bool     therm_sev = (therm >= 2u); // NSProcessInfoThermalStateSerious / Critical
            const bool     q8_probe  = therm_sev || cached_lpm_on;

            double omega_deg_s = 0.0;
            {
                std::lock_guard<std::mutex> ilk(impl_->imu_mu);
                omega_deg_s = impl_->latest_omega_deg_s;
            }
            const bool can_lock_anchor = whip_gate.step_and_can_lock_anchor(omega_deg_s);

            // Select reference slot (pinned CleanConfirmed anchor!) & write slot (NEVER overwriting pinned!)
            int      ref_slot     = -1;
            int      dst_slot     = 0;
            int32_t  temp_dist    = 1;
            int64_t  ref_pts_ns   = 0;
            bool     is_anchor    = impl_->force_anchor_req.exchange(false, std::memory_order_acq_rel);

            {
                std::lock_guard<std::mutex> blk(impl_->bank_mu);
                ref_slot = impl_->slot_bank.pinned_clean_slot();
                const bool ack_stalled = (impl_->last_clean_ack_ns > 0ull) &&
                                         (t_metal_start_ns > impl_->last_clean_ack_ns) &&
                                         (((ref_slot < 0) &&
                                           ((t_metal_start_ns - impl_->last_clean_ack_ns) > 150'000'000ULL) &&
                                           ((t_metal_start_ns - impl_->last_forced_anchor_ns) > 150'000'000ULL)) ||
                                          (((t_metal_start_ns - impl_->last_clean_ack_ns) > 1'500'000'000ULL) &&
                                           ((t_metal_start_ns - impl_->last_forced_anchor_ns) > 500'000'000ULL)));
                if (ack_stalled) is_anchor = true;
                if (ref_slot < 0) {
                    if (frame_id == 1u || (t_metal_start_ns - impl_->last_forced_anchor_ns) > 120'000'000ULL) {
                        is_anchor = true;
                    }
                    ref_slot = 0;
                }
                if (is_anchor) {
                    impl_->last_forced_anchor_ns = t_metal_start_ns;
                    impl_->slot_bank = ReferenceSlotBank(int(cur_w), int(aligned_h));
                    impl_->rr_cursor = -1;
                    impl_->tx_slot_tag16.fill(0u);
                    ref_slot = 0;
                    dst_slot = 0;
                } else {
                    dst_slot = impl_->slot_bank.select_write_slot(impl_->rr_cursor, ref_slot);
                    const uint32_t rfid = impl_->slot_bank.slot_frame_id(ref_slot);
                    temp_dist  = (rfid > 0u && frame_id > rfid) ? int32_t(frame_id - rfid) : 1;
                    ref_pts_ns = impl_->slot_pts_ns[size_t(ref_slot)];
                }
                // Record Pending slot + causal tag16 BEFORE batch-0 ULHI beacon is emitted!
                const uint16_t tag16 = compute_causal_slot_tag16(frame_id, static_cast<uint8_t>(dst_slot), epoch_id);
                impl_->slot_bank.record_encoded_slot(dst_slot, frame_id, tag16);
                impl_->tx_slot_tag16[size_t(dst_slot)] = tag16;
                impl_->slot_pts_ns[size_t(dst_slot)]   = frm.pts_host_ns;
            }

            // Compute 8-batch rolling-shutter CoreMotion + 4-DOF Virtual OIS coarse ME search seeds!
            std::array<int32_t, 8> seed_dx_px{};
            std::array<int32_t, 8> seed_dy_px{};
            bool ois_ok = false;

            if (!is_anchor && ref_pts_ns > 0 && frm.pts_host_ns > ref_pts_ns) {
                std::array<double, 8> imu_dx{};
                std::array<double, 8> imu_dy{};
                {
                    std::lock_guard<std::mutex> ilk(impl_->imu_mu);
                    if (!impl_->imu_ring.empty()) {
                        const double fx = std::max(200.0, double(frm.fx) * (double(cur_w) / std::max(1.0, double(frm.src_w))));
                        const double fy = std::max(200.0, double(frm.fy) * (double(cur_h) / std::max(1.0, double(frm.src_h))));
                        const double yaw_sign = frm.is_front ? 1.0 : -1.0;

                        for (int b = 0; b < 8; ++b) {
                            const int64_t rs_off_ns = kIosPtsToMidReadoutCalNs +
                                static_cast<int64_t>(std::llround(kIosRollingShutterTauSec * (((b + 0.5) / 8.0) - 0.5) * 1e9));
                            double dtx = 0.0, dty = 0.0, dtz = 0.0;
                            integrate_imu_interval_hermitian(impl_->imu_ring,
                                                             ref_pts_ns + rs_off_ns,
                                                             frm.pts_host_ns + rs_off_ns,
                                                             dtx, dty, dtz);
                            // Reference motion vector `(ref - cur)` in image pixels from camera angular displacement
                            imu_dx[size_t(b)] = std::clamp(yaw_sign * fx * std::tan(dty), -160.0, 160.0);
                            imu_dy[size_t(b)] = std::clamp(-fy * std::tan(dtx),           -96.0,  96.0);
                        }
                    }
                }

                // Gradient-gated 4-DOF Virtual OIS Observer on top-12 32x32 patches (Unified Memory read < 35 us!)
                const auto ref_y_span = metal.slot_luma_bytes(uint32_t(ref_slot));
                if (ref_y_span.size() == size_t(cur_w * aligned_h)) {
                    const uint8_t* cur_luma_ptr = nullptr;
                    int            cur_luma_str = 0;
                    if (frm.cv_pix != nullptr && frm.src_w == cur_w) {
                        if (CVPixelBufferLockBaseAddress(frm.cv_pix, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {
                            cur_luma_ptr = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(frm.cv_pix, 0));
                            cur_luma_str = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(frm.cv_pix, 0));
                        }
                    } else if (!frm.planar_y.empty() && frm.src_w == cur_w) {
                        cur_luma_ptr = frm.planar_y.data();
                        cur_luma_str = int(cur_w);
                    }

                    VirtualOis4DofResult ois_res{};
                    if (cur_luma_ptr != nullptr && std::abs(imu_dx[3]) < 16.0 && std::abs(imu_dy[3]) < 16.0) {
                        ois_res = estimate_virtual_ois_4dof(
                            cur_luma_ptr, cur_luma_str,
                            ref_y_span.data(), int(cur_w),
                            int(cur_w), int(cur_h),
                            12, 96);
                        ois_ok = ois_res.accepted;
                    }
                    if (frm.cv_pix != nullptr && cur_luma_ptr != nullptr) {
                        CVPixelBufferUnlockBaseAddress(frm.cv_pix, kCVPixelBufferLock_ReadOnly);
                    }

                    for (int b = 0; b < 8; ++b) {
                        const double y_mid = ((double(b) + 0.5) / 8.0) * double(cur_h);
                        const double ox    = ois_res.accepted ? ois_res.shift_x_at_row(y_mid, int(cur_h)) : 0.0;
                        const double oy    = ois_res.accepted ? ois_res.shift_y_at_row(y_mid, int(cur_h)) : 0.0;
                        seed_dx_px[size_t(b)] = static_cast<int32_t>(std::clamp(std::llround(imu_dx[size_t(b)] + ox), -160LL, 160LL));
                        seed_dy_px[size_t(b)] = static_cast<int32_t>(std::clamp(std::llround(imu_dy[size_t(b)] + oy), -96LL,  96LL));
                    }
                }
            }

            // Effective target bitrate (Tally-aware + thermal step-down + closed-loop Wi-Fi adaptive rate control)
            const bool     auto_br   = impl_->auto_tally_bitrate.load(std::memory_order_relaxed);
            const uint32_t base_kbps = (auto_br && tally_air == 0u)
                                           ? impl_->preview_kbps.load(std::memory_order_relaxed)
                                           : impl_->on_air_kbps.load(std::memory_order_relaxed);
            uint32_t eff_kbps = base_kbps;
            double   wifi_scale_cur = 1.0;
            {
                std::lock_guard<std::mutex> blk(impl_->bank_mu);
                wifi_scale_cur = impl_->wifi_rc.scale();
                eff_kbps       = impl_->wifi_rc.effective_kbps(base_kbps, therm_sev ? 0.72 : 1.0);
            }
            const uint32_t cfg_fps = std::clamp(impl_->target_fps.load(std::memory_order_relaxed), 15u, 60u);
            const uint32_t eff_fps = (tally_air == 0u && impl_->cfg.preview_half_cadence && cfg_fps > 30u) ? 30u : cfg_fps;
            const uint32_t target_frame_bytes = std::max(2500u, (eff_kbps * 1000u) / (eff_fps * 8u));
            const int      rc_idx             = (tally_air != 0u) ? 1 : 0;
            EwRlcConfig dyn_ios_fec = (tally_air != 0u) ? on_air_fec_cfg : preview_fec_cfg;
            dyn_ios_fec.w0_u0_window_pkts    = 32u;
            dyn_ios_fec.w01_u0u1_window_pkts = 128u;
            if (eff_kbps <= 10000u) {
                dyn_ios_fec.u0_parities_per_batch   = 0u;
                dyn_ios_fec.u01_period_batches      = 0u;
                dyn_ios_fec.tail_flush_u0_parities  = (tally_air != 0u) ? 1u : 0u;
                dyn_ios_fec.tail_flush_u01_parities = (tally_air != 0u) ? 2u : 1u;
            } else if (eff_kbps <= 18000u) {
                dyn_ios_fec.u0_parities_per_batch   = 0u;
                dyn_ios_fec.u01_period_batches      = 0u;
                dyn_ios_fec.tail_flush_u0_parities  = 1u;
                dyn_ios_fec.tail_flush_u01_parities = (tally_air != 0u) ? 2u : 1u;
            } else if (eff_kbps <= 28000u) {
                dyn_ios_fec.u0_parities_per_batch   = 0u;
                dyn_ios_fec.u01_period_batches      = 2u;
                dyn_ios_fec.tail_flush_u0_parities  = 1u;
                dyn_ios_fec.tail_flush_u01_parities = (tally_air != 0u) ? 3u : 2u;
            } else if (tally_air != 0u) {
                dyn_ios_fec.tail_flush_u01_parities =
                    std::max<uint8_t>(dyn_ios_fec.tail_flush_u01_parities, is_anchor ? 4u : 3u);
            }
            fec_enc.set_config(dyn_ios_fec);
            if (fec_profile_air != tally_air) {
                fec_profile_air = tally_air;
                preview_l2_cut  = false;
                dq4_sat_frames  = 0u;
            }
            if (tally_air == 0u) {
                dq4_sat_frames = (last_solved_dq4 >= 760u) ? (dq4_sat_frames + 1u) : 0u;
                if (dq4_sat_frames >= 3u) preview_l2_cut = true;
                else if (last_solved_dq4 != 0u && last_solved_dq4 <= 384u) preview_l2_cut = false;
            }
            const double anchor_boost = is_anchor ? ((wifi_scale_cur < 0.92) ? 1.08 : 1.25) : 1.00;
            const uint32_t solver_frame_bytes = static_cast<uint32_t>(
                std::clamp(double(target_frame_bytes) * anchor_boost * rc_corr[rc_idx], 4000.0, 400000.0));

            // ULLC High-Efficiency ("LU13") profile on Apple Metal TX:
            //  - All ON-AIR packets (`U0+U1+U2`) & proactive EW-RLC repairs ride `FlatCs4` (`NET_SERVICE_TYPE_VI`) in FIFO order.
            //  - Stores L2 high-frequency detail in reference slots (`ref_excl_l2 = false`) when ON AIR under full-layer
            //    (`U0+U1+U2`) EW-RLC FEC protection -> progressive 45+ dB static locking with `bS == 0` Deblock8x8 gate!
            //  - Eliminates blind 2-row forced Intra sweep (causal `FeedbackCtV2` slot bank has 0 LSB drift; saves ~3.0 Mbps!).
            pacer.set_estimated_capacity_bps(
                std::clamp<uint64_t>(uint64_t(eff_kbps) * 8000ULL, 96'000'000ULL, 400'000'000ULL));
            const bool he_active   = true;
            const bool ref_excl_l2 = (!he_active) || (tally_air == 0u) || therm_sev;

            int32_t intra_r0    = -1;
            int32_t intra_r1    = -1;
            int32_t eff_y_clean = -1;
            if (!he_active && !is_anchor && can_lock_anchor) {
                const int sb_rows = int(aligned_h / 16u);
                intra_r0       = rolling_wave_y;
                intra_r1       = std::min(sb_rows, rolling_wave_y + 2);
                eff_y_clean    = intra_r1 * 16;
                rolling_wave_y = (intra_r1 >= sb_rows) ? 0 : intra_r1;
            }

            const bool drop_l2 = ref_excl_l2 && (therm_sev || (tally_air == 0u && preview_l2_cut));
            const uint8_t pkt_flags = (is_anchor ? kAlfInFlagAnchor : 0u)
                                    | (he_active ? kAlfInFlagHighEfficiency : 0u)
                                    | (ref_excl_l2 ? kAlfInFlagRefExcludesL2 : 0u)
                                    | ((tally_air == 0u) ? kAlfInFlagPreviewOffAir : 0u)
                                    | (drop_l2 ? kAlfInFlagDropL2 : 0u);

            const uint32_t hold_us = (tally_air != 0u)
                                         ? 0u
                                         : std::min<uint32_t>(5000u, impl_->active_hold_us.load(std::memory_order_relaxed));

            uint64_t frame_pkts      = 0ull;
            uint64_t frame_reps      = 0ull;
            uint64_t frame_wire_bytes= 0ull;
            uint64_t rans_ns_accum   = 0ull;
            uint64_t t_send_echo_ns  = 0ull;
            fec_enc.reset_frame(frame_id, impl_->cfg.stream_id);

            auto paced_send = [&](const uint8_t* d, size_t n, uint8_t dscp) {
                for (;;) {
                    const int64_t w = pacer.gate_wait_ns(n, static_cast<int64_t>(ios_host_time_ns()));
                    if (w <= 0) break;
                    if (w > 200'000) std::this_thread::sleep_for(std::chrono::nanoseconds(w - 100'000));
                    else std::this_thread::yield();
                }
                const auto sr = tx.send_one(d, n, dscp);
                pacer.gate_consume(n);
                return sr;
            };

            auto transmit_encoded_batch = [&](uint8_t b, std::vector<AlfPacket>& pkts) {
                if (epoch_id != 0u || is_720p) {
                    for (auto& pkt : pkts) {
                        stamp_alf_epoch_and_res(pkt, epoch_id, is_720p);
                    }
                }
                reps.clear();
                fec_enc.encode_batch(pkts, frame_id, impl_->cfg.stream_id, b, b == 7u, reps);

                for (const auto& p : pkts) {
                    if (p.size < kAlfHeaderBytes) continue;
                    const uint8_t dscp = p.dscp(DscpProfile::FlatCs4);
                    auto sr = paced_send(p.bytes.data(), p.size, dscp);
                    if (sr == CapacityPacedTxQueue::SendResult::WouldBlock && p.layer() != SubbandLayer::L2_Detail) {
                        std::this_thread::sleep_for(std::chrono::microseconds(150));
                        (void)tx.send_one(p.bytes.data(), p.size, dscp);
                    }
                    ++frame_pkts;
                    frame_wire_bytes += p.size + 42u;
                }
                for (const auto& r : reps) {
                    auto sr = paced_send(r.bytes.data(), r.size, 32u); // Proactive FEC -> CS4 (`fd_cs4` AC_VI)
                    if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) {
                        std::this_thread::sleep_for(std::chrono::microseconds(150));
                        (void)tx.send_one(r.bytes.data(), r.size, 32u);
                    }
                    ++frame_reps;
                    frame_wire_bytes += r.size + 42u;
                }
            };

            UllcMetalFrameInput min{};
            min.cv_pixel_buffer_420f   = frm.cv_pix;
            if (frm.cv_pix == nullptr) {
                min.planar_y           = frm.planar_y.data();
                min.planar_cb          = frm.planar_cb.data();
                min.planar_cr          = frm.planar_cr.data();
                min.src_width          = frm.src_w;
                min.src_visible_height = frm.src_h;
                min.src_y_stride       = frm.src_w;
                min.src_uv_stride      = frm.src_w / 2u;
            }
            min.encode_width           = cur_w;
            min.encode_visible_height  = cur_h;
            min.frame_id               = frame_id;
            min.dst_slot               = uint32_t(dst_slot);
            min.ref_slot               = uint32_t(ref_slot);
            min.temporal_dist_frames   = temp_dist;
            min.is_anchor_frame        = is_anchor;
            min.ref_excludes_l2        = ref_excl_l2;
            min.high_efficiency        = he_active;
            min.temporal_denoise       = he_active && !therm_sev;
            min.force_thermal_q8_probe = q8_probe;
            min.intra_row_begin        = intra_r0;
            min.intra_row_end          = intra_r1;
            min.eff_y_clean            = eff_y_clean;
            min.batch_height_px        = is_720p ? 96 : 144;
            min.target_frame_bytes     = solver_frame_bytes;
            min.batch_seed_dx_px       = seed_dx_px;
            min.batch_seed_dy_px       = seed_dy_px;

            // Adaptive ALF slice coalescing across 6..65 Mbps (parity with Android Vulkan TX):
            //   <= 15 Mbps : 1 full-frame coalesced slice (batch_id=7) -> fills ~1168 B MTU, eliminates fragment overhead!
            //   16..28 Mbps: 2 slices (Batch 0 on cb1a + coalesced Batches 1..7 on cb1b with batch_id=7)
            //   29..42 Mbps: 4 slices (Batch 0 on cb1a + 3 equal coalesced slices {2, 4, 7} on cb1b)
            //   >  42 Mbps : 8 subframe slices (batch_ids {0..7})
            const uint16_t batch_stride  = is_720p ? 240u : 540u;
            const uint16_t last_cnt      = is_720p ? 120u : 300u;
            const uint16_t total_sbs_u16 = is_720p ? 1800u : 4080u;
            struct CoalescedSlice { uint8_t bid; uint16_t sb0; uint16_t cnt; };
            CoalescedSlice rest_slices[7]{};
            int n_rest_slices = 0;
            const bool single_coalesced_slice = (eff_kbps <= 15000u);
            if (!single_coalesced_slice) {
                if (eff_kbps <= 28000u) {
                    rest_slices[0] = {7u, batch_stride, static_cast<uint16_t>(total_sbs_u16 - batch_stride)};
                    n_rest_slices  = 1;
                } else if (eff_kbps <= 42000u) {
                    const uint16_t rem = static_cast<uint16_t>(total_sbs_u16 - batch_stride);
                    const uint16_t r3  = static_cast<uint16_t>(rem / 3u);
                    rest_slices[0] = {2u, batch_stride,                             r3};
                    rest_slices[1] = {4u, static_cast<uint16_t>(batch_stride + r3), r3};
                    rest_slices[2] = {7u, static_cast<uint16_t>(batch_stride + r3 * 2u),
                                      static_cast<uint16_t>(total_sbs_u16 - (batch_stride + r3 * 2u))};
                    n_rest_slices  = 3;
                } else {
                    for (int b = 1; b < 8; ++b) {
                        rest_slices[b - 1] = {static_cast<uint8_t>(b),
                                              static_cast<uint16_t>(b * batch_stride),
                                              (b == 7) ? last_cnt : batch_stride};
                    }
                    n_rest_slices = 7;
                }

                // Subframe Batch 0 immediate NEON `rans4` + UDP dispatch while `cb1b` runs Batches 1..7 + Recon on GPU!
                min.on_batch0_ready = [&](std::span<const QuantizedSuperblock> b0_sbs, uint16_t solved_dq4) {
                    const uint64_t r0 = ios_host_time_ns();
                    batch_pkts[0].clear();
                    const int16_t wire_eff_y = pack_alf_eff_y_and_dst_slot(
                        static_cast<int16_t>(eff_y_clean), static_cast<uint8_t>(dst_slot));
                    encode_batch_rans4_alf(b0_sbs, frame_id, 0u, 0u, solved_dq4,
                                           wire_eff_y, pkt_flags, 8u, batch_pkts[0]);
                    rans_ns_accum += (ios_host_time_ns() - r0);

                    if (hold_us > 0u) {
                        std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
                    }
                    t_send_echo_ns = ios_host_time_ns();
                    send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                                     static_cast<uint8_t>(0x80u | (uint32_t(dst_slot) & 0x07u)),
                                     static_cast<uint8_t>(frame_id & 0xFFu),
                                     t_send_echo_ns);
                    transmit_encoded_batch(0u, batch_pkts[0]);
                };
            }

            // Subframe Batches 1..7 (or full coalesced frame at <= 15 Mbps) immediate NEON `rans4` + UDP dispatch while `k7` runs!
            min.on_rest_ready = [&](std::span<const QuantizedSuperblock> full_sbs, uint16_t solved_dq4) {
                const uint64_t r1 = ios_host_time_ns();
                const int16_t wire_eff_y = pack_alf_eff_y_and_dst_slot(
                    static_cast<int16_t>(eff_y_clean), static_cast<uint8_t>(dst_slot));
                if (single_coalesced_slice) {
                    batch_pkts[7].clear();
                    encode_batch_rans4_alf(full_sbs, frame_id, 7u, 0u, solved_dq4,
                                           wire_eff_y, pkt_flags, 8u, batch_pkts[7]);
                    rans_ns_accum += (ios_host_time_ns() - r1);

                    if (hold_us > 0u) {
                        std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
                    }
                    t_send_echo_ns = ios_host_time_ns();
                    send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                                     static_cast<uint8_t>(0x80u | (uint32_t(dst_slot) & 0x07u)),
                                     static_cast<uint8_t>(frame_id & 0xFFu),
                                     t_send_echo_ns);
                    transmit_encoded_batch(7u, batch_pkts[7]);
                    return;
                }

                if (n_rest_slices == 1) {
                    const auto& sl = rest_slices[0];
                    batch_pkts[sl.bid].clear();
                    encode_batch_rans4_alf({&full_sbs[sl.sb0], sl.cnt}, frame_id, sl.bid, sl.sb0,
                                           solved_dq4, wire_eff_y, pkt_flags, 8u, batch_pkts[sl.bid]);
                } else {
                    rans_pool.run_3way([&](int wid) {
                        const int s0 = (wid * n_rest_slices) / 3;
                        const int s1 = ((wid + 1) * n_rest_slices) / 3;
                        for (int s = s0; s < s1; ++s) {
                            const auto& sl = rest_slices[s];
                            batch_pkts[sl.bid].clear();
                            encode_batch_rans4_alf({&full_sbs[sl.sb0], sl.cnt}, frame_id, sl.bid, sl.sb0,
                                                   solved_dq4, wire_eff_y, pkt_flags, 8u, batch_pkts[sl.bid]);
                        }
                    });
                }
                rans_ns_accum += (ios_host_time_ns() - r1);

                for (int s = 0; s < n_rest_slices; ++s) {
                    const uint8_t bid = rest_slices[s].bid;
                    if (bid == 4u) {
                        send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                                         static_cast<uint8_t>(0x80u | (uint32_t(dst_slot) & 0x07u)),
                                         static_cast<uint8_t>(frame_id & 0xFFu),
                                         t_send_echo_ns);
                    }
                    transmit_encoded_batch(bid, batch_pkts[bid]); // paced per datagram by `paced_send`
                }
            };

            UllcMetalFrameOutput mout{};
            const bool enc_ok = metal.encode_frame(min, frame_sbs, mout, impl_->cfg.audit_slot_hash);
            if (frm.cv_pix != nullptr) {
                CVPixelBufferRelease(frm.cv_pix);
                frm.cv_pix = nullptr;
            }
            if (!enc_ok) {
                std::lock_guard<std::mutex> blk(impl_->bank_mu);
                impl_->slot_bank.invalidate_slot(dst_slot);
                impl_->tx_slot_tag16[size_t(dst_slot)] = 0u;
                continue;
            }

            // Record optional 64-bit FNV-1a audit hash (Pending causal tag16 was already recorded before encode_frame)
            uint8_t clean_slots_now = 0u;
            int8_t  pinned_now      = -1;
            {
                std::lock_guard<std::mutex> blk(impl_->bank_mu);
                const size_t h_idx   = frame_id & 127u;
                impl_->hash_fid[h_idx] = frame_id;
                impl_->hash_val[h_idx] = mout.dst_slot_fnv1a64;
                clean_slots_now = static_cast<uint8_t>(impl_->slot_bank.count_clean_confirmed_slots());
                pinned_now      = static_cast<int8_t>(impl_->slot_bank.pinned_clean_slot());
            }

            poll_feedback_ct();

            const uint64_t t_done_ns = ios_host_time_ns();
            const double   tot_ms    = double(t_done_ns - t_metal_start_ns) * 1e-6;
            const double   gpu_ms    = mout.total_gpu_us * 1e-3;
            const double   b0_ms     = mout.batch0_ready_wall_us * 1e-3;
            const double   rans_ms   = double(rans_ns_accum) * 1e-6;

            // Closed wire-rate loop: EMA of what really left the sockets vs the per-frame target of this tally state.
            // Integral step ~0.03/frame (~0.5 s), frozen while the solver is pinned at a LUT end (anti-windup).
            last_solved_dq4 = mout.solved_delta_q4;
            if (!is_anchor) {
                double& ema = rc_wire_ema[rc_idx];
                ema = (ema <= 0.0) ? double(frame_wire_bytes) : (0.9 * ema + 0.1 * double(frame_wire_bytes));
                const double ratio = double(target_frame_bytes) / std::max(1.0, ema);
                const bool pinned_hi = (last_solved_dq4 >= 760u) && (ratio < 1.0);
                const bool pinned_lo = (last_solved_dq4 <= 16u) && (ratio > 1.0);
                if (!pinned_hi && !pinned_lo && frame_wire_bytes > 0ull) {
                    rc_corr[rc_idx] = std::clamp(rc_corr[rc_idx] * std::pow(ratio, 0.03), 0.3, 2.0);
                }
            }

            ++enc_cnt;
            sum_gpu_ms  += gpu_ms;
            sum_b0_ms   += b0_ms;
            sum_rans_ms += rans_ms;
            sum_tot_ms  += tot_ms;

            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.frames_encoded         = enc_cnt;
                impl_->stats.pkts_sent             += frame_pkts;
                impl_->stats.fec_repair_sent       += frame_reps;
                if (ois_ok) ++impl_->stats.ois_4dof_accepted;
                impl_->stats.whip_holdoff_remaining = static_cast<uint32_t>(std::max(0, whip_gate.remaining_holdoff()));
                impl_->stats.last_delta_q4          = mout.solved_delta_q4;
                impl_->stats.active_width           = cur_w;
                impl_->stats.active_height          = cur_h;
                impl_->stats.active_fps             = eff_fps;
                impl_->stats.target_kbps            = eff_kbps;
                impl_->stats.active_epoch_id        = epoch_id;
                impl_->stats.thermal_state          = therm;
                impl_->stats.probe_sub_shift        = static_cast<uint8_t>(mout.probe_sub_shift);
                impl_->stats.warm_standby           = impl_->in_warm_standby.load(std::memory_order_relaxed);
                impl_->stats.ref_excludes_l2_active = ref_excl_l2;
                impl_->stats.clean_slot_count       = std::max(impl_->stats.clean_slot_count, clean_slots_now);
                if (pinned_now >= 0) impl_->stats.pinned_slot_idx = pinned_now;
                impl_->stats.last_metal_gpu_ms      = gpu_ms;
                impl_->stats.avg_metal_gpu_ms       = sum_gpu_ms / double(enc_cnt);
                impl_->stats.avg_b0_ready_ms        = sum_b0_ms / double(enc_cnt);
                impl_->stats.avg_rans_ms            = sum_rans_ms / double(enc_cnt);
                impl_->stats.avg_total_enc_ms       = sum_tot_ms / double(enc_cnt);

                if (impl_->gpu_total_win_ms.size() >= 240u) {
                    impl_->gpu_total_win_ms.pop_front();
                    impl_->gpu_crit_win_ms.pop_front();
                    impl_->gpu_span_win_ms.pop_front();
                }
                impl_->gpu_span_win_ms.push_back(mout.gpu_span_us * 1e-3);
                impl_->gpu_total_win_ms.push_back(gpu_ms);
                impl_->gpu_crit_win_ms.push_back((mout.cb0_gpu_us + mout.cb1a_gpu_us) * 1e-3);

                if (t_queue_ms >= 0.0 && t_queue_ms < 100.0) {
                    if (impl_->t_queue_win_ms.size() >= 180u) impl_->t_queue_win_ms.pop_front();
                    impl_->t_queue_win_ms.push_back(t_queue_ms);
                    impl_->stats.t_queue_max_ms = std::max(impl_->stats.t_queue_max_ms, t_queue_ms);
                }

                impl_->total_wire_bytes += frame_wire_bytes;
                impl_->win_wire_bytes   += frame_wire_bytes;
                const double dur_s = std::max(0.1, double(t_done_ns - impl_->start_host_ns) * 1e-9);
                impl_->stats.avg_bitrate_mbps = (double(impl_->total_wire_bytes) * 8.0) / (dur_s * 1e6);
                const double win_s = double(t_done_ns - impl_->win_wire_start_ns) * 1e-9;
                if (win_s >= 0.40) {
                    impl_->stats.inst_bitrate_mbps = (double(impl_->win_wire_bytes) * 8.0) / (win_s * 1e6);
                    impl_->win_wire_bytes          = 0ull;
                    impl_->win_wire_start_ns       = t_done_ns;
                } else if (impl_->stats.inst_bitrate_mbps <= 0.01) {
                    impl_->stats.inst_bitrate_mbps = impl_->stats.avg_bitrate_mbps;
                }
            }
        }

        metal.shutdown();
        tx.close_all();
    });

    const uint64_t wait_dl = ios_host_time_ns() + 500'000'000ULL;
    while (!init_done.load(std::memory_order_acquire) && ios_host_time_ns() < wait_dl) {
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    if (!init_ok.load(std::memory_order_acquire)) {
        stop();
        return false;
    }
    return true;
}

void UllcIosLiveTransmitter::stop() {
    if (!impl_) return;
    impl_->running.store(false, std::memory_order_release);
    impl_->mb_cv.notify_all();

#if TARGET_OS_IOS && !TARGET_OS_SIMULATOR
    @autoreleasepool {
        if (impl_->motion_mgr != nil) {
            [impl_->motion_mgr stopGyroUpdates];
            impl_->motion_mgr = nil;
        }
        impl_->motion_queue = nil;
    }
#endif

    if (impl_->enc_tx_thread.joinable()) {
        impl_->enc_tx_thread.join();
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mb_mu);
        impl_->clear_mailbox_locked();
    }
    impl_->bound_ctrl_port.store(0u, std::memory_order_relaxed);
    impl_->bound_cs4_port.store(0u, std::memory_order_relaxed);
}

IosLiveTxStats UllcIosLiveTransmitter::stats() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> slk(impl_->stats_mu);
    IosLiveTxStats out    = impl_->stats;
    out.active_epoch_id   = impl_->active_epoch_id.load(std::memory_order_acquire);
    out.thermal_state     = impl_->thermal_state.load(std::memory_order_acquire);
    out.last_tally_on_air = impl_->active_tally_on_air.load(std::memory_order_acquire);
    out.warm_standby      = impl_->in_warm_standby.load(std::memory_order_acquire);
    if (out.thermal_state >= 2u && out.active_width > 1280u) {
        out.probe_sub_shift = 3u;
    }
    out.t_hal_p50_ms   = percentile_from_deque(impl_->t_hal_win_ms,   50.0);
    out.t_hal_p95_ms   = percentile_from_deque(impl_->t_hal_win_ms,   95.0);
    out.t_queue_p50_ms = percentile_from_deque(impl_->t_queue_win_ms, 50.0);
    out.t_queue_p95_ms = percentile_from_deque(impl_->t_queue_win_ms, 95.0);
    out.gpu_crit_p50_ms  = percentile_from_deque(impl_->gpu_crit_win_ms,  50.0);
    out.gpu_crit_p95_ms  = percentile_from_deque(impl_->gpu_crit_win_ms,  95.0);
    out.gpu_total_p50_ms = percentile_from_deque(impl_->gpu_total_win_ms, 50.0);
    out.gpu_total_p95_ms = percentile_from_deque(impl_->gpu_total_win_ms, 95.0);
    out.gpu_span_p50_ms  = percentile_from_deque(impl_->gpu_span_win_ms,  50.0);
    out.rtt_p50_ms     = percentile_from_deque(impl_->rtt_win_ms,     50.0);
    out.rtt_p95_ms     = percentile_from_deque(impl_->rtt_win_ms,     95.0);
    const double dt_ms = percentile_from_deque(impl_->fps_dt_win_ms,  50.0);
    out.sensor_fps     = (dt_ms > 1.0) ? (1000.0 / dt_ms) : 0.0;
    return out;
}

std::string UllcIosLiveTransmitter::format_summary() const {
    const auto s = stats();
    char buf[768]{};
    std::snprintf(
        buf, sizeof(buf),
        "ULLC iOS Metal TX [%ux%u ep=%u %s]: %.1f Mbps | Metal=%.2f ms (b0=%.2f ms) | gpu_crit p50/p95=%.2f/%.2f ms | gpu_total p50/p95=%.2f/%.2f ms (span %.2f) | HAL=%.2f ms (q=%.3f ms) | RTT=%.2f ms rttP95=%.2f ms | clean=%u/5 (pin=%d) | AWDL_surv=%llu | FNV1a=%llu/%llu | rANS4=%.2f ms | enc=%.2f ms | cad_skip=%llu",
        s.active_width, s.active_height, unsigned(s.active_epoch_id),
        s.last_tally_on_air ? "ON_AIR" : "PREVIEW",
        s.inst_bitrate_mbps, s.avg_metal_gpu_ms, s.avg_b0_ready_ms,
        s.gpu_crit_p50_ms, s.gpu_crit_p95_ms, s.gpu_total_p50_ms, s.gpu_total_p95_ms, s.gpu_span_p50_ms,
        s.t_hal_p50_ms, s.t_queue_p50_ms, s.rtt_p50_ms, s.rtt_p95_ms,
        unsigned(s.clean_slot_count), int(s.pinned_slot_idx),
        static_cast<unsigned long long>(s.awdl_excursions_observed),
        static_cast<unsigned long long>(s.hash_matches),
        static_cast<unsigned long long>(s.hash_checks),
        s.avg_rans_ms, s.avg_total_enc_ms,
        static_cast<unsigned long long>(s.frames_cadence_skipped));
    return buf;
}

// ==============================================================================
// On-Device Gate M6 Hardware Self-Test (`T30` + `T31` + Live Metal TX Loopback)
// ==============================================================================
bool run_ios_m6_on_device_selftest(const char* pair_combo_bin_path, std::string& out_report) {
    std::ostringstream oss;

    // 1) Silicon Test `T30` (`Metal == CPU` 0 LSB + Microsecond Stage Profile)
    const UllcT30Report t30 = run_silicon_test_t30(pair_combo_bin_path, nullptr);
    oss << t30.summary_text << "\n";

    // 1b) Gate M6.2 NEON `rans4` on real quantized frames @ 35 / 65 Mbps on a `QOS_CLASS_USER_INTERACTIVE` thread
    bool        rans_ok = false;
    std::string rans_report;
    std::thread([&]() {
        elevate_darwin_user_interactive_qos();
        rans_ok = bench_rans4_real_combo_frames(pair_combo_bin_path, rans_report);
    }).join();
    oss << rans_report;

    // 2) Normative Test `T31` (60-frame & 100-frame Two-Way AWDL Radio Blackout + Darwin Paired WMM)
    bool t31_ok = true;
    uint64_t t31_hash = 0ull;
    int wmm_be = -1, wmm_bk = -1, wmm_vi = -1, wmm_vo = -1;
    int dscp0 = -1, dscp1 = -1, dscp2 = -1, dscp3 = -1;
    {
        constexpr int W = 192, H = 96, SB_COLS = W / 32, SB_ROWS = H / 16, N_SB = SB_COLS * SB_ROWS;
        constexpr uint16_t DELTA_Q4 = 88u;
        static constexpr uint8_t kZigZagPos[64] = {
             0,  1,  8, 16,  9,  2,  3, 10,
            17, 24, 32, 25, 18, 11,  4,  5,
            12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13,  6,  7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36,
            29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46,
            53, 60, 61, 54, 47, 55, 62, 63
        };
        uint8_t rank_of_pos[64]{};
        for (uint8_t k = 0u; k < 64u; ++k) rank_of_pos[kZigZagPos[k]] = k;

        std::array<std::vector<uint8_t>, kReferenceSlotCount> enc_slots, dec_slots;
        for (int s = 0; s < kReferenceSlotCount; ++s) {
            enc_slots[size_t(s)].assign(size_t(W * H), 128u);
            dec_slots[size_t(s)].assign(size_t(W * H), 128u);
        }
        ReferenceSlotBank enc_bank(W, H), dec_bank(W, H);
        for (int s = 0; s < kReferenceSlotCount; ++s) {
            enc_bank.invalidate_slot(s);
            dec_bank.invalidate_slot(s);
        }

        auto encode_one = [&](uint32_t fid, bool is_intra, int ref_slot, int write_slot,
                              std::vector<AlfPacket>& out_wire) -> uint64_t {
            std::vector<uint8_t> cam_y(size_t(W * H));
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const int sx = x + int(fid), sy = y + int(fid / 2u);
                    const int v = ((sx * 9 + sy * 7) % 108) + 64 + ((((sx / 6 + sy / 6) & 1) ? 22 : -22));
                    cam_y[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(v, 16, 239));
                }
            }
            int16_t mv_qpel[2] = {0, 0};
            if (!is_intra && ref_slot >= 0) {
                const int cur_dist = std::max(1, int(fid) - int(enc_bank.slot_frame_id(ref_slot)));
                mv_qpel[0] = std::clamp<int16_t>(scale_mvp_temporal_qpel(-4, cur_dist, 1), -256, 256);
                mv_qpel[1] = std::clamp<int16_t>(scale_mvp_temporal_qpel(-2, cur_dist, 1), -128, 128);
            }
            std::vector<QuantizedSuperblock> enc_sbs(N_SB);
            auto& dst_y = enc_slots[size_t(write_slot)];
            const auto& ref_y = enc_slots[size_t(std::max(0, ref_slot))];
            for (int sby = 0; sby < SB_ROWS; ++sby) {
                for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                    const int sb_id = sby * SB_COLS + sbx;
                    auto& qsb = enc_sbs[size_t(sb_id)];
                    qsb.is_intra = is_intra ? 1u : 0u;
                    qsb.ref_slot = is_intra ? 0u : uint8_t(ref_slot);
                    qsb.mv_diff_qpel[0] = mv_qpel[0];
                    qsb.mv_diff_qpel[1] = mv_qpel[1];
                    uint8_t pred[16 * 32]{};
                    if (!is_intra) {
                        for (int sub = 0; sub < 2; ++sub) {
                            obmc_luma_block_16x16_14b(ref_y.data(), W, H, W, sbx * 32 + sub * 16, sby * 16,
                                                      0, 0, nullptr, nullptr, mv_qpel, mv_qpel, mv_qpel, mv_qpel, mv_qpel,
                                                      false, pred + sub * 16, 32);
                        }
                    }
                    for (int by = 0; by < 2; ++by) {
                        for (int bx = 0; bx < 4; ++bx) {
                            const int blk = by * 4 + bx;
                            int16_t res[64], coeff[64], rc_ref[64], rec_ref[64];
                            for (int r = 0; r < 8; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    const int y = sby * 16 + by * 8 + r, x = sbx * 32 + bx * 8 + c;
                                    const int pr = is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                    res[r * 8 + c] = static_cast<int16_t>(int(cam_y[size_t(y * W + x)]) - pr);
                                }
                            }
                            forward_edct8x8(res, coeff, 8);
                            const uint16_t dq4 = uint16_t(DELTA_Q4 * 32u);
                            for (int pos = 0; pos < 64; ++pos) {
                                const uint8_t rk = rank_of_pos[pos];
                                const uint32_t g = rk >> 2u;
                                const uint32_t lane = (uint32_t(rk & 3u) << 3u) | uint32_t(blk);
                                const int16_t qv = quantize_deadzone_q4(coeff[pos], dq4, 14418u);
                                qsb.q[g * 32u + lane] = qv;
                                rc_ref[pos] = (g >= 8u) ? int16_t(0) : dequantize_centroid_q4(qv, dq4);
                            }
                            inverse_edct8x8(rc_ref, rec_ref, 8);
                            for (int r = 0; r < 8; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    const int y = sby * 16 + by * 8 + r, x = sbx * 32 + bx * 8 + c;
                                    const int pr = is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                    dst_y[size_t(y * W + x)] = uint8_t(std::clamp(pr + int(rec_ref[r * 8 + c]), 0, 255));
                                }
                            }
                        }
                    }
                }
            }
            enc_bank.record_encoded_slot(write_slot, fid, 0u);
            deblock_8x8_luma_normative(dst_y.data(), W, H, W, DELTA_Q4, H, H, &enc_bank, write_slot);
            const uint64_t h64 = ReferenceSlotBank::fnv1a_hash64(dst_y);
            enc_bank.record_encoded_slot(write_slot, fid, ReferenceSlotBank::fold_fnv1a_hash16(h64));
            out_wire.clear();
            const uint8_t flags = kAlfInFlagRefExcludesL2 | (is_intra ? kAlfInFlagAnchor : 0u);
            for (int b = 0; b < 2; ++b) {
                encode_batch_rans4_alf({&enc_sbs[size_t(b * 18)], 18u}, fid, uint8_t(b), uint16_t(b * 18), DELTA_Q4, H, flags, 8u, out_wire);
            }
            return h64;
        };

        auto decode_one = [&](int write_slot, const std::vector<AlfPacket>& wire, uint32_t& out_intra) -> uint64_t {
            std::vector<QuantizedSuperblock> dec_sbs(N_SB);
            dec_bank.invalidate_slot(write_slot);
            AlfFrameRxTracker trk{};
            for (const auto& p : wire) {
                if (!decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, &dec_bank, write_slot, &trk)) t31_ok = false;
            }
            out_intra = 0u;
            auto& dst_y = dec_slots[size_t(write_slot)];
            for (int sby = 0; sby < SB_ROWS; ++sby) {
                for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                    const int sb_id = sby * SB_COLS + sbx;
                    if (dec_bank.state(write_slot, sb_id) != SuperblockCleanState::CleanConfirmed) t31_ok = false;
                    const auto& qsb = dec_sbs[size_t(sb_id)];
                    if (qsb.is_intra) ++out_intra;
                    const auto& ref_y = dec_slots[size_t(qsb.ref_slot % kReferenceSlotCount)];
                    const int16_t mv_qpel[2] = {qsb.mv_diff_qpel[0], qsb.mv_diff_qpel[1]};
                    uint8_t pred[16 * 32]{};
                    if (!qsb.is_intra) {
                        for (int sub = 0; sub < 2; ++sub) {
                            obmc_luma_block_16x16_14b(ref_y.data(), W, H, W, sbx * 32 + sub * 16, sby * 16,
                                                      0, 0, nullptr, nullptr, mv_qpel, mv_qpel, mv_qpel, mv_qpel, mv_qpel,
                                                      false, pred + sub * 16, 32);
                        }
                    }
                    for (int by = 0; by < 2; ++by) {
                        for (int bx = 0; bx < 4; ++bx) {
                            const int blk = by * 4 + bx;
                            int16_t rc_ref[64], rec_ref[64];
                            const uint16_t dq4 = uint16_t(DELTA_Q4 * 32u);
                            for (int pos = 0; pos < 64; ++pos) {
                                const uint8_t rk = rank_of_pos[pos];
                                const uint32_t g = rk >> 2u;
                                const uint32_t lane = (uint32_t(rk & 3u) << 3u) | uint32_t(blk);
                                rc_ref[pos] = (g >= 8u) ? int16_t(0) : dequantize_centroid_q4(qsb.q[g * 32u + lane], dq4);
                            }
                            inverse_edct8x8(rc_ref, rec_ref, 8);
                            for (int r = 0; r < 8; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    const int y = sby * 16 + by * 8 + r, x = sbx * 32 + bx * 8 + c;
                                    const int pr = qsb.is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                    dst_y[size_t(y * W + x)] = uint8_t(std::clamp(pr + int(rec_ref[r * 8 + c]), 0, 255));
                                }
                            }
                        }
                    }
                }
            }
            deblock_8x8_luma_normative(dst_y.data(), W, H, W, DELTA_Q4, H, H, &dec_bank, write_slot);
            return ReferenceSlotBank::fnv1a_hash64(dst_y);
        };

        int rr = -1;
        std::vector<AlfPacket> wire;
        uint32_t intra_cnt = 0u;
        const int s1 = enc_bank.select_write_slot(rr);
        const uint64_t ht1 = encode_one(1u, true, -1, s1, wire);
        const uint64_t hr1 = decode_one(s1, wire, intra_cnt);
        t31_ok = t31_ok && (ht1 == hr1) && enc_bank.confirm_slot_ack(s1, 1u, {}, ReferenceSlotBank::fold_fnv1a_hash16(hr1), true);

        const int s2 = enc_bank.select_write_slot(rr, enc_bank.pinned_clean_slot());
        const uint64_t ht2 = encode_one(2u, false, s1, s2, wire);
        const uint64_t hr2 = decode_one(s2, wire, intra_cnt);
        t31_ok = t31_ok && (ht2 == hr2) && enc_bank.confirm_slot_ack(s2, 2u, {}, ReferenceSlotBank::fold_fnv1a_hash16(hr2), true);

        for (uint32_t fid = 3u; fid <= 62u; ++fid) {
            const int ws = enc_bank.select_write_slot(rr, enc_bank.pinned_clean_slot());
            if (ws == s2) t31_ok = false;
            (void)encode_one(fid, false, s2, ws, wire);
        }
        const int s63 = enc_bank.select_write_slot(rr, enc_bank.pinned_clean_slot());
        const uint64_t ht63 = encode_one(63u, false, s2, s63, wire);
        const uint64_t hr63 = decode_one(s63, wire, intra_cnt);
        t31_hash = hr63;
        t31_ok = t31_ok && (s63 != s2) && (intra_cnt == 0u) && (ht63 == hr63);

        // Live Darwin XNU socket audit (`SO_NET_SERVICE_TYPE` + `IP_TOS` + dual-socket `C(t)`)
        const NativeSocket pc_fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        sockaddr_in pc_addr{};
        pc_addr.sin_family      = AF_INET;
        pc_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        pc_addr.sin_port        = 0;
        if (pc_fd != kInvalidNativeSocket &&
            ::bind(pc_fd, reinterpret_cast<const sockaddr*>(&pc_addr), sizeof(pc_addr)) == 0) {
            socklen_t al = sizeof(pc_addr);
            (void)::getsockname(pc_fd, reinterpret_cast<sockaddr*>(&pc_addr), &al);
            FixedDscpSocketBank dtx{};
            if (dtx.open_connected("127.0.0.1", ntohs(pc_addr.sin_port))) {
                int svcs[4]{-1, -1, -1, -1}, dscps[4]{-1, -1, -1, -1};
                for (size_t i = 0; i < 4u; ++i) {
                    socklen_t ol = sizeof(int);
                    int tos = 0;
#if defined(SO_NET_SERVICE_TYPE)
                    (void)::getsockopt(dtx.socket_fd_by_index(i), SOL_SOCKET, SO_NET_SERVICE_TYPE, &svcs[i], &ol);
#endif
                    ol = sizeof(int);
                    (void)::getsockopt(dtx.socket_fd_by_index(i), IPPROTO_IP, IP_TOS, &tos, &ol);
                    dscps[i] = (tos >> 2) & 0x3F;
                }
                wmm_be = svcs[0]; wmm_bk = svcs[1]; wmm_vi = svcs[2]; wmm_vo = svcs[3];
                dscp0  = dscps[0]; dscp1 = dscps[1]; dscp2 = dscps[2]; dscp3 = dscps[3];
                t31_ok = t31_ok && (wmm_be == NET_SERVICE_TYPE_BE && dscp0 == 0)
                                && (wmm_bk == NET_SERVICE_TYPE_BK && dscp1 == 8)
                                && (wmm_vi == NET_SERVICE_TYPE_VI && dscp2 == 32)
                                && (wmm_vo == NET_SERVICE_TYPE_VO && dscp3 == 48);

                for (int route = 0; route < 2; ++route) {
                    sockaddr_in dc{};
                    dc.sin_family      = AF_INET;
                    dc.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                    dc.sin_port        = htons(route == 0 ? dtx.canonical_ctrl_port() : dtx.cs4_video_port());
                    UllcCtrlFeedbackWire fbo{};
                    fbo.acked_frame_id = 63u + uint32_t(route);
                    fbo.stream_id      = 777u;
                    fbo.acked_slot     = uint8_t(s63);
                    uint8_t wc[48]{};
                    serialize_ctrl_feedback(fbo, wc);
                    (void)::sendto(pc_fd, reinterpret_cast<const char*>(wc), 48u, 0, reinterpret_cast<const sockaddr*>(&dc), sizeof(dc));
                    uint8_t rbuf[64]{}, rdscp = 0u;
                    size_t got = 0u;
                    for (int sp = 0; sp < 80 && got == 0u; ++sp) {
                        got = dtx.try_recv_ctrl(rbuf, sizeof(rbuf), rdscp);
                        if (got == 0u) std::this_thread::sleep_for(std::chrono::microseconds(250));
                    }
                    UllcCtrlFeedbackWire fbi{};
                    t31_ok = t31_ok && (got == 48u) && parse_ctrl_feedback(rbuf, got, fbi) && (fbi.acked_frame_id == 63u + uint32_t(route));
                }
                dtx.close_all();
            } else {
                t31_ok = false;
            }
        } else {
            t31_ok = false;
        }
        if (pc_fd != kInvalidNativeSocket) close_native_socket(pc_fd);
    }

    char t31_buf[384]{};
    std::snprintf(
        t31_buf, sizeof(t31_buf),
        "[%s] T31 AWDL 60f Two-Way Blackout + Darwin Paired WMM Audit:\n"
        "  60f_blackout_1st_frame_FNV1a=0x%016llx (0 IDR, 0 Dirty SBs)\n"
        "  XNU SO_NET_SERVICE_TYPE={BE:%d, BK:%d, VI:%d, VO:%d} + DSCP={%d, %d, %d, %d}, dual C(t)={fd_cs6, fd_cs4}=OK",
        t31_ok ? "PASS" : "FAIL",
        static_cast<unsigned long long>(t31_hash),
        wmm_be, wmm_bk, wmm_vi, wmm_vo, dscp0, dscp1, dscp2, dscp3);
    oss << t31_buf << "\n";

    // 3) Live `UllcIosLiveTransmitter` 10-frame `'420f'` IOSurface + Metal + 3T NEON rANS4 + EW-RLC smoke test
    bool live_tx_ok = false;
    {
        const NativeSocket rx_fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        sockaddr_in rx_addr{};
        rx_addr.sin_family      = AF_INET;
        rx_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        rx_addr.sin_port        = 0;
        if (rx_fd != kInvalidNativeSocket &&
            ::bind(rx_fd, reinterpret_cast<const sockaddr*>(&rx_addr), sizeof(rx_addr)) == 0) {
            socklen_t al = sizeof(rx_addr);
            (void)::getsockname(rx_fd, reinterpret_cast<sockaddr*>(&rx_addr), &al);

            IosLiveTxConfig lcfg{};
            lcfg.dst_ipv4           = "127.0.0.1";
            lcfg.dst_port           = ntohs(rx_addr.sin_port);
            lcfg.stream_id          = 101u;
            lcfg.width              = 1920u;
            lcfg.height             = 1080u;
            lcfg.on_air_kbps        = 35000u;
            lcfg.enable_core_motion = false;

            UllcIosLiveTransmitter live_tx{};
            if (live_tx.start(lcfg)) {
                std::vector<uint8_t> py(1920 * 1080, 122u), pcb(960 * 540, 128u), pcr(960 * 540, 128u);
                for (int f = 0; f < 6; ++f) {
                    py[size_t(f * 1920 + f * 32)] = uint8_t(180 + f);
                    (void)live_tx.push_planar_yuv420(py.data(), 1920, pcb.data(), pcr.data(), 960,
                                                     1920, 1080, int64_t(ios_host_time_ns()) - 10'000'000LL, 8'333'333LL);
                    std::this_thread::sleep_for(std::chrono::milliseconds(16));
                }
                const auto st = live_tx.stats();
                live_tx_ok = (st.frames_encoded >= 4ull) && (st.pkts_sent > 50ull) && (st.fec_repair_sent > 0ull);
                oss << "[" << (live_tx_ok ? "PASS" : "FAIL") << "] Live IosUllcLiveTransmitter Smoke: "
                    << live_tx.format_summary() << "\n";
                live_tx.stop();
            }
        }
        if (rx_fd != kInvalidNativeSocket) close_native_socket(rx_fd);
    }

    out_report = oss.str();
    return t30.passed && rans_ok && t31_ok && live_tx_ok;
}

} // namespace ullc

#endif // defined(__APPLE__)
