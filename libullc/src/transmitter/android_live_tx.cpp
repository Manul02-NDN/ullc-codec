#include "ullc/android_live_tx.hpp"

#include "ullc/d3d11_receiver.hpp"
#include "ullc/delta_solver.hpp"
#include "ullc/gf256_ew_rlc.hpp"
#include "ullc/isp_ignition.hpp"
#include "ullc/ois_observer.hpp"
#include "ullc/rans4.hpp"
#include "ullc/tx_pacer.hpp"
#include "ullc/types.hpp"
#include "ullc/udp_transport.hpp"
#include "ullc/wifi_rate_control.hpp"

#include "../../../bench_gpu/host/probe_host_common.hpp"
#if defined(__ANDROID__) || defined(ULLC_ENABLE_VULKAN_TX)
#define ULLC_HAS_VULKAN_TX_BACKEND 1
#include "../vulkan/vulkan_tx_encoder.hpp"
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#include <android/looper.h>
#include <android/sensor.h>
#include <dlfcn.h>
#include <poll.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ullc {

namespace {

inline uint64_t mono_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline uint8_t next_nonzero_epoch(uint8_t cur) noexcept {
    const uint8_t nxt = static_cast<uint8_t>(cur + 1u);
    return (nxt == 0u) ? 1u : nxt;
}

inline void pin_to_perf_cluster(bool urgent_prio = true) noexcept {
#if defined(__ANDROID__) || defined(__linux__)
#if defined(__ANDROID__)
    if (urgent_prio) {
        (void)::setpriority(PRIO_PROCESS, 0, -8); // ANDROID_PRIORITY_URGENT_DISPLAY -> unlocks 2.8-2.9 GHz OPP!
    }
#else
    (void)urgent_prio;
#endif
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 6) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (long c = 4; c < nprocs; ++c) {
            CPU_SET(static_cast<size_t>(c), &mask);
        }
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#else
    (void)urgent_prio;
#endif
}

#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
inline void copy_chroma_row(uint8_t* dst, const uint8_t* src, int n, int pix_stride) noexcept {
    if (pix_stride == 1) {
        std::memcpy(dst, src, size_t(n));
        return;
    }
    int x = 0;
#if defined(__ARM_NEON)
    // The last byte of an interleaved plane may be unmapped (V starts one byte after U), so the tail stays scalar.
    if (pix_stride == 2) {
        for (; x + 16 < n; x += 16) vst1q_u8(dst + x, vld2q_u8(src + x * 2).val[0]);
    }
#endif
    for (; x < n; ++x) dst[x] = src[x * pix_stride];
}
#endif

#if defined(__ANDROID__)
inline double read_sysfs_gpu_freq_mhz() noexcept {
    static const char* const kPaths[] = {
        "/sys/class/kgsl/kgsl-3d0/gpuclk",
        "/sys/devices/platform/1c500000.mali/cur_freq",
        "/sys/devices/platform/28000000.mali/cur_freq",
        "/sys/class/misc/mali0/device/cur_freq",
        "/sys/kernel/gpu/gpu_clock"
    };
    for (const char* p : kPaths) {
        if (FILE* f = std::fopen(p, "r")) {
            unsigned long long v = 0ull;
            const int got = std::fscanf(f, "%llu", &v);
            std::fclose(f);
            if (got == 1 && v > 0ull) {
                if (v > 10'000'000ull) return double(v) / 1e6;
                if (v > 10'000ull) return double(v) / 1e3;
                return double(v);
            }
        }
    }
    return 0.0;
}

struct AdpfHintGuard {
    void* lib = nullptr;
    void* session = nullptr;
    using ReportFn = void (*)(void*, int64_t);
    using CloseFn  = void (*)(void*);
    ReportFn report_fn = nullptr;
    CloseFn  close_fn  = nullptr;

    AdpfHintGuard(const int32_t* tids, size_t tid_count, int64_t target_ns) noexcept {
        lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return;
        using GetMgrFn    = void* (*)();
        using CreateSesFn = void* (*)(void*, const int32_t*, size_t, int64_t);
        auto get_mgr  = reinterpret_cast<GetMgrFn>(dlsym(lib, "APerformanceHint_getManager"));
        auto create_s = reinterpret_cast<CreateSesFn>(dlsym(lib, "APerformanceHint_createSession"));
        report_fn = reinterpret_cast<ReportFn>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
        close_fn  = reinterpret_cast<CloseFn>(dlsym(lib, "APerformanceHint_closeSession"));
        if (get_mgr && create_s && report_fn && close_fn && tids && tid_count > 0u) {
            void* mgr = get_mgr();
            if (mgr) {
                session = create_s(mgr, tids, tid_count, target_ns);
            }
        }
    }
    void report(int64_t actual_ns) const noexcept {
        if (session && report_fn) report_fn(session, actual_ns);
    }
    ~AdpfHintGuard() {
        if (session && close_fn) close_fn(session);
        if (lib) dlclose(lib);
    }
};

#endif

} // namespace

struct UllcAndroidLiveTransmitter::Impl {
    AndroidLiveTxConfig cfg{};
    std::atomic<bool>   running{false};
    uint64_t            start_mono_ns = 0ull;

    // Live hot-reconfigurable parameters (LVSP_ULLC_RECONFIG, Lens Epoch, Tally Promotion, Thermal, Warm Standby)
    std::atomic<uint32_t> target_on_air_kbps{35000u};
    std::atomic<uint32_t> target_preview_kbps{12000u};
    std::atomic<bool>     auto_tally_bitrate{true};
    std::atomic<uint32_t> desired_width{1920u};
    std::atomic<uint32_t> desired_height{1080u};
    std::atomic<uint32_t> target_fps{60u};
    std::atomic<int64_t>  next_accept_ts_ns{0};
    // Gate M7 thermal guard: the resolution OBS asked for, and the guard level (0 = normal, 1 = SEVERE 720p30,
    // 2 = CRITICAL 720p15 + forced DropL2).
    std::atomic<uint32_t> user_width{1920u};
    std::atomic<uint32_t> user_height{1080u};
    std::atomic<uint32_t> thermal_level{0u};
    std::atomic<uint64_t> thermal_switches{0ull};
    std::atomic<uint8_t>  active_epoch_id{1u};
    std::atomic<bool>     force_anchor_req{false};
    std::atomic<bool>     epoch_reset_req{false};
    std::atomic<int32_t>  thermal_status{0};
    std::atomic<uint16_t> bound_ctrl_port{0u};
    std::atomic<uint64_t> last_peer_alive_ns{0ull};
    std::atomic<bool>     in_warm_standby{false};
    std::atomic<uint32_t> consecutive_clean_l2_frames{16u};

    // Zero-Standing-Backlog 3-slot atomic drop-oldest Camera2 YUV420 ingress
    struct InFrameSlot {
        std::vector<uint8_t> y;
        std::vector<uint8_t> cb;
        std::vector<uint8_t> cr;
        int                  w                = 1920;
        int                  h                = 1088;
        int                  vis_h            = 1080;
        int64_t              ts_ns            = 0;
        int64_t              exp_ns           = 8'000'000;
        int64_t              t_hal_ns         = -1;
        uint64_t             on_avail_mono_ns = 0ull;
    };
    std::mutex                 in_prod_mu;
    std::mutex                 in_mu;
    std::condition_variable    in_cv;
    std::condition_variable    in_direct_done_cv;
    std::atomic<bool>          in_work_hint{false};
    std::array<InFrameSlot, 3> in_slots{};
    int                        in_ready_slot   = -1;
    int                        in_enc_slot     = -1;
    int                        in_writing_slot = -1;

    struct DirectCamView {
        const uint8_t* y_ptr            = nullptr;
        const uint8_t* u_ptr            = nullptr;
        const uint8_t* v_ptr            = nullptr;
        int            y_stride         = 1920;
        int            uv_row_stride    = 960;
        int            uv_pixel_stride  = 1;
        int            src_w            = 1920;
        int            src_h            = 1080;
        int64_t        ts_ns            = 0;
        int64_t        exp_ns           = 8'000'000;
        int64_t        t_hal_ns         = -1;
        uint64_t       on_avail_mono_ns = 0ull;
    };
    bool          in_enc_waiting  = false;
    bool          in_direct_ready = false;
    bool          in_direct_busy  = false;
    DirectCamView in_direct_view{};

    // Gate M8-B: Zero-copy AHardwareBuffer drop-oldest 1-slot mailbox
    struct AhbFrame {
        void*    ahb              = nullptr;
        int      acquire_fence_fd = -1;
        int      src_w            = 1920;
        int      src_h            = 1080;
        int64_t  ts_ns            = 0;
        int64_t  exp_ns           = 8'000'000;
        int64_t  t_hal_ns         = -1;
        uint64_t on_avail_mono_ns = 0ull;
        void (*release_cb)(void*) = nullptr;
        void*    release_ctx      = nullptr;
    };
    static void release_ahb_frame(AhbFrame& f) noexcept {
#if defined(__ANDROID__)
        if (f.acquire_fence_fd >= 0) {
            ::close(f.acquire_fence_fd);
            f.acquire_fence_fd = -1;
        }
#endif
        auto cb = f.release_cb;
        void* ctx = f.release_ctx;
        f.release_cb = nullptr;
        f.release_ctx = nullptr;
        f.ahb = nullptr;
        if (cb) cb(ctx);
    }
    bool              in_ahb_ready = false;
    AhbFrame          in_ahb_frame{};
    std::atomic<bool> vk_ahb_supported{false};
    std::atomic<bool> ahb_cache_clear_req{false};
    std::mutex              ahb_flush_mu;
    std::condition_variable ahb_flush_done_cv;
    uint64_t                ahb_flush_req_gen = 0ull;
    uint64_t                ahb_flush_ack_gen = 0ull;
    std::atomic<bool>       enc_thread_alive{false};
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
    std::mutex                             vk_persist_mu;
    std::shared_ptr<vktx::VulkanTxEncoder> persistent_vk;
    uint32_t                               persistent_vk_dev_idx = 0xFFFFFFFFu;
    std::thread                            vk_prewarm_thread;
    std::atomic<bool>                      vk_prewarm_started{false};

    std::shared_ptr<vktx::VulkanTxEncoder> acquire_or_init_persistent_vk(uint32_t dev_idx = 0u) {
        std::lock_guard<std::mutex> lk(vk_persist_mu);
        const uint32_t cnt = vktx::VulkanTxEncoder::device_count(/*allow_software=*/false);
        const uint32_t eff_idx = (cnt > 0u && dev_idx < cnt) ? dev_idx : 0u;
        if (!persistent_vk || !persistent_vk->ready() || persistent_vk_dev_idx != eff_idx) {
            persistent_vk.reset();
            auto nv = std::make_shared<vktx::VulkanTxEncoder>();
            if (cnt > 0u && nv->init(eff_idx, /*allow_software=*/false)) {
                persistent_vk         = std::move(nv);
                persistent_vk_dev_idx = eff_idx;
            } else {
                persistent_vk.reset();
                persistent_vk_dev_idx = 0xFFFFFFFFu;
            }
        }
        return persistent_vk;
    }
#endif

    // Sensors & Pre-Ignition + CameraIntrinsicMatrix (updated on lens switch!)
    struct CameraIntrinsicMatrix {
        double fx = 1400.0;
        double fy = 1400.0;
        double cx = 960.0;
        double cy = 540.0;
    };
    std::mutex            sensor_mu;
    CameraIntrinsicMatrix cam_K{};
    WhipAnchorDelayGate   whip_gate;
    IspPreIgnitionTracker pre_ign;
    double                last_omega_deg_s = 0.0;
    float                 last_ois_dx = 0.0f, last_ois_dy = 0.0f;
    std::thread           gyro_thread;

    // Encoder & TX threads
    std::thread enc_thread;
    std::thread tx_thread;
    std::atomic<bool> tx_socket_init_done{false}; // Impl-owned: tx_thread may publish after start() times out

    struct EncodedFrameJob {
        uint32_t                                          frame_id      = 0u;
        uint8_t                                           prev_slot     = 0u;
        uint8_t                                           dst_slot      = 0u;
        uint8_t                                           epoch_id      = 1u;
        bool                                              is_720p       = false;
        uint16_t                                          delta_q4      = 160u;
        int16_t                                           eff_y_clean   = -1;
        uint8_t                                           pkt_flags     = 0u;
        uint8_t                                           tally_air     = 0u;
        uint32_t                                          eff_kbps      = 35000u;
        uint32_t                                          active_fps    = 60u;
        uint32_t                                          target_frame_bytes = 0u; // tally/thermal target before rc_corr
        uint64_t                                          capture_ts_ns = 0ull;
        uint64_t                                          tx_slot_hash  = 0ull;
        std::array<uint16_t, 5>                           ulhi_slot_tag16{};
        std::shared_ptr<std::vector<QuantizedSuperblock>> sbs_ptr; // CPU path
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
        std::shared_ptr<vktx::FrameLease>                 gpu;     // Vulkan path: levels still being written by the GPU
        bool                                              audit_hash = false;
#endif
    };
    std::mutex                                        tx_mu;
    std::condition_variable                           tx_cv;
    std::condition_variable                           tx_space_cv;
    bool                                              tx_has_job = false;
    EncodedFrameJob                                   tx_job{};
    std::shared_ptr<std::vector<QuantizedSuperblock>> recycle_sbs_ptr;

    // Wire-rate control (Gate M5.2 #3, same loop as the Darwin TX): the TX thread measures what really leaves the socket
    // per frame (source + EW-RLC repairs + headers) per tally state and publishes a solver-budget correction (x1000);
    // the encoder thread scales its rANS target by it and drops L2 in Preview while the solver sits at LUT[Delta=768].
    std::atomic<uint32_t> rc_corr_milli[2]{1000u, 1000u}; // [0] Preview, [1] Program
    std::atomic<bool>     preview_l2_cut{false};

    std::mutex                hash_mu;
    std::array<uint32_t, 128> hash_fid{};
    std::array<uint64_t, 128> hash_val{};

    std::atomic<uint8_t>  last_acked_clean_slot{0u};
    std::atomic<uint8_t>  pending_ack_slot{0u};
    std::atomic<bool>     slot0_acked{false};
    std::atomic<bool>     has_any_acked_slot{false};
    std::atomic<uint64_t> last_clean_slot_ack_ns{0ull};
    std::array<std::atomic<uint32_t>, 5> slot_owner_fid{};
    std::array<std::atomic<bool>, 5>     slot_clean_acked{};
    // Gate M9.9: Strict causal slot bank with V2 16-bit causal slot tags (`tx_slot_tag16[0..4]`).
    std::mutex                           ack_mu;
    std::array<uint32_t, 5>              slot_early_ack_fid{};
    std::array<uint16_t, 5>              tx_slot_tag16{};
    std::array<uint16_t, 5>              early_ack_tag16{};
    uint32_t                             inflight_tx_fid       = 0u;
    uint8_t                              inflight_tx_prev_slot = 0xFFu;
    uint8_t                              inflight_tx_dst_slot  = 0xFFu;
    uint64_t                             last_forced_anchor_ns = 0ull;
    std::atomic<uint64_t>                early_acks{0ull};

    bool recompute_best_acked_slot_locked() noexcept {
        uint32_t best_fid = 0u;
        uint8_t  best_sl  = 0u;
        bool     any      = false;
        for (uint8_t s = 0u; s < 5u; ++s) {
            if (slot_clean_acked[s].load(std::memory_order_relaxed)) {
                const uint32_t f = slot_owner_fid[s].load(std::memory_order_relaxed);
                if (!any || f >= best_fid) {
                    best_fid = f;
                    best_sl  = s;
                    any      = true;
                }
            }
        }
        has_any_acked_slot.store(any, std::memory_order_release);
        if (any) {
            last_acked_clean_slot.store(best_sl, std::memory_order_release);
        }
        return any;
    }

    void apply_slot_ack_locked(uint8_t slot) {
        slot_clean_acked[slot].store(true, std::memory_order_release);
        last_clean_slot_ack_ns.store(mono_ns(), std::memory_order_release);
        if (slot == 0u) {
            slot0_acked.store(true, std::memory_order_release);
        }
        if (slot == pending_ack_slot.load(std::memory_order_acquire)) {
            pending_ack_slot.store(0u, std::memory_order_release);
        }
        (void)recompute_best_acked_slot_locked();
    }
    std::atomic<uint32_t> active_hold_us{0u};
    std::atomic<uint8_t>  active_tally_on_air{1u};
    std::atomic<uint32_t> cadence_phase{0u};
    std::atomic<uint32_t> cadence_stride{1u};   // current camera-frame decimation (1 = every frame)
    std::atomic<uint32_t> sensor_dt_us{16667u}; // EMA of the camera frame period
    std::mutex            wifi_rc_mu;
    WifiClosedLoopRateController wifi_rc{};
    std::atomic<uint32_t> wifi_scale_milli{1000u};
    std::atomic<uint8_t>  wifi_scale_pct{100u};
    std::atomic<uint8_t>  wifi_link_grade{0u};

    bool should_skip_for_target_cadence(int64_t frame_ts_ns) noexcept {
        const uint32_t therm_lvl = thermal_level.load(std::memory_order_acquire);
        const uint32_t usr_fps   = std::clamp(target_fps.load(std::memory_order_relaxed), 15u, 60u);
        const bool pvw_slow      = cfg.preview_half_cadence &&
                                   (active_tally_on_air.load(std::memory_order_acquire) == 0u);
        uint32_t want_fps = usr_fps;
        if (therm_lvl >= 2u)      want_fps = std::min(want_fps, 15u);
        else if (therm_lvl >= 1u) want_fps = std::min(want_fps, 30u);
        else if (pvw_slow)        want_fps = std::min(want_fps, 30u);

        const double sens_us  = std::max(4000.0, double(sensor_dt_us.load(std::memory_order_relaxed)));
        const double sens_fps = 1e6 / sens_us;
        if (sens_fps <= double(want_fps) * 1.08) {
            next_accept_ts_ns.store(0, std::memory_order_relaxed);
            cadence_phase.store(0u, std::memory_order_relaxed);
            cadence_stride.store(1u, std::memory_order_relaxed);
            return false;
        }
        const int64_t want_period_ns = int64_t(1'000'000'000LL / int64_t(want_fps));
        const int64_t tol_ns         = int64_t(sens_us * 420.0);
        int64_t nxt = next_accept_ts_ns.load(std::memory_order_relaxed);
        if (frame_ts_ns <= 0 || nxt <= 0 ||
            frame_ts_ns > nxt + 4 * want_period_ns ||
            frame_ts_ns < nxt - 8 * want_period_ns) {
            next_accept_ts_ns.store(frame_ts_ns + want_period_ns, std::memory_order_relaxed);
            return false;
        }
        if (frame_ts_ns + tol_ns < nxt) {
            return true;
        }
        int64_t updated = nxt + want_period_ns;
        if (updated <= frame_ts_ns) updated = frame_ts_ns + want_period_ns;
        next_accept_ts_ns.store(updated, std::memory_order_relaxed);
        return false;
    }

    mutable std::mutex stats_mu;
    AndroidLiveTxStats stats{};
    std::vector<double> rtt_samples_ms;
    std::vector<double> hal_samples_ms;
    std::vector<double> queue_samples_ms;
    std::vector<double> sensor_dt_ms;
    int64_t             prev_sensor_sof_ns = 0;
    uint64_t            total_wire_bytes   = 0ull;
    uint64_t            win_wire_bytes     = 0ull;
    uint64_t            win_wire_start_ns  = 0ull;
    // Wire breakdown since the previous format_summary(): source bytes per SubbandLayer (U0/U1/U2), proactive
    // EW-RLC repair bytes, frames, and intra superblocks (all incl. 42 B IP/UDP/Ethernet overhead per packet).
    uint64_t            bd_layer_bytes[3]  = {0ull, 0ull, 0ull};
    uint64_t            bd_fec_bytes       = 0ull;
    uint64_t            bd_frames          = 0ull;
    uint64_t            bd_intra_sbs       = 0ull;
    uint64_t            bd_total_sbs       = 0ull;
    uint64_t            bd_start_ns        = 0ull;
    uint64_t            bd_frames_preview  = 0ull;
};

UllcAndroidLiveTransmitter::UllcAndroidLiveTransmitter() : impl_(std::make_unique<Impl>()) {}
UllcAndroidLiveTransmitter::~UllcAndroidLiveTransmitter() {
    stop();
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
    if (impl_->vk_prewarm_thread.joinable()) impl_->vk_prewarm_thread.join();
#endif
}

bool UllcAndroidLiveTransmitter::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

uint16_t UllcAndroidLiveTransmitter::canonical_ctrl_port() const noexcept {
    return impl_->bound_ctrl_port.load(std::memory_order_acquire);
}

uint8_t UllcAndroidLiveTransmitter::reconfigure(uint32_t on_air_kbps,
                                                uint32_t preview_kbps,
                                                bool     auto_tally_bitrate,
                                                uint32_t width,
                                                uint32_t height,
                                                uint32_t target_fps) noexcept {
    if (on_air_kbps >= 3000u) {
        impl_->target_on_air_kbps.store(on_air_kbps, std::memory_order_relaxed);
    }
    if (preview_kbps >= 2000u) {
        impl_->target_preview_kbps.store(preview_kbps, std::memory_order_relaxed);
    }
    if (target_fps >= 15u && target_fps <= 60u) {
        impl_->target_fps.store(target_fps, std::memory_order_relaxed);
        impl_->next_accept_ts_ns.store(0, std::memory_order_relaxed);
    }
    impl_->auto_tally_bitrate.store(auto_tally_bitrate, std::memory_order_relaxed);
    impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
    impl_->in_warm_standby.store(false, std::memory_order_release);

    const uint32_t cur_uw = impl_->user_width.load(std::memory_order_relaxed);
    const uint32_t cur_uh = impl_->user_height.load(std::memory_order_relaxed);
    const uint32_t user_w = (width == 0u) ? (cur_uw ? cur_uw : 1920u) : ((width <= 1280u) ? 1280u : 1920u);
    const uint32_t user_h = (width == 0u && height == 0u) ? (cur_uh ? cur_uh : 1080u)
                                                          : ((user_w == 1280u || (height > 0u && height <= 720u)) ? 720u : 1080u);
    impl_->user_width.store(user_w, std::memory_order_relaxed);
    impl_->user_height.store(user_h, std::memory_order_relaxed);
    // While the thermal guard holds 720p30, an OBS-side resolution request only updates what is restored later.
    const bool hot = impl_->thermal_level.load(std::memory_order_acquire) >= 1u;
    const uint32_t norm_w = hot ? 1280u : user_w;
    const uint32_t norm_h = hot ? 720u : user_h;
    const uint32_t prev_w = impl_->desired_width.exchange(norm_w, std::memory_order_acq_rel);
    const uint32_t prev_h = impl_->desired_height.exchange(norm_h, std::memory_order_acq_rel);

    uint8_t ep = impl_->active_epoch_id.load(std::memory_order_acquire);
    if (norm_w != prev_w || norm_h != prev_h) {
        ep = next_nonzero_epoch(ep);
        impl_->active_epoch_id.store(ep, std::memory_order_release);
        impl_->epoch_reset_req.store(true, std::memory_order_release);
        impl_->force_anchor_req.store(true, std::memory_order_release);
    }
    impl_->in_cv.notify_all();
    return ep;
}

uint8_t UllcAndroidLiveTransmitter::bump_epoch_for_lens_switch(float fx_px, float fy_px) noexcept {
    if (fx_px > 100.0f && fy_px > 100.0f) {
        std::lock_guard<std::mutex> lk(impl_->sensor_mu);
        impl_->cam_K.fx = double(fx_px);
        impl_->cam_K.fy = double(fy_px);
        impl_->cam_K.cx = double(impl_->desired_width.load(std::memory_order_relaxed)) * 0.5;
        impl_->cam_K.cy = double(impl_->desired_height.load(std::memory_order_relaxed)) * 0.5;
    }
    const uint8_t ep = next_nonzero_epoch(impl_->active_epoch_id.load(std::memory_order_acquire));
    impl_->active_epoch_id.store(ep, std::memory_order_release);
    impl_->epoch_reset_req.store(true, std::memory_order_release);
    impl_->force_anchor_req.store(true, std::memory_order_release);
    impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
    impl_->in_warm_standby.store(false, std::memory_order_release);
    impl_->in_cv.notify_all();
    return ep;
}

void UllcAndroidLiveTransmitter::set_thermal_status(int android_thermal_status) noexcept {
    const int st = std::clamp(android_thermal_status, 0, 6);
    impl_->thermal_status.store(st, std::memory_order_release);
    // Gate M7 thermal guard, three levels:
    //   0 normal   : OBS-requested resolution, full cadence;
    //   1 SEVERE(3): 720p30 (zero-reopen 3:2 downscale), 1/8 probe;
    //   2 CRITICAL(4+): 720p15, 1/8 probe, forced RefExcludesL2 + DropL2. No codec switch, so the Monitor KMT ring and
    //     the LVSP session stay up.
    // CRITICAL -> SEVERE returns to 720p30, LIGHT (1) or below returns to normal; MODERATE (2) never enters the guard and
    // holds level 1 (the OS status already has hysteresis). A resolution change bumps the epoch and forces an anchor,
    // exactly like an OBS resolution change, so receivers re-ring in one frame; 1 <-> 2 keeps the epoch and only forces
    // an anchor.
    uint32_t cur = impl_->thermal_level.load(std::memory_order_acquire);
    uint32_t next = cur;
    do {
        if (st >= 4) next = 2u;
        else if (st == 3) next = 1u;
        else if (st == 2) next = std::min(cur, 1u);
        else next = 0u;
        if (next == cur) return;
    } while (!impl_->thermal_level.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));
    const bool want_hot = (next >= 1u);
    impl_->thermal_switches.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t w = want_hot ? 1280u : impl_->user_width.load(std::memory_order_relaxed);
    const uint32_t h = want_hot ? 720u : impl_->user_height.load(std::memory_order_relaxed);
    const uint32_t prev_w = impl_->desired_width.exchange(w, std::memory_order_acq_rel);
    const uint32_t prev_h = impl_->desired_height.exchange(h, std::memory_order_acq_rel);
    if (w != prev_w || h != prev_h) {
        impl_->active_epoch_id.store(next_nonzero_epoch(impl_->active_epoch_id.load(std::memory_order_acquire)),
                                     std::memory_order_release);
        impl_->epoch_reset_req.store(true, std::memory_order_release);
    }
    impl_->force_anchor_req.store(true, std::memory_order_release);
    impl_->in_cv.notify_all();
}

void UllcAndroidLiveTransmitter::notify_lvsp_keepalive() noexcept {
    impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
    if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
        impl_->force_anchor_req.store(true, std::memory_order_release);
        impl_->in_cv.notify_all();
    }
}

bool UllcAndroidLiveTransmitter::start(const AndroidLiveTxConfig& cfg) {
    stop();
    impl_->cfg = cfg;
    const uint64_t now0 = mono_ns();
    impl_->start_mono_ns = now0;

    const uint32_t init_w = (cfg.width <= 1280u || cfg.height <= 720u) ? 1280u : 1920u;
    const uint32_t init_h = (init_w == 1280u) ? 720u : 1080u;
    const uint32_t init_on_air_kbps = (cfg.on_air_kbps > 0u) ? cfg.on_air_kbps : (std::max(4u, cfg.target_mbps) * 1000u);
    const uint32_t init_pvw_kbps    = (cfg.preview_kbps > 0u) ? cfg.preview_kbps : 12000u;
    const uint8_t  init_ep          = (cfg.initial_epoch_id == 0u) ? 1u : cfg.initial_epoch_id;

    const uint32_t init_fps         = std::clamp(cfg.target_fps > 0u ? cfg.target_fps : 60u, 15u, 60u);
    impl_->target_on_air_kbps.store(init_on_air_kbps, std::memory_order_relaxed);
    impl_->target_preview_kbps.store(init_pvw_kbps, std::memory_order_relaxed);
    impl_->auto_tally_bitrate.store(cfg.auto_tally_bitrate, std::memory_order_relaxed);
    impl_->desired_width.store(init_w, std::memory_order_relaxed);
    impl_->desired_height.store(init_h, std::memory_order_relaxed);
    impl_->target_fps.store(init_fps, std::memory_order_relaxed);
    impl_->next_accept_ts_ns.store(0, std::memory_order_relaxed);
    impl_->user_width.store(init_w, std::memory_order_relaxed);
    impl_->user_height.store(init_h, std::memory_order_relaxed);
    impl_->thermal_level.store(0u, std::memory_order_relaxed);
    impl_->cadence_phase.store(0u, std::memory_order_relaxed);
    impl_->cadence_stride.store(1u, std::memory_order_relaxed);
    impl_->sensor_dt_us.store(static_cast<uint32_t>(1'000'000u / init_fps), std::memory_order_relaxed);
    impl_->active_epoch_id.store(init_ep, std::memory_order_relaxed);
    impl_->force_anchor_req.store(true, std::memory_order_relaxed);
    impl_->epoch_reset_req.store(false, std::memory_order_relaxed);
    impl_->bound_ctrl_port.store(0u, std::memory_order_relaxed);
    impl_->last_peer_alive_ns.store(now0, std::memory_order_relaxed);
    impl_->in_warm_standby.store(false, std::memory_order_relaxed);
    impl_->consecutive_clean_l2_frames.store(16u, std::memory_order_relaxed);
    impl_->active_tally_on_air.store(cfg.initial_tally_on_air ? 1u : 0u, std::memory_order_relaxed);
    impl_->active_hold_us.store(0u, std::memory_order_relaxed);
    impl_->rc_corr_milli[0].store(1000u, std::memory_order_relaxed);
    impl_->rc_corr_milli[1].store(1000u, std::memory_order_relaxed);
    impl_->preview_l2_cut.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> wlk(impl_->wifi_rc_mu);
        impl_->wifi_rc.reset();
    }
    impl_->wifi_scale_milli.store(1000u, std::memory_order_relaxed);
    impl_->wifi_scale_pct.store(100u, std::memory_order_relaxed);
    impl_->wifi_link_grade.store(0u, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu);
        impl_->stats                   = AndroidLiveTxStats{};
        impl_->stats.active_width      = init_w;
        impl_->stats.active_height     = init_h;
        impl_->stats.active_fps        = init_fps;
        impl_->stats.active_epoch_id   = init_ep;
        impl_->stats.last_tally_on_air = cfg.initial_tally_on_air ? 1u : 0u;
        impl_->stats.target_kbps       = (cfg.initial_tally_on_air || !cfg.auto_tally_bitrate) ? init_on_air_kbps : init_pvw_kbps;
        impl_->rtt_samples_ms.clear();
        impl_->hal_samples_ms.clear();
        impl_->queue_samples_ms.clear();
        impl_->sensor_dt_ms.clear();
        impl_->prev_sensor_sof_ns = 0;
        impl_->total_wire_bytes   = 0ull;
        impl_->win_wire_bytes     = 0ull;
        impl_->win_wire_start_ns  = now0;
    }

    constexpr uint32_t kMaxW = 1920u, kMaxH = 1088u, kMaxCW = 960u, kMaxCH = 544u;
    for (auto& sl : impl_->in_slots) {
        sl.y.assign(size_t(kMaxW) * kMaxH, 128u);
        sl.cb.assign(size_t(kMaxCW) * kMaxCH, 128u);
        sl.cr.assign(size_t(kMaxCW) * kMaxCH, 128u);
        sl.w                = int(init_w);
        sl.h                = (init_h == 720u) ? 720 : 1088;
        sl.vis_h            = int(init_h);
        sl.ts_ns            = 0;
        sl.exp_ns           = 8'000'000;
        sl.t_hal_ns         = -1;
        sl.on_avail_mono_ns = 0ull;
    }
    impl_->in_ready_slot   = -1;
    impl_->in_enc_slot     = -1;
    impl_->in_writing_slot = -1;
    impl_->in_enc_waiting  = false;
    impl_->in_direct_ready = false;
    impl_->in_direct_busy  = false;
    if (impl_->in_ahb_ready) {
        Impl::release_ahb_frame(impl_->in_ahb_frame);
        impl_->in_ahb_frame = Impl::AhbFrame{};
        impl_->in_ahb_ready = false;
    }
    impl_->in_work_hint.store(false, std::memory_order_relaxed);
    impl_->tx_has_job      = false;
    impl_->tx_job          = Impl::EncodedFrameJob{};
    impl_->recycle_sbs_ptr.reset();
    impl_->last_acked_clean_slot.store(0u, std::memory_order_relaxed);
    impl_->pending_ack_slot.store(0u, std::memory_order_relaxed);
    impl_->slot0_acked.store(false, std::memory_order_relaxed);
    impl_->has_any_acked_slot.store(false, std::memory_order_relaxed);
    impl_->last_clean_slot_ack_ns.store(now0, std::memory_order_relaxed);
    impl_->last_forced_anchor_ns = now0;
    for (size_t s = 0u; s < 5u; ++s) {
        impl_->slot_owner_fid[s].store(0u, std::memory_order_relaxed);
        impl_->slot_clean_acked[s].store(false, std::memory_order_relaxed);
        impl_->slot_early_ack_fid[s] = 0u;
        impl_->tx_slot_tag16[s]      = 0u;
        impl_->early_ack_tag16[s]    = 0u;
    }
    impl_->early_acks.store(0ull, std::memory_order_relaxed);

    impl_->tx_socket_init_done.store(false, std::memory_order_relaxed);
    impl_->running.store(true, std::memory_order_release);

#if defined(__ANDROID__)
    // 1) 400 Hz Gyro thread feeding VirtualOis4DofObserver
    impl_->gyro_thread = std::thread([this]() {
        ALooper* looper = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
        ASensorManager* mgr = ASensorManager_getInstanceForPackage("com.lanvid.app");
        if (!looper || !mgr) return;
        const ASensor* gyro = ASensorManager_getDefaultSensor(mgr, ASENSOR_TYPE_GYROSCOPE_UNCALIBRATED);
        const bool uncal = (gyro != nullptr);
        if (!gyro) gyro = ASensorManager_getDefaultSensor(mgr, ASENSOR_TYPE_GYROSCOPE);
        if (!gyro) return;
        ASensorEventQueue* q = ASensorManager_createEventQueue(mgr, looper, 1, nullptr, nullptr);
        if (!q) return;
        const int32_t md = ASensor_getMinDelay(gyro);
        const int32_t per = std::max<int32_t>(2500, (md > 0) ? md : 2500);
        ASensorEventQueue_enableSensor(q, gyro);
        ASensorEventQueue_setEventRate(q, gyro, per);
        ASensorEvent evs[32];
        while (impl_->running.load(std::memory_order_acquire)) {
            ALooper_pollOnce(10, nullptr, nullptr, nullptr);
            ssize_t n = 0;
            while ((n = ASensorEventQueue_getEvents(q, evs, 32)) > 0) {
                std::lock_guard<std::mutex> lk(impl_->sensor_mu);
                for (ssize_t i = 0; i < n; ++i) {
                    const float wx = uncal ? evs[i].uncalibrated_gyro.x_uncalib : evs[i].vector.x;
                    const float wy = uncal ? evs[i].uncalibrated_gyro.y_uncalib : evs[i].vector.y;
                    const float wz = uncal ? evs[i].uncalibrated_gyro.z_uncalib : evs[i].vector.z;
                    const double rad_s = std::sqrt(double(wx) * wx + double(wy) * wy + double(wz) * wz);
                    impl_->last_omega_deg_s = rad_s * (180.0 / 3.14159265358979323846);
                }
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.imu_samples_rx += static_cast<uint64_t>(n);
            }
        }
        ASensorEventQueue_disableSensor(q, gyro);
        ASensorManager_destroyEventQueue(mgr, q);
    });
#endif

    // 2) Dedicated Network TX + EW-RLC + QoS2 CS6 C(t) Rx Thread (`cpu4`)
    impl_->tx_thread = std::thread([this]() {
        pin_to_perf_cluster(true);
        ConnectedDscpTransport tx{};
        // 2 MB SO_SNDBUF: a full 35 Mbit/s anchor frame + repairs never hits EAGAIN mid-batch (Linux caps it at
        // net.core.wmem_max; the capacity gate below keeps the real queue short either way).
        static constexpr int kTxSndBufBytes = 2 * 1024 * 1024;
        const bool opened = tx.open_connected(impl_->cfg.dst_ipv4.c_str(), impl_->cfg.dst_port, kTxSndBufBytes);
        if (!opened) {
            impl_->tx_socket_init_done.store(true, std::memory_order_release);
#if defined(__ANDROID__)
            __android_log_print(ANDROID_LOG_ERROR, "UllcLiveTx", "ConnectedDscpTransport open failed for %s:%u",
                                impl_->cfg.dst_ipv4.c_str(), unsigned(impl_->cfg.dst_port));
#endif
            return;
        }
        const uint16_t cport = tx.canonical_ctrl_port();
        impl_->bound_ctrl_port.store(cport, std::memory_order_release);
        {
            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            impl_->stats.canonical_ctrl_port = cport;
        }
        impl_->tx_socket_init_done.store(true, std::memory_order_release);

        EwRlcEncoder fec_enc{};
        // Balanced studio ON-AIR FEC profile (~15 repairs/frame = ~7.5 Mbps, leaving +47.5 Mbps pure video payload at 55M!):
        // 1 W_0 parity on every batch + cumulative W_01 (U0+U1) parity every 2nd batch + 1 W_0 + 2 W_01 tail-flush parities.
        EwRlcConfig on_air_fec_cfg{};
        on_air_fec_cfg.u0_parities_per_batch   = 1u;
        on_air_fec_cfg.u01_period_batches      = 2u;
        on_air_fec_cfg.tail_flush_u0_parities  = 1u;
        on_air_fec_cfg.tail_flush_u01_parities = 2u;
        // Preview parity profile (Darwin TX parity): lightweight protection for 12 Mbit/s Eco Preview.
        EwRlcConfig preview_fec_cfg{};
        preview_fec_cfg.u0_parities_per_batch   = 0u;
        preview_fec_cfg.u01_period_batches      = 4u;
        preview_fec_cfg.tail_flush_u0_parities  = 1u;
        preview_fec_cfg.tail_flush_u01_parities = 1u;
        uint8_t  fec_profile_air = 0xFFu;
        double   rc_corr[2]      = {1.0, 1.0};
        double   rc_wire_ema[2]  = {0.0, 0.0};
        uint32_t dq4_sat_frames  = 0u;
        bool     l2_cut          = false;
        CapacityPacedTxQueue pacer(160'000'000ULL);
        std::vector<AlfPacket> batch_pkts[8];
        std::vector<EwRlcRepairPacket> reps;
        reps.reserve(16u);
        uint8_t cbuf[128]{};
        uint32_t drop_rng = 0x13579BDFu;
        uint64_t last_log_ns = mono_ns();
        uint64_t last_standby_probe_ns = last_log_ns;
        double sum_rans_stage_ms = 0.0;
        uint64_t rans_stage_cnt = 0ull;

        struct RansSlicePool {
            std::mutex              mu;
            std::condition_variable cv_go;
            std::condition_variable cv_done;
            uint64_t                gen = 0ull;
            uint32_t                done_cnt = 0u;
            bool                    quit = false;
            std::function<void(int)> fn;
            std::thread             t0, t1;
            RansSlicePool() {
                auto worker = [this](int wid) {
                    pin_to_perf_cluster(true);
                    uint64_t my_gen = 0ull;
                    while (true) {
                        std::function<void(int)> task;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() { return quit || gen > my_gen; });
                            if (quit) return;
                            my_gen = gen;
                            task = fn;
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
                    fn = task;
                    done_cnt = 0u;
                    ++gen;
                }
                cv_go.notify_all();
                task(2);
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return done_cnt == 2u; });
            }
            ~RansSlicePool() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    quit = true;
                }
                cv_go.notify_all();
                if (t0.joinable()) t0.join();
                if (t1.joinable()) t1.join();
            }
        } rans_pool;

        auto send_ulhi_beacon = [&](uint16_t hold_us, uint8_t slot_byte, uint8_t fid_lsb, uint64_t ts_ns,
                                    const std::array<uint16_t, 5>* snap_tags = nullptr) {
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
            // Gate M9.9 V2 10-byte tail: advertise causal per-frame `ulhi_slot_tag16[0..4]` snapshot (never future
            // `enc_thread` frame N+1 tags!) so RX detects 100%-lost frames without self-invalidating in-flight refs!
            std::array<uint16_t, 5> tags{};
            if (snap_tags != nullptr) {
                tags = *snap_tags;
            } else {
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                tags = impl_->tx_slot_tag16;
            }
            for (size_t s = 0u; s < 5u; ++s) {
                const uint16_t h16 = tags[s];
                hello[20u + s * 2u + 0u] = static_cast<uint8_t>(h16 & 0xFFu);
                hello[20u + s * 2u + 1u] = static_cast<uint8_t>((h16 >> 8u) & 0xFFu);
            }
            // V3 2-byte Wi-Fi closed-loop rate health tail (bytes 30..31)
            hello[30] = impl_->wifi_scale_pct.load(std::memory_order_relaxed);
            hello[31] = impl_->wifi_link_grade.load(std::memory_order_relaxed);
            (void)tx.send_one(hello, sizeof(hello), 48u);
        };

        for (int w = 0; w < 5; ++w) {
            send_ulhi_beacon(0u, 0u, 0u, mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }

        auto handle_rx_feedback = [&](const UllcCtrlFeedbackWire& fb, uint8_t rx_dscp, uint64_t rx_kernel_ns) {
            // Kernel arrival stamp (CLOCK_MONOTONIC, same clock as the echoed `t_send_ns`), else the poll time.
            const uint64_t now_poll = mono_ns();
            const uint64_t now_rx   = (rx_kernel_ns != 0ull && rx_kernel_ns <= now_poll &&
                                       (now_poll - rx_kernel_ns) < 1'000'000'000ULL)
                                          ? rx_kernel_ns
                                          : now_poll;
            impl_->last_peer_alive_ns.store(now_rx, std::memory_order_release);
            if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
                impl_->force_anchor_req.store(true, std::memory_order_release);
                impl_->in_cv.notify_all();
            }

            const uint8_t new_air  = fb.tally_on_air ? 1u : 0u;
            const uint8_t prev_air = impl_->active_tally_on_air.exchange(new_air, std::memory_order_acq_rel);
            impl_->active_hold_us.store(new_air ? 0u : fb.tx_hold_delay_us, std::memory_order_release);

            if (fb.lost_l2_pkts == 0u) {
                const uint32_t cur_cl = impl_->consecutive_clean_l2_frames.load(std::memory_order_relaxed);
                if (cur_cl < 1000u) {
                    impl_->consecutive_clean_l2_frames.store(cur_cl + 1u, std::memory_order_relaxed);
                }
            } else {
                impl_->consecutive_clean_l2_frames.store(0u, std::memory_order_relaxed);
            }

            // Gate M5.2 2.4: Instant 1-Frame Promotion (`PreviewOffAir -> ProgramOnAir`):
            // immediately zero `tx_hold_delay_us`, jump to `on_air_kbps`, enable L2 in ref if clean, and force `S_anchor`!
            if (prev_air == 0u && new_air == 1u) {
                impl_->force_anchor_req.store(true, std::memory_order_release);
            }

            const bool cur_720 = (impl_->desired_width.load(std::memory_order_relaxed) <= 1280u);
            const uint16_t fallback_sbs = cur_720 ? 1800u : 4080u;
            const uint16_t exp_sbs = ((fb.reserved >> 8u) != 0u)
                                         ? static_cast<uint16_t>((fb.reserved >> 8u) & 0xFFFFu)
                                         : fallback_sbs;

            if (fb.has_v2_slot_hashes) {
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                bool newly_confirmed = false;
                for (uint8_t s = 0u; s < 5u; ++s) {
                    const bool rx_ok = ((fb.ack_slot_mask & (1u << s)) != 0u) && (fb.rx_slot_hash16[s] != 0u);
                    const uint16_t my_tag = impl_->tx_slot_tag16[s];
                    if (rx_ok && my_tag != 0u && fb.rx_slot_hash16[s] == my_tag) {
                        if (!impl_->slot_clean_acked[s].load(std::memory_order_relaxed)) newly_confirmed = true;
                        impl_->slot_clean_acked[s].store(true, std::memory_order_release);
                        if (s == 0u) impl_->slot0_acked.store(true, std::memory_order_release);
                    } else if (!rx_ok) {
                        const uint32_t own_f = impl_->slot_owner_fid[s].load(std::memory_order_relaxed);
                        if (impl_->slot_clean_acked[s].load(std::memory_order_relaxed) &&
                            (fb.ack_slot_mask == 0u || fb.acked_frame_id >= own_f)) {
                            impl_->slot_clean_acked[s].store(false, std::memory_order_release);
                            if (s == 0u) impl_->slot0_acked.store(false, std::memory_order_release);
                        }
                    } else {
                        impl_->early_ack_tag16[s] = fb.rx_slot_hash16[s];
                    }
                }
                if (newly_confirmed) {
                    impl_->last_clean_slot_ack_ns.store(now_rx, std::memory_order_release);
                }
                const bool has_any = impl_->recompute_best_acked_slot_locked();
                if ((!has_any || fb.ack_slot_mask == 0u) &&
                    (now_rx > impl_->last_forced_anchor_ns) &&
                    ((now_rx - impl_->last_forced_anchor_ns) > 45'000'000ULL)) {
                    impl_->last_forced_anchor_ns = now_rx;
                    impl_->force_anchor_req.store(true, std::memory_order_release);
                }
            } else if (fb.clean_sb_count >= exp_sbs && fb.acked_slot < 5u) {
                if (fb.acked_frame_id != 0u) {
                    std::lock_guard<std::mutex> alk(impl_->ack_mu);
                    if (impl_->slot_owner_fid[fb.acked_slot].load(std::memory_order_acquire) == fb.acked_frame_id) {
                        impl_->apply_slot_ack_locked(fb.acked_slot);
                    } else {
                        impl_->slot_early_ack_fid[fb.acked_slot] = fb.acked_frame_id;
                    }
                }
            }

            bool hash_checked = false, hash_ok = false;
            if (impl_->cfg.audit_slot_hash && fb.clean_sb_count >= exp_sbs && fb.rx_slot_fnv1a64 != 0ull) {
                std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                const size_t slot_h = fb.acked_frame_id & 127u;
                if (impl_->hash_fid[slot_h] == fb.acked_frame_id && impl_->hash_val[slot_h] != 0ull) {
                    hash_checked = true;
                    hash_ok = (impl_->hash_val[slot_h] == fb.rx_slot_fnv1a64);
                }
            }

            uint8_t clean_slots = 0u;
            for (size_t s = 0u; s < 5u; ++s) {
                if (impl_->slot_clean_acked[s].load(std::memory_order_relaxed)) ++clean_slots;
            }
            {
                std::lock_guard<std::mutex> wlk(impl_->wifi_rc_mu);
                impl_->wifi_rc.on_feedback(fb, exp_sbs, now_rx);
                impl_->wifi_scale_milli.store(
                    static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround(impl_->wifi_rc.scale() * 1000.0)), 350, 1000)),
                    std::memory_order_relaxed);
                impl_->wifi_scale_pct.store(impl_->wifi_rc.scale_pct(), std::memory_order_relaxed);
                impl_->wifi_link_grade.store(impl_->wifi_rc.link_grade(), std::memory_order_relaxed);
            }

            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            ++impl_->stats.ctrl_cs6_rx;
            if (rx_dscp == 48u) ++impl_->stats.ctrl_dscp48_rx;
            impl_->stats.last_rx_fec_healed = fb.fec_recovered;
            impl_->stats.last_hold_delay_us = new_air ? 0u : fb.tx_hold_delay_us;
            impl_->stats.last_tally_on_air  = new_air;
            impl_->stats.clean_slot_count   = clean_slots;
            if (fb.echo_tx_ns > 0ull && now_rx > fb.echo_tx_ns && (now_rx - fb.echo_tx_ns) < 200'000'000ULL) {
                impl_->rtt_samples_ms.push_back(double(now_rx - fb.echo_tx_ns) * 1e-6);
            }
            if (hash_checked) {
                ++impl_->stats.hash_checks;
                if (hash_ok) ++impl_->stats.hash_matches;
                else ++impl_->stats.hash_mismatches;
            }
        };

        // Drain to EAGAIN: a backlog of C(t) (several cameras, urgent tally bursts) must never age in the socket.
        auto poll_feedback_ct = [&]() {
            for (int poll = 0; poll < 1024; ++poll) {
                uint8_t  rx_dscp      = 0u;
                uint64_t rx_kernel_ns = 0ull;
                const size_t n = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp, &rx_kernel_ns);
                if (n == 0u) break;
                UllcCtrlFeedbackWire fb{};
                if (parse_ctrl_feedback(cbuf, n, fb)) {
                    handle_rx_feedback(fb, rx_dscp, rx_kernel_ns);
                }
            }
        };

        // Mandatory capacity pacing: every ALF datagram and repair passes the token-bucket gate (~8x the target rate,
        // bursts of a quarter quantum), so a frame leaves as an even ~2 ms stream instead of a line-rate burst.
        auto paced_send = [&](const uint8_t* d, size_t n, uint8_t dscp) {
            for (;;) {
                const int64_t w = pacer.gate_wait_ns(n, static_cast<int64_t>(mono_ns()));
                if (w <= 0) break;
                if (w > 200'000) std::this_thread::sleep_for(std::chrono::nanoseconds(w - 100'000));
                else std::this_thread::yield();
            }
            const auto sr = tx.send_one(d, n, dscp);
            pacer.gate_consume(n);
            if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) {
                for (int retry = 0; retry < 3; ++retry) {
                    std::this_thread::sleep_for(std::chrono::microseconds(150));
                    if (tx.send_one(d, n, dscp) != CapacityPacedTxQueue::SendResult::WouldBlock) break;
                }
            }
        };

        while (impl_->running.load(std::memory_order_acquire)) {
            Impl::EncodedFrameJob job{};
            {
                std::unique_lock<std::mutex> lk(impl_->tx_mu);
                impl_->tx_cv.wait_for(lk, std::chrono::milliseconds(2), [&]() {
                    return impl_->tx_has_job || !impl_->running.load(std::memory_order_acquire);
                });
                if (!impl_->tx_has_job) {
                    {
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                if (impl_->inflight_tx_fid == job.frame_id) {
                    impl_->inflight_tx_prev_slot = 0xFFu;
                    impl_->inflight_tx_dst_slot  = 0xFFu;
                }
            }
            poll_feedback_ct();
                    // Warm Standby lightweight 80 ms beacon so PC responds with C(t) within < 20 ms upon reconnection!
                    const uint64_t now_idle = mono_ns();
                    if (impl_->in_warm_standby.load(std::memory_order_acquire) &&
                        (now_idle - last_standby_probe_ns) >= 80'000'000ULL) {
                        last_standby_probe_ns = now_idle;
                        send_ulhi_beacon(0u, 0u, 0u, now_idle);
                    }
                    continue;
                }
                job = std::move(impl_->tx_job);
                impl_->tx_has_job = false;
                lk.unlock();
                impl_->tx_space_cv.notify_one();
            }
            std::span<const QuantizedSuperblock> job_sbs;
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (job.gpu) {
                const uint64_t t_w0 = mono_ns();
                // Batch 0 enters rANS4 on the first fence, while the GPU still quantizes batches 1..7 and rebuilds the
                // reference slot. Feedback keeps flowing during the wait.
                auto& enc = *job.gpu->enc;
                int st = 0;
                while ((st = enc.poll_batch0(job.gpu->ring, 1'000'000ull)) == 0 && (mono_ns() - t_w0) < 1'000'000'000ull) {
                    {
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                if (impl_->inflight_tx_fid == job.frame_id) {
                    impl_->inflight_tx_prev_slot = 0xFFu;
                    impl_->inflight_tx_dst_slot  = 0xFFu;
                }
            }
            poll_feedback_ct();
                }
                if (st != 1) {
                    impl_->force_anchor_req.store(true, std::memory_order_release);
                    continue;
                }
                job.delta_q4 = enc.delta_q4(job.gpu->ring);
                job_sbs = enc.superblocks(job.gpu->ring);
            }
#endif
            if (job.sbs_ptr) job_sbs = *job.sbs_ptr;
            if (job_sbs.empty()) continue;
            const uint64_t t_rans0 = mono_ns();
            std::atomic<bool> gpu_lost{false};
            const uint16_t batch_stride = job.is_720p ? 240u : 540u;
            const uint16_t total_sbs_u16 = static_cast<uint16_t>(job_sbs.size());
            for (int b = 0; b < 8; ++b) batch_pkts[b].clear();

            // Adaptive ALF packet coalescing across 6..65 Mbps:
            //   <= 15 Mbps : 1 full-frame coalesced slice (batch_id=7) -> fills ~1168 B MTU, eliminates tiny fragments!
            //   16..28 Mbps: 2 slices (Batch 0 on fence[0] + coalesced Batches 1..7 on fence[1] with batch_id=7)
            //   29..42 Mbps: 4 slices (Batch 0 `c0` on fence[0] + 3 equal coalesced slices `{2, 4, 7}` on fence[1])
            //   >  42 Mbps : 8 subframe slices (batch_ids {0..7})
            // INVARIANT: `slices[0]` when encoded on `fence[0]` MUST NEVER exceed `b0_ready_sbs` (`r.b0_sb == 540` at 1080p,
            // `240` at 720p), and `wait_rest(ring)` (`fence[1]` + host cache invalidation) MUST complete before any
            // worker reads `job_sbs[>= b0_ready_sbs]`!
            uint16_t b0_ready_sbs = std::min<uint16_t>(batch_stride, total_sbs_u16);
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (job.gpu) {
                const uint32_t gpu_b0 = job.gpu->enc->b0_sb_count(job.gpu->ring);
                b0_ready_sbs = static_cast<uint16_t>(std::min<uint32_t>(gpu_b0, total_sbs_u16));
            }
#endif
            struct CoalescedSlice { uint8_t bid; uint16_t sb0; uint16_t cnt; };
            CoalescedSlice slices[8]{};
            int n_slices = 0;
            if (job.eff_kbps <= 15000u || b0_ready_sbs == 0u || b0_ready_sbs >= total_sbs_u16) {
                slices[0] = {7u, 0u, total_sbs_u16};
                n_slices  = 1;
            } else if (job.eff_kbps <= 28000u) {
                slices[0] = {0u, 0u, b0_ready_sbs};
                slices[1] = {7u, b0_ready_sbs, static_cast<uint16_t>(total_sbs_u16 - b0_ready_sbs)};
                n_slices  = 2;
            } else if (job.eff_kbps <= 42000u) {
                const uint16_t rem = static_cast<uint16_t>(total_sbs_u16 - b0_ready_sbs);
                const uint16_t r3  = static_cast<uint16_t>(rem / 3u);
                slices[0] = {0u, 0u,                                     b0_ready_sbs};
                slices[1] = {2u, b0_ready_sbs,                           r3};
                slices[2] = {4u, static_cast<uint16_t>(b0_ready_sbs + r3),      r3};
                slices[3] = {7u, static_cast<uint16_t>(b0_ready_sbs + r3 * 2u),
                             static_cast<uint16_t>(total_sbs_u16 - (b0_ready_sbs + r3 * 2u))};
                n_slices  = 4;
            } else {
                const uint16_t last_cnt = job.is_720p ? 120u : 300u;
                for (int b = 0; b < 8; ++b) {
                    slices[b] = {static_cast<uint8_t>(b),
                                 static_cast<uint16_t>(b * batch_stride),
                                 (b == 7) ? last_cnt : batch_stride};
                }
                n_slices = 8;
            }

            std::atomic<uint64_t> frame_intra_sbs_atomic{0ull};
            const uint64_t frame_total_sbs = uint64_t(job_sbs.size());
            auto encode_one_slice = [&](const CoalescedSlice& sl) {
                if (sl.cnt == 0u) return;
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
                if ((static_cast<uint32_t>(sl.sb0) + static_cast<uint32_t>(sl.cnt) > static_cast<uint32_t>(b0_ready_sbs)) &&
                    job.gpu && !job.gpu->enc->wait_rest(job.gpu->ring)) {
                    gpu_lost.store(true, std::memory_order_relaxed);
                    return;
                }
#endif
                uint64_t local_intra = 0ull;
                for (uint16_t i = 0u; i < sl.cnt; ++i) {
                    local_intra += job_sbs[sl.sb0 + i].is_intra ? 1ull : 0ull;
                }
                frame_intra_sbs_atomic.fetch_add(local_intra, std::memory_order_relaxed);
                const int16_t wire_eff_y = pack_alf_eff_y_and_dst_slot(job.eff_y_clean, job.dst_slot);
                encode_batch_rans4_alf({&job_sbs[sl.sb0], sl.cnt}, job.frame_id, sl.bid, sl.sb0,
                                       job.delta_q4, wire_eff_y, job.pkt_flags, 8u,
                                       batch_pkts[sl.bid]);
                if (job.epoch_id != 0u || job.is_720p) {
                    for (auto& pkt : batch_pkts[sl.bid]) {
                        stamp_alf_epoch_and_res(pkt, job.epoch_id, job.is_720p);
                    }
                }
            };

            if (n_slices == 1) {
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
                if (job.gpu && !job.gpu->enc->wait_rest(job.gpu->ring)) {
                    gpu_lost.store(true, std::memory_order_relaxed);
                } else
#endif
                {
                    encode_one_slice(slices[0]);
                }
            } else if (n_slices == 2) {
                encode_one_slice(slices[0]); // Runs immediately on fence[0] while GPU finishes rest!
                encode_one_slice(slices[1]);
            } else {
                // Encode batch 0 (`0 .. b0_ready_sbs - 1`) immediately on fence[0] while GPU finishes CB_B,
                // then complete `wait_rest(ring)` once on the TX thread before fanning out `slices[1..n_slices-1]`.
                encode_one_slice(slices[0]);
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
                if (!gpu_lost.load(std::memory_order_relaxed) && job.gpu &&
                    !job.gpu->enc->wait_rest(job.gpu->ring)) {
                    gpu_lost.store(true, std::memory_order_relaxed);
                }
#endif
                if (!gpu_lost.load(std::memory_order_relaxed)) {
                    const int rem_slices = n_slices - 1;
                    rans_pool.run_3way([&](int wid) {
                        const int s0 = 1 + (wid * rem_slices) / 3;
                        const int s1 = 1 + ((wid + 1) * rem_slices) / 3;
                        for (int s = s0; s < s1; ++s) {
                            encode_one_slice(slices[s]);
                            if (gpu_lost.load(std::memory_order_relaxed)) return;
                        }
                    });
                }
            }
            const uint64_t frame_intra_sbs = frame_intra_sbs_atomic.load(std::memory_order_relaxed);
            if (gpu_lost.load(std::memory_order_relaxed)) {
                impl_->force_anchor_req.store(true, std::memory_order_release);
                continue;
            }
            sum_rans_stage_ms += double(mono_ns() - t_rans0) * 1e-6;
            ++rans_stage_cnt;

            if (job.sbs_ptr.use_count() == 1) {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                if (!impl_->recycle_sbs_ptr) {
                    impl_->recycle_sbs_ptr = std::move(job.sbs_ptr);
                }
            }
            job.sbs_ptr.reset();
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (job.gpu && job.audit_hash && job.gpu->enc->wait_recon(job.gpu->ring)) {
                const uint64_t tx_hash = ReferenceSlotBank::fnv1a_hash64(job.gpu->enc->recon_luma(job.gpu->ring));
                std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                const size_t sh = job.frame_id & 127u;
                impl_->hash_fid[sh] = job.frame_id;
                impl_->hash_val[sh] = tx_hash;
            }
            job.gpu.reset(); // the ring entry is free again (the encoder still waits for its last fence before reuse)
#endif

            const uint32_t hold_us = impl_->active_tally_on_air.load(std::memory_order_relaxed)
                                         ? 0u
                                         : std::min<uint32_t>(5000u, impl_->active_hold_us.load(std::memory_order_relaxed));
            if (hold_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
            }

            const uint64_t t_send_ns = mono_ns();
            send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                             static_cast<uint8_t>(0x80u | (job.dst_slot & 0x07u)),
                             static_cast<uint8_t>(job.frame_id & 0xFFu),
                             t_send_ns,
                             &job.ulhi_slot_tag16);

            const double elapsed_s = double(t_send_ns - impl_->start_mono_ns) * 1e-9;
            const bool in_loss_win =
                (impl_->cfg.loss_inject_pct > 0u) &&
                (elapsed_s >= double(impl_->cfg.loss_start_sec)) &&
                (elapsed_s <= double(impl_->cfg.loss_end_sec));

            uint64_t frame_pkts = 0ull, frame_reps = 0ull, frame_inj_drop = 0ull, frame_bytes = 0ull;
            uint64_t frame_layer_bytes[3] = {0ull, 0ull, 0ull}, frame_fec_bytes = 0ull;
            if (fec_profile_air != job.tally_air) {
                fec_profile_air = job.tally_air;
                dq4_sat_frames  = 0u;
                l2_cut          = false;
                impl_->preview_l2_cut.store(false, std::memory_order_relaxed);
            }
            // Proportional full-layer EW-RLC FEC across 6..65 Mbps (heals 2-4 pkt Wi-Fi bursts in 0 ms -> zero freezes!):
            size_t total_src_pkts = 0u;
            for (uint8_t b = 0u; b < 8u; ++b) total_src_pkts += batch_pkts[b].size();
            const bool job_is_anc_fec = (job.pkt_flags & kAlfInFlagAnchor) != 0u;
            EwRlcConfig dyn_fec{};
            dyn_fec.w0_u0_window_pkts    = 32u;
            dyn_fec.w01_u0u1_window_pkts = 128u;
            if (total_src_pkts <= 9u) {
                dyn_fec.u0_parities_per_batch   = 0u;
                dyn_fec.u01_period_batches      = 0u;
                dyn_fec.tail_flush_u0_parities  = (job.tally_air != 0u) ? 1u : 0u;
                dyn_fec.tail_flush_u01_parities = (job.tally_air != 0u) ? 2u : 1u;
            } else if (total_src_pkts <= 18u) {
                dyn_fec.u0_parities_per_batch   = 0u;
                dyn_fec.u01_period_batches      = 0u;
                dyn_fec.tail_flush_u0_parities  = 1u;
                dyn_fec.tail_flush_u01_parities = (job.tally_air != 0u) ? 2u : 1u;
            } else if (total_src_pkts <= 32u) {
                dyn_fec.u0_parities_per_batch   = 0u;
                dyn_fec.u01_period_batches      = 2u;
                dyn_fec.tail_flush_u0_parities  = 1u;
                dyn_fec.tail_flush_u01_parities = (job.tally_air != 0u) ? 3u : 2u;
            } else {
                dyn_fec = (job.tally_air != 0u) ? on_air_fec_cfg : preview_fec_cfg;
                dyn_fec.w01_u0u1_window_pkts = 128u;
                if (job.tally_air != 0u) {
                    dyn_fec.tail_flush_u01_parities =
                        std::max<uint8_t>(dyn_fec.tail_flush_u01_parities, job_is_anc_fec ? 4u : 3u);
                }
            }
            fec_enc.set_config(dyn_fec);

            if (job.target_frame_bytes != 0u) {
                const uint64_t fps_u64 = std::clamp<uint64_t>(job.active_fps > 0u ? job.active_fps : 60u, 15ull, 60ull);
                const uint64_t tgt_bps = uint64_t(job.target_frame_bytes) * 8ull * fps_u64;
                pacer.set_estimated_capacity_bps(std::clamp<uint64_t>(tgt_bps * 8ull, 96'000'000ULL, 400'000'000ULL));
            }
            fec_enc.reset_frame(job.frame_id, impl_->cfg.stream_id);
            for (uint8_t b = 0u; b < 8u; ++b) {
                if (b == 4u && total_src_pkts >= 10u) {
                    send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                                     static_cast<uint8_t>(0x80u | (job.dst_slot & 0x07u)),
                                     static_cast<uint8_t>(job.frame_id & 0xFFu),
                                     t_send_ns,
                                     &job.ulhi_slot_tag16);
                }
                auto& pkts = batch_pkts[b];
                if (pkts.empty() && b != 7u) continue;
                reps.clear();
                fec_enc.encode_batch(pkts, job.frame_id, impl_->cfg.stream_id, b, b == 7u, reps);

                for (const auto& p : pkts) {
                    if (p.size < kAlfHeaderBytes) continue;
                    const SubbandLayer layer = p.layer();
                    // Use FlatCs4 for ON-AIR so U0, U1, U2, and FEC share a single FIFO WMM AC_VI hardware queue:
                    // prevents Wi-Fi routers from reordering U0(frame N+1) ahead of L2(frame N)!
                    const uint8_t dscp = p.dscp(DscpProfile::FlatCs4);
                    if (in_loss_win && layer != SubbandLayer::L2_Detail) {
                        drop_rng ^= drop_rng << 13u; drop_rng ^= drop_rng >> 17u; drop_rng ^= drop_rng << 5u;
                        if ((drop_rng % 100u) < impl_->cfg.loss_inject_pct) {
                            ++frame_inj_drop;
                            continue;
                        }
                    }
                    paced_send(p.bytes.data(), p.size, dscp);
                    ++frame_pkts;
                    frame_bytes += p.size + 42u;
                    frame_layer_bytes[std::min<unsigned>(unsigned(layer), 2u)] += p.size + 42u;
                }
                for (const auto& r : reps) {
                    paced_send(r.bytes.data(), r.size, 32u); // Proactive FEC -> CS4
                    ++frame_reps;
                    frame_bytes += r.size + 42u;
                    frame_fec_bytes += r.size + 42u;
                }
            }

            {
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                if (impl_->inflight_tx_fid == job.frame_id) {
                    impl_->inflight_tx_prev_slot = 0xFFu;
                    impl_->inflight_tx_dst_slot  = 0xFFu;
                }
            }
            poll_feedback_ct();

            // Closed wire-rate loop (Darwin TX parity): EMA of the real wire bytes per frame vs this tally state's
            // target. Skip rare All-Intra Anchor frames (which get a 2.4x quality boost) so they never depress rc_corr!
            const bool job_is_anchor = (job.pkt_flags & kAlfInFlagAnchor) != 0u;
            if (!job_is_anchor && job.target_frame_bytes != 0u && frame_bytes > 0ull) {
                const int rc_idx = (job.tally_air != 0u) ? 1 : 0;
                double& ema = rc_wire_ema[rc_idx];
                ema = (ema <= 0.0) ? double(frame_bytes) : (0.9 * ema + 0.1 * double(frame_bytes));
                const double ratio = double(job.target_frame_bytes) / std::max(1.0, ema);
                const bool pinned_hi = (job.delta_q4 >= 760u) && (ratio < 1.0);
                const bool pinned_lo = (job.delta_q4 <= 16u) && (ratio > 1.0);
                if (!pinned_hi && !pinned_lo) {
                    rc_corr[rc_idx] = std::clamp(rc_corr[rc_idx] * std::pow(ratio, 0.03), 0.3, 2.0);
                    impl_->rc_corr_milli[rc_idx].store(static_cast<uint32_t>(rc_corr[rc_idx] * 1000.0 + 0.5),
                                                       std::memory_order_relaxed);
                }
                if (job.tally_air == 0u) {
                    dq4_sat_frames = (job.delta_q4 >= 760u) ? (dq4_sat_frames + 1u) : 0u;
                    if (dq4_sat_frames >= 3u) l2_cut = true;
                    else if (job.delta_q4 <= 384u) l2_cut = false;
                    impl_->preview_l2_cut.store(l2_cut, std::memory_order_relaxed);
                }
            }

            const uint64_t now_l = mono_ns();
            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.pkts_sent          += frame_pkts;
                impl_->stats.fec_repair_sent    += frame_reps;
                impl_->stats.pkts_injected_loss += frame_inj_drop;
                impl_->total_wire_bytes         += frame_bytes;
                impl_->win_wire_bytes           += frame_bytes;
                for (int l = 0; l < 3; ++l) impl_->bd_layer_bytes[l] += frame_layer_bytes[l];
                impl_->bd_fec_bytes      += frame_fec_bytes;
                impl_->bd_frames         += 1ull;
                impl_->bd_frames_preview += (job.tally_air == 0u) ? 1ull : 0ull;
                impl_->bd_intra_sbs      += frame_intra_sbs;
                impl_->bd_total_sbs      += frame_total_sbs;
                if (impl_->bd_start_ns == 0ull) impl_->bd_start_ns = t_send_ns;
                const double dur_s = std::max(0.1, double(now_l - impl_->start_mono_ns) * 1e-9);
                impl_->stats.avg_bitrate_mbps = (double(impl_->total_wire_bytes) * 8.0) / (dur_s * 1e6);
                const double win_s = double(now_l - impl_->win_wire_start_ns) * 1e-9;
                if (win_s >= 0.40) {
                    impl_->stats.inst_bitrate_mbps = (double(impl_->win_wire_bytes) * 8.0) / (win_s * 1e6);
                    impl_->win_wire_bytes          = 0ull;
                    impl_->win_wire_start_ns       = now_l;
                } else if (impl_->stats.inst_bitrate_mbps <= 0.01) {
                    impl_->stats.inst_bitrate_mbps = impl_->stats.avg_bitrate_mbps;
                }
                if (rans_stage_cnt > 0ull) {
                    impl_->stats.avg_rans_ms = sum_rans_stage_ms / double(rans_stage_cnt);
                }
            }

            if (now_l - last_log_ns >= 2'000'000'000ULL) {
                last_log_ns = now_l;
#if defined(__ANDROID__)
                __android_log_print(ANDROID_LOG_INFO, "UllcLiveTx", "%s", format_summary().c_str());
#endif
            }
        }
    });

    // Wait briefly so `canonical_ctrl_port()` is immediately ready for `LVSP_ULLC_START_ACK`!
    const uint64_t wait_dl = mono_ns() + 60'000'000ULL;
    while (!impl_->tx_socket_init_done.load(std::memory_order_acquire) && mono_ns() < wait_dl) {
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }

    // 3) Main Encoder Thread (Vulkan Mali-G78/Adreno + 3T cpu5..7 + Dynamic 1080p/720p + Warm Standby + Thermal)
    impl_->enc_thread = std::thread([this]() {
        pin_to_perf_cluster(true);
        const auto freq_order = bench::build_freq_order();

#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
        auto vk = impl_->acquire_or_init_persistent_vk(impl_->cfg.gpu_device_index);
        const bool vk_ok = (vk != nullptr && vk->ready());
        const bool ahb_ok = vk_ok && vk->ahb_supported();
        impl_->vk_ahb_supported.store(ahb_ok, std::memory_order_release);
        // Reset peer-alive timestamp AFTER Vulkan init so first-time shader compile never counts toward Warm Standby!
        impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
        {
            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            impl_->stats.vulkan_active = vk_ok;
            impl_->stats.ahb_zero_copy_active = false;
            impl_->stats.gpu_name = vk_ok ? vk->gpu_name() : "CPU-Fallback";
        }
        if (!vk_ok) vk.reset();
        int  gpu_prev_ring = -1; // last submitted frame: its delta* seeds the next probe grid
        auto cpu_path = [&]() { return vk == nullptr; };
#else
        impl_->vk_ahb_supported.store(false, std::memory_order_release);
        auto cpu_path = []() { return true; };
#endif

        int W        = (impl_->desired_width.load(std::memory_order_relaxed) <= 1280u) ? 1280 : 1920;
        int VIS_H    = (W == 1280) ? 720 : 1080;
        int H        = (W == 1280) ? 720 : 1088;
        int CW       = W / 2;
        int CH       = H / 2;
        int SB_COLS  = W / 32;
        int SB_ROWS  = H / 16;
        int TOTAL_SB = SB_COLS * SB_ROWS;

        std::array<std::vector<uint8_t>, 5> slots_y, slots_cb, slots_cr;
        std::vector<uint8_t> next_y, next_cb, next_cr;
        // The CPU reference bank exists only without Vulkan: the GPU keeps its slots in DEVICE_LOCAL memory.
        auto reset_slots = [&]() {
            if (cpu_path()) {
                for (size_t s = 0; s < 5u; ++s) {
                    slots_y[s].assign(size_t(W) * H, 128u);
                    slots_cb[s].assign(size_t(CW) * CH, 128u);
                    slots_cr[s].assign(size_t(CW) * CH, 128u);
                }
                next_y.assign(size_t(W) * H, 128u);
                next_cb.assign(size_t(CW) * CH, 128u);
                next_cr.assign(size_t(CW) * CH, 128u);
            }
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (vk) (void)vk->clear_slots();
#endif
        };
        reset_slots();

        uint32_t fid = 1u;
        uint32_t ring_slot = 0u;
        uint32_t prev_dst_slot = 0u;
        uint64_t pending_ack_sent_ns = 0ull;
        uint16_t cur_delta_q4 = 64u;
        double smooth_dt_s = 1.0 / double(std::clamp(impl_->target_fps.load(std::memory_order_relaxed), 15u, 60u));
        bool   prev_slow_cadence = false;
        double smooth_thermal_scale = 1.0;
        uint64_t prev_enc_start_ns = 0ull;
        uint64_t last_freq_poll_ns = 0ull;

        struct SlicePool {
            std::mutex              mu;
            std::condition_variable cv_go;
            std::condition_variable cv_done;
            std::atomic<uint64_t>   gen{0ull};
            std::atomic<uint32_t>   done_cnt{0u};
            std::atomic<bool>       quit{false};
            std::atomic<int32_t>    worker_tids[2]{{0}, {0}};
            std::function<void(int)> fn;
            std::thread             t0, t1;

            SlicePool() {
                auto worker = [this](int wid) {
                    pin_to_perf_cluster(true);
#if defined(__ANDROID__)
                    worker_tids[wid].store(static_cast<int32_t>(gettid()), std::memory_order_release);
#endif
                    uint64_t my_gen = 0ull;
                    while (true) {
                        bool woke = false;
                        for (int sp = 0; sp < 400; ++sp) {
                            if (quit.load(std::memory_order_relaxed)) return;
                            if (gen.load(std::memory_order_acquire) > my_gen) { woke = true; break; }
                        }
                        if (!woke) {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() {
                                return quit.load(std::memory_order_relaxed) ||
                                       gen.load(std::memory_order_acquire) > my_gen;
                            });
                            if (quit.load(std::memory_order_relaxed)) return;
                        }
                        my_gen = gen.load(std::memory_order_acquire);
                        fn(wid);
                        if (done_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == 2u) {
                            std::lock_guard<std::mutex> lk(mu);
                            cv_done.notify_one();
                        }
                    }
                };
                t0 = std::thread(worker, 0);
                t1 = std::thread(worker, 1);
            }
            void run_3way(const std::function<void(int)>& task) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    fn = task;
                    done_cnt.store(0u, std::memory_order_relaxed);
                    gen.fetch_add(1ull, std::memory_order_release);
                }
                cv_go.notify_all();
                task(2);
                for (int sp = 0; sp < 400; ++sp) {
                    if (done_cnt.load(std::memory_order_acquire) == 2u) return;
                }
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return done_cnt.load(std::memory_order_acquire) == 2u; });
            }
            ~SlicePool() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    quit.store(true, std::memory_order_release);
                }
                cv_go.notify_all();
                if (t0.joinable()) t0.join();
                if (t1.joinable()) t1.join();
            }
        } pool;

#if defined(__ANDROID__)
        for (int wait_it = 0; wait_it < 50; ++wait_it) {
            if (pool.worker_tids[0].load(std::memory_order_acquire) != 0 &&
                pool.worker_tids[1].load(std::memory_order_acquire) != 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        int32_t adpf_tids[3]{
            static_cast<int32_t>(gettid()),
            pool.worker_tids[0].load(std::memory_order_acquire),
            pool.worker_tids[1].load(std::memory_order_acquire)
        };
        const size_t adpf_cnt = (adpf_tids[1] > 0 && adpf_tids[2] > 0) ? 3u : 1u;
        AdpfHintGuard adpf(adpf_tids, adpf_cnt, 1'600'000);
#endif

        double sum_gpu_ms = 0.0, sum_tot_ms = 0.0;
        uint64_t last_vk_keepwarm_ns = mono_ns();
        impl_->enc_thread_alive.store(true, std::memory_order_release);
        struct EncThreadExitGuard {
            Impl* m;
            ~EncThreadExitGuard() {
                m->enc_thread_alive.store(false, std::memory_order_release);
                std::lock_guard<std::mutex> flk(m->ahb_flush_mu);
                m->ahb_flush_ack_gen = m->ahb_flush_req_gen;
                m->ahb_flush_done_cv.notify_all();
            }
        } enc_exit_guard{impl_.get()};

        auto service_pending_ahb_flush = [&]() {
            uint64_t target_gen = 0ull;
            {
                std::lock_guard<std::mutex> flk(impl_->ahb_flush_mu);
                if (impl_->ahb_flush_req_gen <= impl_->ahb_flush_ack_gen) return;
                target_gen = impl_->ahb_flush_req_gen;
            }
            Impl::AhbFrame dropped{};
            {
                std::lock_guard<std::mutex> ilk(impl_->in_mu);
                if (impl_->in_ahb_ready) {
                    dropped = impl_->in_ahb_frame;
                    impl_->in_ahb_frame = Impl::AhbFrame{};
                    impl_->in_ahb_ready = false;
                }
            }
            Impl::release_ahb_frame(dropped);
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (vk) vk->clear_ahb_cache();
#endif
            impl_->ahb_cache_clear_req.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> flk(impl_->ahb_flush_mu);
                impl_->ahb_flush_ack_gen = std::max(impl_->ahb_flush_ack_gen, target_gen);
            }
            impl_->ahb_flush_done_cv.notify_all();
        };

        while (impl_->running.load(std::memory_order_acquire)) {
            service_pending_ahb_flush();
            // Gate M5.2 4.1: Warm Standby (> 8.0 s without C(t) or LVSP keepalive):
            // stops Vulkan keepwarm & frame encoding while keeping camera preview open; resumes < 15 ms on ULHI/C(t) wake!
            const uint64_t now_chk = mono_ns();
            if (impl_->cfg.enable_warm_standby) {
                const uint64_t last_peer = impl_->last_peer_alive_ns.load(std::memory_order_acquire);
                if (now_chk > last_peer && (now_chk - last_peer) > 8'000'000'000ULL) {
                    if (!impl_->in_warm_standby.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> slk(impl_->stats_mu);
                        impl_->stats.warm_standby = true;
                    }
                    Impl::AhbFrame stale_ahb{};
                    {
                        std::unique_lock<std::mutex> lk(impl_->in_mu);
                        impl_->in_ready_slot = -1; // Drain camera mailbox cleanly while sleeping
                        if (impl_->in_ahb_ready) {
                            stale_ahb = impl_->in_ahb_frame;
                            impl_->in_ahb_frame = Impl::AhbFrame{};
                            impl_->in_ahb_ready = false;
                        }
                        impl_->in_cv.wait_for(lk, std::chrono::milliseconds(15), [&]() {
                            return !impl_->in_warm_standby.load(std::memory_order_acquire) ||
                                   !impl_->running.load(std::memory_order_acquire) ||
                                   impl_->in_work_hint.load(std::memory_order_acquire);
                        });
                    }
                    Impl::release_ahb_frame(stale_ahb);
                    prev_enc_start_ns = 0ull;
                    continue;
                } else if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> slk(impl_->stats_mu);
                    impl_->stats.warm_standby = false;
                }
            }

#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (vk && impl_->ahb_cache_clear_req.exchange(false, std::memory_order_acq_rel)) {
                vk->clear_ahb_cache();
            }
#endif
            service_pending_ahb_flush();
            if (prev_enc_start_ns != 0ull) {
                const uint32_t cur_cfg_fps = std::clamp(impl_->target_fps.load(std::memory_order_relaxed), 15u, 60u);
                const uint64_t nom_dt_ns   = 1'000'000'000ULL / uint64_t(cur_cfg_fps);
                const uint64_t since_prev  = mono_ns() - prev_enc_start_ns;
                const uint64_t spin_lo_ns  = (nom_dt_ns * 70ULL) / 100ULL;
                const uint64_t spin_hi_ns  = (nom_dt_ns * 110ULL) / 100ULL;
                if (cur_cfg_fps >= 50u && since_prev >= spin_lo_ns && since_prev <= spin_hi_ns) {
                    {
                        std::lock_guard<std::mutex> lk(impl_->in_mu);
                        if (!impl_->in_ahb_ready && !impl_->in_direct_ready && impl_->in_ready_slot < 0) {
                            impl_->in_enc_waiting = true;
                        }
                    }
                    const uint64_t spin_deadline = prev_enc_start_ns + spin_hi_ns;
                    while (mono_ns() < spin_deadline &&
                           !impl_->in_work_hint.load(std::memory_order_acquire) &&
                           impl_->running.load(std::memory_order_relaxed)) {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#else
                        std::this_thread::yield();
#endif
                    }
                }
            }

            // Gate M9.9: Wait briefly if tx_thread has not popped the previous EncodedFrameJob yet, so we NEVER
            // overwrite TX.slot[dst_slot] on the GPU and then silently discard the previous frame's network job!
            // While waiting here, Camera2's 1-slot AHB mailbox automatically coalesces to the freshest sensor frame.
            {
                std::unique_lock<std::mutex> tlk(impl_->tx_mu);
                if (impl_->tx_has_job) {
                    impl_->tx_space_cv.wait_for(tlk, std::chrono::milliseconds(12), [&]() {
                        return !impl_->tx_has_job || !impl_->running.load(std::memory_order_acquire);
                    });
                }
            }

            int enc_slot_idx = -1;
            bool use_direct_cam = false;
            bool use_ahb = false;
            Impl::DirectCamView dview{};
            Impl::AhbFrame ahb_frame{};
            int slot_w = W, slot_vis_h = VIS_H;
            int64_t cap_ts = 0, exp_ns = 8'000'000, t_hal_ns = -1;
            uint64_t on_avail_mono_ns = 0ull;
            {
                std::unique_lock<std::mutex> lk(impl_->in_mu);
                impl_->in_enc_slot = -1;
                if (!impl_->in_ahb_ready && !impl_->in_direct_ready && impl_->in_ready_slot < 0) {
                    impl_->in_enc_waiting = true;
                    impl_->in_cv.wait_for(lk, std::chrono::microseconds(1800), [&]() {
                        return impl_->in_ahb_ready || impl_->in_direct_ready || impl_->in_ready_slot >= 0 ||
                               !impl_->running.load(std::memory_order_acquire);
                    });
                }
                impl_->in_enc_waiting = false;
                impl_->in_work_hint.store(false, std::memory_order_relaxed);
                if (!impl_->running.load(std::memory_order_acquire)) {
                    if (impl_->in_direct_busy) {
                        impl_->in_direct_busy = false;
                        impl_->in_direct_ready = false;
                        impl_->in_direct_done_cv.notify_all();
                    }
                    if (impl_->in_ahb_ready) {
                        ahb_frame = impl_->in_ahb_frame;
                        impl_->in_ahb_frame = Impl::AhbFrame{};
                        impl_->in_ahb_ready = false;
                    }
                    lk.unlock();
                    Impl::release_ahb_frame(ahb_frame);
                    break;
                }
                if (impl_->in_ahb_ready) {
                    use_ahb             = true;
                    ahb_frame           = impl_->in_ahb_frame;
                    impl_->in_ahb_frame = Impl::AhbFrame{};
                    impl_->in_ahb_ready = false;
                    const bool want_720 = (impl_->desired_width.load(std::memory_order_acquire) <= 1280u);
                    slot_w              = want_720 ? 1280 : 1920;
                    slot_vis_h          = want_720 ? 720  : 1080;
                    cap_ts              = ahb_frame.ts_ns;
                    exp_ns              = ahb_frame.exp_ns;
                    t_hal_ns            = ahb_frame.t_hal_ns;
                    on_avail_mono_ns    = ahb_frame.on_avail_mono_ns;
                } else if (impl_->in_direct_ready) {
                    use_direct_cam         = true;
                    dview                  = impl_->in_direct_view;
                    impl_->in_direct_ready = false;
                    slot_w                 = dview.src_w;
                    slot_vis_h             = dview.src_h;
                    cap_ts                 = dview.ts_ns;
                    exp_ns                 = dview.exp_ns;
                    t_hal_ns               = dview.t_hal_ns;
                    on_avail_mono_ns       = dview.on_avail_mono_ns;
                } else if (impl_->in_ready_slot >= 0) {
                    enc_slot_idx         = impl_->in_ready_slot;
                    impl_->in_ready_slot = -1;
                    impl_->in_enc_slot   = enc_slot_idx;
                    const auto& sl       = impl_->in_slots[size_t(enc_slot_idx)];
                    slot_w               = sl.w;
                    slot_vis_h           = sl.vis_h;
                    cap_ts               = sl.ts_ns;
                    exp_ns               = sl.exp_ns;
                    t_hal_ns             = sl.t_hal_ns;
                    on_avail_mono_ns     = sl.on_avail_mono_ns;
                } else {
#if defined(__ANDROID__)
                    const uint64_t now_kw = mono_ns();
                    if (vk && (now_kw - last_vk_keepwarm_ns) >= 4'000'000ULL) {
                        vk->keep_warm();
                        last_vk_keepwarm_ns = now_kw;
                    }
#endif
                    continue;
                }
            }

            // Apply hot resolution / epoch transitions cleanly on frame boundary!
            const int want_w     = (slot_w <= 1280) ? 1280 : 1920;
            const int want_vis_h = (want_w == 1280) ? 720  : 1080;
            const int want_h     = (want_w == 1280) ? 720  : 1088;
            const bool did_epoch_reset = impl_->epoch_reset_req.exchange(false, std::memory_order_acq_rel);
            if (want_w != W || want_h != H || did_epoch_reset) {
                if (want_w != W || want_h != H) {
                    W        = want_w;
                    VIS_H    = want_vis_h;
                    H        = want_h;
                    CW       = W / 2;
                    CH       = H / 2;
                    SB_COLS  = W / 32;
                    SB_ROWS  = H / 16;
                    TOTAL_SB = SB_COLS * SB_ROWS;
                }
                reset_slots();
                {
                    std::lock_guard<std::mutex> alk(impl_->ack_mu);
                    impl_->slot0_acked.store(false, std::memory_order_release);
                    impl_->has_any_acked_slot.store(false, std::memory_order_release);
                    impl_->last_acked_clean_slot.store(0u, std::memory_order_release);
                    impl_->pending_ack_slot.store(0u, std::memory_order_release);
                    impl_->last_clean_slot_ack_ns.store(mono_ns(), std::memory_order_release);
                    for (size_t s = 0u; s < 5u; ++s) {
                        impl_->slot_owner_fid[s].store(0u, std::memory_order_release);
                        impl_->slot_clean_acked[s].store(false, std::memory_order_release);
                        impl_->slot_early_ack_fid[s] = 0u;
                        impl_->tx_slot_tag16[s]      = 0u;
                        impl_->early_ack_tag16[s]    = 0u;
                    }
                }
            }

            const bool is_720p    = (W == 1280);
            const uint8_t cur_ep  = impl_->active_epoch_id.load(std::memory_order_acquire);
            const int batch_h_px  = is_720p ? 96 : kDefaultBatchHeightPx;

            const uint8_t* const cur_y  = use_ahb ? nullptr : (use_direct_cam ? dview.y_ptr : impl_->in_slots[size_t(enc_slot_idx)].y.data());
            const uint8_t* const cur_cb = use_ahb ? nullptr : (use_direct_cam ? dview.u_ptr : impl_->in_slots[size_t(enc_slot_idx)].cb.data());
            const uint8_t* const cur_cr = use_ahb ? nullptr : (use_direct_cam ? dview.v_ptr : impl_->in_slots[size_t(enc_slot_idx)].cr.data());
            const int cur_y_stride      = use_direct_cam ? dview.y_stride : W;
            const int cur_uv_row_stride = use_direct_cam ? dview.uv_row_stride : CW;
            const int cur_uv_pix_stride = use_direct_cam ? dview.uv_pixel_stride : 1;
            const int cur_src_h         = use_ahb ? ahb_frame.src_h : (use_direct_cam ? std::min(VIS_H, dview.src_h) : std::min(H, slot_vis_h));
            const int cur_src_ch        = std::max(1, cur_src_h / 2);

            const uint64_t t0 = mono_ns();
            last_vk_keepwarm_ns = t0;
            if (on_avail_mono_ns > 0ull && t0 >= on_avail_mono_ns) {
                const double q_ms = double(t0 - on_avail_mono_ns) * 1e-6;
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                if (impl_->queue_samples_ms.size() < 8192u) {
                    impl_->queue_samples_ms.push_back(q_ms);
                }
                if (t_hal_ns >= 0 && impl_->hal_samples_ms.size() < 8192u) {
                    impl_->hal_samples_ms.push_back(double(t_hal_ns) * 1e-6);
                }
                impl_->stats.last_exposure_ms = double(exp_ns) * 1e-6;
            }
            const uint32_t cfg_fps = std::clamp(impl_->target_fps.load(std::memory_order_relaxed), 15u, 60u);
            const double   cfg_dt  = 1.0 / double(cfg_fps);
            if (prev_enc_start_ns != 0ull) {
                const double inst_dt = std::clamp(double(t0 - prev_enc_start_ns) * 1e-9, 0.010, 0.065);
                smooth_dt_s = 0.85 * smooth_dt_s + 0.15 * inst_dt;
            } else {
                smooth_dt_s = cfg_dt;
            }
            prev_enc_start_ns = t0;

            // Compute instantaneous target kbps from Tally + Thermal Safeguard (`THERMAL_STATUS_SEVERE` >= 3 -> -30%)
            const bool tally_air = (impl_->active_tally_on_air.load(std::memory_order_acquire) != 0u);
            const bool auto_br   = impl_->auto_tally_bitrate.load(std::memory_order_relaxed);
            const uint32_t base_kbps = (tally_air || !auto_br)
                                           ? impl_->target_on_air_kbps.load(std::memory_order_relaxed)
                                           : impl_->target_preview_kbps.load(std::memory_order_relaxed);
            const int32_t therm = impl_->thermal_status.load(std::memory_order_acquire);
            const bool thermal_severe = (therm >= 3);
            const double desired_therm_scale = thermal_severe ? 0.70 : 1.00;
            smooth_thermal_scale = 0.90 * smooth_thermal_scale + 0.10 * desired_therm_scale;
            const double wifi_scale_cur = double(impl_->wifi_scale_milli.load(std::memory_order_relaxed)) * 1e-3;
            (void)wifi_scale_cur;
            uint32_t eff_kbps = 6000u;
            {
                std::lock_guard<std::mutex> wlk(impl_->wifi_rc_mu);
                eff_kbps = impl_->wifi_rc.effective_kbps(base_kbps, smooth_thermal_scale);
            }
            const uint32_t therm_level = impl_->thermal_level.load(std::memory_order_acquire);
            const bool slow_cadence = (impl_->cfg.preview_half_cadence && !tally_air && cfg_fps > 30u) || therm_level >= 1u;
            if (!slow_cadence && prev_slow_cadence) {
                smooth_dt_s = std::clamp(double(impl_->sensor_dt_us.load(std::memory_order_relaxed)) * 1e-6,
                                         1.0 / 60.0, 0.065);
            }
            prev_slow_cadence = slow_cadence;
            const double budget_dt_s = slow_cadence ? std::min(smooth_dt_s, cfg_dt) : std::max(smooth_dt_s, cfg_dt * 0.90);
            const double target_frame_bytes = (double(eff_kbps) * 1000.0 / 8.0) * budget_dt_s;
            const uint32_t active_fps_est   = static_cast<uint32_t>(std::clamp(std::lround(1.0 / std::max(0.010, smooth_dt_s)), 15L, 60L));
            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.active_fps = active_fps_est;
            }

#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (vk) vk->keep_warm();
#endif
            {
                std::lock_guard<std::mutex> slk(impl_->sensor_mu);
                impl_->pre_ign.observe_completed_frame(cap_ts, std::max<int64_t>(100'000, exp_ns), int64_t(t0));
                (void)impl_->whip_gate.step_and_can_lock_anchor(impl_->last_omega_deg_s);
            }

            const bool explicit_anchor = impl_->force_anchor_req.exchange(false, std::memory_order_acq_rel);
            bool       is_anchor       = false;
            uint32_t   prev_slot       = 0u;
            uint32_t   dst_slot        = 0u;
            bool       is_ref_candidate = true;
            const uint16_t next_tag_seed_ep = cur_ep;
            (void)pending_ack_sent_ns;
            (void)prev_dst_slot;
            {
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                const bool has_any = impl_->recompute_best_acked_slot_locked();
                const uint64_t last_ack_ns = impl_->last_clean_slot_ack_ns.load(std::memory_order_relaxed);
                // Only force an All-Intra reset when NO confirmed common slot exists (`!has_any`), or if no new slot
                // has been confirmed for > 1.5 s (never wipe a valid pinned anchor on a brief 150 ms Wi-Fi burst!).
                const bool ack_stalled = (!has_any && (last_ack_ns != 0ull) && (t0 > last_ack_ns) &&
                                          ((t0 - last_ack_ns) > 150'000'000ULL) &&
                                          ((t0 - impl_->last_forced_anchor_ns) > 150'000'000ULL)) ||
                                         ((last_ack_ns != 0ull) && (t0 > last_ack_ns) &&
                                          ((t0 - last_ack_ns) > 1'500'000'000ULL) &&
                                          ((t0 - impl_->last_forced_anchor_ns) > 500'000'000ULL));
                const bool uninit_retry = !has_any && (fid > 1u) &&
                                          ((t0 - impl_->last_forced_anchor_ns) > 120'000'000ULL);
                is_anchor = explicit_anchor || (fid == 1u) || ack_stalled || uninit_retry;
                if (is_anchor) {
                    impl_->last_forced_anchor_ns = t0;
                    prev_slot = 0u;
                    dst_slot  = 0u;
                    for (size_t s = 0u; s < 5u; ++s) {
                        impl_->slot_owner_fid[s].store(0u, std::memory_order_release);
                        impl_->slot_clean_acked[s].store(false, std::memory_order_release);
                        impl_->slot_early_ack_fid[s] = 0u;
                        impl_->tx_slot_tag16[s]      = 0u;
                        impl_->early_ack_tag16[s]    = 0u;
                    }
                    impl_->slot0_acked.store(false, std::memory_order_release);
                    impl_->has_any_acked_slot.store(false, std::memory_order_release);
                    impl_->pending_ack_slot.store(0u, std::memory_order_release);
                    impl_->inflight_tx_fid       = fid;
                    impl_->inflight_tx_prev_slot = 0u;
                    impl_->inflight_tx_dst_slot  = 0u;
                } else {
                    // STRICT CAUSAL RULE: ref_slot (`prev_slot`) is ONLY ever a confirmed slot (`has_any == true`),
                    // or slot 0 during the < 80 ms startup RTT window while fid==1's Anchor C(t) is still in flight.
                    prev_slot = has_any ? static_cast<uint32_t>(impl_->last_acked_clean_slot.load(std::memory_order_relaxed)) : 0u;
                    // Pick oldest non-pinned slot in 1..4, ALSO excluding `inflight_tx_prev_slot` and
                    // `inflight_tx_dst_slot` so `enc_thread` on frame K+1 NEVER overwrites a slot still being paced
                    // out by `tx_thread` on frame K!
                    uint32_t best_cand  = 0u;
                    uint32_t oldest_fid = 0xFFFFFFFFu;
                    for (int pass = 0; pass < 2 && best_cand == 0u; ++pass) {
                        for (uint32_t step = 0u; step < 4u; ++step) {
                            const uint32_t cand = ((ring_slot + step) % 4u) + 1u;
                            if (cand == prev_slot) continue;
                            if (cand == impl_->inflight_tx_prev_slot) continue;
                            if (pass == 0 && cand == impl_->inflight_tx_dst_slot) continue;
                            const uint32_t cf = impl_->slot_owner_fid[cand].load(std::memory_order_relaxed);
                            if (best_cand == 0u || cf < oldest_fid) {
                                oldest_fid = cf;
                                best_cand  = cand;
                            }
                        }
                    }
                    dst_slot  = (best_cand != 0u) ? best_cand : ((prev_slot == 1u) ? 2u : 1u);
                    ring_slot = dst_slot;
                    impl_->slot_owner_fid[dst_slot].store(0u, std::memory_order_release);
                    impl_->slot_clean_acked[dst_slot].store(false, std::memory_order_release);
                    impl_->slot_early_ack_fid[dst_slot] = 0u;
                    impl_->tx_slot_tag16[dst_slot]      = 0u;
                    impl_->early_ack_tag16[dst_slot]    = 0u;
                    impl_->inflight_tx_fid              = fid;
                    impl_->inflight_tx_prev_slot        = static_cast<uint8_t>(prev_slot);
                    impl_->inflight_tx_dst_slot         = static_cast<uint8_t>(dst_slot);
                }
            }

            // ULLC High-Efficiency ("LU13") profile on Vulkan TX:
            //  - Disables blind 2-row forced Intra sweep (causal slot bank has 0 LSB drift; saves ~3.0 Mbps!)
            //  - Stores L2 high-frequency detail in reference slots (`ref_excl_l2 = false`) when ON AIR under
            //    proportional full-layer (U0+U1+U2) EW-RLC FEC protection -> progressive 45+ dB static locking!
            const bool he_active   = !cpu_path();
            const int  eff_y_clean = (is_anchor || he_active) ? -1 : int(((fid * 2u) % uint32_t(SB_ROWS)) * 16u);
            (void)impl_->consecutive_clean_l2_frames.load(std::memory_order_relaxed);
            const bool ref_excl_l2 = (!he_active) || (!tally_air) || (therm_level >= 2u);

            const int slice_r1 = SB_ROWS / 3;
            const int slice_r2 = (2 * SB_ROWS) / 3;
            auto run_rows_3way = [&](const std::function<void(int, int)>& fn) {
                pool.run_3way([&](int wid) {
                    const int y0 = (wid == 0) ? 0 : (wid == 1 ? slice_r1 : slice_r2);
                    const int y1 = (wid == 0) ? slice_r1 : (wid == 1 ? slice_r2 : SB_ROWS);
                    fn(y0, y1);
                });
            };
            auto release_direct_cam = [&]() {
                if (!use_direct_cam) return;
                {
                    std::lock_guard<std::mutex> lk(impl_->in_mu);
                    impl_->in_direct_busy = false;
                }
                impl_->in_direct_done_cv.notify_all();
            };
            // `encode_batch_rans4_alf` takes encoder-input flags (kAlfInFlag*), not the wire byte of `pack_alf_flags`:
            // there bit 7 means ProgramOnAir, here it means PreviewOffAir (the wire tally and the FEC tag were inverted).
            const bool drop_l2 = ref_excl_l2 &&
                                 (therm_level >= 2u ||
                                  (!tally_air && impl_->preview_l2_cut.load(std::memory_order_relaxed)));
            Impl::EncodedFrameJob out_job{};
            out_job.frame_id      = fid;
            out_job.prev_slot     = static_cast<uint8_t>(prev_slot);
            out_job.dst_slot      = static_cast<uint8_t>(dst_slot);
            out_job.epoch_id      = cur_ep;
            out_job.is_720p       = is_720p;
            out_job.eff_y_clean   = static_cast<int16_t>(eff_y_clean);
            out_job.pkt_flags     = static_cast<uint8_t>((is_anchor ? kAlfInFlagAnchor : 0u)
                                                       | (he_active ? kAlfInFlagHighEfficiency : 0u)
                                                       | (ref_excl_l2 ? kAlfInFlagRefExcludesL2 : 0u)
                                                       | (tally_air ? 0u : kAlfInFlagPreviewOffAir)
                                                       | (drop_l2 ? kAlfInFlagDropL2 : 0u));
            out_job.tally_air     = tally_air ? 1u : 0u;
            out_job.eff_kbps      = eff_kbps;
            out_job.active_fps    = active_fps_est;
            out_job.target_frame_bytes = static_cast<uint32_t>(std::clamp(target_frame_bytes, 0.0, 4.0e6));
            out_job.capture_ts_ns = static_cast<uint64_t>(cap_ts);
            auto post_job = [&]() {
                if (is_ref_candidate) {
                    const uint16_t tag16 = compute_causal_slot_tag16(
                        fid, static_cast<uint8_t>(dst_slot), static_cast<uint8_t>(next_tag_seed_ep));
                    std::lock_guard<std::mutex> alk(impl_->ack_mu);
                    out_job.ulhi_slot_tag16           = impl_->tx_slot_tag16;
                    out_job.ulhi_slot_tag16[dst_slot] = tag16;
                }
                {
                    std::lock_guard<std::mutex> lk(impl_->tx_mu);
                    impl_->tx_job     = std::move(out_job);
                    impl_->tx_has_job = true;
                }
                impl_->tx_cv.notify_one();
            };
            // The slot now belongs to this frame: an ACK matching its causal `tag16` (or V1 `fid`) confirms it.
            auto publish_slot_owner = [&]() {
                const uint16_t tag16 = compute_causal_slot_tag16(
                    fid, static_cast<uint8_t>(dst_slot), static_cast<uint8_t>(next_tag_seed_ep));
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                impl_->slot_owner_fid[dst_slot].store(fid, std::memory_order_release);
                impl_->tx_slot_tag16[dst_slot] = tag16;
                out_job.ulhi_slot_tag16        = impl_->tx_slot_tag16;
                if ((impl_->early_ack_tag16[dst_slot] != 0u && impl_->early_ack_tag16[dst_slot] == tag16) ||
                    impl_->slot_early_ack_fid[dst_slot] == fid) {
                    impl_->apply_slot_ack_locked(static_cast<uint8_t>(dst_slot));
                    ++impl_->early_acks;
                }
            };
            double prep_ms = 0.0, flush_ms = 0.0, vk_run_ms = 0.0, quant_ms = 0.0, gpu_ms = 0.0;

#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
            if (vk) {
                // Gate M8-A: the CPU only uploads the camera planes; residual, E-DCT, probe, delta*, quantization and the
                // reference slot all stay on the GPU. Nothing below waits for this frame.
                vktx::FrameTimes gt{};
                if (gpu_prev_ring >= 0 && vk->wait_batch0(gpu_prev_ring)) {
                    cur_delta_q4 = vk->delta_q4(gpu_prev_ring);
                    if (vk->frame_times(gpu_prev_ring, gt)) {
                        gpu_ms    = gt.crit_ms + gt.rest_ms + gt.recon_ms;
                        vk_run_ms = gt.crit_ms;
                        quant_ms  = gt.rest_ms;
                    }
                }
                const int ring = vk->acquire(); // -1 only when the device is lost or the TX thread is stuck: skip the frame
                auto lease = (ring >= 0) ? std::make_shared<vktx::FrameLease>(vk, ring) : nullptr;
                if (lease) {
                    const uint64_t t_prep0 = mono_ns();
                    if (use_ahb) {
#if defined(__ANDROID__)
                        // Gate M9.5: Wait strictly for Camera2 ISP acquire fence (loop on EINTR, 250 ms deadline).
                        // NEVER submit k0_ahb_to_planar on unfinished AFBC/SBWC tiles!
                        bool fence_ok = true;
                        if (ahb_frame.acquire_fence_fd >= 0) {
                            const uint64_t dl_ns = mono_ns() + 250'000'000ULL;
                            int prc = 0;
                            while (true) {
                                const uint64_t now_f = mono_ns();
                                const int rem_ms = (now_f < dl_ns) ? int((dl_ns - now_f) / 1'000'000ULL) + 1 : 0;
                                struct pollfd pfd{};
                                pfd.fd = ahb_frame.acquire_fence_fd;
                                pfd.events = POLLIN;
                                prc = ::poll(&pfd, 1, rem_ms);
                                if (prc > 0) {
                                    fence_ok = (pfd.revents & (POLLERR | POLLNVAL)) == 0;
                                    break;
                                }
                                if (prc == 0) {
                                    fence_ok = false;
                                    break;
                                }
                                if (errno != EINTR) {
                                    fence_ok = false;
                                    break;
                                }
                            }
                            ::close(ahb_frame.acquire_fence_fd);
                            ahb_frame.acquire_fence_fd = -1;
                        }
                        if (!fence_ok) {
                            Impl::release_ahb_frame(ahb_frame);
                            lease.reset();
                        }
#else
                        Impl::release_ahb_frame(ahb_frame);
                        lease.reset();
#endif
                    } else {
                        uint8_t* const up_y  = vk->input_planes(ring);
                        uint8_t* const up_cb = up_y + size_t(W) * size_t(H);
                        uint8_t* const up_cr = up_cb + size_t(CW) * size_t(CH);
                        run_rows_3way([&](int y0, int y1) {
                            for (int y = y0 * 16; y < y1 * 16; ++y) {
                                const int sy = std::min(y, cur_src_h - 1);
                                std::memcpy(up_y + size_t(y) * size_t(W), cur_y + size_t(sy) * size_t(cur_y_stride), size_t(W));
                            }
                            for (int y = y0 * 8; y < y1 * 8; ++y) {
                                const int sy = std::min(y, cur_src_ch - 1);
                                const size_t src = size_t(sy) * size_t(cur_uv_row_stride), dst = size_t(y) * size_t(CW);
                                copy_chroma_row(up_cb + dst, cur_cb + src, CW, cur_uv_pix_stride);
                                copy_chroma_row(up_cr + dst, cur_cr + src, CW, cur_uv_pix_stride);
                            }
                        });
                    }
                    prep_ms = double(mono_ns() - t_prep0) * 1e-6;
                } else if (use_ahb) {
                    Impl::release_ahb_frame(ahb_frame);
                }
                release_direct_cam();

                const double rc_corr_enc  = double(impl_->rc_corr_milli[tally_air ? 1 : 0].load(std::memory_order_relaxed)) * 1e-3;
                const double anchor_boost = is_anchor ? ((wifi_scale_cur < 0.92) ? 1.08 : 1.25) : 1.00;
                vktx::FrameParams fp{};
                fp.width            = uint32_t(W);
                fp.height           = uint32_t(H);
                fp.ref_slot         = prev_slot;
                fp.dst_slot         = dst_slot;
                fp.eff_y_clean      = eff_y_clean;
                fp.batch_height_px  = batch_h_px;
                fp.is_anchor        = is_anchor;
                fp.ref_excludes_l2  = ref_excl_l2;
                fp.high_efficiency  = he_active;
                fp.temporal_denoise = he_active;
                fp.thermal_eco_me   = thermal_severe;
                fp.reconstruct      = is_ref_candidate;
                fp.read_back_slot_y = impl_->cfg.audit_slot_hash;
                fp.probe_grid_q4    = build_delta_probe_grid_q4(cur_delta_q4);
                fp.probe_sub_shift  = thermal_severe ? 3u : 2u;
                fp.frame_phase      = fid & 7u;
                fp.target_total_bits = static_cast<uint32_t>(
                    std::max(4000.0, target_frame_bytes * anchor_boost * rc_corr_enc * 8.0 * 0.90));
                fp.target_reliable_bits = static_cast<uint32_t>(double(fp.target_total_bits) * 0.88);

                const uint64_t t_sub0 = mono_ns();
                bool submitted_ok = false;
                if (lease) {
                    if (use_ahb) {
                        auto rel_cb = ahb_frame.release_cb;
                        void* rel_ctx = ahb_frame.release_ctx;
                        ahb_frame.release_cb = nullptr;
                        ahb_frame.release_ctx = nullptr;
                        submitted_ok = vk->submit_ahb(ring, fp, ahb_frame.ahb,
                                                      uint32_t(ahb_frame.src_w), uint32_t(ahb_frame.src_h),
                                                      rel_cb, rel_ctx);
                        if (submitted_ok && !impl_->stats.ahb_zero_copy_active) {
                            std::lock_guard<std::mutex> slk(impl_->stats_mu);
                            impl_->stats.ahb_zero_copy_active = true;
                        }
                    } else {
                        submitted_ok = vk->submit(ring, fp);
                    }
                }
                if (submitted_ok) {
                    flush_ms = double(mono_ns() - t_sub0) * 1e-6;
                    gpu_prev_ring = ring;
                    if (is_ref_candidate) publish_slot_owner(); // queue order: later frames read the finished slot
                    out_job.gpu = std::move(lease);
                    out_job.audit_hash = is_ref_candidate && impl_->cfg.audit_slot_hash;
                    post_job();
                } else {
                    if (is_anchor || !vk->ready()) impl_->force_anchor_req.store(true, std::memory_order_release);
                    if (!vk->ready()) { // device lost: continue on the CPU path from a fresh anchor
                        lease.reset();
                        {
                            std::lock_guard<std::mutex> vlk(impl_->vk_persist_mu);
                            if (impl_->persistent_vk == vk) impl_->persistent_vk.reset();
                        }
                        vk.reset();
                        gpu_prev_ring = -1;
                        impl_->vk_ahb_supported.store(false, std::memory_order_release);
                        impl_->epoch_reset_req.store(true, std::memory_order_release);
                        std::lock_guard<std::mutex> slk(impl_->stats_mu);
                        impl_->stats.vulkan_active = false;
                        impl_->stats.ahb_zero_copy_active = false;
                        impl_->stats.gpu_name = "CPU-Fallback";
                    }
                }
            } else
#endif
            {
            if (use_ahb) {
                Impl::release_ahb_frame(ahb_frame);
                continue;
            }
            std::shared_ptr<std::vector<QuantizedSuperblock>> sbs_ptr;
            {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                sbs_ptr = std::move(impl_->recycle_sbs_ptr);
            }
            if (!sbs_ptr || sbs_ptr->size() != size_t(TOTAL_SB)) {
                sbs_ptr = std::make_shared<std::vector<QuantizedSuperblock>>(size_t(TOTAL_SB));
            }
            auto& frame_sbs = *sbs_ptr;

            auto prep_slice = [&](int sby0, int sby1) {
                for (int sby = sby0; sby < sby1; ++sby) {
                    const bool wave_intra = is_anchor || (sby * 16 == eff_y_clean) || (sby * 16 == ((eff_y_clean + 16) % H));
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                        const uint8_t* ref_y  = slots_y[prev_slot].data();
                        const uint8_t* ref_cb = slots_cb[prev_slot].data();
                        const uint8_t* ref_cr = slots_cr[prev_slot].data();

                        bool use_intra = wave_intra;
                        if (!use_intra) {
                            uint32_t sad_inter = 0u, sad_intra = 0u;
                            for (int r = 0; r < 16; r += 4) {
                                const int sy = std::min(sby * 16 + r, cur_src_h - 1);
                                const size_t ro_src = size_t(sy) * size_t(cur_y_stride) + sbx * 32;
                                const size_t ro_ref = size_t(sby * 16 + r) * size_t(W) + sbx * 32;
                                for (int c = 0; c < 32; c += 4) {
                                    const int cv = int(cur_y[ro_src + c]);
                                    sad_inter += static_cast<uint32_t>(std::abs(cv - int(ref_y[ro_ref + c])));
                                    sad_intra += static_cast<uint32_t>(std::abs(cv - 128));
                                }
                            }
                            if (sad_inter > sad_intra + 64u) {
                                use_intra = true;
                            }
                        }

                        qsb.is_intra = use_intra ? 1u : 0u;
                        qsb.ref_slot = use_intra ? 0u : static_cast<uint8_t>(prev_slot);
                        qsb.mv_diff_qpel[0] = qsb.mv_diff_qpel[1] = qsb.mv_diff_qpel[2] = qsb.mv_diff_qpel[3] = 0;

                        {
                            // Host CPU fallback path (non-Android tests)
                            for (int b = 0; b < 8; ++b) {
                                const int bx = sbx * 32 + (b & 3) * 8;
                                const int by = sby * 16 + (b >> 2) * 8;
                                int16_t res8[64]{}, coeff8[64]{};
                                for (int r = 0; r < 8; ++r) {
                                    const int sy = std::min(by + r, cur_src_h - 1);
                                    const size_t src_off = size_t(sy) * size_t(cur_y_stride) + bx;
                                    const size_t ref_off = size_t(by + r) * size_t(W) + bx;
                                    for (int c = 0; c < 8; ++c) {
                                        const int p = use_intra ? 128 : int(ref_y[ref_off + c]);
                                        res8[r * 8 + c] = static_cast<int16_t>(int(cur_y[src_off + c]) - p);
                                    }
                                }
                                forward_edct8x8(res8, coeff8, 8);
                                for (int rk = 0; rk < 64; ++rk) {
                                    qsb.q[(rk >> 2) * 32 + (rk & 3) * 8 + b] = coeff8[freq_order[size_t(rk)]];
                                }
                            }
                            for (int p = 0; p < 2; ++p) {
                                const uint8_t* sc = (p == 0) ? cur_cb : cur_cr;
                                const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                                for (int hb = 0; hb < 2; ++hb) {
                                    const int cx = sbx * 16 + hb * 8;
                                    const int cy = sby * 8;
                                    int16_t res8[64]{}, coeff8[64]{};
                                    for (int r = 0; r < 8; ++r) {
                                        const int scy = std::min(cy + r, cur_src_ch - 1);
                                        const size_t src_row = size_t(scy) * size_t(cur_uv_row_stride);
                                        const size_t ref_off = size_t(cy + r) * size_t(CW) + cx;
                                        for (int c = 0; c < 8; ++c) {
                                            const int pv = use_intra ? 128 : int(rc[ref_off + c]);
                                            res8[r * 8 + c] = static_cast<int16_t>(int(sc[src_row + (cx + c) * cur_uv_pix_stride]) - pv);
                                        }
                                    }
                                    forward_edct8x8(res8, coeff8, 8);
                                    const int buv = p * 2 + hb;
                                    for (int rk = 0; rk < 64; ++rk) {
                                        qsb.q[(16 + (rk >> 3)) * 32 + (rk & 7) * 4 + buv] = coeff8[freq_order[size_t(rk)]];
                                    }
                                }
                            }
                        }
                    }
                }
            };

            const uint64_t t_prep0 = mono_ns();
            run_rows_3way(prep_slice);
            prep_ms = double(mono_ns() - t_prep0) * 1e-6;
            release_direct_cam();

            bench::ProbeParamsHost qparams{};
            {
                if (is_anchor) cur_delta_q4 = std::max<uint16_t>(cur_delta_q4, 96u);
                auto grid = build_delta_probe_grid_q4(cur_delta_q4);
                grid[2] = cur_delta_q4;
                bench::fill_probe_params(qparams, grid, 0u, uint32_t(SB_COLS), uint32_t(SB_ROWS));
            }

            const uint16_t base_freq_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(uint32_t(cur_delta_q4) * 32u, 1u, 65535u));
            const uint16_t dy_dc_q4     = scale_step_q4(base_freq_q4, kDcStepScaleQ8);
            const uint16_t dy_lay[3]    = {
                scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[0]),
                scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[1]),
                scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[2])
            };
            const uint16_t duv_lay[3]   = {
                scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[0]),
                scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[1]),
                scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[2])
            };

            const uint32_t* xi_v = qparams.xi_theta_q16;

            auto quantize_slice = [&](int sby0, int sby1) {
                for (int sby = sby0; sby < sby1; ++sby) {
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];

                        {
                            // Host CPU quantization path (for non-Android unit/integration tests)
                            for (int g = 0; g < 16; ++g) {
                                const uint32_t lay = (g < 2) ? 0u : ((g < 8) ? 1u : 2u);
                                const uint16_t dq_ac = dy_lay[lay];
                                for (int k = 0; k < 32; ++k) {
                                    const int rk = g * 4 + (k >> 3);
                                    const uint16_t dq = (rk == 0) ? dy_dc_q4 : dq_ac;
                                    qsb.q[g * 32 + k] = quantize_deadzone_q4(qsb.q[g * 32 + k], dq, static_cast<uint16_t>(xi_v[lay]));
                                }
                            }
                            for (int g = 16; g < 24; ++g) {
                                const uint32_t lay = (g == 16) ? 0u : ((g < 20) ? 1u : 2u);
                                const uint16_t dq = duv_lay[lay];
                                for (int k = 0; k < 32; ++k) {
                                    qsb.q[g * 32 + k] = quantize_deadzone_q4(qsb.q[g * 32 + k], dq, static_cast<uint16_t>(xi_v[lay]));
                                }
                            }
                        }
                    }
                }
            };

            const uint64_t t_q0 = mono_ns();
            run_rows_3way(quantize_slice);
            quant_ms = double(mono_ns() - t_q0) * 1e-6;

            out_job.delta_q4 = cur_delta_q4;
            out_job.sbs_ptr  = sbs_ptr;
            post_job();

            const int max_rk = ref_excl_l2 ? 32 : 64;
            if (is_ref_candidate) {
                for (int sby = 0; sby < SB_ROWS; ++sby) {
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        const QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                        const uint8_t* ref_y  = slots_y[qsb.ref_slot].data();
                        const uint8_t* ref_cb = slots_cb[qsb.ref_slot].data();
                        const uint8_t* ref_cr = slots_cr[qsb.ref_slot].data();
                        for (int b = 0; b < 8; ++b) {
                            const int bx = sbx * 32 + (b & 3) * 8;
                            const int by = sby * 16 + (b >> 2) * 8;
                            int16_t coeff[64]{};
                            for (int rk = 0; rk < max_rk; ++rk) {
                                const int g = rk >> 2;
                                const int16_t qv = qsb.q[g * 32 + (rk & 3) * 8 + b];
                                if (qv != 0) {
                                    const uint16_t dq4 = (rk == 0) ? dy_dc_q4 : dy_lay[(rk < 8) ? 0 : ((rk < 32) ? 1 : 2)];
                                    coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                }
                            }
                            int16_t res[64]{};
                            inverse_edct8x8(coeff, res, 8);
                            for (int r = 0; r < 8; ++r) {
                                const size_t off = size_t(by + r) * size_t(W) + bx;
                                for (int c = 0; c < 8; ++c) {
                                    const int pred = qsb.is_intra ? 128 : int(ref_y[off + c]);
                                    next_y[off + c] = static_cast<uint8_t>(std::clamp(pred + int(res[r * 8 + c]), 0, 255));
                                }
                            }
                        }
                        for (int p = 0; p < 2; ++p) {
                            uint8_t* dst_ch = (p == 0) ? next_cb.data() : next_cr.data();
                            const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                            for (int hb = 0; hb < 2; ++hb) {
                                const int cx = sbx * 16 + hb * 8;
                                const int cy = sby * 8;
                                int16_t coeff[64]{};
                                const int buv = p * 2 + hb;
                                for (int rk = 0; rk < max_rk; ++rk) {
                                    const int g = 16 + (rk >> 3);
                                    const int16_t qv = qsb.q[g * 32 + (rk & 7) * 4 + buv];
                                    if (qv != 0) {
                                        const uint16_t dq4 = duv_lay[(rk < 8) ? 0 : ((rk < 32) ? 1 : 2)];
                                        coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                    }
                                }
                                int16_t res[64]{};
                                inverse_edct8x8(coeff, res, 8);
                                for (int r = 0; r < 8; ++r) {
                                    const size_t off = size_t(cy + r) * size_t(CW) + cx;
                                    for (int c = 0; c < 8; ++c) {
                                        const int pred = qsb.is_intra ? 128 : int(rc[off + c]);
                                        dst_ch[off + c] = static_cast<uint8_t>(std::clamp(pred + int(res[r * 8 + c]), 0, 255));
                                    }
                                }
                            }
                        }
                    }
                }
                deblock_8x8_luma_normative(next_y.data(), W, H, W, cur_delta_q4, batch_h_px, eff_y_clean, nullptr, 0);
                slots_y[dst_slot].swap(next_y);
                slots_cb[dst_slot].swap(next_cb);
                slots_cr[dst_slot].swap(next_cr);
                if (impl_->cfg.audit_slot_hash) {
                    const uint64_t tx_hash = ReferenceSlotBank::fnv1a_hash64(slots_y[dst_slot]);
                    std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                    const size_t sh = fid & 127u;
                    impl_->hash_fid[sh] = fid;
                    impl_->hash_val[sh] = tx_hash;
                }
                publish_slot_owner();
            }

            if (sbs_ptr.use_count() == 1) {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                if (!impl_->recycle_sbs_ptr) {
                    impl_->recycle_sbs_ptr = std::move(sbs_ptr);
                }
            }
            } // CPU path

            const uint64_t t_end = mono_ns();
#if defined(__ANDROID__)
            adpf.report(static_cast<int64_t>(t_end - t0));
            double polled_gpu_mhz = 0.0;
            if ((t_end - last_freq_poll_ns) >= 500'000'000ULL) {
                last_freq_poll_ns = t_end;
                polled_gpu_mhz = read_sysfs_gpu_freq_mhz();
            }
#else
            double polled_gpu_mhz = 0.0;
            (void)last_freq_poll_ns;
            (void)last_vk_keepwarm_ns;
#endif
            const double tot_ms = double(t_end - t0) * 1e-6;
            sum_gpu_ms += gpu_ms;
            sum_tot_ms += tot_ms;

            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                ++impl_->stats.frames_encoded;
                const double n = double(impl_->stats.frames_encoded);
                impl_->stats.last_delta_q4          = cur_delta_q4;
                impl_->stats.avg_gpu_ms             = sum_gpu_ms / n;
                impl_->stats.avg_total_enc_ms       = sum_tot_ms / n;
                // Windowed (EMA, ~20 frames) stage breakdown. Vulkan path: CPU plane upload, submit, GPU batch-0 stage and
                // GPU batches 1..7 quantization of the previous frame (timestamps); total = encoder thread CPU time.
                auto ema = [](double& a, double v) { a = (a <= 0.0) ? v : (0.95 * a + 0.05 * v); };
                ema(impl_->stats.ema_prep_ms, prep_ms);
                ema(impl_->stats.ema_flush_ms, flush_ms);
                if (vk_run_ms > 0.0) ema(impl_->stats.ema_vk_run_ms, vk_run_ms);
                if (quant_ms > 0.0) ema(impl_->stats.ema_quant_ms, quant_ms);
                ema(impl_->stats.ema_total_ms, tot_ms);
                impl_->stats.active_width           = uint32_t(W);
                impl_->stats.active_height          = uint32_t(VIS_H);
                impl_->stats.active_epoch_id        = cur_ep;
                impl_->stats.target_kbps            = eff_kbps;
                impl_->stats.thermal_status         = static_cast<uint8_t>(therm);
                impl_->stats.warm_standby           = false;
                impl_->stats.ref_excludes_l2_active = ref_excl_l2;
                if (polled_gpu_mhz > 0.0) {
                    impl_->stats.gpu_freq_mhz = polled_gpu_mhz;
                } else if (impl_->stats.gpu_freq_mhz <= 0.0 && gpu_ms > 0.1) {
                    impl_->stats.gpu_freq_mhz = std::clamp(2200.0 / gpu_ms, 250.0, 1100.0);
                }
            }
            ++fid;
        }

    });

    // A phone that is already hot when the session starts must not wait for the next PowerManager status change.
    set_thermal_status(impl_->thermal_status.load(std::memory_order_acquire));
    return true;
}

void UllcAndroidLiveTransmitter::stop() {
    impl_->running.store(false, std::memory_order_release);
    impl_->in_warm_standby.store(false, std::memory_order_release);
    impl_->in_work_hint.store(true, std::memory_order_release);
    impl_->in_cv.notify_all();
    impl_->in_direct_done_cv.notify_all();
    impl_->tx_cv.notify_all();
    impl_->tx_space_cv.notify_all();
    if (impl_->gyro_thread.joinable()) impl_->gyro_thread.join();
    if (impl_->enc_thread.joinable()) impl_->enc_thread.join();
    if (impl_->tx_thread.joinable()) impl_->tx_thread.join();
    Impl::AhbFrame leftover{};
    {
        std::lock_guard<std::mutex> lk(impl_->in_mu);
        if (impl_->in_ahb_ready) {
            leftover = impl_->in_ahb_frame;
            impl_->in_ahb_frame = Impl::AhbFrame{};
            impl_->in_ahb_ready = false;
        }
    }
    Impl::release_ahb_frame(leftover);
    impl_->vk_ahb_supported.store(false, std::memory_order_release);
}

bool UllcAndroidLiveTransmitter::ahb_zero_copy_supported() const noexcept {
    return impl_->vk_ahb_supported.load(std::memory_order_acquire);
}

bool UllcAndroidLiveTransmitter::probe_ahb_zero_copy_supported() noexcept {
#if defined(__ANDROID__)
    static const bool supported = vktx::VulkanTxEncoder::probe_ahb_extension_fast();
    return supported;
#else
    return false;
#endif
}

uint32_t UllcAndroidLiveTransmitter::vulkan_device_count() noexcept {
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
    return vktx::VulkanTxEncoder::device_count(/*allow_software=*/false);
#else
    return 0u;
#endif
}

std::string UllcAndroidLiveTransmitter::vulkan_device_name(uint32_t device_index) {
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
    return vktx::VulkanTxEncoder::device_name(device_index, /*allow_software=*/false);
#else
    (void)device_index;
    return {};
#endif
}

void UllcAndroidLiveTransmitter::prewarm_vulkan_async() noexcept {
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
    if (impl_->vk_prewarm_started.exchange(true, std::memory_order_acq_rel)) return;
    impl_->vk_prewarm_thread = std::thread([this]() {
        (void)impl_->acquire_or_init_persistent_vk(impl_->cfg.gpu_device_index);
    });
#endif
}

void UllcAndroidLiveTransmitter::clear_ahb_cache() noexcept {
    impl_->ahb_cache_clear_req.store(true, std::memory_order_release);
    impl_->in_work_hint.store(true, std::memory_order_release);
    impl_->in_cv.notify_one();
}

void UllcAndroidLiveTransmitter::flush_and_clear_ahb() noexcept {
    Impl::AhbFrame dropped{};
    {
        std::lock_guard<std::mutex> ilk(impl_->in_mu);
        if (impl_->in_ahb_ready) {
            dropped = impl_->in_ahb_frame;
            impl_->in_ahb_frame = Impl::AhbFrame{};
            impl_->in_ahb_ready = false;
        }
    }
    Impl::release_ahb_frame(dropped);

    if (!impl_->running.load(std::memory_order_acquire) || !impl_->enc_thread_alive.load(std::memory_order_acquire)) {
#if defined(ULLC_HAS_VULKAN_TX_BACKEND)
        std::lock_guard<std::mutex> vlk(impl_->vk_persist_mu);
        if (impl_->persistent_vk) impl_->persistent_vk->clear_ahb_cache();
#endif
        return;
    }

    uint64_t req_gen = 0ull;
    {
        std::lock_guard<std::mutex> flk(impl_->ahb_flush_mu);
        req_gen = ++impl_->ahb_flush_req_gen;
    }
    impl_->in_work_hint.store(true, std::memory_order_release);
    impl_->in_cv.notify_all();
    impl_->tx_space_cv.notify_all();

    std::unique_lock<std::mutex> flk(impl_->ahb_flush_mu);
    impl_->ahb_flush_done_cv.wait_for(flk, std::chrono::milliseconds(1500), [&]() {
        return impl_->ahb_flush_ack_gen >= req_gen ||
               !impl_->running.load(std::memory_order_acquire) ||
               !impl_->enc_thread_alive.load(std::memory_order_acquire);
    });
}

bool UllcAndroidLiveTransmitter::push_camera_ahb(void* ahb,
                                                 int acquire_fence_fd,
                                                 int src_w, int src_h,
                                                 int64_t frame_ts_ns,
                                                 int64_t exposure_ns,
                                                 int64_t t_hal_ns,
                                                 int64_t on_avail_mono_ns,
                                                 void (*release_cb)(void*),
                                                 void* release_ctx) {
    Impl::AhbFrame f{};
    f.ahb              = ahb;
    f.acquire_fence_fd = acquire_fence_fd;
    f.src_w            = src_w;
    f.src_h            = src_h;
    f.ts_ns            = frame_ts_ns;
    f.exp_ns           = exposure_ns;
    f.t_hal_ns         = t_hal_ns;
    f.on_avail_mono_ns = (on_avail_mono_ns > 0) ? static_cast<uint64_t>(on_avail_mono_ns) : mono_ns();
    f.release_cb       = release_cb;
    f.release_ctx      = release_ctx;

    if (!impl_->running.load(std::memory_order_acquire) || !ahb || src_w <= 0 || src_h <= 0) {
        Impl::release_ahb_frame(f);
        return false;
    }

    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_captured;
        if (impl_->prev_sensor_sof_ns > 0 && frame_ts_ns > impl_->prev_sensor_sof_ns) {
            const double dt_ms = double(frame_ts_ns - impl_->prev_sensor_sof_ns) * 1e-6;
            if (dt_ms >= 4.0 && dt_ms <= 100.0 && impl_->sensor_dt_ms.size() < 8192u) {
                impl_->sensor_dt_ms.push_back(dt_ms);
            }
            if (dt_ms >= 4.0 && dt_ms <= 100.0) {
                const double ema_us = 0.9 * double(impl_->sensor_dt_us.load(std::memory_order_relaxed)) + 100.0 * dt_ms;
                impl_->sensor_dt_us.store(static_cast<uint32_t>(ema_us + 0.5), std::memory_order_relaxed);
            }
        }
        impl_->prev_sensor_sof_ns = frame_ts_ns;
    }

    if (impl_->in_warm_standby.load(std::memory_order_acquire)) {
        Impl::release_ahb_frame(f);
        return true;
    }

    if (impl_->should_skip_for_target_cadence(frame_ts_ns)) {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_cadence_skipped;
        Impl::release_ahb_frame(f);
        return true;
    }

    Impl::AhbFrame dropped{};
    bool was_dropped = false;
    {
        std::lock_guard<std::mutex> lk(impl_->in_mu);
        if (impl_->in_ahb_ready) {
            dropped = impl_->in_ahb_frame;
            was_dropped = true;
        }
        impl_->in_ahb_frame = f;
        impl_->in_ahb_ready = true;
        impl_->in_work_hint.store(true, std::memory_order_release);
    }
    impl_->in_cv.notify_one();
    if (was_dropped) {
        Impl::release_ahb_frame(dropped);
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_dropped_busy;
    }
    return true;
}

bool UllcAndroidLiveTransmitter::push_camera_yuv420(const uint8_t* y_src, int y_stride,
                                                    const uint8_t* u_src, const uint8_t* v_src,
                                                    int uv_row_stride, int uv_pixel_stride,
                                                    int src_w, int src_h,
                                                    int64_t frame_ts_ns,
                                                    int64_t exposure_ns,
                                                    int64_t t_hal_ns,
                                                    int64_t on_avail_mono_ns) {
    if (!impl_->running.load(std::memory_order_acquire) || !y_src || !u_src || !v_src) return false;

    thread_local bool s_cam_pinned = false;
    if (!s_cam_pinned) {
        pin_to_perf_cluster(true);
        s_cam_pinned = true;
    }

    const uint64_t eff_avail_mono = (on_avail_mono_ns > 0) ? static_cast<uint64_t>(on_avail_mono_ns) : mono_ns();
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_captured;
        if (impl_->prev_sensor_sof_ns > 0 && frame_ts_ns > impl_->prev_sensor_sof_ns) {
            const double dt_ms = double(frame_ts_ns - impl_->prev_sensor_sof_ns) * 1e-6;
            if (dt_ms >= 4.0 && dt_ms <= 100.0 && impl_->sensor_dt_ms.size() < 8192u) {
                impl_->sensor_dt_ms.push_back(dt_ms);
            }
            if (dt_ms >= 4.0 && dt_ms <= 100.0) {
                const double ema_us = 0.9 * double(impl_->sensor_dt_us.load(std::memory_order_relaxed)) + 100.0 * dt_ms;
                impl_->sensor_dt_us.store(static_cast<uint32_t>(ema_us + 0.5), std::memory_order_relaxed);
            }
        }
        impl_->prev_sensor_sof_ns = frame_ts_ns;
    }

    // In Warm Standby, keep Camera2 sensor stream alive and cool without touching YUV buffers!
    if (impl_->in_warm_standby.load(std::memory_order_acquire)) {
        return true;
    }

    if (impl_->should_skip_for_target_cadence(frame_ts_ns)) {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_cadence_skipped;
        return true;
    }

    std::lock_guard<std::mutex> plk(impl_->in_prod_mu);
    int write_slot = -1;
    {
        std::lock_guard<std::mutex> lk(impl_->in_mu);
        for (int k = 0; k < 3; ++k) {
            if (k != impl_->in_enc_slot && k != impl_->in_ready_slot) {
                write_slot = k;
                break;
            }
        }
        if (write_slot < 0) return false;
        impl_->in_writing_slot = write_slot;
    }

    auto& dst_sl = impl_->in_slots[size_t(write_slot)];
    const bool want_720p = (impl_->desired_width.load(std::memory_order_acquire) <= 1280u);
    const int W     = want_720p ? 1280 : 1920;
    const int VIS_H = want_720p ? 720  : 1080;
    const int H     = want_720p ? 720  : 1088;
    const int CW    = W / 2;
    const int CH    = H / 2;
    dst_sl.w        = W;
    dst_sl.h        = H;
    dst_sl.vis_h    = VIS_H;

    if (want_720p && src_w >= 1920 && src_h >= 1080) {
        // Zero-reopen 3:2 downscale (1920x1080 -> 1280x720) so OBS 1080p <-> 720p switches in 1 frame (< 16 ms)!
        for (int dy = 0; dy < 720; ++dy) {
            const int sy = (dy * 3) >> 1;
            const uint8_t* sy0 = y_src + size_t(sy) * size_t(y_stride);
            const uint8_t* sy1 = y_src + size_t(std::min(src_h - 1, sy + 1)) * size_t(y_stride);
            uint8_t* out_y = &dst_sl.y[size_t(dy) * 1280u];
            for (int dx = 0; dx < 1280; dx += 2) {
                const int sx = dx + (dx >> 1); // 0, 3, 6, ...
                out_y[dx + 0] = static_cast<uint8_t>((uint32_t(sy0[sx + 0]) + uint32_t(sy0[sx + 1]) +
                                                      uint32_t(sy1[sx + 0]) + uint32_t(sy1[sx + 1]) + 2u) >> 2u);
                out_y[dx + 1] = static_cast<uint8_t>((uint32_t(sy0[sx + 1]) + uint32_t(sy0[sx + 2]) +
                                                      uint32_t(sy1[sx + 1]) + uint32_t(sy1[sx + 2]) + 2u) >> 2u);
            }
        }
        const int src_ch = src_h / 2;
        for (int dy = 0; dy < 360; ++dy) {
            const int sy = std::min(src_ch - 1, (dy * 3) >> 1);
            const uint8_t* su = u_src + size_t(sy) * size_t(uv_row_stride);
            const uint8_t* sv = v_src + size_t(sy) * size_t(uv_row_stride);
            uint8_t* du = &dst_sl.cb[size_t(dy) * 640u];
            uint8_t* dv = &dst_sl.cr[size_t(dy) * 640u];
            for (int dx = 0; dx < 640; ++dx) {
                const int sx = (dx * 3) >> 1;
                du[dx] = su[sx * uv_pixel_stride];
                dv[dx] = sv[sx * uv_pixel_stride];
            }
        }
    } else {
        const int copy_w  = std::min(W, src_w);
        const int copy_h  = std::min(VIS_H, src_h);
        const int copy_cw = copy_w / 2;
        const int copy_ch = copy_h / 2;

        if (y_stride == W && copy_w == W) {
            std::memcpy(dst_sl.y.data(), y_src, size_t(copy_h) * size_t(W));
        } else {
            for (int y = 0; y < copy_h; ++y) {
                std::memcpy(&dst_sl.y[size_t(y) * size_t(W)], y_src + size_t(y) * size_t(y_stride), size_t(copy_w));
            }
        }
        for (int y = copy_h; y < H; ++y) {
            std::memcpy(&dst_sl.y[size_t(y) * size_t(W)], &dst_sl.y[size_t(copy_h - 1) * size_t(W)], size_t(W));
        }

        if (uv_pixel_stride == 1) {
            for (int y = 0; y < copy_ch; ++y) {
                std::memcpy(&dst_sl.cb[size_t(y) * size_t(CW)], u_src + size_t(y) * size_t(uv_row_stride), size_t(copy_cw));
                std::memcpy(&dst_sl.cr[size_t(y) * size_t(CW)], v_src + size_t(y) * size_t(uv_row_stride), size_t(copy_cw));
            }
        } else if (uv_pixel_stride == 2) {
            for (int y = 0; y < copy_ch; ++y) {
                const uint8_t* su = u_src + size_t(y) * size_t(uv_row_stride);
                const uint8_t* sv = v_src + size_t(y) * size_t(uv_row_stride);
                uint8_t* du = &dst_sl.cb[size_t(y) * size_t(CW)];
                uint8_t* dv = &dst_sl.cr[size_t(y) * size_t(CW)];
                int x = 0;
#if defined(__ARM_NEON)
                if (sv == su + 1) {
                    for (; x + 16 <= copy_cw; x += 16) {
                        const uint8x16x2_t uv = vld2q_u8(su + x * 2);
                        vst1q_u8(du + x, uv.val[0]);
                        vst1q_u8(dv + x, uv.val[1]);
                    }
                } else if (su == sv + 1) {
                    for (; x + 16 <= copy_cw; x += 16) {
                        const uint8x16x2_t vu = vld2q_u8(sv + x * 2);
                        vst1q_u8(dv + x, vu.val[0]);
                        vst1q_u8(du + x, vu.val[1]);
                    }
                } else {
                    for (; x + 16 <= copy_cw; x += 16) {
                        const uint8x16x2_t u2 = vld2q_u8(su + x * 2);
                        const uint8x16x2_t v2 = vld2q_u8(sv + x * 2);
                        vst1q_u8(du + x, u2.val[0]);
                        vst1q_u8(dv + x, v2.val[0]);
                    }
                }
#endif
                for (; x < copy_cw; ++x) {
                    du[x] = su[x * 2];
                    dv[x] = sv[x * 2];
                }
            }
        } else {
            for (int y = 0; y < copy_ch; ++y) {
                const uint8_t* su = u_src + size_t(y) * size_t(uv_row_stride);
                const uint8_t* sv = v_src + size_t(y) * size_t(uv_row_stride);
                uint8_t* du = &dst_sl.cb[size_t(y) * size_t(CW)];
                uint8_t* dv = &dst_sl.cr[size_t(y) * size_t(CW)];
                for (int x = 0; x < copy_cw; ++x) {
                    du[x] = su[x * uv_pixel_stride];
                    dv[x] = sv[x * uv_pixel_stride];
                }
            }
        }
        for (int y = copy_ch; y < CH; ++y) {
            std::memcpy(&dst_sl.cb[size_t(y) * size_t(CW)], &dst_sl.cb[size_t(copy_ch - 1) * size_t(CW)], size_t(CW));
            std::memcpy(&dst_sl.cr[size_t(y) * size_t(CW)], &dst_sl.cr[size_t(copy_ch - 1) * size_t(CW)], size_t(CW));
        }
    }

    const uint64_t post_dma_mono = mono_ns();
    const int64_t dma_delta_ns = (post_dma_mono >= eff_avail_mono) ? int64_t(post_dma_mono - eff_avail_mono) : 0;
    dst_sl.ts_ns            = frame_ts_ns;
    dst_sl.exp_ns           = exposure_ns;
    dst_sl.t_hal_ns         = (t_hal_ns >= 0) ? (t_hal_ns + dma_delta_ns) : t_hal_ns;
    dst_sl.on_avail_mono_ns = post_dma_mono;

    bool dropped_older = false;
    {
        std::lock_guard<std::mutex> lk(impl_->in_mu);
        dropped_older          = (impl_->in_ready_slot >= 0);
        impl_->in_ready_slot   = write_slot;
        impl_->in_writing_slot = -1;
        impl_->in_work_hint.store(true, std::memory_order_release);
    }
    if (dropped_older) {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_dropped_busy;
    }
    impl_->in_cv.notify_one();
    return true;
}

void UllcAndroidLiveTransmitter::push_ois_shift(int64_t /*ts_ns*/, float shift_x_px, float shift_y_px) {
    if (!impl_->running.load(std::memory_order_acquire)) return;
    {
        std::lock_guard<std::mutex> lk(impl_->sensor_mu);
        impl_->last_ois_dx = shift_x_px;
        impl_->last_ois_dy = shift_y_px;
    }
    std::lock_guard<std::mutex> slk(impl_->stats_mu);
    ++impl_->stats.ois_samples_rx;
}

AndroidLiveTxStats UllcAndroidLiveTransmitter::stats() const {
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    AndroidLiveTxStats s = impl_->stats;
    auto pct_stats = [](const std::vector<double>& src, double& p50, double& p95, double& pmax) {
        if (src.empty()) return;
        std::vector<double> v = src;
        std::sort(v.begin(), v.end());
        p50  = v[v.size() / 2u];
        p95  = v[std::min(v.size() - 1u, (v.size() * 95u) / 100u)];
        pmax = v.back();
    };
    if (!impl_->rtt_samples_ms.empty()) {
        std::vector<double> r = impl_->rtt_samples_ms;
        std::sort(r.begin(), r.end());
        s.rtt_p50_ms = r[r.size() / 2u];
        s.rtt_p95_ms = r[std::min(r.size() - 1u, r.size() * 95u / 100u)];
    }
    pct_stats(impl_->hal_samples_ms, s.t_hal_p50_ms, s.t_hal_p95_ms, s.t_hal_max_ms);
    pct_stats(impl_->queue_samples_ms, s.t_queue_p50_ms, s.t_queue_p95_ms, s.t_queue_max_ms);
    if (!impl_->sensor_dt_ms.empty()) {
        std::vector<double> d = impl_->sensor_dt_ms;
        std::sort(d.begin(), d.end());
        const double med_dt = d[d.size() / 2u];
        if (med_dt > 0.1) s.sensor_fps = 1000.0 / med_dt;
    }
    return s;
}

std::string UllcAndroidLiveTransmitter::format_summary() const {
    const auto s = stats();
    // Wire breakdown window: Mbit/s per layer, repair share, intra superblock share, Preview frame share.
    double bd_mbps[4] = {0.0, 0.0, 0.0, 0.0};
    double bd_intra_pct = 0.0, bd_pvw_pct = 0.0;
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        const uint64_t now = mono_ns();
        const double dt = (impl_->bd_start_ns != 0ull && now > impl_->bd_start_ns)
                              ? double(now - impl_->bd_start_ns) * 1e-9 : 0.0;
        if (dt > 0.05) {
            for (int l = 0; l < 3; ++l) bd_mbps[l] = double(impl_->bd_layer_bytes[l]) * 8.0 / (dt * 1e6);
            bd_mbps[3] = double(impl_->bd_fec_bytes) * 8.0 / (dt * 1e6);
        }
        if (impl_->bd_total_sbs) bd_intra_pct = 100.0 * double(impl_->bd_intra_sbs) / double(impl_->bd_total_sbs);
        if (impl_->bd_frames) bd_pvw_pct = 100.0 * double(impl_->bd_frames_preview) / double(impl_->bd_frames);
        for (auto& v : impl_->bd_layer_bytes) v = 0ull;
        impl_->bd_fec_bytes = impl_->bd_frames = impl_->bd_frames_preview = 0ull;
        impl_->bd_intra_sbs = impl_->bd_total_sbs = 0ull;
        impl_->bd_start_ns = now;
    }
    char buf[1280];
    std::snprintf(buf, sizeof(buf),
                  "GPU=%s(%s,%.0fMHz) %ux%u ep=%u fps=%.2f exp=%.2fms cap=%llu enc=%llu drop=%llu | "
                  "t_hal=%.2f/%.2f/%.2fms t_queue=%.2f/%.2f/%.2fms | "
                  "%.1f/%.1f Mbps(tgt=%uk) delta=%u gpu=%.2fms rans=%.2fms tot=%.2fms | "
                  "pkts=%llu fec_tx=%llu rx_healed=%u slots=%u/5 early_ack=%llu exclL2=%u therm=%u stby=%u | "
                  "C(t)=%llu(CS6:%llu) rttP50=%.2fms rttP95=%.2fms tally=%u hold=%uus | hash=%llu/%llu(drift=%llu) | "
                  "rc=%.2f/%.2f l2cut=%u | U0/U1/U2/FEC=%.1f/%.1f/%.1f/%.1f Mbps intra=%.1f%% pvw=%.0f%% cad_skip=%llu | "
                  "stage prep/flush/vk/quant/tot=%.1f/%.1f/%.1f/%.1f/%.1fms grid=%ux%u cad=1/%u thermal=L%u(sw=%llu)",
                  s.gpu_name.c_str(),
                  s.vulkan_active ? (s.ahb_zero_copy_active ? "VK+AHB" : "VK") : "CPU",
                  s.gpu_freq_mhz,
                  unsigned(s.active_width), unsigned(s.active_height), unsigned(s.active_epoch_id),
                  s.sensor_fps, s.last_exposure_ms,
                  static_cast<unsigned long long>(s.frames_captured),
                  static_cast<unsigned long long>(s.frames_encoded),
                  static_cast<unsigned long long>(s.frames_dropped_busy),
                  s.t_hal_p50_ms, s.t_hal_p95_ms, s.t_hal_max_ms,
                  s.t_queue_p50_ms, s.t_queue_p95_ms, s.t_queue_max_ms,
                  s.inst_bitrate_mbps, s.avg_bitrate_mbps, unsigned(s.target_kbps / 1000u),
                  unsigned(s.last_delta_q4),
                  s.avg_gpu_ms, s.avg_rans_ms, s.avg_total_enc_ms,
                  static_cast<unsigned long long>(s.pkts_sent),
                  static_cast<unsigned long long>(s.fec_repair_sent),
                  unsigned(s.last_rx_fec_healed),
                  unsigned(s.clean_slot_count),
                  static_cast<unsigned long long>(impl_->early_acks.load(std::memory_order_relaxed)),
                  unsigned(s.ref_excludes_l2_active ? 1u : 0u),
                  unsigned(s.thermal_status), unsigned(s.warm_standby ? 1u : 0u),
                  static_cast<unsigned long long>(s.ctrl_cs6_rx),
                  static_cast<unsigned long long>(s.ctrl_dscp48_rx),
                  s.rtt_p50_ms, s.rtt_p95_ms, unsigned(s.last_tally_on_air), unsigned(s.last_hold_delay_us),
                  static_cast<unsigned long long>(s.hash_matches),
                  static_cast<unsigned long long>(s.hash_checks),
                  static_cast<unsigned long long>(s.hash_mismatches),
                  double(impl_->rc_corr_milli[0].load(std::memory_order_relaxed)) * 1e-3,
                  double(impl_->rc_corr_milli[1].load(std::memory_order_relaxed)) * 1e-3,
                  unsigned(impl_->preview_l2_cut.load(std::memory_order_relaxed) ? 1u : 0u),
                  bd_mbps[0], bd_mbps[1], bd_mbps[2], bd_mbps[3], bd_intra_pct, bd_pvw_pct,
                  static_cast<unsigned long long>(s.frames_cadence_skipped),
                  s.ema_prep_ms, s.ema_flush_ms, s.ema_vk_run_ms, s.ema_quant_ms, s.ema_total_ms,
                  unsigned(s.active_width / 32u), unsigned((s.active_height + 15u) / 16u),
                  unsigned(impl_->cadence_stride.load(std::memory_order_relaxed)),
                  unsigned(impl_->thermal_level.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(impl_->thermal_switches.load(std::memory_order_relaxed)));
    return buf;
}

} // namespace ullc
