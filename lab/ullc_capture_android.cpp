#if defined(__ANDROID__)

#include <android/log.h>
#include <android/looper.h>
#include <android/sensor.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "lab/ullc_capture.hpp"

namespace lanvid::lab {

namespace {

inline int64_t read_clock_ns(clockid_t clk) noexcept {
    struct timespec ts{};
    ::clock_gettime(clk, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + static_cast<int64_t>(ts.tv_nsec);
}

struct SystemMemStats {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_avail_bytes = 0;
};

inline SystemMemStats query_proc_meminfo() noexcept {
    SystemMemStats st{};
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return st;
    char line[128] = {};
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long kb = 0;
        if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
            st.mem_total_bytes = static_cast<uint64_t>(kb) * 1024ull;
        } else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            st.mem_avail_bytes = static_cast<uint64_t>(kb) * 1024ull;
        }
    }
    std::fclose(fp);
    return st;
}

} // namespace

int64_t AndroidPrefaultedRawRecorder::query_boottime_minus_monotonic_ns() noexcept {
    // Bracket monotonic around boottime to minimize scheduling skew (< 1 us typical)
    const int64_t m0 = read_clock_ns(CLOCK_MONOTONIC);
    const int64_t bt = read_clock_ns(CLOCK_BOOTTIME);
    const int64_t m1 = read_clock_ns(CLOCK_MONOTONIC);
    return bt - ((m0 + m1) / 2);
}

bool AndroidPrefaultedRawRecorder::allocate_and_prefault(int width, int height, int max_frames) {
    release();
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1) || max_frames <= 0) return false;

    const size_t frame_sz = static_cast<size_t>(width) * static_cast<size_t>(height) * 3 / 2;
    const SystemMemStats ms = query_proc_meminfo();

    // On <= 8 GB RAM phones (e.g. Galaxy S21), cap single raw take to 360 frames (6.0 s = 1.12 GB)
    // and ensure >= 320 MB headroom remains in MemAvailable so lmkd/kswapd never stall Camera2.
    if (ms.mem_total_bytes > 0 && ms.mem_total_bytes <= 8800ull * 1024ull * 1024ull) {
        max_frames = std::min(max_frames, 360);
    }
    if (ms.mem_avail_bytes > 400ull * 1024ull * 1024ull) {
        const size_t safe_budget = static_cast<size_t>(ms.mem_avail_bytes - 320ull * 1024ull * 1024ull);
        const int budget_frames = static_cast<int>(safe_budget / frame_sz);
        if (budget_frames < 120) {
            __android_log_print(ANDROID_LOG_ERROR, "UllcLab",
                                "Insufficient MemAvailable (%llu MB) for raw 1080p60 capture",
                                static_cast<unsigned long long>(ms.mem_avail_bytes / (1024ull * 1024ull)));
            return false;
        }
        max_frames = std::min(max_frames, budget_frames);
    }

    const size_t total_bytes = frame_sz * static_cast<size_t>(max_frames);
    void* ptr = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED || !ptr) return false;

    // Fill every 4 KB page with non-compressible xorshift64* noise so Android zRAM cannot treat
    // pre-faulted pages as 0-byte same-filled pages or LZ4-compressible blocks!
    auto* words = static_cast<uint64_t*>(ptr);
    const size_t num_words = total_bytes / sizeof(uint64_t);
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(read_clock_ns(CLOCK_MONOTONIC));
    for (size_t i = 0; i < num_words; ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        words[i] = rng * 0x2545F4914F6CDD1Dull;
    }

    mem_ = static_cast<uint8_t*>(ptr);
    mem_bytes_ = total_bytes;
    width_ = width;
    height_ = height;
    max_frames_ = max_frames;
    frame_count_.store(0, std::memory_order_relaxed);
    frame_metas_.clear();
    frame_metas_.reserve(static_cast<size_t>(max_frames));
    ois_samples_.clear();
    imu_samples_.clear();
    return true;
}

bool AndroidPrefaultedRawRecorder::push_yuv420_frame(const uint8_t* y_src, int y_stride,
                                                     const uint8_t* u_src, const uint8_t* v_src,
                                                     int uv_row_stride, int uv_pixel_stride,
                                                     const CaptureFrameMeta& meta) {
    if (!mem_ || !y_src || !u_src || !v_src) return false;
    const int idx = frame_count_.load(std::memory_order_relaxed);
    if (idx >= max_frames_) return false;

    const size_t y_sz = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    const size_t frame_sz = y_sz + y_sz / 2;
    uint8_t* dst_y = mem_ + static_cast<size_t>(idx) * frame_sz;
    uint8_t* dst_uv = dst_y + y_sz;

    for (int y = 0; y < height_; ++y) {
        std::memcpy(dst_y + static_cast<size_t>(y) * static_cast<size_t>(width_),
                    y_src + static_cast<size_t>(y) * static_cast<size_t>(y_stride),
                    static_cast<size_t>(width_));
    }

    const int cw = width_ / 2;
    const int ch = height_ / 2;
    for (int y = 0; y < ch; ++y) {
        const uint8_t* su = u_src + static_cast<size_t>(y) * static_cast<size_t>(uv_row_stride);
        const uint8_t* sv = v_src + static_cast<size_t>(y) * static_cast<size_t>(uv_row_stride);
        uint8_t* duv = dst_uv + static_cast<size_t>(y) * static_cast<size_t>(width_);
        for (int x = 0; x < cw; ++x) {
            duv[x * 2 + 0] = su[x * uv_pixel_stride];
            duv[x * 2 + 1] = sv[x * uv_pixel_stride];
        }
    }

    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        CaptureFrameMeta m = meta;
        m.frame_idx = idx;
        frame_metas_.push_back(m);
    }
    frame_count_.store(idx + 1, std::memory_order_release);
    return true;
}

bool AndroidPrefaultedRawRecorder::start_gyro(int requested_hz) {
    stop_gyro();
    requested_hz = std::clamp(requested_hz, 50, 1000);
    gyro_running_.store(true, std::memory_order_release);

    gyro_thread_ = std::thread([this, requested_hz]() {
        ALooper* looper = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
#if __ANDROID_API__ >= 26
        ASensorManager* mgr = ASensorManager_getInstanceForPackage("com.lanvid.app");
#else
        ASensorManager* mgr = ASensorManager_getInstance();
#endif
        if (!looper || !mgr) return;

        const ASensor* gyro = ASensorManager_getDefaultSensor(mgr, ASENSOR_TYPE_GYROSCOPE_UNCALIBRATED);
        const bool is_uncal = (gyro != nullptr);
        if (!gyro) {
            gyro = ASensorManager_getDefaultSensor(mgr, ASENSOR_TYPE_GYROSCOPE);
        }
        if (!gyro) return;

        ASensorEventQueue* queue = ASensorManager_createEventQueue(mgr, looper, 1, nullptr, nullptr);
        if (!queue) return;

        const int32_t min_delay_us = ASensor_getMinDelay(gyro);
        const int32_t period_us = std::max<int32_t>(1000000 / requested_hz,
                                                    (min_delay_us > 0) ? min_delay_us : 2000);
        ASensorEventQueue_enableSensor(queue, gyro);
        const int rc_rate = ASensorEventQueue_setEventRate(queue, gyro, period_us);
        __android_log_print(ANDROID_LOG_INFO, "UllcLab",
                            "Gyro sensor='%s' minDelay=%d us requestedPeriod=%d us rc=%d",
                            ASensor_getName(gyro) ? ASensor_getName(gyro) : "unknown",
                            min_delay_us, period_us, rc_rate);

        ASensorEvent events[64];
        while (gyro_running_.load(std::memory_order_acquire)) {
            ALooper_pollOnce(5, nullptr, nullptr, nullptr);
            ssize_t n = 0;
            while ((n = ASensorEventQueue_getEvents(queue, events, 64)) > 0) {
                std::lock_guard<std::mutex> lk(meta_mu_);
                for (ssize_t i = 0; i < n; ++i) {
                    ImuGyroSample s{};
                    s.ts_ns = events[i].timestamp; // Always CLOCK_BOOTTIME on Android
                    if (is_uncal) {
                        s.wx = events[i].uncalibrated_gyro.x_uncalib;
                        s.wy = events[i].uncalibrated_gyro.y_uncalib;
                        s.wz = events[i].uncalibrated_gyro.z_uncalib;
                        s.bx = events[i].uncalibrated_gyro.x_bias;
                        s.by = events[i].uncalibrated_gyro.y_bias;
                        s.bz = events[i].uncalibrated_gyro.z_bias;
                    } else {
                        s.wx = events[i].vector.x;
                        s.wy = events[i].vector.y;
                        s.wz = events[i].vector.z;
                    }
                    imu_samples_.push_back(s);
                }
            }
        }

        ASensorEventQueue_disableSensor(queue, gyro);
        ASensorManager_destroyEventQueue(mgr, queue);
    });
    return true;
}

void AndroidPrefaultedRawRecorder::stop_gyro() {
    gyro_running_.store(false, std::memory_order_release);
    if (gyro_thread_.joinable()) {
        gyro_thread_.join();
    }
}

void AndroidPrefaultedRawRecorder::push_ois_sample(const OisShiftSample& sample) {
    std::lock_guard<std::mutex> lk(meta_mu_);
    ois_samples_.push_back(sample);
}

bool AndroidPrefaultedRawRecorder::flush_to_disk(const CaptureDumpPaths& paths, CaptureSessionInfo& info) {
    stop_gyro();
    const int n_frames = frame_count_.load(std::memory_order_acquire);
    if (!mem_ || n_frames <= 0) return false;

    info.width = width_;
    info.height = height_;
    info.boottime_minus_mono_ns = query_boottime_minus_monotonic_ns();

    const size_t y_sz = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    const size_t frame_sz = y_sz + y_sz / 2;

    // Compute mid-clip mean luma Y to immediately validate scene exposure (target Y_bar in [90, 145])
    {
        const int mid_idx = n_frames / 2;
        const uint8_t* mid_y = mem_ + static_cast<size_t>(mid_idx) * frame_sz;
        uint64_t sum_y = 0;
        for (size_t i = 0; i < y_sz; i += 4) {
            sum_y += mid_y[i];
        }
        info.mean_luma_y = static_cast<double>(sum_y) / static_cast<double>((y_sz + 3) / 4);
    }

    std::vector<RawFrameView> views;
    views.reserve(static_cast<size_t>(n_frames));
    for (int i = 0; i < n_frames; ++i) {
        const uint8_t* base = mem_ + static_cast<size_t>(i) * frame_sz;
        RawFrameView v{};
        v.y_plane   = base;
        v.u_plane   = base + y_sz; // NV12 interleaved UV
        v.v_plane   = nullptr;
        v.width     = width_;
        v.height    = height_;
        v.y_stride  = width_;
        v.uv_stride = width_;
        views.push_back(v);
    }

    if (!paths.y4m_path.empty()) {
        if (!save_y4m_420(paths.y4m_path, views, info.fps, 1)) return false;
    }

    std::lock_guard<std::mutex> lk(meta_mu_);
    if (info.fx <= 0.0f && !frame_metas_.empty()) {
        info.fx = frame_metas_.front().fx;
        info.fy = frame_metas_.front().fy;
        info.cx = frame_metas_.front().cx;
        info.cy = frame_metas_.front().cy;
    }
    if (imu_samples_.size() >= 4) {
        std::vector<int64_t> dts;
        dts.reserve(imu_samples_.size() - 1);
        for (size_t i = 1; i < imu_samples_.size(); ++i) {
            const int64_t dt = imu_samples_[i].ts_ns - imu_samples_[i - 1].ts_ns;
            if (dt > 0) dts.push_back(dt);
        }
        if (!dts.empty()) {
            std::sort(dts.begin(), dts.end());
            const int64_t med_dt_ns = dts[dts.size() / 2];
            if (med_dt_ns > 0) {
                info.imu_measured_hz = 1e9 / static_cast<double>(med_dt_ns);
            }
        }
    }
    return write_capture_metadata(paths, info, frame_metas_, imu_samples_, ois_samples_);
}

void AndroidPrefaultedRawRecorder::release() {
    stop_gyro();
    if (mem_) {
        ::munmap(mem_, mem_bytes_);
        mem_ = nullptr;
        mem_bytes_ = 0;
    }
    frame_count_.store(0, std::memory_order_relaxed);
    width_ = 0;
    height_ = 0;
    max_frames_ = 0;
}

} // namespace lanvid::lab

#endif // defined(__ANDROID__)
