#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "lab/ullc_hw_replay.hpp"

namespace lanvid::lab {

// Per-frame capture metadata recorded alongside raw 1080p60 YUV frames.
// Includes ISO, exposure, lens focus position, and camera intrinsics to support:
//  - Sensor photon-noise floor sigma_n^2(Y) & D_struct estimation (H1)
//  - IMU-to-video timestamp sync & focus-breathing delta_f_t analysis (H2)
struct CaptureFrameMeta {
    int     frame_idx         = 0;
    int64_t sensor_ts_ns      = 0; // Unified host/boottime clock domain (ns)
    int64_t raw_sensor_ts_ns  = 0; // Original HAL timestamp before clock conversion
    int64_t exposure_ns       = 0; // Exposure duration (ns)
    float   iso               = 0.0f;
    float   lens_focus        = 0.0f; // Diopters (Android) or lensPosition 0..1 (iOS)
    float   focal_length_mm   = 0.0f;
    float   fx                = 0.0f;
    float   fy                = 0.0f;
    float   cx                = 0.0f;
    float   cy                = 0.0f;
};

struct ImuGyroSample {
    int64_t ts_ns = 0;  // Same clock domain as CaptureFrameMeta::sensor_ts_ns
    double  wx    = 0.0; // rad/s
    double  wy    = 0.0; // rad/s
    double  wz    = 0.0; // rad/s
    double  bx    = 0.0; // estimated drift/bias rad/s (0 if unavailable)
    double  by    = 0.0;
    double  bz    = 0.0;
};

struct OisShiftSample {
    int64_t ts_ns       = 0;
    float   x_shift     = 0.0f; // Output-frame pixel shift (scaled by crop factor s)
    float   y_shift     = 0.0f; // Output-frame pixel shift (scaled by crop factor s)
    float   raw_x_shift = 0.0f; // Unscaled sensor active-array shift
    float   raw_y_shift = 0.0f; // Unscaled sensor active-array shift
};

struct CaptureSessionInfo {
    std::string device_model;
    std::string os_version;
    std::string scene_tag;               // e.g. "static_tripod", "pan_roll_imu"
    std::string physical_camera_id;      // Active physical sensor ID inside logical multi-camera
    std::string color_range = "FULL";    // "FULL" (420f / COLOR_RANGE_FULL)
    std::string pixel_format = "NV12";   // "NV12" or "I420"
    std::string ts_clock_source;         // "BOOTTIME_REALTIME", "HOST_TIME_CLOCK", etc.
    int64_t     boottime_minus_mono_ns = 0;
    int         width       = 1920;
    int         height      = 1080;
    int         fps         = 60;
    int         imu_hz      = 0;
    double      imu_measured_hz = 0.0;
    double      mean_luma_y     = 0.0;
    float       crop_scale_s    = 1.0f;
    bool        eis_enabled = false;
    bool        ois_enabled = false;
    bool        ae_locked   = true;
    int64_t     fixed_exposure_ns = 10'000'000LL;
    float       fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
};

struct CaptureDumpPaths {
    std::string raw_nv12_path;   // Page-aligned raw capture buffer dump
    std::string y4m_path;        // Final exported 4:2:0 Full-Range .y4m
    std::string frames_csv_path; // Per-frame sensor/exposure/ISO/focus timestamps
    std::string imu_csv_path;    // High-rate uncalibrated gyro samples
    std::string ois_csv_path;    // Android STATISTICS_OIS_SAMPLES (optional)
    std::string cam_json_path;   // Device, clock offsets, intrinsics, HW codec info
};

inline bool write_capture_metadata(const CaptureDumpPaths& paths,
                                   const CaptureSessionInfo& info,
                                   const std::vector<CaptureFrameMeta>& frames,
                                   const std::vector<ImuGyroSample>& imu,
                                   const std::vector<OisShiftSample>& ois) {
    if (!paths.frames_csv_path.empty()) {
        FILE* fp = std::fopen(paths.frames_csv_path.c_str(), "w");
        if (!fp) return false;
        std::fprintf(fp, "frame_idx,sensor_ts_ns,raw_sensor_ts_ns,exposure_ns,iso,lens_focus,focal_length_mm,fx,fy,cx,cy\n");
        for (const auto& f : frames) {
            std::fprintf(fp, "%d,%lld,%lld,%lld,%.2f,%.6f,%.4f,%.3f,%.3f,%.3f,%.3f\n",
                         f.frame_idx,
                         static_cast<long long>(f.sensor_ts_ns),
                         static_cast<long long>(f.raw_sensor_ts_ns),
                         static_cast<long long>(f.exposure_ns),
                         f.iso, f.lens_focus, f.focal_length_mm,
                         f.fx, f.fy, f.cx, f.cy);
        }
        std::fclose(fp);
    }

    if (!paths.imu_csv_path.empty()) {
        FILE* fp = std::fopen(paths.imu_csv_path.c_str(), "w");
        if (!fp) return false;
        std::fprintf(fp, "ts_ns,wx_rad_s,wy_rad_s,wz_rad_s,bx_rad_s,by_rad_s,bz_rad_s\n");
        for (const auto& s : imu) {
            std::fprintf(fp, "%lld,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
                         static_cast<long long>(s.ts_ns),
                         s.wx, s.wy, s.wz, s.bx, s.by, s.bz);
        }
        std::fclose(fp);
    }

    if (!paths.ois_csv_path.empty() && !ois.empty()) {
        FILE* fp = std::fopen(paths.ois_csv_path.c_str(), "w");
        if (!fp) return false;
        std::fprintf(fp, "ts_ns,x_shift,y_shift,raw_x_shift,raw_y_shift\n");
        for (const auto& o : ois) {
            std::fprintf(fp, "%lld,%.6f,%.6f,%.6f,%.6f\n",
                         static_cast<long long>(o.ts_ns),
                         o.x_shift, o.y_shift,
                         o.raw_x_shift, o.raw_y_shift);
        }
        std::fclose(fp);
    }

    if (!paths.cam_json_path.empty()) {
        FILE* fp = std::fopen(paths.cam_json_path.c_str(), "w");
        if (!fp) return false;
        std::fprintf(fp,
            "{\n"
            "  \"device_model\": \"%s\",\n"
            "  \"os_version\": \"%s\",\n"
            "  \"scene_tag\": \"%s\",\n"
            "  \"physical_camera_id\": \"%s\",\n"
            "  \"width\": %d,\n"
            "  \"height\": %d,\n"
            "  \"fps\": %d,\n"
            "  \"frame_count\": %zu,\n"
            "  \"imu_sample_count\": %zu,\n"
            "  \"ois_sample_count\": %zu,\n"
            "  \"imu_hz\": %d,\n"
            "  \"imu_measured_hz\": %.2f,\n"
            "  \"mean_luma_y\": %.2f,\n"
            "  \"crop_scale_s\": %.6f,\n"
            "  \"color_range\": \"%s\",\n"
            "  \"pixel_format\": \"%s\",\n"
            "  \"ts_clock_source\": \"%s\",\n"
            "  \"boottime_minus_mono_ns\": %lld,\n"
            "  \"eis_enabled\": %s,\n"
            "  \"ois_enabled\": %s,\n"
            "  \"ae_locked\": %s,\n"
            "  \"fixed_exposure_ns\": %lld,\n"
            "  \"intrinsics\": { \"fx\": %.4f, \"fy\": %.4f, \"cx\": %.4f, \"cy\": %.4f }\n"
            "}\n",
            info.device_model.c_str(),
            info.os_version.c_str(),
            info.scene_tag.c_str(),
            info.physical_camera_id.c_str(),
            info.width, info.height, info.fps,
            frames.size(), imu.size(), ois.size(),
            info.imu_hz,
            info.imu_measured_hz,
            info.mean_luma_y,
            info.crop_scale_s,
            info.color_range.c_str(),
            info.pixel_format.c_str(),
            info.ts_clock_source.c_str(),
            static_cast<long long>(info.boottime_minus_mono_ns),
            info.eis_enabled ? "true" : "false",
            info.ois_enabled ? "true" : "false",
            info.ae_locked ? "true" : "false",
            static_cast<long long>(info.fixed_exposure_ns),
            info.fx, info.fy, info.cx, info.cy);
        std::fclose(fp);
    }
    return true;
}

// Convert a tightly packed raw NV12 capture file into a Full-Range I420 .y4m file offline.
inline bool convert_raw_nv12_file_to_y4m(const std::string& raw_nv12_path,
                                         const std::string& y4m_path,
                                         int width, int height,
                                         int frame_count,
                                         int fps_num = 60, int fps_den = 1) {
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1) || frame_count <= 0) return false;
    FILE* in = std::fopen(raw_nv12_path.c_str(), "rb");
    FILE* out = std::fopen(y4m_path.c_str(), "wb");
    if (!in || !out) {
        if (in) std::fclose(in);
        if (out) std::fclose(out);
        return false;
    }

    std::fprintf(out, "YUV4MPEG2 W%d H%d F%d:%d Ip A1:1 C420jpeg XYSCSS=420JPEG XCOLORRANGE=FULL\n",
                 width, height, fps_num, fps_den);

    const size_t y_sz = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t uv_sz = y_sz / 2;
    const size_t frame_sz = y_sz + uv_sz;
    const size_t plane_uv_sz = y_sz / 4;

    std::vector<uint8_t> nv12_buf(frame_sz);
    std::vector<uint8_t> u_plane(plane_uv_sz);
    std::vector<uint8_t> v_plane(plane_uv_sz);

    for (int f = 0; f < frame_count; ++f) {
        if (std::fread(nv12_buf.data(), 1, frame_sz, in) != frame_sz) break;
        const uint8_t* uv = nv12_buf.data() + y_sz;
        for (size_t i = 0; i < plane_uv_sz; ++i) {
            u_plane[i] = uv[i * 2 + 0];
            v_plane[i] = uv[i * 2 + 1];
        }
        std::fwrite("FRAME\n", 1, 6, out);
        std::fwrite(nv12_buf.data(), 1, y_sz, out);
        std::fwrite(u_plane.data(), 1, plane_uv_sz, out);
        std::fwrite(v_plane.data(), 1, plane_uv_sz, out);
    }

    std::fclose(in);
    std::fclose(out);
    return true;
}

#if defined(__APPLE__)
// 16 KB page-aligned F_NOCACHE ring writer for iOS/macOS 420f raw capture (256 MB default ring,
// 4 MB aligned flushes, clean ftruncate after F_NOCACHE disable) + CMSyncConvertTime helper.
class AppleAlignedRawRingWriter {
public:
    AppleAlignedRawRingWriter() = default;
    ~AppleAlignedRawRingWriter() { close(); }

    AppleAlignedRawRingWriter(const AppleAlignedRawRingWriter&) = delete;
    AppleAlignedRawRingWriter& operator=(const AppleAlignedRawRingWriter&) = delete;

    // ring_bytes & flush_chunk_bytes are rounded up to 16384-byte Apple Silicon page multiples.
    bool open(const std::string& raw_path,
              size_t ring_bytes = 256ull * 1024ull * 1024ull,
              size_t flush_chunk_bytes = 4ull * 1024ull * 1024ull);

    // Copies tightly packed 420f NV12 frame into the ring; returns false on overflow (frame dropped).
    bool push_nv12_frame(const uint8_t* y_src, int y_stride,
                         const uint8_t* uv_src, int uv_stride,
                         int width, int height);

    // Stops background writer thread, flushes tail, disables F_NOCACHE, and ftruncates to exact bytes.
    bool close();

    uint64_t bytes_written() const noexcept { return total_written_.load(std::memory_order_relaxed); }
    uint32_t frames_pushed() const noexcept { return frames_pushed_.load(std::memory_order_relaxed); }
    uint32_t frames_dropped() const noexcept { return frames_dropped_.load(std::memory_order_relaxed); }

private:
    void writer_loop();

    int fd_ = -1;
    uint8_t* ring_ = nullptr;
    size_t ring_cap_ = 0;
    size_t flush_chunk_ = 0;
    std::atomic<size_t> head_{0};
    std::atomic<size_t> tail_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> io_error_{false};
    std::atomic<uint64_t> total_written_{0};
    std::atomic<uint32_t> frames_pushed_{0};
    std::atomic<uint32_t> frames_dropped_{0};
    std::thread writer_thread_;
};

// Converts CMSampleBuffer PTS from AVCaptureSession.synchronizationClock to CMClockGetHostTimeClock()
// (same mach_absolute_time domain as CMMotionManager CMGyroData.timestamp), returning nanoseconds.
int64_t apple_convert_capture_pts_to_host_ns(const void* cm_sample_buffer_ref,
                                             const void* session_sync_clock_ref);
#endif

#if defined(__ANDROID__)
// Pre-faulted RAM mmap capture buffer + Android CLOCK_BOOTTIME / CLOCK_MONOTONIC alignment helpers
// and ASensorManager (GYROSCOPE_UNCALIBRATED 400-500 Hz) capture wrapper.
class AndroidPrefaultedRawRecorder {
public:
    AndroidPrefaultedRawRecorder() = default;
    ~AndroidPrefaultedRawRecorder() { release(); }

    AndroidPrefaultedRawRecorder(const AndroidPrefaultedRawRecorder&) = delete;
    AndroidPrefaultedRawRecorder& operator=(const AndroidPrefaultedRawRecorder&) = delete;

    // Allocates and pre-faults every 4 KB page before Camera2 capture begins to avoid page-fault stalls.
    bool allocate_and_prefault(int width, int height, int max_frames);

    // Appends one YUV_420_888 frame (packed into contiguous NV12 inside RAM buffer).
    bool push_yuv420_frame(const uint8_t* y_src, int y_stride,
                           const uint8_t* u_src, const uint8_t* v_src,
                           int uv_row_stride, int uv_pixel_stride,
                           const CaptureFrameMeta& meta);

    // Starts/stops ASensorManager GYROSCOPE_UNCALIBRATED capture (requested_hz = 400..500).
    bool start_gyro(int requested_hz = 500);
    void stop_gyro();

    void push_ois_sample(const OisShiftSample& sample);

    // Dumps .y4m + frames.csv + imu.csv + ois.csv + cam.json after capture stops.
    bool flush_to_disk(const CaptureDumpPaths& paths, CaptureSessionInfo& info);
    void release();

    int max_frames() const noexcept { return max_frames_; }
    int captured_frames() const noexcept { return frame_count_.load(std::memory_order_relaxed); }

    static int64_t query_boottime_minus_monotonic_ns() noexcept;

private:
    uint8_t* mem_ = nullptr;
    size_t mem_bytes_ = 0;
    int width_ = 0;
    int height_ = 0;
    int max_frames_ = 0;
    std::atomic<int> frame_count_{0};
    std::vector<CaptureFrameMeta> frame_metas_;
    std::vector<OisShiftSample> ois_samples_;
    std::vector<ImuGyroSample> imu_samples_;
    std::mutex meta_mu_;
    std::atomic<bool> gyro_running_{false};
    std::thread gyro_thread_;
};
#endif

} // namespace lanvid::lab
