#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#elif defined(__linux__) || defined(__ANDROID__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#endif

namespace lanvid::lab {

enum class ReplayMode : uint8_t {
    H1a_VBR_Core,   // 30-frame ping-pong preroll, IDR at seq=0 and seq=30 (k=0)
    H1b_LLCBR_Sys   // Straight 0..N-1 pass, IDR only at seq=0, scoring window k>=30
};

enum class ReplayCodec : uint8_t {
    H264,
    HEVC
};

struct ReplayEncoderConfig {
    int         width                    = 1920;
    int         height                   = 1080;
    int         fps                      = 60;
    uint32_t    bitrate_kbps             = 30000;
    ReplayCodec codec                    = ReplayCodec::H264;
    ReplayMode  mode                     = ReplayMode::H1b_LLCBR_Sys;
    bool        apple_low_latency_rc     = false; // VideoToolbox EnableLowLatencyRateControl
    bool        android_request_latency0 = true;  // MediaFormat KEY_LATENCY = 0 probe
    std::string android_component_name;           // Explicit HW C2 name from MediaCodecList
};

struct RawFrameView {
    const uint8_t* y_plane  = nullptr;
    const uint8_t* u_plane  = nullptr; // For NV12: interleaved UV plane pointer, v_plane == nullptr
    const uint8_t* v_plane  = nullptr;
    int width     = 1920;
    int height    = 1080;
    int y_stride  = 1920;
    int uv_stride = 960;

    bool is_nv12() const noexcept { return u_plane != nullptr && v_plane == nullptr; }
    bool is_i420() const noexcept { return u_plane != nullptr && v_plane != nullptr; }
};

struct EncodedAuEvent {
    int64_t  pts_us       = 0;
    int64_t  t_out_us     = 0;   // Stamped in async callback via steady_now_ns() / 1000
    uint32_t size_bytes   = 0;   // Full Annex-B Access Unit byte size
    uint32_t filler_bytes = 0;   // NAL_FILLER_DATA bytes (type 12 AVC / type 38 HEVC)
    uint16_t slices       = 0;   // Number of VCL slice NALUs in this AU
    bool     is_keyframe  = false;
    bool     dropped      = false;
};

struct AnnexBStats {
    uint32_t filler_bytes    = 0;
    uint16_t slices          = 0;
    bool     has_idr_or_irap = false;
};

// Inspect Annex-B Access Unit before writing to .h264 / .hevc file.
inline AnnexBStats inspect_annexb_au(std::span<const uint8_t> au, bool is_hevc) noexcept {
    AnnexBStats st{};
    const size_t n = au.size();

    auto find_sc = [&](size_t from, size_t& sc_len) -> size_t {
        for (size_t p = from; p + 3 <= n; ++p) {
            if (au[p] == 0 && au[p + 1] == 0) {
                if (au[p + 2] == 1) {
                    sc_len = 3;
                    return p;
                }
                if (p + 4 <= n && au[p + 2] == 0 && au[p + 3] == 1) {
                    sc_len = 4;
                    return p;
                }
            }
        }
        sc_len = 0;
        return n;
    };

    size_t sc_len = 0;
    size_t pos = find_sc(0, sc_len);
    while (pos < n) {
        const size_t hdr_pos = pos + sc_len;
        size_t next_sc_len = 0;
        const size_t next_pos = find_sc(hdr_pos, next_sc_len);
        const size_t nal_total_bytes = next_pos - pos;

        if (hdr_pos < n) {
            if (!is_hevc) {
                const uint8_t nal_type = au[hdr_pos] & 0x1Fu;
                if (nal_type == 1u || nal_type == 5u) {
                    ++st.slices;
                    if (nal_type == 5u) st.has_idr_or_irap = true;
                } else if (nal_type == 12u) {
                    st.filler_bytes += static_cast<uint32_t>(nal_total_bytes);
                }
            } else {
                const uint8_t nal_type = (au[hdr_pos] >> 1u) & 0x3Fu;
                if (nal_type <= 9u || (nal_type >= 16u && nal_type <= 21u)) {
                    ++st.slices;
                    if (nal_type >= 16u && nal_type <= 21u) st.has_idr_or_irap = true;
                } else if (nal_type == 38u) {
                    st.filler_bytes += static_cast<uint32_t>(nal_total_bytes);
                }
            }
        }
        pos = next_pos;
        sc_len = next_sc_len;
    }
    return st;
}

class IHwReplayEncoder {
public:
    using OutputCallback = std::function<void(const EncodedAuEvent&, std::span<const uint8_t>)>;
    virtual ~IHwReplayEncoder() = default;

    virtual bool start(OutputCallback on_au) = 0;
    virtual bool submit_frame(const RawFrameView& frame, int64_t pts_us, bool force_idr) = 0;
    virtual void drain_and_stop() = 0;
    virtual std::string codec_component_name() const = 0; // e.g. "c2.exynos.h264.encoder"
    virtual std::string output_format_summary() const { return {}; }
};

inline int64_t steady_now_ns() noexcept {
#if defined(__APPLE__)
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    const uint64_t ticks = mach_absolute_time();
    return static_cast<int64_t>((static_cast<__uint128_t>(ticks) * tb.numer) /
                                (tb.denom ? tb.denom : 1u));
#elif defined(__linux__) || defined(__ANDROID__)
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + static_cast<int64_t>(ts.tv_nsec);
#else
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
#endif
}

// Elevates current pacing thread to real-time / interactive scheduling to prevent OS timer coalescing.
inline bool elevate_pacing_thread_realtime(uint32_t period_us = 16667) noexcept {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    const uint32_t numer = tb.numer ? tb.numer : 1u;
    auto us_to_ticks = [&](uint32_t us) -> uint32_t {
        const uint64_t ticks = (static_cast<uint64_t>(us) * 1000ull * tb.denom) / numer;
        return static_cast<uint32_t>(std::min<uint64_t>(ticks, UINT32_MAX));
    };
    thread_time_constraint_policy_data_t pol{};
    pol.period      = us_to_ticks(period_us);
    pol.computation = us_to_ticks(2000);
    pol.constraint  = us_to_ticks(4000);
    pol.preemptible = TRUE;
    const kern_return_t kr = thread_policy_set(
        pthread_mach_thread_np(pthread_self()),
        THREAD_TIME_CONSTRAINT_POLICY,
        reinterpret_cast<thread_policy_t>(&pol),
        THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    return kr == KERN_SUCCESS;
#elif defined(__linux__) || defined(__ANDROID__)
    (void)period_us;
    sched_param sp{};
    sp.sched_priority = std::min(50, sched_get_priority_max(SCHED_FIFO));
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) == 0) {
        return true;
    }
    // Non-root Android fallback: urgent display nice priority (-16)
    return ::setpriority(PRIO_PROCESS, 0, -16) == 0;
#else
    (void)period_us;
    return false;
#endif
}

// Hybrid deadline kernel sleep (mach_wait_until on XNU / clock_nanosleep hrtimer on Linux/Android)
// + short spin-tail (250 us) to defeat 5 ms POSIX nanosleep coalescing (< 30 us jitter).
inline void precise_sleep_until_ns(int64_t deadline_ns) noexcept {
    constexpr int64_t kSpinMarginNs = 250'000LL; // 250 us spin-tail
    const int64_t now = steady_now_ns();
    if (now >= deadline_ns) return;

    const int64_t sleep_target_ns = deadline_ns - kSpinMarginNs;
    if (sleep_target_ns > now) {
#if defined(__APPLE__)
        static const mach_timebase_info_data_t tb = [] {
            mach_timebase_info_data_t info{};
            mach_timebase_info(&info);
            return info;
        }();
        const uint64_t target_ticks = static_cast<uint64_t>(
            (static_cast<__uint128_t>(sleep_target_ns) * (tb.denom ? tb.denom : 1u)) /
            (tb.numer ? tb.numer : 1u));
        mach_wait_until(target_ticks);
#elif defined(__linux__) || defined(__ANDROID__)
        struct timespec ts{};
        ts.tv_sec  = static_cast<time_t>(sleep_target_ns / 1'000'000'000LL);
        ts.tv_nsec = static_cast<long>(sleep_target_ns % 1'000'000'000LL);
        ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
#else
        std::this_thread::sleep_until(
            std::chrono::steady_clock::time_point(std::chrono::nanoseconds(sleep_target_ns)));
#endif
    }
    while (steady_now_ns() < deadline_ns) {
#if defined(__aarch64__) || defined(_M_ARM64)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
        asm volatile("pause" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }
}

inline int ping_pong_index(int x, int max_idx) noexcept {
    if (max_idx <= 0) return 0;
    const int period = 2 * max_idx;
    int m = x % period;
    if (m < 0) m += period;
    return (m <= max_idx) ? m : (period - m);
}

struct ReplaySummary {
    bool     ok                     = false;
    bool     rt_thread_active       = false;
    bool     pacing_jitter_ok       = false; // true if p99 |dt_in - target_dt| < 1000 us
    bool     zero_frame_latch_pass  = false; // true if t_out(15) arrived before t_in(16)
    bool     h1a_k0_is_keyframe     = false; // true if clip_k == 0 landed as IDR
    int64_t  p99_pacing_jitter_us   = -1;    // 99th percentile |dt_in(k) - target_dt(k)|
    int64_t  max_pacing_jitter_us   = -1;
    int64_t  frame15_enc_us         = -1;    // Direct t_out(15) - t_in(15)
    int64_t  frame15_actual_gap_us  = -1;    // Actual t_in(16) - t_in(15) (nominal 35000 us)
    int64_t  latch_probe_margin_us  = 0;     // t_in(16) - t_out(15)
    int      total_seq_frames       = 0;
    int      scored_frames          = 0;     // Frames in steady-state window (clip_k >= 0 in H1a, >= 30 in H1b)
    int      dropped_frames         = 0;
    uint64_t total_bytes            = 0;
    uint64_t total_filler_bytes     = 0;
    int64_t  median_payload_bits    = -1;    // Median of (size_bytes - filler_bytes)*8 over non-IDR scored frames
    int64_t  median_enc_us          = -1;    // Median of enc_us over non-IDR scored frames
    int64_t  p95_enc_us             = -1;
    double   enc_drift_pct          = 0.0;   // Within-run thermal drift: (second_half_med - first_half_med)/first_half_med * 100
    std::string component_name;
    std::string output_format_summary;
};

inline ReplaySummary run_paced_hw_replay(
    IHwReplayEncoder& encoder,
    std::span<const RawFrameView> clip_frames,
    ReplayMode mode,
    const std::string& bitstream_path,
    const std::string& frames_csv_path,
    int fps = 60,
    int preroll_override = -1)
{
    ReplaySummary summary{};
    if (clip_frames.empty() || fps <= 0) return summary;

    FILE* f_bs  = std::fopen(bitstream_path.c_str(), "wb");
    FILE* f_csv = std::fopen(frames_csv_path.c_str(), "w");
    if (!f_bs || !f_csv) {
        if (f_bs) std::fclose(f_bs);
        if (f_csv) std::fclose(f_csv);
        return summary;
    }

    const int64_t frame_period_ns = (fps == 60) ? 16'666'667LL : (1'000'000'000LL / fps);
    constexpr int64_t kLatchProbeNs = 35'000'000LL; // 35 ms pause after seq_idx == 15
    const int preroll = (preroll_override >= 0)
        ? preroll_override
        : ((mode == ReplayMode::H1a_VBR_Core) ? 30 : 0);
    const int total_seq = preroll + static_cast<int>(clip_frames.size());

    struct FrameRecord {
        int            seq_idx      = 0;
        int            clip_k       = 0; // Negative for preroll, 0..N-1 for scored clip
        int64_t        pts_us       = 0;
        int64_t        t_in_us      = 0;
        int64_t        target_dt_us = 0;
        EncodedAuEvent out{};
        bool           has_output   = false;
    };

    std::mutex mtx;
    std::vector<FrameRecord> records(static_cast<size_t>(total_seq));
    std::unordered_map<int64_t, int> pts_to_seq;
    pts_to_seq.reserve(static_cast<size_t>(total_seq));

    const bool started = encoder.start([&](const EncodedAuEvent& ev, std::span<const uint8_t> bytes) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!bytes.empty()) {
            std::fwrite(bytes.data(), 1, bytes.size(), f_bs);
        }
        auto it = pts_to_seq.find(ev.pts_us);
        if (it != pts_to_seq.end()) {
            records[static_cast<size_t>(it->second)].out = ev;
            records[static_cast<size_t>(it->second)].has_output = true;
        }
    });

    if (!started) {
        std::fclose(f_bs);
        std::fclose(f_csv);
        return summary;
    }

    summary.rt_thread_active = elevate_pacing_thread_realtime(
        static_cast<uint32_t>(frame_period_ns / 1000LL));

    int64_t next_deadline_ns = steady_now_ns() + 2'000'000LL; // 2 ms initial settle lead

    for (int seq_idx = 0; seq_idx < total_seq; ++seq_idx) {
        precise_sleep_until_ns(next_deadline_ns);

        const int src_idx = (seq_idx < preroll)
            ? ping_pong_index(preroll - seq_idx, static_cast<int>(clip_frames.size()) - 1)
            : (seq_idx - preroll);

        const int64_t pts_us = (static_cast<int64_t>(seq_idx) * frame_period_ns) / 1000LL;
        const bool force_idr = (seq_idx == 0) ||
                               (mode == ReplayMode::H1a_VBR_Core && seq_idx == preroll);
        const int64_t t_in_us = steady_now_ns() / 1000LL;
        const int64_t expected_prev_gap_us = (seq_idx == 0)
            ? 0
            : ((seq_idx == 16) ? (kLatchProbeNs / 1000LL) : (frame_period_ns / 1000LL));

        {
            std::lock_guard<std::mutex> lk(mtx);
            auto& rec = records[static_cast<size_t>(seq_idx)];
            rec.seq_idx         = seq_idx;
            rec.clip_k          = seq_idx - preroll;
            rec.pts_us          = pts_us;
            rec.t_in_us         = t_in_us;
            rec.target_dt_us    = expected_prev_gap_us;
            pts_to_seq[pts_us]  = seq_idx;
        }

        encoder.submit_frame(clip_frames[static_cast<size_t>(src_idx)], pts_us, force_idr);

        // On seq_idx == 0, VideoToolbox / Codec2 may perform a one-time synchronous XPC/ION attach
        // (> 16.67 ms). Re-anchor the wall-clock grid if frame 0 overran its slot so frames 1..2
        // never compress into an accordion burst, and audit pacing jitter from seq_idx >= 2 onward.
        if (seq_idx == 0) {
            const int64_t after0_ns = steady_now_ns();
            if (after0_ns + 1'000'000LL > next_deadline_ns + frame_period_ns) {
                next_deadline_ns = after0_ns + frame_period_ns;
                continue;
            }
        }

        // Shift wall-clock schedule after seq_idx == 15 so frame 17 preserves 16.67 ms spacing
        next_deadline_ns += (seq_idx == 15) ? kLatchProbeNs : frame_period_ns;
    }

    encoder.drain_and_stop();
    std::fclose(f_bs);

    summary.component_name        = encoder.codec_component_name();
    summary.output_format_summary = encoder.output_format_summary();
    summary.total_seq_frames      = total_seq;

    std::vector<int64_t> enc_times;
    std::vector<int64_t> pacing_jitters;
    enc_times.reserve(static_cast<size_t>(total_seq));
    pacing_jitters.reserve(static_cast<size_t>(total_seq));

    for (size_t i = 2; i < records.size(); ++i) {
        const int64_t dt_in_us = records[i].t_in_us - records[i - 1].t_in_us;
        const int64_t jitter = std::abs(dt_in_us - records[i].target_dt_us);
        pacing_jitters.push_back(jitter);
    }
    if (!pacing_jitters.empty()) {
        std::sort(pacing_jitters.begin(), pacing_jitters.end());
        const size_t p99_idx = std::min(pacing_jitters.size() - 1, (pacing_jitters.size() * 99) / 100);
        summary.p99_pacing_jitter_us = pacing_jitters[p99_idx];
        summary.max_pacing_jitter_us = pacing_jitters.back();
        summary.pacing_jitter_ok = (summary.p99_pacing_jitter_us < 1000); // Strictly < 1.0 ms @ P99
    } else {
        summary.p99_pacing_jitter_us = 0;
        summary.max_pacing_jitter_us = 0;
        summary.pacing_jitter_ok = true;
    }

    const int score_start_seq = (mode == ReplayMode::H1a_VBR_Core) ? preroll : 30;
    std::vector<int64_t> payload_bits_p;
    std::vector<int64_t> enc_times_chronological;
    payload_bits_p.reserve(static_cast<size_t>(total_seq));
    enc_times_chronological.reserve(static_cast<size_t>(total_seq));

    for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        const bool dropped = !r.has_output || r.out.dropped || (r.out.size_bytes == 0);
        const int64_t t_out = r.has_output ? r.out.t_out_us : -1;
        const int64_t enc_us = (!dropped && t_out >= r.t_in_us) ? (t_out - r.t_in_us) : -1;

        if (r.seq_idx >= score_start_seq) {
            ++summary.scored_frames;
        }
        if (dropped) {
            ++summary.dropped_frames;
        } else {
            summary.total_bytes += r.out.size_bytes;
            summary.total_filler_bytes += r.out.filler_bytes;
            // Exclude IDR/IRAP keyframes so steady-state P-frame medians & Theil-Sen are never skewed by intra hardware path
            if (enc_us >= 0 && r.seq_idx >= score_start_seq && !r.out.is_keyframe) {
                enc_times.push_back(enc_us);
                enc_times_chronological.push_back(enc_us);
                const uint32_t pure_bytes = (r.out.size_bytes >= r.out.filler_bytes)
                    ? (r.out.size_bytes - r.out.filler_bytes)
                    : 0u;
                payload_bits_p.push_back(static_cast<int64_t>(pure_bytes) * 8LL);
            }
        }
        if (r.clip_k == 0 && !dropped && r.out.is_keyframe) {
            summary.h1a_k0_is_keyframe = true;
        }
    }

    if (!payload_bits_p.empty()) {
        std::sort(payload_bits_p.begin(), payload_bits_p.end());
        summary.median_payload_bits = payload_bits_p[payload_bits_p.size() / 2];
    }
    if (enc_times_chronological.size() >= 16) {
        const size_t half = enc_times_chronological.size() / 2;
        std::vector<int64_t> h1(enc_times_chronological.begin(), enc_times_chronological.begin() + static_cast<ptrdiff_t>(half));
        std::vector<int64_t> h2(enc_times_chronological.begin() + static_cast<ptrdiff_t>(half), enc_times_chronological.end());
        std::sort(h1.begin(), h1.end());
        std::sort(h2.begin(), h2.end());
        const double m1 = static_cast<double>(h1[h1.size() / 2]);
        const double m2 = static_cast<double>(h2[h2.size() / 2]);
        if (m1 > 1.0) {
            summary.enc_drift_pct = ((m2 - m1) / m1) * 100.0;
        }
    }

    if (!enc_times.empty()) {
        std::sort(enc_times.begin(), enc_times.end());
        summary.median_enc_us = enc_times[enc_times.size() / 2];
        const size_t p95_idx = std::min(enc_times.size() - 1, (enc_times.size() * 95) / 100);
        summary.p95_enc_us = enc_times[p95_idx];
    }

    if (total_seq > 16 && records[15].has_output && !records[15].out.dropped) {
        summary.frame15_enc_us = records[15].out.t_out_us - records[15].t_in_us;
        summary.frame15_actual_gap_us = records[16].t_in_us - records[15].t_in_us;
        summary.latch_probe_margin_us = records[16].t_in_us - records[15].out.t_out_us;
        summary.zero_frame_latch_pass = (records[15].out.t_out_us < records[16].t_in_us);
    }

    std::fprintf(f_csv,
        "# component=%s,mode=%s,fps=%d,rt_thread=%d,p99_jitter_us=%lld,max_jitter_us=%lld,"
        "f15_enc_us=%lld,f15_gap_us=%lld,out_fmt=%s\n"
        "seq_idx,clip_k,pts_us,t_in_us,dt_in_us,target_dt_us,t_out_us,enc_us,size_bytes,filler_bytes,slices,is_keyframe,dropped\n",
        summary.component_name.c_str(),
        (mode == ReplayMode::H1a_VBR_Core) ? "H1a_VBR" : "H1b_LLCBR",
        fps,
        summary.rt_thread_active ? 1 : 0,
        static_cast<long long>(summary.p99_pacing_jitter_us),
        static_cast<long long>(summary.max_pacing_jitter_us),
        static_cast<long long>(summary.frame15_enc_us),
        static_cast<long long>(summary.frame15_actual_gap_us),
        summary.output_format_summary.c_str());

    for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        const int64_t dt_in_us = (i == 0) ? 0 : (r.t_in_us - records[i - 1].t_in_us);
        const bool dropped = !r.has_output || r.out.dropped || (r.out.size_bytes == 0);
        const int64_t t_out = r.has_output ? r.out.t_out_us : -1;
        const int64_t enc_us = (!dropped && t_out >= r.t_in_us) ? (t_out - r.t_in_us) : -1;

        std::fprintf(f_csv, "%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%u,%u,%u,%d,%d\n",
            r.seq_idx, r.clip_k,
            static_cast<long long>(r.pts_us),
            static_cast<long long>(r.t_in_us),
            static_cast<long long>(dt_in_us),
            static_cast<long long>(r.target_dt_us),
            static_cast<long long>(t_out),
            static_cast<long long>(enc_us),
            r.out.size_bytes, r.out.filler_bytes, r.out.slices,
            r.out.is_keyframe ? 1 : 0,
            dropped ? 1 : 0);
    }
    std::fclose(f_csv);

    summary.ok = true;
    return summary;
}

// ---------------------------------------------------------------- Minimal Y4M 4:2:0 (I420) I/O

struct Y4mClip {
    int width   = 0;
    int height  = 0;
    int fps_num = 60;
    int fps_den = 1;
    std::vector<uint8_t> storage;
    std::vector<RawFrameView> frames;
};

inline bool save_y4m_420(const std::string& path,
                         std::span<const RawFrameView> frames,
                         int fps_num = 60,
                         int fps_den = 1)
{
    if (frames.empty()) return false;
    const int w = frames[0].width;
    const int h = frames[0].height;
    if (w <= 0 || h <= 0 || (w & 1) || (h & 1)) return false;

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;

    std::fprintf(fp, "YUV4MPEG2 W%d H%d F%d:%d Ip A1:1 C420jpeg XYSCSS=420JPEG XCOLORRANGE=FULL\n",
                 w, h, fps_num, fps_den);

    const int cw = w / 2;
    const int ch = h / 2;
    std::vector<uint8_t> u_row(static_cast<size_t>(cw));
    std::vector<uint8_t> v_row(static_cast<size_t>(cw));

    for (const auto& f : frames) {
        if (!f.y_plane || !f.u_plane || f.width != w || f.height != h) {
            std::fclose(fp);
            return false;
        }
        std::fwrite("FRAME\n", 1, 6, fp);
        for (int y = 0; y < h; ++y) {
            std::fwrite(f.y_plane + static_cast<size_t>(y) * static_cast<size_t>(f.y_stride),
                        1, static_cast<size_t>(w), fp);
        }
        if (f.is_i420()) {
            for (int y = 0; y < ch; ++y) {
                std::fwrite(f.u_plane + static_cast<size_t>(y) * static_cast<size_t>(f.uv_stride),
                            1, static_cast<size_t>(cw), fp);
            }
            for (int y = 0; y < ch; ++y) {
                std::fwrite(f.v_plane + static_cast<size_t>(y) * static_cast<size_t>(f.uv_stride),
                            1, static_cast<size_t>(cw), fp);
            }
        } else {
            for (int y = 0; y < ch; ++y) {
                const uint8_t* uv = f.u_plane + static_cast<size_t>(y) * static_cast<size_t>(f.uv_stride);
                for (int x = 0; x < cw; ++x) u_row[static_cast<size_t>(x)] = uv[x * 2 + 0];
                std::fwrite(u_row.data(), 1, static_cast<size_t>(cw), fp);
            }
            for (int y = 0; y < ch; ++y) {
                const uint8_t* uv = f.u_plane + static_cast<size_t>(y) * static_cast<size_t>(f.uv_stride);
                for (int x = 0; x < cw; ++x) v_row[static_cast<size_t>(x)] = uv[x * 2 + 1];
                std::fwrite(v_row.data(), 1, static_cast<size_t>(cw), fp);
            }
        }
    }
    std::fclose(fp);
    return true;
}

inline bool load_y4m_420(const std::string& path, Y4mClip& out, int max_frames = 0) {
    out = Y4mClip{};
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;

    char hdr[512] = {};
    if (!std::fgets(hdr, sizeof(hdr), fp) || std::strncmp(hdr, "YUV4MPEG2", 9) != 0) {
        std::fclose(fp);
        return false;
    }

    const char* p = hdr + 9;
    while (*p && *p != '\n') {
        while (*p == ' ') ++p;
        if (*p == 'W') {
            out.width = std::atoi(p + 1);
        } else if (*p == 'H') {
            out.height = std::atoi(p + 1);
        } else if (*p == 'F') {
            int n = 0, d = 1;
            if (std::sscanf(p + 1, "%d:%d", &n, &d) == 2 && n > 0 && d > 0) {
                out.fps_num = n;
                out.fps_den = d;
            }
        }
        while (*p && *p != ' ' && *p != '\n') ++p;
    }

    if (out.width <= 0 || out.height <= 0 || (out.width & 1) || (out.height & 1)) {
        std::fclose(fp);
        return false;
    }

    const size_t y_sz = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
    const size_t uv_sz = y_sz / 4;
    const size_t frame_sz = y_sz + 2 * uv_sz;

    std::vector<size_t> offsets;
    char line[256] = {};
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "FRAME", 5) != 0) break;
        const size_t off = out.storage.size();
        out.storage.resize(off + frame_sz);
        if (std::fread(out.storage.data() + off, 1, frame_sz, fp) != frame_sz) {
            out.storage.resize(off);
            break;
        }
        offsets.push_back(off);
        if (max_frames > 0 && static_cast<int>(offsets.size()) >= max_frames) break;
    }
    std::fclose(fp);

    if (offsets.empty()) return false;

    out.frames.reserve(offsets.size());
    const uint8_t* base = out.storage.data();
    for (size_t off : offsets) {
        RawFrameView v{};
        v.y_plane   = base + off;
        v.u_plane   = base + off + y_sz;
        v.v_plane   = base + off + y_sz + uv_sz;
        v.width     = out.width;
        v.height    = out.height;
        v.y_stride  = out.width;
        v.uv_stride = out.width / 2;
        out.frames.push_back(v);
    }
    return true;
}

} // namespace lanvid::lab
