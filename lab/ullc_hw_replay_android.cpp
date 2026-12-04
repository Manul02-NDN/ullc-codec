#if defined(__ANDROID__)

#include <android/log.h>
#include <dlfcn.h>
#include <media/NdkMediaCodec.h>
#include <media/NdkMediaFormat.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "lab/ullc_hw_replay_android.hpp"

namespace lanvid::lab {

namespace {

inline const char* android_mime_for(ReplayCodec codec) noexcept {
    return (codec == ReplayCodec::HEVC) ? "video/hevc" : "video/avc";
}

inline bool is_known_software_codec_name(const std::string& name) {
    std::string lower = name;
    for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return (lower.rfind("c2.google.", 0) == 0)
        || (lower.rfind("omx.google.", 0) == 0)
        || (lower.rfind("c2.android.", 0) == 0);
}

using GetFormatFn = AMediaFormat* (*)(AMediaCodec*);
using GetNameFn   = media_status_t (*)(AMediaCodec*, char**);
using ReleaseNameFn = void (*)(AMediaCodec*, char*);

template <typename Fn>
Fn resolve_mediandk_symbol(const char* sym_name) {
    if (void* s = dlsym(RTLD_DEFAULT, sym_name)) {
        return reinterpret_cast<Fn>(s);
    }
    static void* lib = dlopen("libmediandk.so", RTLD_NOW | RTLD_LOCAL);
    if (lib) {
        if (void* s = dlsym(lib, sym_name)) {
            return reinterpret_cast<Fn>(s);
        }
    }
    return nullptr;
}

inline void pad_nv12_edges(uint8_t* y_plane, uint8_t* uv_plane,
                           int width, int height, int stride, int slice_h, int uv_alloc_rows) noexcept {
    if (stride > width && width > 0) {
        const size_t pad_w = static_cast<size_t>(stride - width);
        for (int y = 0; y < height; ++y) {
            uint8_t* row = y_plane + static_cast<size_t>(y) * static_cast<size_t>(stride);
            std::memset(row + width, row[width - 1], pad_w);
        }
    }
    if (slice_h > height && height > 0) {
        const uint8_t* last_y = y_plane + static_cast<size_t>(height - 1) * static_cast<size_t>(stride);
        for (int y = height; y < slice_h; ++y) {
            std::memcpy(y_plane + static_cast<size_t>(y) * static_cast<size_t>(stride),
                        last_y, static_cast<size_t>(stride));
        }
    }
    const int uv_h = (height + 1) / 2;
    const int uv_w_bytes = (width + 1) & ~1;
    if (stride > uv_w_bytes && uv_w_bytes >= 2) {
        for (int y = 0; y < uv_h; ++y) {
            uint8_t* row = uv_plane + static_cast<size_t>(y) * static_cast<size_t>(stride);
            const uint8_t u_last = row[uv_w_bytes - 2];
            const uint8_t v_last = row[uv_w_bytes - 1];
            for (int x = uv_w_bytes; x + 1 < stride; x += 2) {
                row[x + 0] = u_last;
                row[x + 1] = v_last;
            }
        }
    }
    if (uv_alloc_rows > uv_h && uv_h > 0) {
        const uint8_t* last_uv = uv_plane + static_cast<size_t>(uv_h - 1) * static_cast<size_t>(stride);
        for (int y = uv_h; y < uv_alloc_rows; ++y) {
            std::memcpy(uv_plane + static_cast<size_t>(y) * static_cast<size_t>(stride),
                        last_uv, static_cast<size_t>(stride));
        }
    }
}

inline void pad_i420_plane(uint8_t* plane, int w, int h, int stride, int slice_h) noexcept {
    if (stride > w && w > 0) {
        const size_t pad_w = static_cast<size_t>(stride - w);
        for (int y = 0; y < h; ++y) {
            uint8_t* row = plane + static_cast<size_t>(y) * static_cast<size_t>(stride);
            std::memset(row + w, row[w - 1], pad_w);
        }
    }
    if (slice_h > h && h > 0) {
        const uint8_t* last = plane + static_cast<size_t>(h - 1) * static_cast<size_t>(stride);
        for (int y = h; y < slice_h; ++y) {
            std::memcpy(plane + static_cast<size_t>(y) * static_cast<size_t>(stride),
                        last, static_cast<size_t>(stride));
        }
    }
}

inline bool has_parameter_set_nalu(std::span<const uint8_t> au, bool is_hevc) noexcept {
    const size_t n = au.size();
    for (size_t p = 0; p + 4 <= n; ++p) {
        if (au[p] == 0 && au[p + 1] == 0) {
            size_t hdr = n;
            if (au[p + 2] == 1) hdr = p + 3;
            else if (au[p + 2] == 0 && au[p + 3] == 1 && p + 4 < n) hdr = p + 4;
            if (hdr < n) {
                if (!is_hevc) {
                    const uint8_t nt = au[hdr] & 0x1Fu;
                    if (nt == 7u || nt == 8u) return true;
                } else {
                    const uint8_t nt = (au[hdr] >> 1u) & 0x3Fu;
                    if (nt == 32u || nt == 33u || nt == 34u) return true;
                }
            }
        }
    }
    return false;
}

class AndroidMcReplayEncoder final : public IHwReplayEncoder {
public:
    explicit AndroidMcReplayEncoder(const ReplayEncoderConfig& cfg) : cfg_(cfg) {
        cfg_.width &= ~1;
        cfg_.height &= ~1;
        cfg_.fps = std::clamp(cfg_.fps, 1, 240);
        cfg_.bitrate_kbps = std::clamp<uint32_t>(cfg_.bitrate_kbps, 250u, 150000u);
    }

    ~AndroidMcReplayEncoder() override {
        drain_and_stop();
    }

    bool start(OutputCallback on_au) override {
        drain_and_stop();
        if (cfg_.width < 64 || cfg_.height < 64 || !on_au) return false;

        if (!cfg_.android_component_name.empty()) {
            if (is_known_software_codec_name(cfg_.android_component_name)) {
                __android_log_print(ANDROID_LOG_ERROR, "UllcLab",
                                    "Refusing software codec '%s' for hardware replay benchmark",
                                    cfg_.android_component_name.c_str());
                return false;
            }
            codec_ = AMediaCodec_createCodecByName(cfg_.android_component_name.c_str());
            component_name_ = cfg_.android_component_name;
        } else {
            codec_ = AMediaCodec_createEncoderByType(android_mime_for(cfg_.codec));
            component_name_ = query_codec_name(codec_);
            if (component_name_.empty()) {
                component_name_ = std::string("default:") + android_mime_for(cfg_.codec);
            }
            if (is_known_software_codec_name(component_name_)) {
                __android_log_print(ANDROID_LOG_ERROR, "UllcLab",
                                    "createEncoderByType selected software codec '%s'; pass explicit HW name from MediaCodecList",
                                    component_name_.c_str());
                AMediaCodec_delete(codec_);
                codec_ = nullptr;
                return false;
            }
        }
        if (!codec_) return false;

        auto make_fmt = [&](bool set_bitrate_mode, bool set_latency_key) -> AMediaFormat* {
            AMediaFormat* f = AMediaFormat_new();
            AMediaFormat_setString(f, AMEDIAFORMAT_KEY_MIME, android_mime_for(cfg_.codec));
            AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_WIDTH, cfg_.width);
            AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_HEIGHT, cfg_.height);
            AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_COLOR_FORMAT, 21); // COLOR_FormatYUV420SemiPlanar (NV12)
            AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_BIT_RATE, static_cast<int32_t>(cfg_.bitrate_kbps * 1000u));
            AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_FRAME_RATE, cfg_.fps);
            // Very large i-frame-interval so IDRs occur ONLY when submit_frame requests "request-sync"
            AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_I_FRAME_INTERVAL, 3600);
            AMediaFormat_setInt32(f, "operating-rate", cfg_.fps);
            AMediaFormat_setInt32(f, "priority", 0);      // Real-time priority
            AMediaFormat_setInt32(f, "max-bframes", 0);   // Strictly 0 B-frames
            AMediaFormat_setInt32(f, "low-latency", 1);
            if (set_latency_key && cfg_.android_request_latency0) {
                AMediaFormat_setInt32(f, "latency", 0);
            }
            if (set_bitrate_mode) {
                // 1 = BITRATE_MODE_VBR (H1a), 2 = BITRATE_MODE_CBR (H1b)
                const int32_t bm = (cfg_.mode == ReplayMode::H1a_VBR_Core) ? 1 : 2;
                AMediaFormat_setInt32(f, "bitrate-mode", bm);
            }
            // Match Full-Range BT.709 raw capture
            AMediaFormat_setInt32(f, "color-range", 1);    // COLOR_RANGE_FULL
            AMediaFormat_setInt32(f, "color-standard", 1); // COLOR_STANDARD_BT709
            AMediaFormat_setInt32(f, "color-transfer", 3); // COLOR_TRANSFER_SDR_VIDEO
            return f;
        };

        media_status_t st = AMEDIA_ERROR_UNKNOWN;
        const bool attempts[3][2] = {{true, true}, {true, false}, {false, false}};
        for (const auto& a : attempts) {
            AMediaFormat* fmt = make_fmt(a[0], a[1]);
            st = AMediaCodec_configure(codec_, fmt, nullptr, nullptr, AMEDIACODEC_CONFIGURE_FLAG_ENCODE);
            AMediaFormat_delete(fmt);
            if (st == AMEDIA_OK) break;
        }
        if (st != AMEDIA_OK || AMediaCodec_start(codec_) != AMEDIA_OK) {
            AMediaCodec_delete(codec_);
            codec_ = nullptr;
            return false;
        }

        // Query aligned stride & slice-height (critical on S21 Exynos & Pixel 8 Pro where 1080 -> 1088)
        in_stride_ = cfg_.width;
        in_slice_h_ = cfg_.height;
        in_color_fmt_ = 21;
        if (auto get_in_fmt = resolve_mediandk_symbol<GetFormatFn>("AMediaCodec_getInputFormat")) {
            if (AMediaFormat* in_fmt = get_in_fmt(codec_)) {
                int32_t s = 0, sh = 0, cf = 0;
                if (AMediaFormat_getInt32(in_fmt, "stride", &s) && s >= cfg_.width) in_stride_ = s;
                if (AMediaFormat_getInt32(in_fmt, "slice-height", &sh) && sh >= cfg_.height) in_slice_h_ = sh;
                if (AMediaFormat_getInt32(in_fmt, "color-format", &cf) && cf > 0) in_color_fmt_ = cf;
                AMediaFormat_delete(in_fmt);
            }
        }

        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            output_fmt_summary_ = "in_stride=" + std::to_string(in_stride_)
                                + ";in_slice_h=" + std::to_string(in_slice_h_)
                                + ";in_cf=" + std::to_string(in_color_fmt_);
        }

        on_au_ = std::move(on_au);
        cached_csd_.clear();
        stop_reader_.store(false, std::memory_order_relaxed);
        eos_seen_.store(false, std::memory_order_relaxed);
        started_ = true;

        reader_thread_ = std::thread(&AndroidMcReplayEncoder::output_reader_loop, this);
        return true;
    }

    bool submit_frame(const RawFrameView& frame, int64_t pts_us, bool force_idr) override {
        if (!started_ || !codec_ || !frame.y_plane || !frame.u_plane) return false;
        if (frame.width != cfg_.width || frame.height != cfg_.height) return false;

        // ByteBuffer mode shares ALooper with setParameters(), so calling "request-sync" immediately
        // before queueInputBuffer deterministically attaches C2StreamRequestSyncTuning to this frame.
        if (force_idr) {
            AMediaFormat* p = AMediaFormat_new();
            AMediaFormat_setInt32(p, "request-sync", 0);
            AMediaCodec_setParameters(codec_, p);
            AMediaFormat_delete(p);
        }

        const ssize_t in_idx = AMediaCodec_dequeueInputBuffer(codec_, 50000);
        if (in_idx < 0) return false;

        size_t in_cap = 0;
        uint8_t* in_buf = AMediaCodec_getInputBuffer(codec_, static_cast<size_t>(in_idx), &in_cap);
        if (!in_buf) {
            AMediaCodec_queueInputBuffer(codec_, static_cast<size_t>(in_idx), 0, 0, 0, 0);
            return false;
        }

        size_t copy_sz = 0;
        if (!pack_frame_into_staging(frame, in_cap, copy_sz)) {
            AMediaCodec_queueInputBuffer(codec_, static_cast<size_t>(in_idx), 0, 0, 0, 0);
            return false;
        }

        std::memcpy(in_buf, staging_.data(), copy_sz);
        const media_status_t qst = AMediaCodec_queueInputBuffer(
            codec_, static_cast<size_t>(in_idx), 0, copy_sz, static_cast<uint64_t>(pts_us), 0);
        return qst == AMEDIA_OK;
    }

    void drain_and_stop() override {
        if (!codec_) return;

        if (started_) {
            // Signal EOS via an empty input buffer so the output reader drains all in-flight frames cleanly.
            const ssize_t in_idx = AMediaCodec_dequeueInputBuffer(codec_, 50000);
            if (in_idx >= 0) {
                AMediaCodec_queueInputBuffer(
                    codec_, static_cast<size_t>(in_idx), 0, 0, 0, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);
            } else {
                stop_reader_.store(true, std::memory_order_release);
            }

            // Wait up to 2 seconds for EOS on output thread, then force stop
            for (int i = 0; i < 200 && !eos_seen_.load(std::memory_order_acquire); ++i) {
                if (stop_reader_.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            stop_reader_.store(true, std::memory_order_release);
            if (reader_thread_.joinable()) {
                reader_thread_.join();
            }

            AMediaCodec_stop(codec_);
            started_ = false;
        }

        AMediaCodec_delete(codec_);
        codec_ = nullptr;
        on_au_ = nullptr;
    }

    std::string codec_component_name() const override { return component_name_; }

    std::string output_format_summary() const override {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return output_fmt_summary_;
    }

private:
    static std::string query_codec_name(AMediaCodec* c) {
        if (!c) return {};
        auto get_name = resolve_mediandk_symbol<GetNameFn>("AMediaCodec_getName");
        auto rel_name = resolve_mediandk_symbol<ReleaseNameFn>("AMediaCodec_releaseName");
        if (!get_name) return {};
        char* raw = nullptr;
        if (get_name(c, &raw) == AMEDIA_OK && raw) {
            std::string s(raw);
            if (rel_name) rel_name(c, raw);
            return s;
        }
        return {};
    }

    bool pack_frame_into_staging(const RawFrameView& frame, size_t in_cap, size_t& out_copy_sz) {
        const int w = cfg_.width;
        const int h = cfg_.height;
        const int cw = w / 2;
        const int ch = h / 2;

        if (in_color_fmt_ == 19) {
            // Planar I420 (COLOR_FormatYUV420Planar)
            const int c_stride = in_stride_ / 2;
            const int c_slice_h = (in_slice_h_ + 1) / 2;
            const size_t y_sz = static_cast<size_t>(in_stride_) * static_cast<size_t>(in_slice_h_);
            const size_t c_sz = static_cast<size_t>(c_stride) * static_cast<size_t>(c_slice_h);
            const size_t full_sz = y_sz + 2 * c_sz;
            const size_t min_sz = y_sz + c_sz + static_cast<size_t>(c_stride) * static_cast<size_t>(ch - 1)
                                + static_cast<size_t>(cw);
            if (in_cap < min_sz) return false;
            if (staging_.size() != full_sz) staging_.assign(full_sz, 128);

            uint8_t* dy = staging_.data();
            uint8_t* du = dy + y_sz;
            uint8_t* dv = du + c_sz;

            for (int y = 0; y < h; ++y) {
                std::memcpy(dy + static_cast<size_t>(y) * static_cast<size_t>(in_stride_),
                            frame.y_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.y_stride),
                            static_cast<size_t>(w));
            }
            if (frame.is_i420()) {
                for (int y = 0; y < ch; ++y) {
                    std::memcpy(du + static_cast<size_t>(y) * static_cast<size_t>(c_stride),
                                frame.u_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.uv_stride),
                                static_cast<size_t>(cw));
                    std::memcpy(dv + static_cast<size_t>(y) * static_cast<size_t>(c_stride),
                                frame.v_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.uv_stride),
                                static_cast<size_t>(cw));
                }
            } else {
                for (int y = 0; y < ch; ++y) {
                    const uint8_t* suv = frame.u_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.uv_stride);
                    uint8_t* urow = du + static_cast<size_t>(y) * static_cast<size_t>(c_stride);
                    uint8_t* vrow = dv + static_cast<size_t>(y) * static_cast<size_t>(c_stride);
                    for (int x = 0; x < cw; ++x) {
                        urow[x] = suv[x * 2 + 0];
                        vrow[x] = suv[x * 2 + 1];
                    }
                }
            }
            pad_i420_plane(dy, w, h, in_stride_, in_slice_h_);
            pad_i420_plane(du, cw, ch, c_stride, c_slice_h);
            pad_i420_plane(dv, cw, ch, c_stride, c_slice_h);
            out_copy_sz = std::min(full_sz, in_cap);
            return true;
        }

        // Semi-planar NV12 (COLOR_FormatYUV420SemiPlanar = 21)
        const int uv_rows_full = (in_slice_h_ + 1) / 2;
        const size_t y_sz = static_cast<size_t>(in_stride_) * static_cast<size_t>(in_slice_h_);
        const size_t full_sz = y_sz + static_cast<size_t>(in_stride_) * static_cast<size_t>(uv_rows_full);
        const size_t min_sz = y_sz + static_cast<size_t>(in_stride_) * static_cast<size_t>(ch - 1)
                            + static_cast<size_t>(w);
        if (in_cap < min_sz) return false;
        if (staging_.size() != full_sz) staging_.assign(full_sz, 128);

        uint8_t* dy = staging_.data();
        uint8_t* duv = dy + y_sz;

        for (int y = 0; y < h; ++y) {
            std::memcpy(dy + static_cast<size_t>(y) * static_cast<size_t>(in_stride_),
                        frame.y_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.y_stride),
                        static_cast<size_t>(w));
        }
        if (frame.is_nv12()) {
            for (int y = 0; y < ch; ++y) {
                std::memcpy(duv + static_cast<size_t>(y) * static_cast<size_t>(in_stride_),
                            frame.u_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.uv_stride),
                            static_cast<size_t>(w));
            }
        } else {
            for (int y = 0; y < ch; ++y) {
                const uint8_t* su = frame.u_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.uv_stride);
                const uint8_t* sv = frame.v_plane + static_cast<size_t>(y) * static_cast<size_t>(frame.uv_stride);
                uint8_t* uvrow = duv + static_cast<size_t>(y) * static_cast<size_t>(in_stride_);
                for (int x = 0; x < cw; ++x) {
                    uvrow[x * 2 + 0] = su[x];
                    uvrow[x * 2 + 1] = sv[x];
                }
            }
        }
        pad_nv12_edges(dy, duv, w, h, in_stride_, in_slice_h_, uv_rows_full);
        out_copy_sz = std::min(full_sz, in_cap);
        return true;
    }

    void capture_output_format_details() {
        AMediaFormat* out_fmt = AMediaCodec_getOutputFormat(codec_);
        if (!out_fmt) return;

        std::ostringstream oss;
        oss << "in_stride=" << in_stride_
            << ";in_slice_h=" << in_slice_h_
            << ";in_cf=" << in_color_fmt_;

        int32_t v = 0;
        if (AMediaFormat_getInt32(out_fmt, "latency", &v)) oss << ";out_latency=" << v;
        if (AMediaFormat_getInt32(out_fmt, "low-latency", &v)) oss << ";out_low_latency=" << v;
        if (AMediaFormat_getInt32(out_fmt, "intra-refresh-period", &v)) oss << ";intra_refresh=" << v;
        if (AMediaFormat_getInt32(out_fmt, "color-range", &v)) oss << ";out_range=" << v;
        if (AMediaFormat_getInt32(out_fmt, "bitrate-mode", &v)) oss << ";out_bmode=" << v;

        AMediaFormat_delete(out_fmt);
        std::lock_guard<std::mutex> lk(meta_mu_);
        output_fmt_summary_ = oss.str();
    }

    void output_reader_loop() {
        const bool is_hevc = (cfg_.codec == ReplayCodec::HEVC);
        std::vector<uint8_t> au_buf;
        au_buf.reserve(128 * 1024);

        while (!stop_reader_.load(std::memory_order_acquire)) {
            AMediaCodecBufferInfo info{};
            const ssize_t out_idx = AMediaCodec_dequeueOutputBuffer(codec_, &info, 5000);
            if (out_idx >= 0) {
                const int64_t t_out_us = steady_now_ns() / 1000LL;
                const bool is_eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                const bool is_csd = (info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG) != 0;

                size_t out_cap = 0;
                uint8_t* out_ptr = AMediaCodec_getOutputBuffer(codec_, static_cast<size_t>(out_idx), &out_cap);

                if (out_ptr && info.size > 0) {
                    const uint8_t* p = out_ptr + info.offset;
                    if (is_csd) {
                        cached_csd_.assign(p, p + info.size);
                    } else {
                        au_buf.clear();
                        const bool flag_kf = (info.flags & 1u) != 0; // BUFFER_FLAG_KEY_FRAME
                        std::span<const uint8_t> raw_span(p, static_cast<size_t>(info.size));
                        if (flag_kf && !cached_csd_.empty() && !has_parameter_set_nalu(raw_span, is_hevc)) {
                            au_buf.insert(au_buf.end(), cached_csd_.begin(), cached_csd_.end());
                        }
                        au_buf.insert(au_buf.end(), p, p + info.size);

                        const AnnexBStats st = inspect_annexb_au(au_buf, is_hevc);
                        EncodedAuEvent ev{};
                        ev.pts_us       = static_cast<int64_t>(info.presentationTimeUs);
                        ev.t_out_us     = t_out_us;
                        ev.size_bytes   = static_cast<uint32_t>(au_buf.size());
                        ev.filler_bytes = st.filler_bytes;
                        ev.slices       = st.slices;
                        ev.is_keyframe  = flag_kf || st.has_idr_or_irap;
                        ev.dropped      = false;

                        if (on_au_) on_au_(ev, au_buf);
                    }
                }

                AMediaCodec_releaseOutputBuffer(codec_, static_cast<size_t>(out_idx), false);
                if (is_eos) {
                    eos_seen_.store(true, std::memory_order_release);
                    break;
                }
            } else if (out_idx == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) {
                capture_output_format_details();
            } else if (out_idx == AMEDIACODEC_INFO_TRY_AGAIN_LATER) {
                continue;
            } else if (out_idx == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED) {
                continue;
            } else {
                break;
            }
        }
    }

    ReplayEncoderConfig cfg_;
    AMediaCodec* codec_ = nullptr;
    bool started_ = false;
    int in_stride_ = 0;
    int in_slice_h_ = 0;
    int in_color_fmt_ = 21;
    std::vector<uint8_t> staging_;
    std::vector<uint8_t> cached_csd_;
    OutputCallback on_au_;
    std::string component_name_;
    mutable std::mutex meta_mu_;
    std::string output_fmt_summary_;
    std::atomic<bool> stop_reader_{false};
    std::atomic<bool> eos_seen_{false};
    std::thread reader_thread_;
};

} // namespace

std::unique_ptr<IHwReplayEncoder> create_android_mc_replay_encoder(const ReplayEncoderConfig& cfg) {
    return std::make_unique<AndroidMcReplayEncoder>(cfg);
}

} // namespace lanvid::lab

#endif // defined(__ANDROID__)
