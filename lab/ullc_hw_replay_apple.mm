#if defined(__APPLE__)

#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "lab/ullc_hw_replay_apple.hpp"

namespace lanvid::lab {

namespace {

inline CMVideoCodecType to_cm_codec(ReplayCodec codec) noexcept {
    return (codec == ReplayCodec::HEVC) ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264;
}

inline void append_annexb_nalu(std::vector<uint8_t>& dst, const uint8_t* data, size_t size) {
    if (!data || size == 0) return;
    static constexpr uint8_t kStartCode[4] = {0, 0, 0, 1};
    dst.insert(dst.end(), kStartCode, kStartCode + 4);
    dst.insert(dst.end(), data, data + size);
}

inline void copy_raw_frame_to_nv12(const RawFrameView& src,
                                   uint8_t* dst_y, int dst_y_stride,
                                   uint8_t* dst_uv, int dst_uv_stride) noexcept {
    const int w = src.width;
    const int h = src.height;
    for (int y = 0; y < h; ++y) {
        std::memcpy(dst_y + static_cast<size_t>(y) * static_cast<size_t>(dst_y_stride),
                    src.y_plane + static_cast<size_t>(y) * static_cast<size_t>(src.y_stride),
                    static_cast<size_t>(w));
    }

    const int cw = w / 2;
    const int ch = h / 2;
    if (src.is_nv12()) {
        const size_t row_bytes = static_cast<size_t>(w);
        for (int y = 0; y < ch; ++y) {
            std::memcpy(dst_uv + static_cast<size_t>(y) * static_cast<size_t>(dst_uv_stride),
                        src.u_plane + static_cast<size_t>(y) * static_cast<size_t>(src.uv_stride),
                        row_bytes);
        }
    } else if (src.is_i420()) {
        for (int y = 0; y < ch; ++y) {
            const uint8_t* su = src.u_plane + static_cast<size_t>(y) * static_cast<size_t>(src.uv_stride);
            const uint8_t* sv = src.v_plane + static_cast<size_t>(y) * static_cast<size_t>(src.uv_stride);
            uint8_t* duv = dst_uv + static_cast<size_t>(y) * static_cast<size_t>(dst_uv_stride);
            for (int x = 0; x < cw; ++x) {
                duv[x * 2 + 0] = su[x];
                duv[x * 2 + 1] = sv[x];
            }
        }
    }
}

class AppleVtReplayEncoder final : public IHwReplayEncoder {
public:
    explicit AppleVtReplayEncoder(const ReplayEncoderConfig& cfg) : cfg_(cfg) {
        cfg_.width &= ~1;
        cfg_.height &= ~1;
        cfg_.fps = std::clamp(cfg_.fps, 1, 240);
        cfg_.bitrate_kbps = std::clamp<uint32_t>(cfg_.bitrate_kbps, 250u, 150000u);
    }

    ~AppleVtReplayEncoder() override {
        drain_and_stop();
    }

    bool start(OutputCallback on_au) override {
        drain_and_stop();
        if (cfg_.width < 64 || cfg_.height < 64 || !on_au) return false;

        {
            std::lock_guard<std::mutex> lk(cb_mu_);
            on_au_ = std::move(on_au);
        }

        CFMutableDictionaryRef enc_spec = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        if (!enc_spec) return false;

#if !TARGET_OS_IPHONE
        CFDictionarySetValue(enc_spec,
                             kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder,
                             kCFBooleanTrue);
#endif
        bool llrc_requested = false;
        if (cfg_.apple_low_latency_rc) {
            if (@available(iOS 14.5, macOS 11.3, *)) {
                CFDictionarySetValue(enc_spec,
                                     kVTVideoEncoderSpecification_EnableLowLatencyRateControl,
                                     kCFBooleanTrue);
                llrc_requested = true;
            }
        }

        // Strictly Full-Range NV12 (420f) so 0..255 raw captures are never clamped to 16..235.
        CFMutableDictionaryRef src_attrs = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        if (src_attrs) {
            const int32_t pf = static_cast<int32_t>(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
            const int32_t w32 = static_cast<int32_t>(cfg_.width);
            const int32_t h32 = static_cast<int32_t>(cfg_.height);
            CFNumberRef pf_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pf);
            CFNumberRef w_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &w32);
            CFNumberRef h_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &h32);
            CFMutableDictionaryRef io_props = CFDictionaryCreateMutable(
                kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
            if (pf_num) { CFDictionarySetValue(src_attrs, kCVPixelBufferPixelFormatTypeKey, pf_num); CFRelease(pf_num); }
            if (w_num) { CFDictionarySetValue(src_attrs, kCVPixelBufferWidthKey, w_num); CFRelease(w_num); }
            if (h_num) { CFDictionarySetValue(src_attrs, kCVPixelBufferHeightKey, h_num); CFRelease(h_num); }
            if (io_props) {
                CFDictionarySetValue(src_attrs, kCVPixelBufferIOSurfacePropertiesKey, io_props);
                CFRelease(io_props);
            }
        }

        OSStatus st = VTCompressionSessionCreate(
            kCFAllocatorDefault,
            cfg_.width,
            cfg_.height,
            to_cm_codec(cfg_.codec),
            enc_spec,
            src_attrs,
            kCFAllocatorDefault,
            &AppleVtReplayEncoder::output_callback,
            this,
            &session_);
        if (src_attrs) CFRelease(src_attrs);
        CFRelease(enc_spec);
        if (st != noErr || !session_) {
            session_ = nullptr;
            return false;
        }

        // Core low-latency settings common to both StandardRealTime and EnableLowLatencyRateControl
        VTSessionSetProperty(session_, kVTCompressionPropertyKey_RealTime, kCFBooleanTrue);
        VTSessionSetProperty(session_, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);

        // Explicitly tag BT.709 Full-Range VUI so decoders do not reinterpret 420f as studio range
        VTSessionSetProperty(session_, kVTCompressionPropertyKey_ColorPrimaries,
                             kCVImageBufferColorPrimaries_ITU_R_709_2);
        VTSessionSetProperty(session_, kVTCompressionPropertyKey_TransferFunction,
                             kCVImageBufferTransferFunction_ITU_R_709_2);
        VTSessionSetProperty(session_, kVTCompressionPropertyKey_YCbCrMatrix,
                             kCVImageBufferYCbCrMatrix_ITU_R_709_2);

        const double fps_val = static_cast<double>(cfg_.fps);
        if (CFNumberRef fps_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberDoubleType, &fps_val)) {
            VTSessionSetProperty(session_, kVTCompressionPropertyKey_ExpectedFrameRate, fps_num);
            CFRelease(fps_num);
        }

        if (cfg_.codec == ReplayCodec::H264) {
            VTSessionSetProperty(session_, kVTCompressionPropertyKey_ProfileLevel,
                                 kVTProfileLevel_H264_High_AutoLevel);
        } else {
            VTSessionSetProperty(session_, kVTCompressionPropertyKey_ProfileLevel,
                                 kVTProfileLevel_HEVC_Main_AutoLevel);
        }

        // Match Infinite GOP across StandardRealTime and LowLatencyRateControl so IDRs occur ONLY
        // when submit_frame(..., force_idr = true) explicitly requests kVTEncodeFrameOptionKey_ForceKeyFrame.
        // Note: in VideoToolbox, 0 means "encoder default (~1 s / 60 frames)", NOT infinite!
        if (!llrc_requested) {
            const int32_t inf_kf = 360000; // 100 minutes @ 60 fps
            if (CFNumberRef kf_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &inf_kf)) {
                VTSessionSetProperty(session_, kVTCompressionPropertyKey_MaxKeyFrameInterval, kf_num);
                CFRelease(kf_num);
            }
            const double inf_dur = 6000.0;
            if (CFNumberRef dur_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberDoubleType, &inf_dur)) {
                VTSessionSetProperty(session_, kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, dur_num);
                CFRelease(dur_num);
            }
            if (@available(iOS 14.0, macOS 11.0, *)) {
                // Gate M1 empirical rule: keep PrioritizeEncodingSpeedOverQuality OFF on Apple AVE
                // (enabling it degrades hardware HEVC by -1.09 dB / +48.6% BD-rate with 0.06 ms speed difference!).
                VTSessionSetProperty(session_,
                                     kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality,
                                     kCFBooleanFalse);
            }
        }

        const int64_t bps = static_cast<int64_t>(cfg_.bitrate_kbps) * 1000LL;
        if (CFNumberRef br_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &bps)) {
            VTSessionSetProperty(session_, kVTCompressionPropertyKey_AverageBitRate, br_num);
            CFRelease(br_num);
        }

        // DataRateLimits is incompatible with EnableLowLatencyRateControl (-12900 / ignored).
        // When applied in H1b_LLCBR_Sys under StandardRealTime, use 1.50x over 0.50 s to bound IDR bursts
        // without triggering Apple AVE's -19.6% steady-state AverageBitRate undershoot at 1.15x/0.25 s.
        if (!llrc_requested && cfg_.mode == ReplayMode::H1b_LLCBR_Sys) {
            const double limit_sec = 0.50;
            const int64_t limit_bytes = std::max<int64_t>(
                96 * 1024LL, static_cast<int64_t>(static_cast<double>(bps) * 1.50 * limit_sec / 8.0));
            CFNumberRef bytes_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &limit_bytes);
            CFNumberRef sec_num = CFNumberCreate(kCFAllocatorDefault, kCFNumberDoubleType, &limit_sec);
            if (bytes_num && sec_num) {
                const void* vals[2] = {bytes_num, sec_num};
                if (CFArrayRef limits = CFArrayCreate(kCFAllocatorDefault, vals, 2, &kCFTypeArrayCallBacks)) {
                    VTSessionSetProperty(session_, kVTCompressionPropertyKey_DataRateLimits, limits);
                    CFRelease(limits);
                }
            }
            if (bytes_num) CFRelease(bytes_num);
            if (sec_num) CFRelease(sec_num);
        }

        VTCompressionSessionPrepareToEncodeFrames(session_);

        // Pre-warm IOSurface-backed CVPixelBufferPool before the timed loop starts so seq_idx == 0
        // never stalls the real-time pacing thread on lazy kernel IOSurface allocation.
        if (CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(session_)) {
            CVPixelBufferRef warm_pbs[4] = {};
            for (auto& wpb : warm_pbs) {
                CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &wpb);
            }
            for (auto& wpb : warm_pbs) {
                if (wpb) CVPixelBufferRelease(wpb);
            }
        }

        bool using_hw = true;
#if !TARGET_OS_IPHONE
        CFBooleanRef hw_flag = nullptr;
        if (VTSessionCopyProperty(session_,
                                  kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
                                  kCFAllocatorDefault,
                                  &hw_flag) == noErr && hw_flag) {
            using_hw = (hw_flag == kCFBooleanTrue);
            CFRelease(hw_flag);
        }
#endif
        component_name_ = std::string("VideoToolbox.")
                        + (cfg_.codec == ReplayCodec::HEVC ? "HEVC" : "H264")
                        + (using_hw ? ".HW" : ".SW")
                        + (llrc_requested ? ".LLRC" : ".RT");

        output_fmt_summary_ = std::string("pixfmt=420f;llrc=") + (llrc_requested ? "1" : "0")
                            + ";gop=inf;kbps=" + std::to_string(cfg_.bitrate_kbps);
        return true;
    }

    bool submit_frame(const RawFrameView& frame, int64_t pts_us, bool force_idr) override {
        if (!session_ || !frame.y_plane || !frame.u_plane) return false;
        if (frame.width != cfg_.width || frame.height != cfg_.height) return false;

        CVPixelBufferRef pb = acquire_pixel_buffer_420f();
        if (!pb) return false;

        CVPixelBufferLockBaseAddress(pb, 0);
        auto* dst_y = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
        auto* dst_uv = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pb, 1));
        const int y_stride = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(pb, 0));
        const int uv_stride = static_cast<int>(CVPixelBufferGetBytesPerRowOfPlane(pb, 1));
        copy_raw_frame_to_nv12(frame, dst_y, y_stride, dst_uv, uv_stride);
        CVPixelBufferUnlockBaseAddress(pb, 0);

        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey,
                              kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey,
                              kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);

        CFMutableDictionaryRef frame_props = nullptr;
        if (force_idr) {
            frame_props = CFDictionaryCreateMutable(
                kCFAllocatorDefault, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
            if (frame_props) {
                CFDictionarySetValue(frame_props, kVTEncodeFrameOptionKey_ForceKeyFrame, kCFBooleanTrue);
            }
        }

        const CMTime pts = CMTimeMake(pts_us, 1000000);
        const CMTime dur = CMTimeMake(1000000LL / cfg_.fps, 1000000);
        // Pass exact pts_us in sourceFrameRefcon so dropped frames (sbuf == nullptr) still map
        // deterministically back to the exact input frame record in run_paced_hw_replay.
        void* ref_pts = reinterpret_cast<void*>(static_cast<intptr_t>(pts_us));

        VTEncodeInfoFlags info_flags = 0;
        const OSStatus st = VTCompressionSessionEncodeFrame(
            session_, pb, pts, dur, frame_props, ref_pts, &info_flags);

        if (frame_props) CFRelease(frame_props);
        CVPixelBufferRelease(pb);
        return st == noErr;
    }

    void drain_and_stop() override {
        if (session_) {
            VTCompressionSessionCompleteFrames(session_, kCMTimeInvalid);
            VTCompressionSessionInvalidate(session_);
            CFRelease(session_);
            session_ = nullptr;
        }
        std::lock_guard<std::mutex> lk(cb_mu_);
        on_au_ = nullptr;
    }

    std::string codec_component_name() const override { return component_name_; }
    std::string output_format_summary() const override { return output_fmt_summary_; }

private:
    CVPixelBufferRef acquire_pixel_buffer_420f() {
        CVPixelBufferRef pb = nullptr;
        if (CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(session_)) {
            if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb) == kCVReturnSuccess && pb) {
                return pb;
            }
        }
        CFMutableDictionaryRef io_props = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFMutableDictionaryRef attrs = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        if (attrs && io_props) {
            CFDictionarySetValue(attrs, kCVPixelBufferIOSurfacePropertiesKey, io_props);
        }
        const CVReturn cr = CVPixelBufferCreate(
            kCFAllocatorDefault,
            static_cast<size_t>(cfg_.width),
            static_cast<size_t>(cfg_.height),
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            attrs,
            &pb);
        if (attrs) CFRelease(attrs);
        if (io_props) CFRelease(io_props);
        return (cr == kCVReturnSuccess) ? pb : nullptr;
    }

    static void output_callback(void* refcon,
                                void* source_frame_refcon,
                                OSStatus status,
                                VTEncodeInfoFlags info_flags,
                                CMSampleBufferRef sbuf) {
        const int64_t t_out_us = steady_now_ns() / 1000LL;
        auto* self = static_cast<AppleVtReplayEncoder*>(refcon);
        if (!self) return;

        const int64_t ref_pts_us = static_cast<int64_t>(reinterpret_cast<intptr_t>(source_frame_refcon));

        EncodedAuEvent ev{};
        ev.pts_us = ref_pts_us;
        ev.t_out_us = t_out_us;

        const bool frame_dropped = (status != noErr)
                                || (sbuf == nullptr)
                                || ((info_flags & kVTEncodeInfo_FrameDropped) != 0);
        if (frame_dropped) {
            ev.dropped = true;
            std::lock_guard<std::mutex> lk(self->cb_mu_);
            if (self->on_au_) self->on_au_(ev, {});
            return;
        }

        const CMTime s_pts = CMSampleBufferGetPresentationTimeStamp(sbuf);
        if (CMTIME_IS_VALID(s_pts) && s_pts.timescale > 0) {
            ev.pts_us = (s_pts.value * 1000000LL) / s_pts.timescale;
        }

        bool is_kf = true;
        if (CFArrayRef atts = CMSampleBufferGetSampleAttachmentsArray(sbuf, false)) {
            if (CFArrayGetCount(atts) > 0) {
                auto dict = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(atts, 0));
                if (dict && CFDictionaryContainsKey(dict, kCMSampleAttachmentKey_NotSync)) {
                    is_kf = !CFBooleanGetValue(
                        static_cast<CFBooleanRef>(CFDictionaryGetValue(dict, kCMSampleAttachmentKey_NotSync)));
                }
            }
        }

        std::vector<uint8_t> annexb;
        annexb.reserve(64 * 1024);

        const bool is_hevc = (self->cfg_.codec == ReplayCodec::HEVC);
        if (is_kf) {
            if (CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sbuf)) {
                size_t count = 0;
                if (!is_hevc) {
                    CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, 0, nullptr, nullptr, &count, nullptr);
                    for (size_t i = 0; i < count; ++i) {
                        const uint8_t* ptr = nullptr;
                        size_t sz = 0;
                        if (CMVideoFormatDescriptionGetH264ParameterSetAtIndex(fmt, i, &ptr, &sz, nullptr, nullptr) == noErr) {
                            append_annexb_nalu(annexb, ptr, sz);
                        }
                    }
                } else {
                    CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, 0, nullptr, nullptr, &count, nullptr);
                    for (size_t i = 0; i < count; ++i) {
                        const uint8_t* ptr = nullptr;
                        size_t sz = 0;
                        if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, i, &ptr, &sz, nullptr, nullptr) == noErr) {
                            append_annexb_nalu(annexb, ptr, sz);
                        }
                    }
                }
            }
        }

        CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sbuf);
        if (!bb) {
            ev.dropped = true;
            std::lock_guard<std::mutex> lk(self->cb_mu_);
            if (self->on_au_) self->on_au_(ev, {});
            return;
        }

        size_t len_at_offset = 0;
        size_t total_len = 0;
        char* data_ptr = nullptr;
        std::vector<uint8_t> contig;
        const uint8_t* bytes = nullptr;

        if (CMBlockBufferGetDataPointer(bb, 0, &len_at_offset, &total_len, &data_ptr) == kCMBlockBufferNoErr &&
            data_ptr && len_at_offset == total_len) {
            bytes = reinterpret_cast<const uint8_t*>(data_ptr);
        } else {
            total_len = CMBlockBufferGetDataLength(bb);
            if (total_len == 0) {
                ev.dropped = true;
                std::lock_guard<std::mutex> lk(self->cb_mu_);
                if (self->on_au_) self->on_au_(ev, {});
                return;
            }
            contig.resize(total_len);
            if (CMBlockBufferCopyDataBytes(bb, 0, total_len, contig.data()) != kCMBlockBufferNoErr) {
                ev.dropped = true;
                std::lock_guard<std::mutex> lk(self->cb_mu_);
                if (self->on_au_) self->on_au_(ev, {});
                return;
            }
            bytes = contig.data();
        }

        size_t off = 0;
        while (off + 4 <= total_len) {
            const uint32_t nalu_len = (static_cast<uint32_t>(bytes[off + 0]) << 24)
                                    | (static_cast<uint32_t>(bytes[off + 1]) << 16)
                                    | (static_cast<uint32_t>(bytes[off + 2]) << 8)
                                    | static_cast<uint32_t>(bytes[off + 3]);
            off += 4;
            if (nalu_len == 0 || off + nalu_len > total_len) break;
            append_annexb_nalu(annexb, bytes + off, nalu_len);
            off += nalu_len;
        }

        const AnnexBStats st = inspect_annexb_au(annexb, is_hevc);
        ev.size_bytes   = static_cast<uint32_t>(annexb.size());
        ev.filler_bytes = st.filler_bytes;
        ev.slices       = st.slices;
        ev.is_keyframe  = is_kf || st.has_idr_or_irap;
        ev.dropped      = annexb.empty();

        std::lock_guard<std::mutex> lk(self->cb_mu_);
        if (self->on_au_) {
            self->on_au_(ev, annexb);
        }
    }

    ReplayEncoderConfig cfg_;
    VTCompressionSessionRef session_ = nullptr;
    std::mutex cb_mu_;
    OutputCallback on_au_;
    std::string component_name_;
    std::string output_fmt_summary_;
};

} // namespace

std::unique_ptr<IHwReplayEncoder> create_apple_vt_replay_encoder(const ReplayEncoderConfig& cfg) {
    return std::make_unique<AppleVtReplayEncoder>(cfg);
}

} // namespace lanvid::lab

#endif // defined(__APPLE__)
