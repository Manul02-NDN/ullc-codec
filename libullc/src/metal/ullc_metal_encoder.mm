#if defined(__APPLE__)

#include "ullc/metal_encoder.hpp"
#include "ullc/delta_solver.hpp"

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <vector>

namespace ullc {

namespace {

uint64_t metal_mono_ns() noexcept {
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    return static_cast<uint64_t>((static_cast<__uint128_t>(mach_absolute_time()) * tb.numer) / tb.denom);
}

const char* kEmbeddedUllcEncoderMsl24 =
#include "ullc_encoder_v12_2_msl.inc"
;

struct alignas(16) MetalAnalysisParamsCpu {
    uint32_t width;
    uint32_t height;
    uint32_t visible_height;
    uint32_t src_width;

    uint32_t src_height;
    uint32_t sb_cols;
    uint32_t sb_rows;
    uint32_t total_sb;

    uint32_t ref_slot;
    uint32_t dst_slot;
    uint32_t is_anchor_frame;
    uint32_t gmc_identity;

    int32_t  intra_row_begin;
    int32_t  intra_row_end;
    int32_t  batch_height_px;
    uint32_t bit_depth;

    uint32_t probe_ctrl;
    uint32_t quant_sb_offset;
    uint32_t quant_sb_count;
    uint32_t pad0;

    uint32_t inv_delta_y_q16[6][4];
    uint32_t delta_y_q4[6][4];
    uint32_t inv_delta_uv_q16[6][4];
    uint32_t delta_uv_q4[6][4];
    uint32_t xi_theta_q16[4];
    uint32_t lambda_y_q4[2][4];
    uint32_t lambda_uv_q4[2][4];
    uint32_t rans_lut[16][4];
    uint32_t pos_of_rank[4][4];
    int32_t  batch_seed_px[8][2];
};
static_assert(sizeof(MetalAnalysisParamsCpu) == 928u, "MetalAnalysisParamsCpu must match MSL UllcMetalAnalysisParams (928 B)");

struct alignas(16) MetalReconParamsCpu {
    uint32_t width;
    uint32_t height;
    uint32_t visible_height;
    uint32_t sb_cols;

    uint32_t sb_rows;
    uint32_t cur_slot;
    uint32_t fallback_slot;
    uint32_t theta_q16;

    uint32_t dy_dc_q4;
    uint32_t dy_l0_q4;
    uint32_t dy_l1_q4;
    uint32_t dy_l2_q4;

    uint32_t duv_l0_q4;
    uint32_t duv_l1_q4;
    uint32_t duv_l2_q4;
    uint32_t frame_delta_q4;

    int32_t  batch_height_px;
    int32_t  eff_y_clean;
    uint32_t ref_excludes_l2;
    uint32_t use_single_step;

    uint32_t pos_of_rank[4][4];
};
static_assert(sizeof(MetalReconParamsCpu) == 144u, "MetalReconParamsCpu must match MSL UllcMetalReconParams (144 B)");

// Mirror of MSL `UllcSolveDeltaParams` (`k5b_solve_delta`).
struct SolveDeltaParamsCpu {
    uint32_t probe_q4[6];
    uint32_t target_total_bits;
    uint32_t target_reliable_bits;
    uint32_t ref_excludes_l2;
    uint32_t fixed_delta_q4;
    uint32_t stripes;
    uint32_t stripe_stride;
    uint32_t lut_row_words;
    uint32_t n_ana;
    uint32_t n_rec;
    uint32_t pad0;
    uint32_t ana_off[20];
    uint32_t rec_off[8];
};
static_assert(sizeof(SolveDeltaParamsCpu) == 176u, "SolveDeltaParamsCpu must match MSL UllcSolveDeltaParams");

// Δ-dependent words of `MetalAnalysisParamsCpu` (probe-grid index 2 = the solved Δ*) and `MetalReconParamsCpu`.
constexpr uint32_t kDeltaLutMin   = 16u;
constexpr uint32_t kDeltaLutMax   = 768u;
constexpr uint32_t kDeltaLutAna   = 18u;  // delta_y[2][0..3], inv_delta_y[2][0..3], delta_uv[2][0..3], inv_delta_uv[2][0..3], lambda_y[0][2], lambda_uv[0][2]
constexpr uint32_t kDeltaLutRec   = 8u;   // dy_dc, dy_l0..l2, duv_l0..l2, frame_delta
constexpr uint32_t kDeltaLutRow   = kDeltaLutAna + kDeltaLutRec;

struct alignas(16) SbMetaCpu {
    int32_t mv0;
    int32_t mv1;
    int32_t flags;
    int32_t pad;
};
static_assert(sizeof(SbMetaCpu) == 16u, "SbMetaCpu must match MSL int4");

std::array<int, 64> build_radial_freq_order() noexcept {
    std::array<int, 64> order{};
    for (int i = 0; i < 64; ++i) order[size_t(i)] = i;
    std::sort(order.begin(), order.end(), [](int a, int b) {
        const int ua = a / 8, va = a % 8, ub = b / 8, vb = b % 8;
        const int da = ua * ua + va * va, db = ub * ub + vb * vb;
        return (da != db) ? (da < db) : (a < b);
    });
    return order;
}

void build_rans_and_rank_rom(uint32_t out_rans_lut[16][4], uint32_t out_pos_of_rank[4][4]) noexcept {
    static constexpr double kCtxMul[4] = {0.55, 0.95, 1.45, 2.20};
    for (int s = 0; s < 16; ++s) {
        const double base_mean = std::max(0.02, (1.35 * static_cast<double>(1u << s)) / 32.0);
        for (int c = 0; c < 4; ++c) {
            const double mu    = base_mean * kCtxMul[c];
            const double theta = std::clamp(mu / (1.0 + mu), 0.002, 0.965);
            double raw_p[33]{}, p_cur = 1.0 - theta, rem = 1.0;
            for (int a = 0; a < 32; ++a) {
                raw_p[a] = p_cur;
                rem -= p_cur;
                p_cur *= theta;
            }
            raw_p[32] = std::max(1e-9, rem);
            int freq[33]{}, sum_f = 0, max_i = 0;
            for (int a = 0; a < 33; ++a) {
                freq[a] = std::max(1, static_cast<int>(std::llround(raw_p[a] * 4096.0)));
                sum_f += freq[a];
                if (freq[a] > freq[max_i]) max_i = a;
            }
            freq[max_i] += (4096 - sum_f);

            const double b0_bits    = std::log2(4096.0 / static_cast<double>(freq[0]));
            const double slope_bits = -std::log2(theta);
            const double esc_bits   = std::log2(4096.0 / static_cast<double>(freq[32]));

            const uint32_t c0_q7    = static_cast<uint32_t>(std::clamp(std::llround(b0_bits    * 128.0), 0LL, 2047LL));
            const uint32_t slope_q7 = static_cast<uint32_t>(std::clamp(std::llround(slope_bits * 128.0), 0LL, 2047LL));
            const uint32_t esc_q6   = static_cast<uint32_t>(std::clamp(std::llround(esc_bits   *  64.0), 0LL, 1023LL));
            out_rans_lut[s][c] = c0_q7 | (slope_q7 << 11u) | (esc_q6 << 22u);
        }
    }

    const auto order = build_radial_freq_order();
    uint32_t* flat = &out_pos_of_rank[0][0];
    for (int w = 0; w < 16; ++w) {
        flat[w] = static_cast<uint32_t>(order[size_t(w * 4 + 0)])
                | (static_cast<uint32_t>(order[size_t(w * 4 + 1)]) << 8u)
                | (static_cast<uint32_t>(order[size_t(w * 4 + 2)]) << 16u)
                | (static_cast<uint32_t>(order[size_t(w * 4 + 3)]) << 24u);
    }
}

void fill_step_tables_from_grid(MetalAnalysisParamsCpu& p,
                                const std::array<uint16_t, kProbeCount>& grid_px_q4) noexcept
{
    p.xi_theta_q16[0] = 17039u; // 0.26 in Q16
    p.xi_theta_q16[1] = 14418u; // 0.22 in Q16
    p.xi_theta_q16[2] = 12452u; // 0.19 in Q16
    p.xi_theta_q16[3] = kDefaultCentroidThetaQ16; // 2621u

    std::memset(p.lambda_y_q4, 0, sizeof(p.lambda_y_q4));
    std::memset(p.lambda_uv_q4, 0, sizeof(p.lambda_uv_q4));

    for (size_t i = 0; i < kProbeCount; ++i) {
        const uint16_t base_freq_q4 = static_cast<uint16_t>(
            std::clamp<uint32_t>(uint32_t(grid_px_q4[i]) * 32u, 16u, 65535u));

        const uint32_t dy[4] = {
            scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[0]),
            scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[1]),
            scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[2]),
            scale_step_q4(base_freq_q4, kDcStepScaleQ8)
        };
        const uint32_t duv[3] = {
            scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[0]),
            scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[1]),
            scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[2])
        };

        for (size_t c = 0; c < 4u; ++c) {
            const uint32_t d = std::max<uint32_t>(16u, dy[c]);
            p.delta_y_q4[i][c]      = d;
            p.inv_delta_y_q16[i][c] = std::max<uint32_t>(1u, (1048576u + (d >> 1u)) / d);
        }
        for (size_t c = 0; c < 3u; ++c) {
            const uint32_t d = std::max<uint32_t>(16u, duv[c]);
            p.delta_uv_q4[i][c]      = d;
            p.inv_delta_uv_q16[i][c] = std::max<uint32_t>(1u, (1048576u + (d >> 1u)) / d);
        }
        p.delta_uv_q4[i][3]      = 16u;
        p.inv_delta_uv_q16[i][3] = 65536u;

        const double d_freq = 32.0 * (static_cast<double>(grid_px_q4[i]) / 16.0);
        const double lam_y  = 0.085 * d_freq * d_freq;
        const double lam_uv = 0.085 * (1.55 * d_freq) * (1.55 * d_freq);
        p.lambda_y_q4[i >> 2u][i & 3u]  = static_cast<uint32_t>(std::clamp(std::llround(lam_y  * 16.0), 1LL, 0x7FFFFFFFLL));
        p.lambda_uv_q4[i >> 2u][i & 3u] = static_cast<uint32_t>(std::clamp(std::llround(lam_uv * 16.0), 1LL, 0x7FFFFFFFLL));
    }
}

double median_val(std::vector<double> v) noexcept {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

double pct_val(std::vector<double> v, double pct) noexcept {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1u, size_t(std::ceil(pct / 100.0 * double(v.size()))) - (pct > 0.0 ? 1u : 0u));
    return v[idx];
}

uint64_t host_ns_now() noexcept {
    static mach_timebase_info_data_t tb{};
    if (tb.denom == 0u) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

uint64_t ns_to_mach(uint64_t ns) noexcept {
    static mach_timebase_info_data_t tb{};
    if (tb.denom == 0u) mach_timebase_info(&tb);
    return ns * tb.denom / tb.numer;
}

// 1920x1080 `'420f'` IOSurface-backed pixel buffer from a real planar frame or the synthetic aliased pattern.
CVPixelBufferRef create_profile_pixbuf(const UllcMetalProfileFrame* real_frame) {
    constexpr uint32_t W = 1920u, vis_H = 1080u;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey  : @YES
    };
    CVPixelBufferRef pix = nullptr;
    if (CVPixelBufferCreate(kCFAllocatorDefault, W, vis_H, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                            (__bridge CFDictionaryRef)attrs, &pix) != kCVReturnSuccess || !pix) {
        return nullptr;
    }
    CVPixelBufferLockBaseAddress(pix, 0);
    auto* py  = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pix, 0));
    auto* puv = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pix, 1));
    const size_t sy  = CVPixelBufferGetBytesPerRowOfPlane(pix, 0);
    const size_t suv = CVPixelBufferGetBytesPerRowOfPlane(pix, 1);
    const bool use_real = real_frame && real_frame->y && real_frame->cb && real_frame->cr;
    if (use_real) {
        for (uint32_t y = 0; y < vis_H; ++y) {
            std::memcpy(py + y * sy, real_frame->y + size_t(y) * real_frame->y_stride, W);
        }
        for (uint32_t y = 0; y < vis_H / 2u; ++y) {
            const uint8_t* scb = real_frame->cb + size_t(y) * real_frame->uv_stride;
            const uint8_t* scr = real_frame->cr + size_t(y) * real_frame->uv_stride;
            for (uint32_t x = 0; x < W / 2u; ++x) {
                puv[y * suv + x * 2 + 0] = scb[x];
                puv[y * suv + x * 2 + 1] = scr[x];
            }
        }
    } else {
        for (uint32_t y = 0; y < vis_H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                py[y * sy + x] = static_cast<uint8_t>(40 + ((x * 13 + y * 9 + (x ^ y)) % 175));
            }
        }
        for (uint32_t y = 0; y < vis_H / 2u; ++y) {
            for (uint32_t x = 0; x < W / 2u; ++x) {
                puv[y * suv + x * 2 + 0] = static_cast<uint8_t>(112 + ((x + y) & 31));
                puv[y * suv + x * 2 + 1] = static_cast<uint8_t>(140 - ((x ^ y) & 31));
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pix, 0);
    return pix;
}

void unpack_sbs_range(const SbMetaCpu* meta_ptr,
                      const int32_t* quant_ptr,
                      uint32_t sb_begin,
                      uint32_t sb_count,
                      bool high_efficiency,
                      QuantizedSuperblock* dst_sbs) noexcept
{
    for (uint32_t i = 0u; i < sb_count; ++i) {
        const uint32_t sb = sb_begin + i;
        const SbMetaCpu m = meta_ptr[sb];
        QuantizedSuperblock& qsb = dst_sbs[i];
        qsb.mv_diff_qpel[0] = static_cast<int16_t>(m.mv0 & 0xFFFF);
        qsb.mv_diff_qpel[1] = static_cast<int16_t>(m.mv0 >> 16);
        qsb.mv_diff_qpel[2] = static_cast<int16_t>(m.mv1 & 0xFFFF);
        qsb.mv_diff_qpel[3] = static_cast<int16_t>(m.mv1 >> 16);
        const uint32_t flg  = static_cast<uint32_t>(m.flags);
        qsb.is_intra        = ((flg & 1u) != 0u) ? 1u : 0u;
        qsb.ref_slot        = qsb.is_intra ? 0u : static_cast<uint8_t>((flg >> 8u) & 7u);
        if (high_efficiency) {
            const uint8_t aq_cls    = static_cast<uint8_t>((flg >> 16u) & 3u);
            const uint8_t he_planar = (qsb.is_intra != 0u && ((flg & (1u << 18u)) != 0u)) ? 4u : 0u;
            qsb.reserved[0]         = static_cast<uint8_t>(aq_cls | he_planar);
            qsb.reserved[1]         = static_cast<uint8_t>(static_cast<uint32_t>(m.pad) & 0xFFu);
        } else {
            qsb.reserved[0] = 0u;
            qsb.reserved[1] = 0u;
        }
        std::memcpy(qsb.q, quant_ptr + size_t(sb) * 384u, 768u * sizeof(int16_t));
    }
}

} // namespace

struct UllcMetalEncoder::Impl {
    static constexpr uint32_t kProbeStripes     = 32u;
    static constexpr uint32_t kStripeStrideU32  = 16u;
    static constexpr size_t   kProbeWords       = size_t(kProbeStripes) * kStripeStrideU32; // 512 u32 (2 KB)

    id<MTLDevice>               device          = nil;
    id<MTLCommandQueue>         queue           = nil;
    id<MTLLibrary>              library         = nil;
    id<MTLSharedEvent>          b0_shared_event = nil;
    MTLSharedEventListener*     event_listener  = nil;
    dispatch_queue_t            b0_notify_queue = nullptr;
    CVMetalTextureCacheRef      tex_cache       = nullptr;

    id<MTLComputePipelineState> pso_k0_unpack   = nil;
    id<MTLComputePipelineState> pso_k0b_denoise = nil;
    id<MTLComputePipelineState> pso_k1a_pyr     = nil;
    id<MTLComputePipelineState> pso_k1b_coarse  = nil;
    id<MTLComputePipelineState> pso_k2_fine     = nil;
    id<MTLComputePipelineState> pso_k3_obmc     = nil;
    id<MTLComputePipelineState> pso_k4_edct     = nil;
    id<MTLComputePipelineState> pso_k5_probe    = nil;
    id<MTLComputePipelineState> pso_k6_quant    = nil;
    id<MTLComputePipelineState> pso_k7a_recon   = nil;
    id<MTLComputePipelineState> pso_k7b_deb_v   = nil;
    id<MTLComputePipelineState> pso_k7c_deb_h   = nil;
    id<MTLComputePipelineState> pso_k5b_solve   = nil;
    id<MTLBuffer>               buf_solve_params = nil;
    id<MTLBuffer>               buf_rc_state     = nil;   // [0] = GPU Δ*, [1..12] = summed probe bits (R_all, R_U0U1)
    id<MTLBuffer>               buf_delta_lut    = nil;   // (768 - 16 + 1) x 26 u32, built once by the host
    SolveDeltaParamsCpu         solve_tpl{};              // offsets / LUT geometry (per-frame fields patched)
    uint64_t                    delta_check_frames  = 0u;
    uint32_t                    delta_check_max_abs = 0u;
    uint64_t                    delta_check_over1   = 0u;

    // Coherent Apple Silicon Unified Memory buffers (`MTLResourceStorageModeShared`)
    id<MTLBuffer> buf_cur_y         = nil;
    id<MTLBuffer> buf_cur_cb        = nil;
    id<MTLBuffer> buf_cur_cr        = nil;
    id<MTLBuffer> buf_prev_raw_y    = nil;
    id<MTLBuffer> buf_prev_raw_cb   = nil;
    id<MTLBuffer> buf_prev_raw_cr   = nil;
    id<MTLBuffer> buf_slot_y        = nil; // 5 * active_w * active_h contiguous planar bytes per slot
    id<MTLBuffer> buf_slot_cb       = nil; // 5 * (active_w/2) * (active_h/2)
    id<MTLBuffer> buf_slot_cr       = nil;
    id<MTLBuffer> buf_pyr_scratch   = nil;
    id<MTLBuffer> buf_mv_scratch    = nil;
    id<MTLBuffer> buf_sb_meta       = nil;
    id<MTLBuffer> buf_res_packed    = nil;
    id<MTLBuffer> buf_coeff_packed  = nil;
    id<MTLBuffer> buf_probe_stripes = nil;
    id<MTLBuffer> buf_quant_packed  = nil;
    id<MTLBuffer> buf_scratch_y     = nil;
    id<MTLBuffer> buf_scratch_cb    = nil;
    id<MTLBuffer> buf_scratch_cr    = nil;

    id<MTLBuffer> buf_params_cb0    = nil;
    id<MTLBuffer> buf_params_b0     = nil;
    id<MTLBuffer> buf_params_rest   = nil;
    id<MTLBuffer> buf_recon_params  = nil;

    uint32_t max_width              = 0u;
    uint32_t max_aligned_height     = 0u;
    uint32_t max_sb_cols            = 0u;
    uint32_t max_sb_rows            = 0u;
    uint32_t max_total_sb           = 0u;

    uint32_t cur_width              = 1920u;
    uint32_t cur_aligned_height     = 1088u;
    uint32_t cur_visible_height     = 1080u;
    uint32_t cur_total_sb           = 4080u;

    uint16_t prev_delta_q4          = 128u;
    double   ema_gpu_us             = 2500.0;
    bool     auto_q8_hysteresis     = false;
    uint64_t b0_event_counter       = 0ull;
    bool     apple7_supported       = false;
    uint32_t simd_width             = 32u;
    bool     prev_raw_seeded        = false;
    uint32_t prev_raw_w             = 0u;
    uint32_t prev_raw_h             = 0u;
    bool     ready                  = false;

    uint32_t rom_rans_lut[16][4]{};
    uint32_t rom_pos_of_rank[4][4]{};
};

UllcMetalEncoder::UllcMetalEncoder() : impl_(std::make_unique<Impl>()) {}

UllcMetalEncoder::~UllcMetalEncoder() {
    shutdown();
}

void UllcMetalEncoder::shutdown() noexcept {
    if (!impl_) return;
    if (impl_->tex_cache != nullptr) {
        CFRelease(impl_->tex_cache);
        impl_->tex_cache = nullptr;
    }
    impl_->event_listener  = nil;
    impl_->b0_shared_event = nil;
    impl_->b0_notify_queue = nullptr;

    impl_->pso_k0_unpack   = nil;
    impl_->pso_k0b_denoise = nil;
    impl_->pso_k1a_pyr     = nil;
    impl_->pso_k1b_coarse = nil;
    impl_->pso_k2_fine    = nil;
    impl_->pso_k3_obmc    = nil;
    impl_->pso_k4_edct    = nil;
    impl_->pso_k5_probe   = nil;
    impl_->pso_k6_quant   = nil;
    impl_->pso_k7a_recon  = nil;
    impl_->pso_k7b_deb_v  = nil;
    impl_->pso_k7c_deb_h  = nil;
    impl_->pso_k5b_solve  = nil;
    impl_->buf_solve_params = nil;
    impl_->buf_rc_state     = nil;
    impl_->buf_delta_lut    = nil;

    impl_->buf_cur_y         = nil;
    impl_->buf_cur_cb        = nil;
    impl_->buf_cur_cr        = nil;
    impl_->buf_prev_raw_y    = nil;
    impl_->buf_prev_raw_cb   = nil;
    impl_->buf_prev_raw_cr   = nil;
    impl_->buf_slot_y        = nil;
    impl_->buf_slot_cb       = nil;
    impl_->buf_slot_cr       = nil;
    impl_->buf_pyr_scratch   = nil;
    impl_->buf_mv_scratch    = nil;
    impl_->buf_sb_meta       = nil;
    impl_->buf_res_packed    = nil;
    impl_->buf_coeff_packed  = nil;
    impl_->buf_probe_stripes = nil;
    impl_->buf_quant_packed  = nil;
    impl_->buf_scratch_y     = nil;
    impl_->buf_scratch_cb    = nil;
    impl_->buf_scratch_cr    = nil;
    impl_->buf_params_cb0    = nil;
    impl_->buf_params_b0     = nil;
    impl_->buf_params_rest   = nil;
    impl_->buf_recon_params  = nil;

    impl_->library = nil;
    impl_->queue   = nil;
    impl_->device  = nil;
    impl_->ready   = false;
}

bool UllcMetalEncoder::init(uint32_t max_width,
                            uint32_t max_visible_height,
                            const char* metal_source_override_path)
{
    @autoreleasepool {
        shutdown();

        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) return false;

#if TARGET_OS_SIMULATOR
        // Simulator guard (Gate M6 §0.3): avoid assuming physical Apple7 GPU family on x86_64 Simulator
        impl_->apple7_supported = false;
#else
        if (@available(iOS 16.0, macOS 13.0, *)) {
            impl_->apple7_supported = [impl_->device supportsFamily:MTLGPUFamilyApple7];
        }
#endif

        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) { shutdown(); return false; }

        CVReturn cv_rc = CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, impl_->device, nullptr, &impl_->tex_cache);
        if (cv_rc != kCVReturnSuccess || impl_->tex_cache == nullptr) {
            shutdown();
            return false;
        }

        NSError* err = nil;
        NSString* msl_src = nil;
        if (metal_source_override_path != nullptr && metal_source_override_path[0] != '\0') {
            msl_src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_source_override_path]
                                                encoding:NSUTF8StringEncoding
                                                   error:&err];
        } else {
            msl_src = [NSString stringWithUTF8String:kEmbeddedUllcEncoderMsl24];
        }
        if (!msl_src) {
            shutdown();
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion2_4;
        if (@available(iOS 18.0, macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
        impl_->library = [impl_->device newLibraryWithSource:msl_src options:opts error:&err];
        if (!impl_->library) {
            std::fprintf(stderr, "[UllcMetalEncoder] MSL 2.4 compile error: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            shutdown();
            return false;
        }

        auto make_pso = [&](NSString* name, __strong id<MTLComputePipelineState>& out_pso) -> bool {
            id<MTLFunction> fn = [impl_->library newFunctionWithName:name];
            if (!fn) {
                std::fprintf(stderr, "[UllcMetalEncoder] Missing Metal kernel '%s'\n", [name UTF8String]);
                return false;
            }
            NSError* perr = nil;
            out_pso = [impl_->device newComputePipelineStateWithFunction:fn error:&perr];
            if (!out_pso) {
                std::fprintf(stderr, "[UllcMetalEncoder] PSO failed for '%s': %s\n",
                             [name UTF8String], perr ? [[perr localizedDescription] UTF8String] : "unknown");
                return false;
            }
            return true;
        };

        if (!make_pso(@"k0_unpack_420f_to_planar_1088", impl_->pso_k0_unpack) ||
            !make_pso(@"k0b_temporal_clean_planar",     impl_->pso_k0b_denoise) ||
            !make_pso(@"k1a_pyr4_build",                impl_->pso_k1a_pyr) ||
            !make_pso(@"k1b_pyr4_coarse_me",            impl_->pso_k1b_coarse) ||
            !make_pso(@"k2_me_fine",                    impl_->pso_k2_fine) ||
            !make_pso(@"k3_obmc_pred",                  impl_->pso_k3_obmc) ||
            !make_pso(@"k4_edct_only",                  impl_->pso_k4_edct) ||
            !make_pso(@"k5_probe_only",                 impl_->pso_k5_probe) ||
            !make_pso(@"k6_quant_batch",                impl_->pso_k6_quant) ||
            !make_pso(@"k7a_recon_idct_obmc",           impl_->pso_k7a_recon) ||
            !make_pso(@"k7b_deblock_pass_v",            impl_->pso_k7b_deb_v) ||
            !make_pso(@"k7c_deblock_pass_h_commit",     impl_->pso_k7c_deb_h) ||
            !make_pso(@"k5b_solve_delta",               impl_->pso_k5b_solve))
        {
            shutdown();
            return false;
        }

        impl_->simd_width = static_cast<uint32_t>(impl_->pso_k2_fine.threadExecutionWidth);

        dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        impl_->b0_notify_queue = dispatch_queue_create("com.lanvid.ullc.metal.b0", qattr);
        impl_->b0_shared_event = [impl_->device newSharedEvent];
        if (impl_->b0_shared_event && impl_->b0_notify_queue) {
            impl_->event_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:impl_->b0_notify_queue];
        }

        impl_->max_width          = (std::max(64u, max_width) + 31u) & ~31u;
        impl_->max_aligned_height = (std::max(32u, max_visible_height) + 15u) & ~15u;
        impl_->max_sb_cols        = impl_->max_width / 32u;
        impl_->max_sb_rows        = impl_->max_aligned_height / 16u;
        impl_->max_total_sb       = impl_->max_sb_cols * impl_->max_sb_rows;

        impl_->cur_width          = impl_->max_width;
        impl_->cur_aligned_height = impl_->max_aligned_height;
        impl_->cur_visible_height = max_visible_height;
        impl_->cur_total_sb       = impl_->max_total_sb;

        const size_t luma_sz      = size_t(impl_->max_width) * impl_->max_aligned_height;
        const size_t uv_sz        = size_t(impl_->max_width / 2u) * (impl_->max_aligned_height / 2u);
        const size_t pyr_words    = size_t((impl_->max_width / 4u) * (impl_->max_aligned_height / 4u)) / 4u;
        const size_t mv_words     = size_t(impl_->max_total_sb) * 3u;
        const size_t coeff_words  = size_t(impl_->max_total_sb) * 384u;

        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        impl_->buf_cur_y         = [impl_->device newBufferWithLength:luma_sz                          options:sh];
        impl_->buf_cur_cb        = [impl_->device newBufferWithLength:uv_sz                            options:sh];
        impl_->buf_cur_cr        = [impl_->device newBufferWithLength:uv_sz                            options:sh];
        impl_->buf_prev_raw_y    = [impl_->device newBufferWithLength:luma_sz                          options:sh];
        impl_->buf_prev_raw_cb   = [impl_->device newBufferWithLength:uv_sz                            options:sh];
        impl_->buf_prev_raw_cr   = [impl_->device newBufferWithLength:uv_sz                            options:sh];
        impl_->buf_slot_y        = [impl_->device newBufferWithLength:kReferenceSlotCount * luma_sz    options:sh];
        impl_->buf_slot_cb       = [impl_->device newBufferWithLength:kReferenceSlotCount * uv_sz      options:sh];
        impl_->buf_slot_cr       = [impl_->device newBufferWithLength:kReferenceSlotCount * uv_sz      options:sh];
        impl_->buf_pyr_scratch   = [impl_->device newBufferWithLength:2u * pyr_words * sizeof(uint32_t)options:sh];
        impl_->buf_mv_scratch    = [impl_->device newBufferWithLength:mv_words * sizeof(int32_t)       options:sh];
        impl_->buf_sb_meta       = [impl_->device newBufferWithLength:impl_->max_total_sb * sizeof(SbMetaCpu) options:sh];
        impl_->buf_res_packed    = [impl_->device newBufferWithLength:coeff_words * sizeof(int32_t)    options:sh];
        impl_->buf_coeff_packed  = [impl_->device newBufferWithLength:coeff_words * sizeof(int32_t)    options:sh];
        impl_->buf_probe_stripes = [impl_->device newBufferWithLength:Impl::kProbeWords * sizeof(uint32_t) options:sh];
        impl_->buf_quant_packed  = [impl_->device newBufferWithLength:coeff_words * sizeof(int32_t)    options:sh];
        impl_->buf_scratch_y     = [impl_->device newBufferWithLength:luma_sz                          options:sh];
        impl_->buf_scratch_cb    = [impl_->device newBufferWithLength:uv_sz                            options:sh];
        impl_->buf_scratch_cr    = [impl_->device newBufferWithLength:uv_sz                            options:sh];

        impl_->buf_params_cb0    = [impl_->device newBufferWithLength:sizeof(MetalAnalysisParamsCpu)   options:sh];
        impl_->buf_params_b0     = [impl_->device newBufferWithLength:sizeof(MetalAnalysisParamsCpu)   options:sh];
        impl_->buf_params_rest   = [impl_->device newBufferWithLength:sizeof(MetalAnalysisParamsCpu)   options:sh];
        impl_->buf_recon_params  = [impl_->device newBufferWithLength:sizeof(MetalReconParamsCpu)      options:sh];

        impl_->buf_solve_params  = [impl_->device newBufferWithLength:sizeof(SolveDeltaParamsCpu)       options:sh];
        impl_->buf_rc_state      = [impl_->device newBufferWithLength:16u * sizeof(uint32_t)           options:sh];
        impl_->buf_delta_lut     = [impl_->device newBufferWithLength:size_t(kDeltaLutMax - kDeltaLutMin + 1u) *
                                                                       kDeltaLutRow * sizeof(uint32_t) options:sh];
        if (impl_->buf_delta_lut) {
            // Host-built LUT[Δ]: the exact CPU functions, so GPU-solved and CPU-solved frames feed `k6` / `k7`
            // bit-identical words for the same Δ.
            auto* lut = static_cast<uint32_t*>([impl_->buf_delta_lut contents]);
            for (uint32_t d = kDeltaLutMin; d <= kDeltaLutMax; ++d) {
                MetalAnalysisParamsCpu t{};
                std::array<uint16_t, kProbeCount> g{};
                g.fill(uint16_t(d));
                fill_step_tables_from_grid(t, g);
                uint32_t* row = lut + size_t(d - kDeltaLutMin) * kDeltaLutRow;
                size_t k = 0;
                for (int c = 0; c < 4; ++c) row[k++] = t.delta_y_q4[2][c];
                for (int c = 0; c < 4; ++c) row[k++] = t.inv_delta_y_q16[2][c];
                for (int c = 0; c < 4; ++c) row[k++] = t.delta_uv_q4[2][c];
                for (int c = 0; c < 4; ++c) row[k++] = t.inv_delta_uv_q16[2][c];
                row[k++] = t.lambda_y_q4[0][2];
                row[k++] = t.lambda_uv_q4[0][2];
                const uint16_t bf = static_cast<uint16_t>(std::clamp<uint32_t>(d * 32u, 16u, 65535u));
                row[k++] = scale_step_q4(bf, kDcStepScaleQ8);
                row[k++] = scale_step_q4(bf, kLumaLayerScaleQ8[0]);
                row[k++] = scale_step_q4(bf, kLumaLayerScaleQ8[1]);
                row[k++] = scale_step_q4(bf, kLumaLayerScaleQ8[2]);
                row[k++] = scale_step_q4(bf, kChromaLayerScaleQ8[0]);
                row[k++] = scale_step_q4(bf, kChromaLayerScaleQ8[1]);
                row[k++] = scale_step_q4(bf, kChromaLayerScaleQ8[2]);
                row[k++] = d;
            }
            auto& tp = impl_->solve_tpl;
            tp = SolveDeltaParamsCpu{};
            tp.stripes       = Impl::kProbeStripes;
            tp.stripe_stride = Impl::kStripeStrideU32;
            tp.lut_row_words = kDeltaLutRow;
            tp.n_ana         = kDeltaLutAna;
            tp.n_rec         = kDeltaLutRec;
            auto woff = [](size_t byte_off) { return uint32_t(byte_off / sizeof(uint32_t)); };
            using A = MetalAnalysisParamsCpu;
            using R = MetalReconParamsCpu;
            size_t k = 0;
            for (uint32_t c = 0; c < 4u; ++c) tp.ana_off[k++] = woff(offsetof(A, delta_y_q4))       + 2u * 4u + c;
            for (uint32_t c = 0; c < 4u; ++c) tp.ana_off[k++] = woff(offsetof(A, inv_delta_y_q16))  + 2u * 4u + c;
            for (uint32_t c = 0; c < 4u; ++c) tp.ana_off[k++] = woff(offsetof(A, delta_uv_q4))      + 2u * 4u + c;
            for (uint32_t c = 0; c < 4u; ++c) tp.ana_off[k++] = woff(offsetof(A, inv_delta_uv_q16)) + 2u * 4u + c;
            tp.ana_off[k++] = woff(offsetof(A, lambda_y_q4))  + 2u;
            tp.ana_off[k++] = woff(offsetof(A, lambda_uv_q4)) + 2u;
            tp.rec_off[0] = woff(offsetof(R, dy_dc_q4));
            tp.rec_off[1] = woff(offsetof(R, dy_l0_q4));
            tp.rec_off[2] = woff(offsetof(R, dy_l1_q4));
            tp.rec_off[3] = woff(offsetof(R, dy_l2_q4));
            tp.rec_off[4] = woff(offsetof(R, duv_l0_q4));
            tp.rec_off[5] = woff(offsetof(R, duv_l1_q4));
            tp.rec_off[6] = woff(offsetof(R, duv_l2_q4));
            tp.rec_off[7] = woff(offsetof(R, frame_delta_q4));
        }

        if (!impl_->buf_cur_y || !impl_->buf_prev_raw_y || !impl_->buf_slot_y || !impl_->buf_quant_packed ||
            !impl_->buf_recon_params || !impl_->buf_solve_params || !impl_->buf_rc_state || !impl_->buf_delta_lut) {
            shutdown();
            return false;
        }

        build_rans_and_rank_rom(impl_->rom_rans_lut, impl_->rom_pos_of_rank);
        clear_reference_slots();
        impl_->ready = true;
        return true;
    }
}

void UllcMetalEncoder::delta_solver_check(uint64_t& frames, uint32_t& max_abs_diff, uint64_t& over1) const noexcept {
    frames       = impl_ ? impl_->delta_check_frames : 0u;
    max_abs_diff = impl_ ? impl_->delta_check_max_abs : 0u;
    over1        = impl_ ? impl_->delta_check_over1 : 0u;
}

bool UllcMetalEncoder::is_ready() const noexcept {
    return impl_ && impl_->ready;
}

std::string UllcMetalEncoder::device_name() const {
    if (!impl_ || !impl_->device) return "none";
    return [[impl_->device name] UTF8String];
}

uint32_t UllcMetalEncoder::simd_execution_width() const noexcept {
    return impl_ ? impl_->simd_width : 0u;
}

bool UllcMetalEncoder::supports_apple7_family() const noexcept {
    return impl_ && impl_->apple7_supported;
}

double UllcMetalEncoder::ema_gpu_phase_us() const noexcept {
    return impl_ ? impl_->ema_gpu_us : 0.0;
}

uint32_t UllcMetalEncoder::active_width() const noexcept {
    return impl_ ? impl_->cur_width : 0u;
}

uint32_t UllcMetalEncoder::active_aligned_height() const noexcept {
    return impl_ ? impl_->cur_aligned_height : 0u;
}

void UllcMetalEncoder::clear_reference_slots() noexcept {
    if (!impl_ || !impl_->buf_slot_y) return;
    std::memset([impl_->buf_slot_y contents],  128, [impl_->buf_slot_y length]);
    std::memset([impl_->buf_slot_cb contents], 128, [impl_->buf_slot_cb length]);
    std::memset([impl_->buf_slot_cr contents], 128, [impl_->buf_slot_cr length]);
    impl_->prev_raw_seeded = false;
}

bool UllcMetalEncoder::upload_seed_slot_yuv(uint32_t slot,
                                            uint32_t width,
                                            uint32_t visible_height,
                                            const uint8_t* y_plane,
                                            const uint8_t* cb_plane,
                                            const uint8_t* cr_plane,
                                            uint32_t y_stride,
                                            uint32_t uv_stride) noexcept
{
    if (!is_ready() || slot >= kReferenceSlotCount || !y_plane || !cb_plane || !cr_plane) return false;
    const uint32_t W  = (width + 31u) & ~31u;
    const uint32_t H  = (visible_height + 15u) & ~15u;
    const uint32_t CW = W / 2u;
    const uint32_t CH = H / 2u;
    if (W > impl_->max_width || H > impl_->max_aligned_height) return false;

    impl_->cur_width          = W;
    impl_->cur_aligned_height = H;
    impl_->cur_visible_height = visible_height;
    impl_->cur_total_sb       = (W / 32u) * (H / 16u);

    const uint32_t ys  = (y_stride != 0u)  ? y_stride  : W;
    const uint32_t uvs = (uv_stride != 0u) ? uv_stride : CW;

    auto* dst_y  = static_cast<uint8_t*>([impl_->buf_slot_y contents])  + size_t(slot) * W * H;
    auto* dst_cb = static_cast<uint8_t*>([impl_->buf_slot_cb contents]) + size_t(slot) * CW * CH;
    auto* dst_cr = static_cast<uint8_t*>([impl_->buf_slot_cr contents]) + size_t(slot) * CW * CH;

    for (uint32_t r = 0u; r < H; ++r) {
        const uint32_t sr = std::min(r, visible_height - 1u);
        std::memcpy(dst_y + size_t(r) * W, y_plane + size_t(sr) * ys, W);
    }
    const uint32_t vis_ch = std::max(1u, visible_height / 2u);
    for (uint32_t r = 0u; r < CH; ++r) {
        const uint32_t sr = std::min(r, vis_ch - 1u);
        std::memcpy(dst_cb + size_t(r) * CW, cb_plane + size_t(sr) * uvs, CW);
        std::memcpy(dst_cr + size_t(r) * CW, cr_plane + size_t(sr) * uvs, CW);
    }
    return true;
}

bool UllcMetalEncoder::encode_frame(const UllcMetalFrameInput& in,
                                    std::vector<QuantizedSuperblock>& out_frame_sbs,
                                    UllcMetalFrameOutput& out_stats,
                                    bool compute_slot_hash)
{
    @autoreleasepool {
        out_stats = UllcMetalFrameOutput{};
        if (!is_ready()) return false;

        const uint64_t t_wall0 = metal_mono_ns();

        const uint32_t W       = (in.encode_width + 31u) & ~31u;
        const uint32_t vis_H   = in.encode_visible_height;
        const uint32_t H       = (vis_H + 15u) & ~15u;
        const uint32_t CW      = W / 2u;
        const uint32_t CH      = H / 2u;
        const uint32_t sb_cols = W / 32u;
        const uint32_t sb_rows = H / 16u;
        const uint32_t total_sb= sb_cols * sb_rows;
        if (W > impl_->max_width || H > impl_->max_aligned_height || total_sb == 0u) return false;

        impl_->cur_width          = W;
        impl_->cur_aligned_height = H;
        impl_->cur_visible_height = vis_H;
        impl_->cur_total_sb       = total_sb;

        const uint32_t dst_slot = in.dst_slot % kReferenceSlotCount;
        const uint32_t ref_slot = in.ref_slot % kReferenceSlotCount;

        // Bind zero-copy IOSurface `'420f'` textures if provided, else copy planar input into `buf_cur_*`
        CVMetalTextureRef cv_tex_y    = nullptr;
        CVMetalTextureRef cv_tex_cbcr = nullptr;
        id<MTLTexture>    mtl_tex_y   = nil;
        id<MTLTexture>    mtl_tex_uv  = nil;
        uint32_t          src_w       = W;
        uint32_t          src_h       = vis_H;

        if (in.cv_pixel_buffer_420f != nullptr) {
            CVPixelBufferRef pix = static_cast<CVPixelBufferRef>(in.cv_pixel_buffer_420f);
            src_w = static_cast<uint32_t>(CVPixelBufferGetWidthOfPlane(pix, 0));
            src_h = static_cast<uint32_t>(CVPixelBufferGetHeightOfPlane(pix, 0));
            const CVReturn r0 = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault, impl_->tex_cache, pix, nullptr,
                MTLPixelFormatR8Uint, src_w, src_h, 0, &cv_tex_y);
            const CVReturn r1 = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault, impl_->tex_cache, pix, nullptr,
                MTLPixelFormatRG8Uint, src_w / 2u, src_h / 2u, 1, &cv_tex_cbcr);
            if (r0 != kCVReturnSuccess || r1 != kCVReturnSuccess || !cv_tex_y || !cv_tex_cbcr) {
                if (cv_tex_y) CFRelease(cv_tex_y);
                if (cv_tex_cbcr) CFRelease(cv_tex_cbcr);
                return false;
            }
            mtl_tex_y  = CVMetalTextureGetTexture(cv_tex_y);
            mtl_tex_uv = CVMetalTextureGetTexture(cv_tex_cbcr);
        } else if (in.planar_y && in.planar_cb && in.planar_cr) {
            const uint32_t ys  = (in.src_y_stride != 0u)  ? in.src_y_stride  : W;
            const uint32_t uvs = (in.src_uv_stride != 0u) ? in.src_uv_stride : CW;
            auto* cy  = static_cast<uint8_t*>([impl_->buf_cur_y contents]);
            auto* ccb = static_cast<uint8_t*>([impl_->buf_cur_cb contents]);
            auto* ccr = static_cast<uint8_t*>([impl_->buf_cur_cr contents]);
            for (uint32_t r = 0u; r < H; ++r) {
                const uint32_t sr = std::min(r, vis_H - 1u);
                std::memcpy(cy + size_t(r) * W, in.planar_y + size_t(sr) * ys, W);
            }
            const uint32_t vis_ch = std::max(1u, vis_H / 2u);
            for (uint32_t r = 0u; r < CH; ++r) {
                const uint32_t sr = std::min(r, vis_ch - 1u);
                std::memcpy(ccb + size_t(r) * CW, in.planar_cb + size_t(sr) * uvs, CW);
                std::memcpy(ccr + size_t(r) * CW, in.planar_cr + size_t(sr) * uvs, CW);
            }
        } else {
            return false;
        }

        // GPU tachometer thermal hysteresis (`1/4` 1020 WG <-> `1/8` 510 WG)
        if (in.force_thermal_q8_probe || impl_->ema_gpu_us > 5500.0) {
            impl_->auto_q8_hysteresis = true;
        } else if (!in.force_thermal_q8_probe && impl_->ema_gpu_us < 4200.0) {
            impl_->auto_q8_hysteresis = false;
        }

        uint32_t sub_shift = 0u;
        uint32_t probe_wgs = total_sb;
        if (total_sb >= 4080u && sb_cols == 60u) {
            sub_shift = impl_->auto_q8_hysteresis ? 3u : 2u;
            probe_wgs = total_sb >> sub_shift; // 1020 WG (1/4) or 510 WG (1/8)
        }

        uint16_t seed_delta = (in.fixed_delta_q4 != 0u) ? in.fixed_delta_q4 : impl_->prev_delta_q4;
        if (in.is_anchor_frame && in.fixed_delta_q4 == 0u) {
            seed_delta = std::max<uint16_t>(seed_delta, 144u);
        }
        auto probe_grid = build_delta_probe_grid_q4(seed_delta);

        auto* p_cb0 = static_cast<MetalAnalysisParamsCpu*>([impl_->buf_params_cb0 contents]);
        std::memset(p_cb0, 0, sizeof(MetalAnalysisParamsCpu));
        p_cb0->width           = W;
        p_cb0->height          = H;
        p_cb0->visible_height  = vis_H;
        p_cb0->src_width       = src_w;
        p_cb0->src_height      = src_h;
        p_cb0->sb_cols         = sb_cols;
        p_cb0->sb_rows         = sb_rows;
        p_cb0->total_sb        = total_sb;
        p_cb0->ref_slot        = ref_slot;
        p_cb0->dst_slot        = dst_slot;
        p_cb0->is_anchor_frame = in.is_anchor_frame ? 1u : 0u;
        p_cb0->gmc_identity    = 1u;
        p_cb0->intra_row_begin = in.intra_row_begin;
        p_cb0->intra_row_end   = in.intra_row_end;
        p_cb0->batch_height_px = (in.batch_height_px > 0) ? in.batch_height_px : ((vis_H <= 720u) ? 96 : 144);
        p_cb0->bit_depth       = 8u;
        const bool denoise_seed = !impl_->prev_raw_seeded || (impl_->prev_raw_w != W) || (impl_->prev_raw_h != H);
        p_cb0->probe_ctrl      = 31u | (sub_shift << 8u) | ((in.frame_id & 3u) << 16u);
        p_cb0->pad0            = (in.high_efficiency ? 1u : 0u)
                               | (in.ref_excludes_l2 ? 2u : 0u)
                               | (denoise_seed       ? 4u : 0u);
        std::memcpy(p_cb0->rans_lut,    impl_->rom_rans_lut,    sizeof(impl_->rom_rans_lut));
        std::memcpy(p_cb0->pos_of_rank, impl_->rom_pos_of_rank, sizeof(impl_->rom_pos_of_rank));
        fill_step_tables_from_grid(*p_cb0, probe_grid);
        for (size_t b = 0; b < 8u; ++b) {
            p_cb0->batch_seed_px[b][0] = in.batch_seed_dx_px[b];
            p_cb0->batch_seed_px[b][1] = in.batch_seed_dy_px[b];
        }

        // Clear 2 KB probe stripes directly in coherent Unified Memory (< 0.1 us on CPU!)
        std::memset([impl_->buf_probe_stripes contents], 0, Impl::kProbeWords * sizeof(uint32_t));

        // Pre-fill `cb1a` / `cb1b` parameters BEFORE `cb0` is committed. Every Δ-independent word is final here;
        // the Δ-dependent words (grid index 2 steps / lambdas, recon steps) are overwritten on the GPU by
        // `k5b_solve_delta` from LUT[Δ*], so the CPU never waits for `cb0` inside the frame.
        const uint32_t batch_h_px   = static_cast<uint32_t>(p_cb0->batch_height_px);
        const uint32_t batch0_rows  = std::max(1u, batch_h_px / 16u);
        const uint32_t batch0_sbs   = std::min(total_sb, batch0_rows * sb_cols); // 540 @ 1080p, 240 @ 720p
        const uint32_t rest_sbs     = total_sb - batch0_sbs;

        auto* p_b0   = static_cast<MetalAnalysisParamsCpu*>([impl_->buf_params_b0 contents]);
        auto* p_rest = static_cast<MetalAnalysisParamsCpu*>([impl_->buf_params_rest contents]);
        *p_b0 = *p_cb0;
        fill_step_tables_from_grid(*p_b0, probe_grid);
        p_b0->quant_sb_offset = 0u;
        p_b0->quant_sb_count  = batch0_sbs;

        *p_rest = *p_b0;
        p_rest->quant_sb_offset = batch0_sbs;
        p_rest->quant_sb_count  = rest_sbs;

        const uint16_t base_freq_q4 = static_cast<uint16_t>(
            std::clamp<uint32_t>(uint32_t(probe_grid[2]) * 32u, 16u, 65535u));
        auto* p_rec = static_cast<MetalReconParamsCpu*>([impl_->buf_recon_params contents]);
        std::memset(p_rec, 0, sizeof(MetalReconParamsCpu));
        p_rec->width           = W;
        p_rec->height          = H;
        p_rec->visible_height  = vis_H;
        p_rec->sb_cols         = sb_cols;
        p_rec->sb_rows         = sb_rows;
        p_rec->cur_slot        = dst_slot;
        p_rec->fallback_slot   = ref_slot;
        p_rec->theta_q16       = kDefaultCentroidThetaQ16;
        p_rec->dy_dc_q4        = scale_step_q4(base_freq_q4, kDcStepScaleQ8);
        p_rec->dy_l0_q4        = scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[0]);
        p_rec->dy_l1_q4        = scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[1]);
        p_rec->dy_l2_q4        = scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[2]);
        p_rec->duv_l0_q4       = scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[0]);
        p_rec->duv_l1_q4       = scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[1]);
        p_rec->duv_l2_q4       = scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[2]);
        p_rec->frame_delta_q4  = probe_grid[2];
        p_rec->batch_height_px = int32_t(batch_h_px);
        p_rec->eff_y_clean     = in.eff_y_clean;
        p_rec->ref_excludes_l2 = in.ref_excludes_l2 ? 1u : 0u;
        p_rec->use_single_step = 2u | (in.high_efficiency ? 4u : 0u); // Bit 1 (`2u`): cached 8-bit `pred`; Bit 2 (`4u`): "LU13" HE!
        std::memcpy(p_rec->pos_of_rank, impl_->rom_pos_of_rank, sizeof(impl_->rom_pos_of_rank));


        auto* p_solve = static_cast<SolveDeltaParamsCpu*>([impl_->buf_solve_params contents]);
        *p_solve = impl_->solve_tpl;
        for (size_t i = 0; i < kProbeCount; ++i) p_solve->probe_q4[i] = probe_grid[i];
        p_solve->target_total_bits    = static_cast<uint32_t>(std::max(10000.0, double(in.target_frame_bytes) * 8.0 * 0.82));
        p_solve->target_reliable_bits = static_cast<uint32_t>(double(p_solve->target_total_bits) * 0.72);
        p_solve->ref_excludes_l2      = in.ref_excludes_l2 ? 1u : 0u;
        p_solve->fixed_delta_q4       = in.fixed_delta_q4;
        auto* rc_state = static_cast<uint32_t*>([impl_->buf_rc_state contents]);
        rc_state[0] = 0u;

        // ======================================================================
        // Command Buffer `cb0`: ONE compute encoder `k0` -> `k1a/k1b` -> `k2` -> `k3` -> `k4` -> `k5`
        //   (concurrent dispatch type + explicit `MTLBarrierScopeBuffers` barrier between dependent passes)
        // ======================================================================
        id<MTLCommandBuffer> cb0 = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        if (mtl_tex_y != nil && mtl_tex_uv != nil) {
            [enc0 setComputePipelineState:impl_->pso_k0_unpack];
            [enc0 setTexture:mtl_tex_y  atIndex:0];
            [enc0 setTexture:mtl_tex_uv atIndex:1];
            [enc0 setBuffer:impl_->buf_cur_y      offset:0 atIndex:0];
            [enc0 setBuffer:impl_->buf_cur_cb     offset:0 atIndex:1];
            [enc0 setBuffer:impl_->buf_cur_cr     offset:0 atIndex:2];
            [enc0 setBuffer:impl_->buf_params_cb0 offset:0 atIndex:3];
            const uint32_t words_w = W >> 2u;
            [enc0 dispatchThreadgroups:MTLSizeMake((words_w + 15u) / 16u, (H + 15u) / 16u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }

        if (in.temporal_denoise) {
            if (mtl_tex_y != nil && mtl_tex_uv != nil) {
                [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc0 setComputePipelineState:impl_->pso_k0b_denoise];
            [enc0 setBuffer:impl_->buf_cur_y       offset:0 atIndex:0];
            [enc0 setBuffer:impl_->buf_cur_cb      offset:0 atIndex:1];
            [enc0 setBuffer:impl_->buf_cur_cr      offset:0 atIndex:2];
            [enc0 setBuffer:impl_->buf_prev_raw_y  offset:0 atIndex:3];
            [enc0 setBuffer:impl_->buf_prev_raw_cb offset:0 atIndex:4];
            [enc0 setBuffer:impl_->buf_prev_raw_cr offset:0 atIndex:5];
            [enc0 setBuffer:impl_->buf_params_cb0  offset:0 atIndex:6];
            const uint32_t luma_words = (W * H) >> 2u;
            const uint32_t tot_words  = luma_words + (luma_words >> 1u);
            [enc0 dispatchThreadgroups:MTLSizeMake((tot_words + 63u) / 64u, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            impl_->prev_raw_seeded = true;
            impl_->prev_raw_w      = W;
            impl_->prev_raw_h      = H;
        }

        if (!in.is_anchor_frame) {
            const uint32_t pyr_words = ((W >> 2u) * (H >> 2u)) >> 2u;
            [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc0 setComputePipelineState:impl_->pso_k1a_pyr];
            [enc0 setBuffer:impl_->buf_cur_y       offset:0 atIndex:0];
            [enc0 setBuffer:impl_->buf_slot_y      offset:0 atIndex:1];
            [enc0 setBuffer:impl_->buf_pyr_scratch offset:0 atIndex:2];
            [enc0 setBuffer:impl_->buf_params_cb0  offset:0 atIndex:3];
            [enc0 dispatchThreadgroups:MTLSizeMake((pyr_words + 63u) / 64u, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc0 setComputePipelineState:impl_->pso_k1b_coarse];
            [enc0 setBuffer:impl_->buf_pyr_scratch offset:0 atIndex:0];
            [enc0 setBuffer:impl_->buf_mv_scratch  offset:0 atIndex:1];
            [enc0 setBuffer:impl_->buf_params_cb0  offset:0 atIndex:2];
            [enc0 dispatchThreadgroups:MTLSizeMake((total_sb + 3u) / 4u, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }

        [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc0 setComputePipelineState:impl_->pso_k2_fine];
        [enc0 setBuffer:impl_->buf_cur_y      offset:0 atIndex:0];
        [enc0 setBuffer:impl_->buf_slot_y     offset:0 atIndex:1];
        [enc0 setBuffer:impl_->buf_mv_scratch offset:0 atIndex:2];
        [enc0 setBuffer:impl_->buf_sb_meta    offset:0 atIndex:3];
        [enc0 setBuffer:impl_->buf_params_cb0 offset:0 atIndex:4];
        [enc0 setBuffer:impl_->buf_cur_cb     offset:0 atIndex:5];
        [enc0 setBuffer:impl_->buf_cur_cr     offset:0 atIndex:6];
        [enc0 setBuffer:impl_->buf_slot_cb    offset:0 atIndex:7];
        [enc0 setBuffer:impl_->buf_slot_cr    offset:0 atIndex:8];
        [enc0 dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc0 setComputePipelineState:impl_->pso_k3_obmc];
        [enc0 setBuffer:impl_->buf_cur_y      offset:0 atIndex:0];
        [enc0 setBuffer:impl_->buf_cur_cb     offset:0 atIndex:1];
        [enc0 setBuffer:impl_->buf_cur_cr     offset:0 atIndex:2];
        [enc0 setBuffer:impl_->buf_slot_y     offset:0 atIndex:3];
        [enc0 setBuffer:impl_->buf_slot_cb    offset:0 atIndex:4];
        [enc0 setBuffer:impl_->buf_slot_cr    offset:0 atIndex:5];
        [enc0 setBuffer:impl_->buf_mv_scratch offset:0 atIndex:6];
        [enc0 setBuffer:impl_->buf_sb_meta    offset:0 atIndex:7];
        [enc0 setBuffer:impl_->buf_res_packed offset:0 atIndex:8];
        [enc0 setBuffer:impl_->buf_scratch_y  offset:0 atIndex:9];
        [enc0 setBuffer:impl_->buf_scratch_cb offset:0 atIndex:10];
        [enc0 setBuffer:impl_->buf_scratch_cr offset:0 atIndex:11];
        [enc0 setBuffer:impl_->buf_params_cb0 offset:0 atIndex:12];
        [enc0 dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc0 setComputePipelineState:impl_->pso_k4_edct];
        [enc0 setBuffer:impl_->buf_res_packed   offset:0 atIndex:0];
        [enc0 setBuffer:impl_->buf_coeff_packed offset:0 atIndex:1];
        [enc0 setBuffer:impl_->buf_params_cb0   offset:0 atIndex:2];
        [enc0 dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc0 setComputePipelineState:impl_->pso_k5_probe];
        [enc0 setBuffer:impl_->buf_coeff_packed  offset:0 atIndex:0];
        [enc0 setBuffer:impl_->buf_probe_stripes offset:0 atIndex:1];
        [enc0 setBuffer:impl_->buf_params_cb0    offset:0 atIndex:2];
        [enc0 dispatchThreadgroups:MTLSizeMake(probe_wgs, 1u, 1u)
             threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        // `k5b`: GPU-resident Δ* solve -> LUT[Δ*] words into `params_b0` / `params_rest` / `recon_params`.
        [enc0 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc0 setComputePipelineState:impl_->pso_k5b_solve];
        [enc0 setBuffer:impl_->buf_probe_stripes offset:0 atIndex:0];
        [enc0 setBuffer:impl_->buf_solve_params  offset:0 atIndex:1];
        [enc0 setBuffer:impl_->buf_delta_lut     offset:0 atIndex:2];
        [enc0 setBuffer:impl_->buf_params_b0     offset:0 atIndex:3];
        [enc0 setBuffer:impl_->buf_params_rest   offset:0 atIndex:4];
        [enc0 setBuffer:impl_->buf_recon_params  offset:0 atIndex:5];
        [enc0 setBuffer:impl_->buf_rc_state      offset:0 atIndex:6];
        [enc0 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        [enc0 endEncoding];
        [cb0 commit];   // no wait: `cb1a` / `cb1b` follow in the same burst (0 us CPU round-trip inside the frame)

        const volatile uint32_t* rc_ptr = static_cast<const volatile uint32_t*>([impl_->buf_rc_state contents]);

        out_frame_sbs.resize(total_sb);
        const auto* meta_ptr  = static_cast<const SbMetaCpu*>([impl_->buf_sb_meta contents]);
        const auto* quant_ptr = static_cast<const int32_t*>([impl_->buf_quant_packed contents]);

        // ======================================================================
        // Gate M6.2 subframe execution: 2 command buffers committed back-to-back
        //   - `cb1a`: `k6` Batch 0 (540 WGs) -> `MTLSharedEvent` value `2n - 1` ->
        //     `QOS_CLASS_USER_INTERACTIVE` listener wakes NEON `rans4` for Batch 0 immediately.
        //   - `cb1b`: ONE command buffer `k6` Batches 1..7 -> `k7a` -> `k7b` -> `k7c` (concurrent dispatch type,
        //     explicit `MTLBarrierScopeBuffers` barriers between `k7a`, `k7b`, `k7c`). The encoder is split exactly
        //     once after `k6` to signal event value `2n` (events cannot be signalled inside an encoder), so the
        //     unpack + 3-thread NEON `rans4` of Batches 1..7 overlap `k7a..k7c` on the GPU instead of waiting for
        //     the reference-slot reconstruction. (Without a shared event: one encoder + barrier, wait for `cb1b`.)
        // ======================================================================
        id<MTLCommandBuffer> cb1a = [impl_->queue commandBuffer];
        id<MTLCommandBuffer> cb1b = [impl_->queue commandBuffer];
        const bool has_event = (impl_->b0_shared_event != nil) && (impl_->event_listener != nil);

        {
            id<MTLComputeCommandEncoder> enc1a = [cb1a computeCommandEncoder];
            [enc1a setComputePipelineState:impl_->pso_k6_quant];
            [enc1a setBuffer:impl_->buf_coeff_packed offset:0 atIndex:0];
            [enc1a setBuffer:impl_->buf_quant_packed offset:0 atIndex:1];
            [enc1a setBuffer:impl_->buf_params_b0    offset:0 atIndex:2];
            [enc1a setBuffer:impl_->buf_cur_y        offset:0 atIndex:3];
            [enc1a setBuffer:impl_->buf_sb_meta      offset:0 atIndex:4];
            [enc1a setBuffer:impl_->buf_rc_state     offset:0 atIndex:5];
            [enc1a dispatchThreadgroups:MTLSizeMake(batch0_sbs, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc1a endEncoding];
        }

        const uint64_t b0_sig_val   = impl_->b0_event_counter + 1u;
        const uint64_t rest_sig_val = impl_->b0_event_counter + 2u;
        impl_->b0_event_counter += 2u;
        if (has_event) {
            [cb1a encodeSignalEvent:impl_->b0_shared_event value:b0_sig_val];
        }

        std::atomic<uint64_t> b0_ready_ns{0ull};
        std::atomic<bool>     b0_unpacked_done{false};
        dispatch_semaphore_t  b0_cb_sem = nullptr;
        auto* p_b0_ready_ns      = &b0_ready_ns;
        auto* p_b0_unpacked_done = &b0_unpacked_done;

        const bool he_flag = in.high_efficiency;
        if (in.on_batch0_ready) {
            b0_cb_sem = dispatch_semaphore_create(0);
            QuantizedSuperblock* sbs_base = out_frame_sbs.data();
            const auto* p_user_cb = &in.on_batch0_ready;
            auto fire_b0 = [=]() {
                if (p_b0_unpacked_done->exchange(true, std::memory_order_acq_rel)) return;
                p_b0_ready_ns->store(metal_mono_ns(), std::memory_order_release);
                unpack_sbs_range(meta_ptr, quant_ptr, 0u, batch0_sbs, he_flag, sbs_base);
                (*p_user_cb)(std::span<const QuantizedSuperblock>(sbs_base, batch0_sbs), uint16_t(rc_ptr[0]));
                dispatch_semaphore_signal(b0_cb_sem);
            };
            if (has_event) {
                [impl_->b0_shared_event notifyListener:impl_->event_listener
                                               atValue:b0_sig_val
                                                 block:^(id<MTLSharedEvent>, uint64_t) {
                                                     fire_b0();
                                                 }];
            } else {
                [cb1a addCompletedHandler:^(id<MTLCommandBuffer>) {
                    fire_b0();
                }];
            }
        } else {
            [cb1a addCompletedHandler:^(id<MTLCommandBuffer>) {
                p_b0_ready_ns->store(metal_mono_ns(), std::memory_order_release);
            }];
        }

        // Always split when the event exists: even without a consumer, the CPU unpack of Batches 1..7 (~130 us on
        // M1 Pro) then overlaps `k7` instead of trailing it (single-encoder `cb1b` measured +140 us wall).
        const bool           split_rest = has_event;
        dispatch_semaphore_t rest_sem   = split_rest ? dispatch_semaphore_create(0) : nullptr;
        {
            id<MTLComputeCommandEncoder> enc1b = [cb1b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (rest_sbs > 0u) {
                [enc1b setComputePipelineState:impl_->pso_k6_quant];
                [enc1b setBuffer:impl_->buf_coeff_packed offset:0 atIndex:0];
                [enc1b setBuffer:impl_->buf_quant_packed offset:0 atIndex:1];
                [enc1b setBuffer:impl_->buf_params_rest  offset:0 atIndex:2];
                [enc1b setBuffer:impl_->buf_cur_y        offset:0 atIndex:3];
                [enc1b setBuffer:impl_->buf_sb_meta      offset:0 atIndex:4];
                [enc1b setBuffer:impl_->buf_rc_state     offset:0 atIndex:5];
                [enc1b dispatchThreadgroups:MTLSizeMake(rest_sbs, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
            if (split_rest) {
                [enc1b endEncoding];
                [cb1b encodeSignalEvent:impl_->b0_shared_event value:rest_sig_val];
                dispatch_semaphore_t sem = rest_sem;
                [impl_->b0_shared_event notifyListener:impl_->event_listener
                                               atValue:rest_sig_val
                                                 block:^(id<MTLSharedEvent>, uint64_t) {
                                                     dispatch_semaphore_signal(sem);
                                                 }];
                enc1b = [cb1b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else {
                [enc1b memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // Pass 1: Dequant + Col->Row IDCT + cached 8-bit ExactOBMC -> `scratch_y/cb/cr`
            [enc1b setComputePipelineState:impl_->pso_k7a_recon];
            [enc1b setBuffer:impl_->buf_quant_packed offset:0 atIndex:0];
            [enc1b setBuffer:impl_->buf_sb_meta      offset:0 atIndex:1];
            [enc1b setBuffer:impl_->buf_slot_y       offset:0 atIndex:2];
            [enc1b setBuffer:impl_->buf_slot_cb      offset:0 atIndex:3];
            [enc1b setBuffer:impl_->buf_slot_cr      offset:0 atIndex:4];
            [enc1b setBuffer:impl_->buf_scratch_y    offset:0 atIndex:5];
            [enc1b setBuffer:impl_->buf_scratch_cb   offset:0 atIndex:6];
            [enc1b setBuffer:impl_->buf_scratch_cr   offset:0 atIndex:7];
            [enc1b setBuffer:impl_->buf_recon_params offset:0 atIndex:8];
            [enc1b dispatchThreadgroups:MTLSizeMake(sb_cols, sb_rows, 1u)
                  threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            // Pass 2 (strictly FIRST deblock): Vertical 8x8 edges `x = 8, 16, ..., W - 8`
            [enc1b memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc1b setComputePipelineState:impl_->pso_k7b_deb_v];
            [enc1b setBuffer:impl_->buf_sb_meta      offset:0 atIndex:0];
            [enc1b setBuffer:impl_->buf_scratch_y    offset:0 atIndex:1];
            [enc1b setBuffer:impl_->buf_recon_params offset:0 atIndex:2];
            [enc1b dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, (W / 8u) - 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            // Pass 3 (strictly SECOND deblock + commit): Horizontal 8x8 edges `y = 8, 16, ..., H - 8` -> `SlotBank[dst_slot]`
            [enc1b memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc1b setComputePipelineState:impl_->pso_k7c_deb_h];
            [enc1b setBuffer:impl_->buf_sb_meta      offset:0 atIndex:0];
            [enc1b setBuffer:impl_->buf_scratch_y    offset:0 atIndex:1];
            [enc1b setBuffer:impl_->buf_scratch_cb   offset:0 atIndex:2];
            [enc1b setBuffer:impl_->buf_scratch_cr   offset:0 atIndex:3];
            [enc1b setBuffer:impl_->buf_slot_y       offset:0 atIndex:4];
            [enc1b setBuffer:impl_->buf_slot_cb      offset:0 atIndex:5];
            [enc1b setBuffer:impl_->buf_slot_cr      offset:0 atIndex:6];
            [enc1b setBuffer:impl_->buf_recon_params offset:0 atIndex:7];
            [enc1b dispatchThreadgroups:MTLSizeMake((W + 63u) / 64u, (H / 8u) - 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc1b endEncoding];
        }

        // Commit `cb1a` and `cb1b` back-to-back into the single hardware queue (0 us GPU idle gap!)
        [cb1a commit];
        [cb1b commit];

        [cb1a waitUntilCompleted];
        const uint16_t solved_delta_q4 = static_cast<uint16_t>(rc_ptr[0]);
        impl_->prev_delta_q4 = solved_delta_q4;
        uint16_t cpu_delta_q4 = solved_delta_q4;
        if (in.fixed_delta_q4 == 0u) {
            // Control check: the CPU reference solver on the very same GPU-summed probe bits.
            std::array<uint32_t, kProbeCount> all_b{}, u01_b{};
            for (size_t i = 0; i < kProbeCount; ++i) {
                all_b[i] = rc_ptr[1u + i];
                u01_b[i] = rc_ptr[7u + i];
            }
            const uint32_t tt = static_cast<uint32_t>(std::max(10000.0, double(in.target_frame_bytes) * 8.0 * 0.82));
            const uint32_t tr = static_cast<uint32_t>(double(tt) * 0.72);
            const auto dual = solve_frame_delta_nonref_aware_q4(probe_grid, all_b, u01_b, tr, tt, in.ref_excludes_l2);
            cpu_delta_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(dual.delta_q4, 16u, 768u));
            const uint32_t diff = uint32_t(std::abs(int(cpu_delta_q4) - int(solved_delta_q4)));
            ++impl_->delta_check_frames;
            impl_->delta_check_max_abs = std::max(impl_->delta_check_max_abs, diff);
            if (diff > 1u) ++impl_->delta_check_over1;
        }
        if (!in.on_batch0_ready) {
            unpack_sbs_range(meta_ptr, quant_ptr, 0u, batch0_sbs, he_flag, out_frame_sbs.data());
        } else if (b0_cb_sem != nullptr) {
            dispatch_semaphore_wait(b0_cb_sem, DISPATCH_TIME_FOREVER);
        }

        if (split_rest) {
            dispatch_semaphore_wait(rest_sem, DISPATCH_TIME_FOREVER);   // `k6` Batches 1..7 done, `k7` still running
        } else {
            [cb1b waitUntilCompleted];
        }
        if (rest_sbs > 0u) {
            unpack_sbs_range(meta_ptr, quant_ptr, batch0_sbs, rest_sbs, he_flag, out_frame_sbs.data() + batch0_sbs);
        }
        // Run 3-thread NEON `rans4` + UDP dispatch of Batches 1..7 on CPU in parallel while `k7a..k7c` finish on GPU!
        if (in.on_rest_ready) {
            in.on_rest_ready(std::span<const QuantizedSuperblock>(out_frame_sbs.data(), total_sb), solved_delta_q4);
        }

        [cb1b waitUntilCompleted];
        if (cv_tex_y) CFRelease(cv_tex_y);
        if (cv_tex_cbcr) CFRelease(cv_tex_cbcr);

        const uint64_t t_wall1 = metal_mono_ns();
        const uint64_t b0_ns   = b0_ready_ns.load(std::memory_order_acquire);

        // Public Apple GPU hardware tachometer (`GPUEndTime - GPUStartTime`, zero root/private SPI!)
        const double cb0_us  = (cb0.GPUEndTime  > cb0.GPUStartTime)  ? ((cb0.GPUEndTime  - cb0.GPUStartTime)  * 1e6) : 0.0;
        const double cb1a_us = (cb1a.GPUEndTime > cb1a.GPUStartTime) ? ((cb1a.GPUEndTime - cb1a.GPUStartTime) * 1e6) : 0.0;
        const double cb1b_us = (cb1b.GPUEndTime > cb1b.GPUStartTime) ? ((cb1b.GPUEndTime - cb1b.GPUStartTime) * 1e6) : 0.0;
        const double tot_gpu = cb0_us + cb1a_us + cb1b_us;
        if (tot_gpu > 10.0) {
            impl_->ema_gpu_us = 0.85 * impl_->ema_gpu_us + 0.15 * tot_gpu;
        }

        out_stats.ok                     = (cb0.status  == MTLCommandBufferStatusCompleted &&
                                            cb1a.status == MTLCommandBufferStatusCompleted &&
                                            cb1b.status == MTLCommandBufferStatusCompleted);
        out_stats.solved_delta_q4        = solved_delta_q4;
        out_stats.probe_sub_shift        = sub_shift;
        out_stats.auto_thermal_throttled = impl_->auto_q8_hysteresis;
        out_stats.cb0_gpu_us             = cb0_us;
        out_stats.cb1a_gpu_us            = cb1a_us;
        out_stats.cb1b_gpu_us            = cb1b_us;
        out_stats.cpu_check_delta_q4     = cpu_delta_q4;
        out_stats.gpu_span_us            = (cb1b.GPUEndTime > cb0.GPUStartTime) ? ((cb1b.GPUEndTime - cb0.GPUStartTime) * 1e6) : 0.0;
        out_stats.total_gpu_us           = tot_gpu;
        out_stats.batch0_ready_wall_us   = (b0_ns > t_wall0) ? (double(b0_ns - t_wall0) * 1e-3) : (double(t_wall1 - t_wall0) * 1e-3);
        out_stats.total_wall_us          = double(t_wall1 - t_wall0) * 1e-3;
        if (compute_slot_hash) {
            out_stats.dst_slot_fnv1a64 = compute_slot_fnv1a64(dst_slot);
        }
        return out_stats.ok;
    }
}

std::span<const uint8_t> UllcMetalEncoder::slot_luma_bytes(uint32_t slot) const noexcept {
    if (!is_ready() || slot >= kReferenceSlotCount) return {};
    const size_t sz = size_t(impl_->cur_width) * impl_->cur_aligned_height;
    const auto* base = static_cast<const uint8_t*>([impl_->buf_slot_y contents]);
    return {base + size_t(slot) * sz, sz};
}

std::span<const uint8_t> UllcMetalEncoder::slot_cb_bytes(uint32_t slot) const noexcept {
    if (!is_ready() || slot >= kReferenceSlotCount) return {};
    const size_t sz = size_t(impl_->cur_width / 2u) * (impl_->cur_aligned_height / 2u);
    const auto* base = static_cast<const uint8_t*>([impl_->buf_slot_cb contents]);
    return {base + size_t(slot) * sz, sz};
}

std::span<const uint8_t> UllcMetalEncoder::slot_cr_bytes(uint32_t slot) const noexcept {
    if (!is_ready() || slot >= kReferenceSlotCount) return {};
    const size_t sz = size_t(impl_->cur_width / 2u) * (impl_->cur_aligned_height / 2u);
    const auto* base = static_cast<const uint8_t*>([impl_->buf_slot_cr contents]);
    return {base + size_t(slot) * sz, sz};
}

uint64_t UllcMetalEncoder::compute_slot_fnv1a64(uint32_t slot) const noexcept {
    return ReferenceSlotBank::fnv1a_hash64(slot_luma_bytes(slot));
}

std::span<const int32_t> UllcMetalEncoder::last_residual_packed() const noexcept {
    if (!is_ready()) return {};
    return {static_cast<const int32_t*>([impl_->buf_res_packed contents]), size_t(impl_->cur_total_sb) * 384u};
}

std::span<const int32_t> UllcMetalEncoder::last_coeff_packed() const noexcept {
    if (!is_ready()) return {};
    return {static_cast<const int32_t*>([impl_->buf_coeff_packed contents]), size_t(impl_->cur_total_sb) * 384u};
}

std::span<const int32_t> UllcMetalEncoder::last_mv_scratch() const noexcept {
    if (!is_ready()) return {};
    return {static_cast<const int32_t*>([impl_->buf_mv_scratch contents]), size_t(impl_->cur_total_sb) * 3u};
}

int UllcMetalEncoder::verify_k3_adversarial_parity(uint32_t seed, int cases, int& out_max_err_lsb) {
    out_max_err_lsb = -1;
    if (!is_ready() || cases <= 0) return -1;

    struct Dims { uint32_t w, h; };
    static constexpr Dims kDims[4] = {{1920u, 1088u}, {1280u, 720u}, {256u, 128u}, {64u, 48u}};
    uint32_t rng = seed ? seed : 0x9E3779B9u;
    auto next = [&rng]() noexcept -> uint32_t {        // xorshift32
        rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u;
        return rng;
    };
    auto rnd_range = [&](int lo, int hi) noexcept -> int {  // inclusive
        return lo + int(next() % uint32_t(hi - lo + 1));
    };

    int mismatching = 0;
    int max_err     = 0;
    @autoreleasepool {
        for (int c = 0; c < cases; ++c) {
            const Dims     d        = kDims[size_t(c) % 4u];
            const uint32_t W        = d.w, H = d.h, CW = W / 2u, CH = H / 2u;
            const uint32_t sb_cols  = W / 32u, sb_rows = H / 16u, total_sb = sb_cols * sb_rows;
            const uint32_t mv_cols  = sb_cols * 2u;
            const int      dist     = (c / 4) % 6;
            const uint32_t ref_slot = next() % kReferenceSlotCount;
            const bool     anchor   = (c % 23) == 22;
            if (W > impl_->max_width || H > impl_->max_aligned_height) continue;

            auto* cur_y  = static_cast<uint8_t*>([impl_->buf_cur_y contents]);
            auto* cur_cb = static_cast<uint8_t*>([impl_->buf_cur_cb contents]);
            auto* cur_cr = static_cast<uint8_t*>([impl_->buf_cur_cr contents]);
            auto* ref_y  = static_cast<uint8_t*>([impl_->buf_slot_y contents])  + size_t(ref_slot) * W * H;
            auto* ref_cb = static_cast<uint8_t*>([impl_->buf_slot_cb contents]) + size_t(ref_slot) * CW * CH;
            auto* ref_cr = static_cast<uint8_t*>([impl_->buf_slot_cr contents]) + size_t(ref_slot) * CW * CH;
            const bool smooth = (c & 1) != 0;
            for (uint32_t i = 0; i < W * H; ++i) {
                cur_y[i] = static_cast<uint8_t>(next());
                ref_y[i] = smooth ? static_cast<uint8_t>((i * 7u + (i / W) * 13u + (next() % 9u)) & 255u)
                                  : static_cast<uint8_t>(next());
            }
            for (uint32_t i = 0; i < CW * CH; ++i) {
                cur_cb[i] = static_cast<uint8_t>(next());
                cur_cr[i] = static_cast<uint8_t>(next());
                ref_cb[i] = static_cast<uint8_t>(next());
                ref_cr[i] = static_cast<uint8_t>(next());
            }

            // 16x16-block quarter-pel MV field (`mv_scratch[total_sb + by16 * mv_cols + bx16]`)
            std::vector<int16_t> mvx(size_t(mv_cols) * sb_rows), mvy(size_t(mv_cols) * sb_rows);
            for (size_t i = 0; i < mvx.size(); ++i) {
                int vx = 0, vy = 0;
                switch (dist) {
                    case 0: vx = rnd_range(-4, 4) * 4; vy = rnd_range(-4, 4) * 4;              // integer-pel, coherent
                            if (i > 0 && (next() % 3u) == 0u) { vx = mvx[i - 1]; vy = mvy[i - 1]; }
                            break;
                    case 1: vx = rnd_range(-64, 64); vy = rnd_range(-64, 64); break;             // quarter-pel +-16 px
                    case 2: vx = rnd_range(-600, 600); vy = rnd_range(-600, 600); break;         // far: frame clamps
                    case 3: { static constexpr int16_t kSet[4][2] = {{0, 0}, {5, -3}, {-17, 11}, {64, -48}};
                              const uint32_t k = next() % 4u; vx = kSet[k][0]; vy = kSet[k][1]; break; }  // folding mix
                    case 4: vx = rnd_range(-1000, 1000); vy = rnd_range(-100, 100);              // edge-heavy
                            if (next() & 1u) vx = (vx / 4) * 4;
                            break;
                    default: vx = rnd_range(-16, 16); vy = rnd_range(-16, 16); break;            // small quarter-pel
                }
                mvx[i] = static_cast<int16_t>(vx);
                mvy[i] = static_cast<int16_t>(vy);
            }
            auto* mv   = static_cast<int32_t*>([impl_->buf_mv_scratch contents]);
            auto* meta = static_cast<SbMetaCpu*>([impl_->buf_sb_meta contents]);
            auto pack  = [](int lo, int hi) noexcept { return int32_t((uint32_t(lo) & 0xFFFFu) | (uint32_t(hi) << 16u)); };
            for (size_t i = 0; i < mvx.size(); ++i) mv[total_sb + i] = pack(mvx[i], mvy[i]);
            std::vector<uint8_t> intra(total_sb, 0u);
            for (uint32_t sb = 0; sb < total_sb; ++sb) {
                const size_t a = size_t(sb / sb_cols) * mv_cols + size_t(sb % sb_cols) * 2u;
                mv[sb] = pack((mvx[a] + mvx[a + 1]) >> 3, (mvy[a] + mvy[a + 1]) >> 3);
                intra[sb] = ((next() % 11u) == 0u) ? 1u : 0u;
                meta[sb] = SbMetaCpu{mv[total_sb + a], mv[total_sb + a + 1], int32_t(intra[sb]), 0};
            }

            auto* prm = static_cast<MetalAnalysisParamsCpu*>([impl_->buf_params_cb0 contents]);
            std::memset(prm, 0, sizeof(MetalAnalysisParamsCpu));
            prm->width = W; prm->height = H; prm->visible_height = H; prm->src_width = W; prm->src_height = H;
            prm->sb_cols = sb_cols; prm->sb_rows = sb_rows; prm->total_sb = total_sb;
            prm->ref_slot = ref_slot; prm->dst_slot = (ref_slot + 1u) % kReferenceSlotCount;
            prm->is_anchor_frame = anchor ? 1u : 0u; prm->gmc_identity = 1u;

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_k3_obmc];
            id<MTLBuffer> binds[13] = {impl_->buf_cur_y, impl_->buf_cur_cb, impl_->buf_cur_cr,
                                       impl_->buf_slot_y, impl_->buf_slot_cb, impl_->buf_slot_cr,
                                       impl_->buf_mv_scratch, impl_->buf_sb_meta, impl_->buf_res_packed,
                                       impl_->buf_scratch_y, impl_->buf_scratch_cb, impl_->buf_scratch_cr,
                                       impl_->buf_params_cb0};
            for (NSUInteger k = 0; k < 13u; ++k) [enc setBuffer:binds[k] offset:0 atIndex:k];
            [enc dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { ++mismatching; max_err = 255; continue; }

            const auto* g_res = static_cast<const int16_t*>([impl_->buf_res_packed contents]);
            const auto* g_py  = static_cast<const uint8_t*>([impl_->buf_scratch_y contents]);
            const auto* g_pcb = static_cast<const uint8_t*>([impl_->buf_scratch_cb contents]);
            const auto* g_pcr = static_cast<const uint8_t*>([impl_->buf_scratch_cr contents]);
            auto mv16 = [&](int bx16, int by16, int16_t out[2]) {
                const size_t i = size_t(std::clamp(by16, 0, int(sb_rows) - 1)) * mv_cols + size_t(std::clamp(bx16, 0, int(mv_cols) - 1));
                out[0] = mvx[i]; out[1] = mvy[i];
            };
            int case_err = 0;
            for (uint32_t sb = 0; sb < total_sb; ++sb) {
                const int  sbx = int(sb % sb_cols), sby = int(sb / sb_cols);
                const bool is_intra = (intra[sb] != 0u) || anchor;
                uint8_t pred_y[16 * 32];
                std::memset(pred_y, 128, sizeof(pred_y));
                if (!is_intra) {
                    for (int sub = 0; sub < 2; ++sub) {
                        int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                        mv16(sbx * 2 + sub, sby, mc);     mv16(sbx * 2 + sub - 1, sby, ml);
                        mv16(sbx * 2 + sub + 1, sby, mr); mv16(sbx * 2 + sub, sby - 1, mt);
                        mv16(sbx * 2 + sub, sby + 1, mb);
                        obmc_luma_block_16x16_14b(ref_y, int(W), int(H), int(W), sbx * 32 + sub * 16, sby * 16,
                                                  0, 0, nullptr, nullptr, mc, ml, mr, mt, mb, true, pred_y + sub * 16, 32);
                    }
                }
                const int16_t* gr = g_res + size_t(sb) * 768u;
                for (int ly = 0; ly < 16; ++ly) {
                    for (int lx = 0; lx < 32; ++lx) {
                        const size_t gi  = size_t(sby * 16 + ly) * W + size_t(sbx * 32 + lx);
                        const int    pr  = int(pred_y[ly * 32 + lx]);
                        const int    blk = (ly >> 3) * 4 + (lx >> 3);
                        case_err = std::max(case_err, std::abs(pr - int(g_py[gi])));
                        case_err = std::max(case_err, std::abs((int(cur_y[gi]) - pr) - int(gr[blk * 64 + (ly & 7) * 8 + (lx & 7)])));
                    }
                }
                for (int buv = 0; buv < 4; ++buv) {
                    const int  sub   = buv & 1;
                    const bool is_cr = buv >= 2;
                    int16_t m[2] = {0, 0};
                    if (!is_intra) mv16(sbx * 2 + sub, sby, m);
                    const uint8_t* rp = is_cr ? ref_cr : ref_cb;
                    const uint8_t* cp = is_cr ? cur_cr : cur_cb;
                    const uint8_t* gp = is_cr ? g_pcr : g_pcb;
                    for (int r = 0; r < 8; ++r) {
                        for (int q = 0; q < 8; ++q) {
                            const int cx = sbx * 16 + sub * 8 + q, cy = sby * 8 + r;
                            const int pr = is_intra ? 128 : std::clamp<int>(
                                (sample_4tap_catmull_q4_s6(rp, int(CW), int(CH), int(CW), (cx << 4) + m[0] * 2, (cy << 4) + m[1] * 2) + 32) >> 6, 0, 255);
                            const size_t gi = size_t(cy) * CW + size_t(cx);
                            case_err = std::max(case_err, std::abs(pr - int(gp[gi])));
                            case_err = std::max(case_err, std::abs((int(cp[gi]) - pr) - int(gr[(8 + buv) * 64 + r * 8 + q])));
                        }
                    }
                }
            }
            if (case_err != 0) ++mismatching;
            max_err = std::max(max_err, case_err);
        }
    }
    out_max_err_lsb = max_err;
    return mismatching;
}

UllcMetalStageProfile UllcMetalEncoder::profile_stages_us(int warmup_iters, int measure_iters,
                                                          const UllcMetalProfileFrame* real_frame,
                                                          UllcMetalProfileClock clock) {
    const bool sustained = (clock == UllcMetalProfileClock::SustainedPeak);
    UllcMetalStageProfile prof{};
    if (!is_ready()) return prof;

    @autoreleasepool {
        constexpr uint32_t W = 1920u, vis_H = 1080u, H = 1088u, sb_cols = 60u, sb_rows = 68u, total_sb = 4080u;
        if (W > impl_->max_width || H > impl_->max_aligned_height) return prof;

        const bool use_real = real_frame && real_frame->y && real_frame->cb && real_frame->cr;
        CVPixelBufferRef pix = create_profile_pixbuf(real_frame);
        if (!pix) return prof;

        UllcMetalFrameInput fin{};
        fin.cv_pixel_buffer_420f  = pix;
        fin.encode_width          = W;
        fin.encode_visible_height = vis_H;
        fin.frame_id              = 10u;
        fin.dst_slot              = 1u;
        fin.ref_slot              = 0u;
        fin.is_anchor_frame       = false;
        fin.ref_excludes_l2       = true;
        fin.target_frame_bytes    = use_real ? real_frame->target_frame_bytes : 72000u;

        std::vector<QuantizedSuperblock> sbs;
        UllcMetalFrameOutput fout{};

        if (sustained) {
            // Gap-free pre-heat: back-to-back fused frames for >= 300 ms (the GPU only idles for the in-frame
            // CPU sync points: Δ* solve after cb0 and the Batch 0 unpack), then 60 measured frames.
            const uint64_t t_heat0 = host_ns_now();
            uint32_t fid = 10u;
            while (host_ns_now() - t_heat0 < 300'000'000ull) {
                fin.frame_id = fid++;
                (void)encode_frame(fin, sbs, fout, false);
            }
            prof.preheat_ms = double(host_ns_now() - t_heat0) * 1e-6;
            measure_iters   = std::max(measure_iters, 60);
        } else {
            for (int i = 0; i < warmup_iters; ++i) {
                fin.frame_id = uint32_t(10 + i);
                (void)encode_frame(fin, sbs, fout, false);
            }
        }

        std::vector<double> v_cb0, v_cb1a, v_cb1b, v_tot_gpu, v_b0_wall, v_tot_wall, v_crit, v_span;
        double sum_gpu_us = 0.0;
        const uint64_t t_meas0 = host_ns_now();
        for (int i = 0; i < measure_iters; ++i) {
            fin.frame_id = uint32_t(100 + i);
            fin.on_batch0_ready = [](std::span<const QuantizedSuperblock>, uint16_t) {};
            if (encode_frame(fin, sbs, fout, false)) {
                v_cb0.push_back(fout.cb0_gpu_us);
                v_cb1a.push_back(fout.cb1a_gpu_us);
                v_cb1b.push_back(fout.cb1b_gpu_us);
                v_tot_gpu.push_back(fout.total_gpu_us);
                v_b0_wall.push_back(fout.batch0_ready_wall_us);
                v_tot_wall.push_back(fout.total_wall_us);
                v_crit.push_back(fout.cb0_gpu_us + fout.cb1a_gpu_us);
                v_span.push_back(fout.gpu_span_us);
                sum_gpu_us += fout.total_gpu_us;
            }
        }
        const double meas_wall_us = double(host_ns_now() - t_meas0) * 1e-3;
        prof.fused_frames       = int(v_tot_gpu.size());
        prof.fused_crit_gpu_us  = median_val(v_crit);
        prof.fused_span_us      = median_val(v_span);
        prof.fused_crit_p95_us  = pct_val(v_crit, 95.0);
        prof.fused_total_p95_us = pct_val(v_tot_gpu, 95.0);
        prof.gpu_busy_pct       = (meas_wall_us > 0.0) ? (100.0 * sum_gpu_us / meas_wall_us) : 0.0;
        prof.fused_cb0_gpu_us    = median_val(v_cb0);
        prof.fused_cb1a_gpu_us   = median_val(v_cb1a);
        prof.fused_cb1b_gpu_us   = median_val(v_cb1b);
        prof.fused_total_gpu_us  = median_val(v_tot_gpu);
        prof.fused_b0_wall_us    = median_val(v_b0_wall);
        prof.fused_total_wall_us = median_val(v_tot_wall);

        auto measure_single = [&](auto&& encode_block) -> double {
            if (sustained) {
                // Pipelined stream of the same stage (<= 3 CBs in flight, queue never drains): >= 40 ms of
                // un-sampled lead-in, then 60 samples on the pre-heated clock.
                std::vector<id<MTLCommandBuffer>> inflight;
                std::vector<double> samples;
                const uint64_t t_lead0 = host_ns_now();
                int measured_committed = 0;
                std::vector<bool> is_sample;
                std::vector<id<MTLCommandBuffer>> all;
                while (measured_committed < 60) {
                    const bool lead = (host_ns_now() - t_lead0) < 40'000'000ull;
                    if (inflight.size() >= 3u) {
                        [inflight.front() waitUntilCompleted];
                        inflight.erase(inflight.begin());
                    }
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    encode_block(enc);
                    [enc endEncoding];
                    [cb commit];
                    inflight.push_back(cb);
                    all.push_back(cb);
                    is_sample.push_back(!lead);
                    if (!lead) ++measured_committed;
                }
                for (auto& cb : inflight) [cb waitUntilCompleted];
                for (size_t k = 0; k < all.size(); ++k) {
                    if (is_sample[k] && all[k].GPUEndTime > all[k].GPUStartTime) {
                        samples.push_back((all[k].GPUEndTime - all[k].GPUStartTime) * 1e6);
                    }
                }
                return median_val(samples);
            }
            std::vector<double> samples;
            samples.reserve(size_t(measure_iters));
            // Enqueue bursts of 4 back-to-back command buffers so iOS mobile DVFS holds active GPU clock
            // instead of dropping to 220 MHz idle sleep between single-stage waits!
            const int total_runs = std::max(8, warmup_iters + measure_iters);
            for (int base = 0; base < total_runs; base += 4) {
                id<MTLCommandBuffer> cbs[4]{nil, nil, nil, nil};
                const int batch_n = std::min(4, total_runs - base);
                for (int k = 0; k < batch_n; ++k) {
                    cbs[k] = [impl_->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cbs[k] computeCommandEncoder];
                    encode_block(enc);
                    [enc endEncoding];
                    [cbs[k] commit];
                }
                [cbs[batch_n - 1] waitUntilCompleted];
                for (int k = 0; k < batch_n; ++k) {
                    if ((base + k) >= warmup_iters && cbs[k].GPUEndTime > cbs[k].GPUStartTime) {
                        samples.push_back((cbs[k].GPUEndTime - cbs[k].GPUStartTime) * 1e6);
                    }
                }
            }
            return median_val(samples);
        };

        std::vector<std::function<void(id<MTLComputeCommandEncoder>)>> cb0_chain;
        auto keep = [&](auto&& block) -> double {
            cb0_chain.emplace_back(block);
            return measure_single(block);
        };

        CVMetalTextureRef cv_y = nullptr, cv_uv = nullptr;
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, impl_->tex_cache, pix, nullptr,
                                                  MTLPixelFormatR8Uint, W, vis_H, 0, &cv_y);
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, impl_->tex_cache, pix, nullptr,
                                                  MTLPixelFormatRG8Uint, W / 2u, vis_H / 2u, 1, &cv_uv);
        id<MTLTexture> ty  = cv_y  ? CVMetalTextureGetTexture(cv_y)  : nil;
        id<MTLTexture> tuv = cv_uv ? CVMetalTextureGetTexture(cv_uv) : nil;

        if (ty && tuv) {
            prof.k0_unpack_420f_us = keep([&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:impl_->pso_k0_unpack];
                [enc setTexture:ty  atIndex:0];
                [enc setTexture:tuv atIndex:1];
                [enc setBuffer:impl_->buf_cur_y      offset:0 atIndex:0];
                [enc setBuffer:impl_->buf_cur_cb     offset:0 atIndex:1];
                [enc setBuffer:impl_->buf_cur_cr     offset:0 atIndex:2];
                [enc setBuffer:impl_->buf_params_cb0 offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(((W >> 2u) + 15u) / 16u, (H + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            });
        }

        const uint32_t pyr_words = ((W >> 2u) * (H >> 2u)) >> 2u;
        prof.k1_pyr4_coarse_me_us = keep([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k1a_pyr];
            [enc setBuffer:impl_->buf_cur_y       offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_slot_y      offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_pyr_scratch offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_params_cb0  offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((pyr_words + 63u) / 64u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:impl_->pso_k1b_coarse];
            [enc setBuffer:impl_->buf_pyr_scratch offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_mv_scratch  offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_params_cb0  offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(total_sb / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        prof.k2_me_fine_us = keep([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k2_fine];
            [enc setBuffer:impl_->buf_cur_y      offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_slot_y     offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_mv_scratch offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_sb_meta    offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_params_cb0 offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_cur_cb     offset:0 atIndex:5];
            [enc setBuffer:impl_->buf_cur_cr     offset:0 atIndex:6];
            [enc setBuffer:impl_->buf_slot_cb    offset:0 atIndex:7];
            [enc setBuffer:impl_->buf_slot_cr    offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        prof.k3_obmc_pred_us = keep([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k3_obmc];
            [enc setBuffer:impl_->buf_cur_y      offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_cur_cb     offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_cur_cr     offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_slot_y     offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_slot_cb    offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_slot_cr    offset:0 atIndex:5];
            [enc setBuffer:impl_->buf_mv_scratch offset:0 atIndex:6];
            [enc setBuffer:impl_->buf_sb_meta    offset:0 atIndex:7];
            [enc setBuffer:impl_->buf_res_packed offset:0 atIndex:8];
            [enc setBuffer:impl_->buf_scratch_y  offset:0 atIndex:9];
            [enc setBuffer:impl_->buf_scratch_cb offset:0 atIndex:10];
            [enc setBuffer:impl_->buf_scratch_cr offset:0 atIndex:11];
            [enc setBuffer:impl_->buf_params_cb0 offset:0 atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        prof.k4_edct_only_us = keep([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k4_edct];
            [enc setBuffer:impl_->buf_res_packed   offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_coeff_packed offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_params_cb0   offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(total_sb, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        auto* p_cb0 = static_cast<MetalAnalysisParamsCpu*>([impl_->buf_params_cb0 contents]);
        p_cb0->probe_ctrl = 31u | (2u << 8u);
        prof.k5_probe_q4_us = keep([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k5_probe];
            [enc setBuffer:impl_->buf_coeff_packed  offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_probe_stripes offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_params_cb0    offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1020u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        if (sustained && cb0_chain.size() == 6u) {
            enum { kSerial = 0, kConcurrent = 1, kSplit = 2 };
            auto measure_chain = [&](int how, size_t n_blocks = 6u, size_t depth = 3u, uint64_t gap_ns = 0u) -> double {
                std::vector<id<MTLCommandBuffer>> all, inflight;
                std::vector<bool> is_sample;
                const uint64_t t_lead0 = host_ns_now();
                int committed = 0;
                while (committed < 60) {
                    const bool lead = (host_ns_now() - t_lead0) < 40'000'000ull;
                    if (inflight.size() >= depth) {
                        [inflight.front() waitUntilCompleted];
                        inflight.erase(inflight.begin());
                        if (gap_ns > 0u) mach_wait_until(ns_to_mach(host_ns_now() + gap_ns));
                    }
                    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                    if (how == kSplit) {
                        for (size_t b = 0; b < n_blocks; ++b) {
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            cb0_chain[b](e);
                            [e endEncoding];
                        }
                    } else {
                        id<MTLComputeCommandEncoder> e = (how == kConcurrent)
                            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                            : [cb computeCommandEncoder];
                        for (size_t b = 0; b < n_blocks; ++b) {
                            if (how == kConcurrent && b > 0u) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            cb0_chain[b](e);
                        }
                        [e endEncoding];
                    }
                    [cb commit];
                    inflight.push_back(cb);
                    all.push_back(cb);
                    is_sample.push_back(!lead);
                    if (!lead) ++committed;
                }
                for (auto& cb : inflight) [cb waitUntilCompleted];
                std::vector<double> v;
                for (size_t k = 0; k < all.size(); ++k) {
                    if (is_sample[k] && all[k].GPUEndTime > all[k].GPUStartTime) {
                        v.push_back((all[k].GPUEndTime - all[k].GPUStartTime) * 1e6);
                    }
                }
                return median_val(v);
            };
            prof.cb0_chain_serial_us     = measure_chain(kSerial);
            prof.cb0_chain_concurrent_us = measure_chain(kConcurrent);
            prof.cb0_chain_split_us      = measure_chain(kSplit);
            prof.cb0_prefix_k0_k3_us     = measure_chain(kConcurrent, 4u);
            prof.cb0_prefix_k0_k4_us     = measure_chain(kConcurrent, 5u);
            prof.cb0_chain_depth1_us     = measure_chain(kConcurrent, 6u, 1u);
            prof.cb0_chain_depth2_us     = measure_chain(kConcurrent, 6u, 2u);
            const uint64_t gaps_ns[5] = {0u, 100'000u, 300'000u, 1'000'000u, 3'000'000u};
            for (int g = 0; g < 5; ++g) prof.cb0_chain_gap_us[g] = measure_chain(kConcurrent, 6u, 1u, gaps_ns[g]);
        }

        p_cb0->probe_ctrl = 31u | (3u << 8u);
        prof.k5_probe_q8_us = measure_single([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k5_probe];
            [enc setBuffer:impl_->buf_coeff_packed  offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_probe_stripes offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_params_cb0    offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(510u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        prof.k6_quant_b0_us = measure_single([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k6_quant];
            [enc setBuffer:impl_->buf_coeff_packed offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_quant_packed offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_params_b0    offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_cur_y        offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_sb_meta      offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_rc_state     offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(540u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        prof.k6_quant_rest_us = measure_single([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k6_quant];
            [enc setBuffer:impl_->buf_coeff_packed offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_quant_packed offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_params_rest  offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_cur_y        offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_sb_meta      offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_rc_state     offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(3540u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });

        prof.k7_recon_deblock_us = measure_single([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:impl_->pso_k7a_recon];
            [enc setBuffer:impl_->buf_quant_packed offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_sb_meta      offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_slot_y       offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_slot_cb      offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_slot_cr      offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_scratch_y    offset:0 atIndex:5];
            [enc setBuffer:impl_->buf_scratch_cb   offset:0 atIndex:6];
            [enc setBuffer:impl_->buf_scratch_cr   offset:0 atIndex:7];
            [enc setBuffer:impl_->buf_recon_params offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(sb_cols, sb_rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:impl_->pso_k7b_deb_v];
            [enc setBuffer:impl_->buf_sb_meta      offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_scratch_y    offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_recon_params offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, (W / 8u) - 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:impl_->pso_k7c_deb_h];
            [enc setBuffer:impl_->buf_sb_meta      offset:0 atIndex:0];
            [enc setBuffer:impl_->buf_scratch_y    offset:0 atIndex:1];
            [enc setBuffer:impl_->buf_scratch_cb   offset:0 atIndex:2];
            [enc setBuffer:impl_->buf_scratch_cr   offset:0 atIndex:3];
            [enc setBuffer:impl_->buf_slot_y       offset:0 atIndex:4];
            [enc setBuffer:impl_->buf_slot_cb      offset:0 atIndex:5];
            [enc setBuffer:impl_->buf_slot_cr      offset:0 atIndex:6];
            [enc setBuffer:impl_->buf_recon_params offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((W + 63u) / 64u, (H / 8u) - 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        });
        if (cv_y) CFRelease(cv_y);
        if (cv_uv) CFRelease(cv_uv);
        CVPixelBufferRelease(pix);
    }
    return prof;
}

UllcMetalPacedProfile UllcMetalEncoder::profile_paced_us(const UllcMetalProfileFrame* real_frame,
                                                         int frames, double period_us, double pulse_lead_us) {
    UllcMetalPacedProfile out{};
    out.pulse_lead_us = pulse_lead_us;
    if (!is_ready() || frames <= 0 || period_us <= 0.0) return out;

    @autoreleasepool {
        constexpr uint32_t W = 1920u, vis_H = 1080u;
        if (W > impl_->max_width || 1088u > impl_->max_aligned_height) return out;
        CVPixelBufferRef pix = create_profile_pixbuf(real_frame);
        if (!pix) return out;
        const bool use_real = real_frame && real_frame->y && real_frame->cb && real_frame->cr;

        UllcMetalFrameInput fin{};
        fin.cv_pixel_buffer_420f  = pix;
        fin.encode_width          = W;
        fin.encode_visible_height = vis_H;
        fin.dst_slot              = 1u;
        fin.ref_slot              = 0u;
        fin.is_anchor_frame       = false;
        fin.ref_excludes_l2       = true;
        fin.target_frame_bytes    = use_real ? real_frame->target_frame_bytes : 72000u;
        fin.on_batch0_ready       = [](std::span<const QuantizedSuperblock>, uint16_t) {};
        std::vector<QuantizedSuperblock> sbs;
        UllcMetalFrameOutput fout{};

        // One un-timed frame so the pulse CB sees valid `params_cb0` and the PSOs are resident.
        fin.frame_id = 1000u;
        (void)encode_frame(fin, sbs, fout, false);

        std::vector<double> v_cb0, v_crit, v_tot, v_wall, v_span;
        const uint64_t period_ns = uint64_t(std::llround(period_us * 1000.0));
        const uint64_t lead_ns   = uint64_t(std::llround(std::max(0.0, pulse_lead_us) * 1000.0));
        const uint64_t t0        = host_ns_now() + 2u * period_ns;
        for (int i = 0; i < frames; ++i) {
            const uint64_t due = t0 + uint64_t(i) * period_ns;
            if (lead_ns > 0u) {
                const uint64_t pulse_at = due - lead_ns;
                if (host_ns_now() < pulse_at) mach_wait_until(ns_to_mach(pulse_at));
                // 1-threadgroup `k4` (SB 0 only; overwritten by the frame's own `k4` below).
                id<MTLCommandBuffer> pcb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
                [penc setComputePipelineState:impl_->pso_k4_edct];
                [penc setBuffer:impl_->buf_res_packed   offset:0 atIndex:0];
                [penc setBuffer:impl_->buf_coeff_packed offset:0 atIndex:1];
                [penc setBuffer:impl_->buf_params_cb0   offset:0 atIndex:2];
                [penc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                [penc endEncoding];
                [pcb commit];
            }
            if (host_ns_now() < due) mach_wait_until(ns_to_mach(due));
            fin.frame_id = uint32_t(1001 + i);
            if (encode_frame(fin, sbs, fout, false)) {
                v_cb0.push_back(fout.cb0_gpu_us);
                v_crit.push_back(fout.cb0_gpu_us + fout.cb1a_gpu_us);
                v_tot.push_back(fout.total_gpu_us);
                v_wall.push_back(fout.total_wall_us);
                v_span.push_back(fout.gpu_span_us);
                if (fout.total_wall_us > period_us) ++out.overruns;
            }
        }
        CVPixelBufferRelease(pix);

        out.frames       = int(v_tot.size());
        out.cb0_p50_us   = median_val(v_cb0);
        out.crit_p50_us  = median_val(v_crit);
        out.crit_p95_us  = pct_val(v_crit, 95.0);
        out.total_p50_us = median_val(v_tot);
        out.total_p95_us = pct_val(v_tot, 95.0);
        out.wall_p50_us  = median_val(v_wall);
        out.span_p50_us  = median_val(v_span);
    }
    return out;
}

// ==============================================================================
// Gate M6 §1 Silicon Test `T30` (Apple Metal == Vulkan == `ullc_normative` CPU)
// ==============================================================================
namespace {

int sample_chroma_norm_u8(const uint8_t* plane, int cw, int ch, int x_q4, int y_q4) noexcept {
    const int32_t s6 = sample_4tap_catmull_q4_s6(plane, cw, ch, cw, x_q4, y_q4);
    return std::clamp<int>((s6 + 32) >> 6, 0, 255);
}

void verify_cpu_parity_for_frame(
    int W, int H, int vis_H,
    const uint8_t* cur_y_1088, const uint8_t* cur_cb_544, const uint8_t* cur_cr_544,
    const uint8_t* ref_y_1088, const uint8_t* ref_cb_544, const uint8_t* ref_cr_544,
    std::span<const QuantizedSuperblock> frame_sbs,
    uint16_t delta_q4, int batch_h_px, int eff_y_clean, bool ref_excludes_l2,
    std::span<const int32_t> gpu_res_packed,
    std::span<const int32_t> gpu_coeff_packed,
    std::span<const uint8_t> gpu_slot_y,
    std::span<const uint8_t> gpu_slot_cb,
    std::span<const uint8_t> gpu_slot_cr,
    int& out_max_err_obmc,
    int& out_max_err_edct,
    int& out_max_err_recon,
    uint64_t& out_cpu_fnv1a64,
    bool high_efficiency = false)
{
    (void)vis_H;
    const int sb_cols = W / 32;
    const int sb_rows = H / 16;
    const int CW      = W / 2;
    const int CH      = H / 2;
    const auto order  = build_radial_freq_order();

    const uint16_t base_freq_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(uint32_t(delta_q4) * 32u, 16u, 65535u));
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

    auto get_mv16 = [&](int bx16, int by16, int16_t out_mv[2]) {
        const int cx = std::clamp(bx16, 0, sb_cols * 2 - 1);
        const int cy = std::clamp(by16, 0, sb_rows - 1);
        const QuantizedSuperblock& s = frame_sbs[size_t(cy * sb_cols + (cx >> 1))];
        if (s.is_intra != 0u) {
            out_mv[0] = 0;
            out_mv[1] = 0;
        } else if ((cx & 1) == 0) {
            out_mv[0] = s.mv_diff_qpel[0];
            out_mv[1] = s.mv_diff_qpel[1];
        } else {
            out_mv[0] = s.mv_diff_qpel[2];
            out_mv[1] = s.mv_diff_qpel[3];
        }
    };

    std::vector<uint8_t> cpu_rec_y(size_t(W * H), 128u);
    std::vector<uint8_t> cpu_rec_cb(size_t(CW * CH), 128u);
    std::vector<uint8_t> cpu_rec_cr(size_t(CW * CH), 128u);
    ReferenceSlotBank cpu_bank(W, H);

    int max_err_obmc  = 0;
    int max_err_edct  = 0;
    int max_err_recon = 0;

    for (int sby = 0; sby < sb_rows; ++sby) {
        for (int sbx = 0; sbx < sb_cols; ++sbx) {
            const int sb_idx = sby * sb_cols + sbx;
            const QuantizedSuperblock& qsb = frame_sbs[size_t(sb_idx)];
            cpu_bank.mark_sent_pending(0, sb_idx);

            const uint8_t aq_cls = high_efficiency ? static_cast<uint8_t>(qsb.reserved[0] & 3u) : 0u;
            const bool he_planar = high_efficiency && (qsb.is_intra != 0u) && ((qsb.reserved[0] & 4u) != 0u);
            uint8_t tl7 = 64u, tr7 = 64u, bl7 = 64u, br7 = 64u, cb7 = 64u, cr7 = 64u;
            if (he_planar) {
                const uint16_t w00 = static_cast<uint16_t>(qsb.mv_diff_qpel[0]);
                const uint16_t w01 = static_cast<uint16_t>(qsb.mv_diff_qpel[1]);
                const uint16_t w10 = static_cast<uint16_t>(qsb.mv_diff_qpel[2]);
                tl7 = static_cast<uint8_t>(w00 & 0x7Fu);
                tr7 = static_cast<uint8_t>((w00 >> 8u) & 0x7Fu);
                bl7 = static_cast<uint8_t>(w01 & 0x7Fu);
                br7 = static_cast<uint8_t>((w01 >> 8u) & 0x7Fu);
                cb7 = static_cast<uint8_t>(w10 & 0x7Fu);
                cr7 = static_cast<uint8_t>((w10 >> 8u) & 0x7Fu);
            }

            uint8_t pred_y[16 * 32]{};
            if (!qsb.is_intra) {
                for (int sub = 0; sub < 2; ++sub) {
                    const int bx16 = sbx * 2 + sub;
                    int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                    get_mv16(bx16,     sby,     mc);
                    get_mv16(bx16 - 1, sby,     ml);
                    get_mv16(bx16 + 1, sby,     mr);
                    get_mv16(bx16,     sby - 1, mt);
                    get_mv16(bx16,     sby + 1, mb);
                    obmc_luma_block_16x16_14b(
                        ref_y_1088, W, H, W,
                        sbx * 32 + sub * 16, sby * 16,
                        0, 0, nullptr, nullptr, mc, ml, mr, mt, mb,
                        /*gmc_identity=*/true, pred_y + sub * 16, 32);
                }
            } else if (he_planar) {
                for (int ly = 0; ly < 16; ++ly) {
                    for (int lx = 0; lx < 32; ++lx) {
                        pred_y[ly * 32 + lx] = intra_planar_luma_px(lx, ly, tl7, tr7, bl7, br7);
                    }
                }
            } else {
                std::memset(pred_y, 128, sizeof(pred_y));
            }

            const auto* gp_res   = reinterpret_cast<const int16_t*>(&gpu_res_packed[size_t(sb_idx) * 384u]);
            const auto* gp_coeff = reinterpret_cast<const int16_t*>(&gpu_coeff_packed[size_t(sb_idx) * 384u]);
            int16_t cpu_blk_coeff[12][64]{};

            // 8 Luma 8x8 blocks: verify ExactOBMC/Planar residual, E-DCT forward, and IDCT+OBMC recon
            for (int blk = 0; blk < 8; ++blk) {
                const int bx = (blk & 3) * 8;
                const int by = (blk >> 2) * 8;
                int16_t cpu_res[64]{};
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        const int x = sbx * 32 + bx + c;
                        const int y = sby * 16 + by + r;
                        const int pr = int(pred_y[(by + r) * 32 + (bx + c)]);
                        const int cr = int(cur_y_1088[y * W + x]) - pr;
                        cpu_res[r * 8 + c] = static_cast<int16_t>(cr);
                        const int g_r = int(gp_res[blk * 64 + r * 8 + c]);
                        max_err_obmc = std::max(max_err_obmc, std::abs(cr - g_r));
                    }
                }
                forward_edct8x8(cpu_res, cpu_blk_coeff[blk], 8);

                int16_t rc[64]{}, rec[64]{};
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = rk >> 2;
                    const int lay = (g < 2) ? 0 : ((g < 8) ? 1 : 2);
                    if (ref_excludes_l2 && lay == 2) continue;
                    uint16_t dq4 = (rk == 0) ? dy_dc_q4 : dy_lay[lay];
                    if (high_efficiency) dq4 = scale_aq_step_q4(dq4, aq_cls);
                    const int16_t qv = qsb.q[g * 32 + (rk & 3) * 8 + blk];
                    rc[order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                }
                inverse_edct8x8(rc, rec, 8);
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        const int lx = bx + c;
                        const int ly = by + r;
                        const int pr = int(pred_y[ly * 32 + lx]);
                        cpu_rec_y[size_t((sby * 16 + ly) * W + sbx * 32 + lx)] =
                            static_cast<uint8_t>(std::clamp(pr + int(rec[r * 8 + c]), 0, 255));
                    }
                }
            }

            // 4 Chroma 8x8 blocks (`0..1 = Cb`, `2..3 = Cr`)
            for (int buv = 0; buv < 4; ++buv) {
                const int  sub   = buv & 1;
                const bool is_cr = (buv >= 2);
                int16_t mv[2]{0, 0};
                if (!qsb.is_intra) get_mv16(sbx * 2 + sub, sby, mv);
                const uint8_t* ref_pl = is_cr ? ref_cr_544 : ref_cb_544;
                const uint8_t* cur_pl = is_cr ? cur_cr_544 : cur_cb_544;
                uint8_t*       dst_pl = is_cr ? cpu_rec_cr.data() : cpu_rec_cb.data();
                const int      ia_uv  = he_planar ? int((is_cr ? cr7 : cb7) << 1) : 128;

                int16_t cpu_res[64]{};
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        const int cx = sbx * 16 + sub * 8 + c;
                        const int cy = sby * 8 + r;
                        const int pr = qsb.is_intra
                            ? ia_uv
                            : sample_chroma_norm_u8(ref_pl, CW, CH, (cx << 4) + (mv[0] << 1), (cy << 4) + (mv[1] << 1));
                        const int cr = int(cur_pl[cy * CW + cx]) - pr;
                        cpu_res[r * 8 + c] = static_cast<int16_t>(cr);
                        const int g_r = int(gp_res[(8 + buv) * 64 + r * 8 + c]);
                        max_err_obmc = std::max(max_err_obmc, std::abs(cr - g_r));
                    }
                }
                forward_edct8x8(cpu_res, cpu_blk_coeff[8 + buv], 8);

                int16_t rc[64]{}, rec[64]{};
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = 16 + (rk >> 3);
                    const int lay = (g == 16) ? 0 : ((g < 20) ? 1 : 2);
                    if (ref_excludes_l2 && lay == 2) continue;
                    uint16_t duv = duv_lay[lay];
                    if (high_efficiency) duv = scale_aq_step_q4(refine_he_chroma_step_q4(duv), aq_cls);
                    const int16_t qv = qsb.q[g * 32 + (rk & 7) * 4 + buv];
                    rc[order[size_t(rk)]] = dequantize_centroid_q4(qv, duv);
                }
                inverse_edct8x8(rc, rec, 8);
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        const int cx = sbx * 16 + sub * 8 + c;
                        const int cy = sby * 8 + r;
                        const int pr = qsb.is_intra
                            ? ia_uv
                            : sample_chroma_norm_u8(ref_pl, CW, CH, (cx << 4) + (mv[0] << 1), (cy << 4) + (mv[1] << 1));
                        dst_pl[cy * CW + cx] = static_cast<uint8_t>(std::clamp(pr + int(rec[r * 8 + c]), 0, 255));
                    }
                }
            }

            // Compare all 768 frequency-grouped E-DCT coefficients against Metal `k4_edct_only`
            for (int g = 0; g < 16; ++g) {
                for (int f = 0; f < 4; ++f) {
                    for (int b = 0; b < 8; ++b) {
                        const int c_val = int(cpu_blk_coeff[b][order[size_t(g * 4 + f)]]);
                        const int g_val = int(gp_coeff[g * 32 + f * 8 + b]);
                        max_err_edct = std::max(max_err_edct, std::abs(c_val - g_val));
                    }
                }
            }
            for (int g = 0; g < 8; ++g) {
                for (int f = 0; f < 8; ++f) {
                    for (int b = 0; b < 4; ++b) {
                        const int c_val = int(cpu_blk_coeff[8 + b][order[size_t(g * 8 + f)]]);
                        const int g_val = int(gp_coeff[(16 + g) * 32 + f * 4 + b]);
                        max_err_edct = std::max(max_err_edct, std::abs(c_val - g_val));
                    }
                }
            }
        }
    }

    if (high_efficiency) {
        deblock_8x8_luma_normative_he(cpu_rec_y.data(), W, H, W, delta_q4, batch_h_px, eff_y_clean,
                                      frame_sbs, ref_excludes_l2, &cpu_bank, 0);
    } else {
        deblock_8x8_luma_normative(cpu_rec_y.data(), W, H, W, delta_q4, batch_h_px, eff_y_clean, &cpu_bank, 0);
    }

    for (size_t i = 0; i < cpu_rec_y.size(); ++i) {
        max_err_recon = std::max(max_err_recon, std::abs(int(cpu_rec_y[i]) - int(gpu_slot_y[i])));
    }
    for (size_t i = 0; i < cpu_rec_cb.size(); ++i) {
        max_err_recon = std::max(max_err_recon, std::abs(int(cpu_rec_cb[i]) - int(gpu_slot_cb[i])));
        max_err_recon = std::max(max_err_recon, std::abs(int(cpu_rec_cr[i]) - int(gpu_slot_cr[i])));
    }

    out_max_err_obmc  = max_err_obmc;
    out_max_err_edct  = max_err_edct;
    out_max_err_recon = max_err_recon;
    out_cpu_fnv1a64   = ReferenceSlotBank::fnv1a_hash64(cpu_rec_y);
}

bool try_load_combo_a15_pair(const char* explicit_bin_path,
                             std::vector<uint8_t>& f0_yuv_1088,
                             std::vector<uint8_t>& f1_yuv_1088)
{
    constexpr size_t kFrame1088Bytes = size_t(1920 * 1088) + 2u * size_t(960 * 544); // 3,133,440 B
    std::vector<std::string> cand_bins;
    if (explicit_bin_path && explicit_bin_path[0] != '\0') {
        cand_bins.emplace_back(explicit_bin_path);
    }
    @autoreleasepool {
        NSString* bundle_bin = [[NSBundle mainBundle] pathForResource:@"pair_combo_a15" ofType:@"bin"];
        if (bundle_bin) cand_bins.emplace_back([bundle_bin UTF8String]);
        NSArray<NSString*>* docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
        if (docs.count > 0) {
            NSString* doc_bin = [docs[0] stringByAppendingPathComponent:@"pair_combo_a15.bin"];
            cand_bins.emplace_back([doc_bin UTF8String]);
        }
        NSString* tmp_bin = [NSTemporaryDirectory() stringByAppendingPathComponent:@"pair_combo_a15.bin"];
        if (tmp_bin) cand_bins.emplace_back([tmp_bin UTF8String]);
    }

    for (const auto& p : cand_bins) {
        FILE* fp = std::fopen(p.c_str(), "rb");
        if (!fp) continue;
        f0_yuv_1088.resize(kFrame1088Bytes);
        f1_yuv_1088.resize(kFrame1088Bytes);
        const size_t n0 = std::fread(f0_yuv_1088.data(), 1u, kFrame1088Bytes, fp);
        const size_t n1 = std::fread(f1_yuv_1088.data(), 1u, kFrame1088Bytes, fp);
        std::fclose(fp);
        if (n0 == kFrame1088Bytes && n1 == kFrame1088Bytes) {
            return true;
        }
    }
    return false;
}

} // namespace

bool load_combo_a15_pair(const char* explicit_bin_path, std::vector<uint8_t>& f0_yuv_1088, std::vector<uint8_t>& f1_yuv_1088) {
    return try_load_combo_a15_pair(explicit_bin_path, f0_yuv_1088, f1_yuv_1088);
}

// Records a T30 reconstruction (reference planes, superblocks, Metal slot hash) for the cross-backend check of the Vulkan
// encoder: ULLC_T30_VEC_DIR=<dir> ullc_test_metal_encoder_m6; ullc_test_vulkan_tx_m8 --vec <file>.
static void dump_t30_vector(const char* name, int w, int h, uint32_t delta_q4, uint32_t batch_h, bool excl_l2,
                            uint64_t slot_hash, const uint8_t* y, const uint8_t* cb, const uint8_t* cr,
                            const std::vector<QuantizedSuperblock>& sbs)
{
    const char* dir = std::getenv("ULLC_T30_VEC_DIR");
    if (!dir) return;
    FILE* fp = std::fopen((std::string(dir) + "/" + name).c_str(), "wb");
    if (!fp) return;
    const uint32_t hdr[8] = {0x56303454u, uint32_t(w), uint32_t(h), delta_q4, batch_h, 0xFFFFFFFFu, excl_l2 ? 1u : 0u, 0u};
    const size_t ny = size_t(w) * size_t(h);
    std::fwrite(hdr, sizeof(hdr), 1, fp);
    std::fwrite(&slot_hash, sizeof(slot_hash), 1, fp);
    std::fwrite(y, ny, 1, fp);
    std::fwrite(cb, ny / 4u, 1, fp);
    std::fwrite(cr, ny / 4u, 1, fp);
    std::fwrite(sbs.data(), sizeof(QuantizedSuperblock), sbs.size(), fp);
    std::fclose(fp);
}

UllcT30Report run_silicon_test_t30(const char* pair_combo_bin_path,
                                   const char* metal_shader_path)
{
    UllcT30Report rep{};
    @autoreleasepool {
        UllcMetalEncoder enc;
        if (!enc.init(1920u, 1080u, metal_shader_path)) {
            rep.summary_text = "[FAIL] T30: UllcMetalEncoder::init failed";
            return rep;
        }

        rep.device_name   = enc.device_name();
        rep.simd_width    = enc.simd_execution_width();
        rep.apple7_family = enc.supports_apple7_family();

        // ----------------------------------------------------------------------
        // 1) Load real `combo_a15` 1080p pair (or deterministic camera texture fallback)
        // ----------------------------------------------------------------------
        constexpr int W = 1920, vis_H = 1080, H = 1088, CW = 960, CH = 544;
        constexpr size_t kYSize  = size_t(W * H);
        constexpr size_t kUVSize = size_t(CW * CH);
        constexpr size_t kFrmSz  = kYSize + 2u * kUVSize;

        std::vector<uint8_t> f0(kFrmSz), f1(kFrmSz);
        rep.used_real_combo_a15 = try_load_combo_a15_pair(pair_combo_bin_path, f0, f1);
        if (!rep.used_real_combo_a15) {
            auto gen_cam = [](int frame_shift, uint8_t* dst) {
                uint8_t* y_p  = dst;
                uint8_t* cb_p = dst + kYSize;
                uint8_t* cr_p = dst + kYSize + kUVSize;
                for (int y = 0; y < H; ++y) {
                    const int sy = std::min(y, vis_H - 1) + frame_shift * 2;
                    for (int x = 0; x < W; ++x) {
                        const int sx = x + frame_shift * 7;
                        const int v = 42 + ((sx * 17 + sy * 11 + ((sx ^ sy) * 5)) % 172);
                        y_p[y * W + x] = static_cast<uint8_t>(v);
                    }
                }
                for (int y = 0; y < CH; ++y) {
                    const int sy = std::min(y, (vis_H / 2) - 1) + frame_shift;
                    for (int x = 0; x < CW; ++x) {
                        const int sx = x + frame_shift * 3;
                        cb_p[y * CW + x] = static_cast<uint8_t>(96 + ((sx * 7 + sy * 5) % 64));
                        cr_p[y * CW + x] = static_cast<uint8_t>(160 - ((sx * 5 + sy * 9) % 64));
                    }
                }
            };
            gen_cam(0, f0.data());
            gen_cam(1, f1.data());
        } else {
            // Ensure edge rows 1080..1087 / 540..543 in `f1` match row-1079/539 duplication of `'420f'` unpack!
            for (int r = vis_H; r < H; ++r) {
                std::memcpy(f1.data() + size_t(r) * W, f1.data() + size_t(vis_H - 1) * W, W);
            }
            for (int r = vis_H / 2; r < CH; ++r) {
                std::memcpy(f1.data() + kYSize + size_t(r) * CW,
                            f1.data() + kYSize + size_t((vis_H / 2) - 1) * CW, CW);
                std::memcpy(f1.data() + kYSize + kUVSize + size_t(r) * CW,
                            f1.data() + kYSize + kUVSize + size_t((vis_H / 2) - 1) * CW, CW);
            }
        }

        const uint8_t* f0_y  = f0.data();
        const uint8_t* f0_cb = f0.data() + kYSize;
        const uint8_t* f0_cr = f0.data() + kYSize + kUVSize;

        const uint8_t* f1_y  = f1.data();
        const uint8_t* f1_cb = f1.data() + kYSize;
        const uint8_t* f1_cr = f1.data() + kYSize + kUVSize;

        // Seed Slot 0 with `f0` (aligned 1088 rows preserved)
        if (!enc.upload_seed_slot_yuv(0u, W, H, f0_y, f0_cb, f0_cr, W, CW)) {
            rep.summary_text = "[FAIL] T30: upload_seed_slot_yuv failed";
            return rep;
        }

        // Create real IOSurface-backed `'420f'` `CVPixelBufferRef` (`1920x1080`) for `f1` -> tests zero-copy `k0`!
        NSDictionary* attrs = @{
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
            (id)kCVPixelBufferMetalCompatibilityKey  : @YES
        };
        CVPixelBufferRef pix_f1 = nullptr;
        if (CVPixelBufferCreate(kCFAllocatorDefault, W, vis_H,
                                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                (__bridge CFDictionaryRef)attrs, &pix_f1) != kCVReturnSuccess || !pix_f1) {
            rep.summary_text = "[FAIL] T30: CVPixelBufferCreate('420f') failed";
            return rep;
        }
        CVPixelBufferLockBaseAddress(pix_f1, 0);
        {
            auto* dst_y  = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pix_f1, 0));
            auto* dst_uv = static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pix_f1, 1));
            const size_t sy  = CVPixelBufferGetBytesPerRowOfPlane(pix_f1, 0);
            const size_t suv = CVPixelBufferGetBytesPerRowOfPlane(pix_f1, 1);
            for (int y = 0; y < vis_H; ++y) {
                std::memcpy(dst_y + size_t(y) * sy, f1_y + size_t(y) * W, W);
            }
            for (int y = 0; y < vis_H / 2; ++y) {
                for (int x = 0; x < CW; ++x) {
                    dst_uv[size_t(y) * suv + size_t(x) * 2u + 0u] = f1_cb[y * CW + x];
                    dst_uv[size_t(y) * suv + size_t(x) * 2u + 1u] = f1_cr[y * CW + x];
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pix_f1, 0);

        bool b0_callback_fired = false;
        size_t b0_callback_sbs = 0u;

        UllcMetalFrameInput in_combo{};
        in_combo.cv_pixel_buffer_420f  = pix_f1;
        in_combo.encode_width          = W;
        in_combo.encode_visible_height = vis_H;
        in_combo.frame_id              = 2u;
        in_combo.dst_slot              = 1u;
        in_combo.ref_slot              = 0u;
        in_combo.is_anchor_frame       = false;
        in_combo.ref_excludes_l2       = true;
        in_combo.batch_height_px       = 144;
        in_combo.eff_y_clean           = -1;
        in_combo.target_frame_bytes    = 72000u;
        in_combo.on_batch0_ready       = [&](std::span<const QuantizedSuperblock> b0_sbs, uint16_t) {
            b0_callback_fired = true;
            b0_callback_sbs   = b0_sbs.size();
        };

        std::vector<QuantizedSuperblock> combo_sbs;
        UllcMetalFrameOutput combo_out{};
        const bool ok_combo = enc.encode_frame(in_combo, combo_sbs, combo_out, /*compute_slot_hash=*/true);
        CVPixelBufferRelease(pix_f1);
        if (!ok_combo || !b0_callback_fired || b0_callback_sbs != 540u) {
            rep.summary_text = "[FAIL] T30: encode_frame(combo_a15) or cb1a Batch 0 callback failed";
            return rep;
        }

        // `k0_unpack_420f_to_planar_1088` unpack accuracy is implicitly verified to 0 LSB by `max_err_obmc_combo == 0`!
        verify_cpu_parity_for_frame(
            W, H, vis_H,
            f1_y, f1_cb, f1_cr,
            f0_y, f0_cb, f0_cr,
            combo_sbs, combo_out.solved_delta_q4, 144, -1, /*ref_excludes_l2=*/true,
            enc.last_residual_packed(),
            enc.last_coeff_packed(),
            enc.slot_luma_bytes(1u),
            enc.slot_cb_bytes(1u),
            enc.slot_cr_bytes(1u),
            rep.max_err_obmc_combo,
            rep.max_err_edct_combo,
            rep.max_err_recon_combo,
            rep.cpu_fnv1a_combo);
        rep.max_err_unpack_420f = rep.max_err_obmc_combo;
        rep.metal_fnv1a_combo   = combo_out.dst_slot_fnv1a64;
        dump_t30_vector("t30_combo.bin", W, H, combo_out.solved_delta_q4, 144u, true, rep.metal_fnv1a_combo,
                        f0_y, f0_cb, f0_cr, combo_sbs);

        // ----------------------------------------------------------------------
        // 2) `T17` Counter-Moving `+-48 px` (`96 px` Head-On Shear, `256x128` = 64 SBs)
        // ----------------------------------------------------------------------
        constexpr int SW = 256, SH = 128, SCW = 128, SCH = 64;
        std::vector<uint8_t> sh_ref_y(SW * SH, 128u), sh_cur_y(SW * SH, 128u);
        std::vector<uint8_t> sh_ref_cb(SCW * SCH, 120u), sh_cur_cb(SCW * SCH, 120u);
        std::vector<uint8_t> sh_ref_cr(SCW * SCH, 136u), sh_cur_cr(SCW * SCH, 136u);

        auto wall_noise = [](uint32_t s) noexcept -> int {
            s ^= s >> 16u; s *= 0x7feb352du; s ^= s >> 15u;
            return int(s & 1u);
        };
        auto fg_tex = [](int x, int y) noexcept -> uint8_t {
            return static_cast<uint8_t>(35 + ((x * 31 + y * 47 + ((x ^ y) * 17)) % 185));
        };
        for (int y = 0; y < SH; ++y) {
            for (int x = 0; x < SW; ++x) {
                sh_ref_y[size_t(y * SW + x)] = static_cast<uint8_t>(126 + ((x >> 4) & 1) + wall_noise(uint32_t(y * SW + x) ^ 0x1111u));
                sh_cur_y[size_t(y * SW + x)] = static_cast<uint8_t>(126 + ((x >> 4) & 1) + wall_noise(uint32_t(y * SW + x) ^ 0x2222u));
            }
        }
        for (int y = 32; y < 64; ++y) {
            for (int x = 64; x < 192; ++x) {
                const uint8_t v = fg_tex(x, y);
                sh_ref_y[size_t(y * SW + (x + 48))] = v;
                sh_cur_y[size_t(y * SW + x)]        = v;
            }
        }
        for (int y = 64; y < 96; ++y) {
            for (int x = 64; x < 192; ++x) {
                const uint8_t v = fg_tex(x + 200, y + 70);
                sh_ref_y[size_t(y * SW + (x - 48))] = v;
                sh_cur_y[size_t(y * SW + x)]        = v;
            }
        }

        if (!enc.upload_seed_slot_yuv(2u, SW, SH, sh_ref_y.data(), sh_ref_cb.data(), sh_ref_cr.data(), SW, SCW)) {
            rep.summary_text = "[FAIL] T30: upload_seed_slot_yuv(shear48) failed";
            return rep;
        }

        UllcMetalFrameInput in_shear{};
        in_shear.planar_y              = sh_cur_y.data();
        in_shear.planar_cb             = sh_cur_cb.data();
        in_shear.planar_cr             = sh_cur_cr.data();
        in_shear.src_width             = SW;
        in_shear.src_visible_height    = SH;
        in_shear.src_y_stride          = SW;
        in_shear.src_uv_stride         = SCW;
        in_shear.encode_width          = SW;
        in_shear.encode_visible_height = SH;
        in_shear.frame_id              = 3u;
        in_shear.dst_slot              = 3u;
        in_shear.ref_slot              = 2u;
        in_shear.is_anchor_frame       = false;
        in_shear.ref_excludes_l2       = false;
        in_shear.batch_height_px       = 64;
        in_shear.fixed_delta_q4        = 64u;

        std::vector<QuantizedSuperblock> shear_sbs;
        UllcMetalFrameOutput shear_out{};
        if (!enc.encode_frame(in_shear, shear_sbs, shear_out, /*compute_slot_hash=*/true)) {
            rep.summary_text = "[FAIL] T30: encode_frame(shear48) failed";
            return rep;
        }

        // Verify coarse/fine ME locked (0,0) on noisy wall and +-48 px (+-192 qpel) on interior shear bands!
        bool shear_mv_lock_ok = true;
        for (int sby = 0; sby < 8; ++sby) {
            for (int sbx = 0; sbx < 8; ++sbx) {
                const auto& qsb = shear_sbs[size_t(sby * 8 + sbx)];
                if (sby == 0 || sby == 7) {
                    if (qsb.mv_diff_qpel[0] != 0 || qsb.mv_diff_qpel[1] != 0) shear_mv_lock_ok = false;
                } else if (sbx == 3 || sbx == 4) {
                    if (sby == 2 || sby == 3) {
                        if (std::abs(int(qsb.mv_diff_qpel[0]) - 192) > 4) shear_mv_lock_ok = false;
                    } else if (sby == 4 || sby == 5) {
                        if (std::abs(int(qsb.mv_diff_qpel[0]) + 192) > 4) shear_mv_lock_ok = false;
                    }
                }
            }
        }

        int dummy_edct_err = -1;
        verify_cpu_parity_for_frame(
            SW, SH, SH,
            sh_cur_y.data(), sh_cur_cb.data(), sh_cur_cr.data(),
            sh_ref_y.data(), sh_ref_cb.data(), sh_ref_cr.data(),
            shear_sbs, shear_out.solved_delta_q4, 64, -1, /*ref_excludes_l2=*/false,
            enc.last_residual_packed(),
            enc.last_coeff_packed(),
            enc.slot_luma_bytes(3u),
            enc.slot_cb_bytes(3u),
            enc.slot_cr_bytes(3u),
            rep.max_err_obmc_shear48,
            dummy_edct_err,
            rep.max_err_recon_shear48,
            rep.cpu_fnv1a_shear48);
        rep.metal_fnv1a_shear48 = shear_out.dst_slot_fnv1a64;
        dump_t30_vector("t30_shear48.bin", SW, SH, shear_out.solved_delta_q4, 64u, false, rep.metal_fnv1a_shear48,
                        sh_ref_y.data(), sh_ref_cb.data(), sh_ref_cr.data(), shear_sbs);

        // ----------------------------------------------------------------------
        // 2b) ULLC-HE ("LU13") 1080p Parity + ALF rANS4 Bitstream Round-Trip (0 LSB!)
        //   Covers: 4-corner Planar Intra (`intra_row_begin..end` + occlusion Intra),
        //           4-class Perceptual AQ (`kAqScaleQ8` / `kAqInvScaleQ8`),
        //           `315/256` & `208/256` chroma step refinement,
        //           `bS == 0` Boundary-Strength Deblock8x8 gate (`ref_excludes_l2 = false`),
        //           and full `"LU13"` `encode_batch_rans4_alf` -> `decode_alf_packet_rans4`!
        // ----------------------------------------------------------------------
        {
            if (!enc.upload_seed_slot_yuv(0u, W, H, f0_y, f0_cb, f0_cr, W, CW)) {
                rep.summary_text = "[FAIL] T30: upload_seed_slot_yuv(LU13) failed";
                return rep;
            }
            UllcMetalFrameInput in_he{};
            in_he.planar_y              = f1_y;
            in_he.planar_cb             = f1_cb;
            in_he.planar_cr             = f1_cr;
            in_he.src_width             = W;
            in_he.src_visible_height    = vis_H;
            in_he.src_y_stride          = W;
            in_he.src_uv_stride         = CW;
            in_he.encode_width          = W;
            in_he.encode_visible_height = vis_H;
            in_he.frame_id              = 4u;
            in_he.dst_slot              = 4u;
            in_he.ref_slot              = 0u;
            in_he.is_anchor_frame       = false;
            in_he.ref_excludes_l2       = false;
            in_he.high_efficiency       = true;
            in_he.temporal_denoise      = false; // raw `f1` compared directly against CPU normative
            in_he.intra_row_begin       = 8;     // force rows 8..11 as 4-corner Planar Intra alongside Inter rows!
            in_he.intra_row_end         = 12;
            in_he.eff_y_clean           = 12 * 16;
            in_he.batch_height_px       = 144;
            in_he.target_frame_bytes    = 48000u;

            std::vector<QuantizedSuperblock> he_sbs;
            UllcMetalFrameOutput he_out{};
            if (!enc.encode_frame(in_he, he_sbs, he_out, /*compute_slot_hash=*/true) || he_sbs.size() != 4080u) {
                rep.summary_text = "[FAIL] T30: encode_frame(LU13) failed";
                return rep;
            }
            int he_obmc_err = -1, he_edct_err = -1;
            verify_cpu_parity_for_frame(
                W, H, vis_H,
                f1_y, f1_cb, f1_cr,
                f0_y, f0_cb, f0_cr,
                he_sbs, he_out.solved_delta_q4, 144, 12 * 16, /*ref_excludes_l2=*/false,
                enc.last_residual_packed(),
                enc.last_coeff_packed(),
                enc.slot_luma_bytes(4u),
                enc.slot_cb_bytes(4u),
                enc.slot_cr_bytes(4u),
                he_obmc_err,
                he_edct_err,
                rep.max_err_recon_he,
                rep.cpu_fnv1a_he,
                /*high_efficiency=*/true);
            if (he_obmc_err != 0 || he_edct_err != 0) {
                rep.max_err_recon_he = std::max({rep.max_err_recon_he, he_obmc_err, he_edct_err});
            }
            rep.metal_fnv1a_he = he_out.dst_slot_fnv1a64;

            // Verify coalesced "LU13" ALF rANS4 round-trip preserves 100% of superblocks & produces 0-LSB recon!
            std::vector<AlfPacket> he_pkts;
            const int16_t wire_eff = pack_alf_eff_y_and_dst_slot(static_cast<int16_t>(12 * 16), 4u);
            encode_batch_rans4_alf(he_sbs, 4u, 7u, 0u, he_out.solved_delta_q4, wire_eff,
                                   kAlfInFlagHighEfficiency, 8u, he_pkts);
            std::vector<QuantizedSuperblock> dec_sbs(4080u);
            ReferenceSlotBank rx_bank(W, H);
            AlfFrameRxTracker rx_trk{};
            bool alf_ok = !he_pkts.empty();
            for (const auto& pkt : he_pkts) {
                if (!decode_alf_packet_rans4({pkt.bytes.data(), pkt.size}, 8u, dec_sbs, &rx_bank, 4, &rx_trk)) {
                    alf_ok = false;
                }
            }
            for (size_t i = 0u; i < he_sbs.size() && alf_ok; ++i) {
                if (dec_sbs[i].is_intra != he_sbs[i].is_intra ||
                    dec_sbs[i].ref_slot != he_sbs[i].ref_slot ||
                    (dec_sbs[i].reserved[0] & 7u) != (he_sbs[i].reserved[0] & 7u) ||
                    std::memcmp(dec_sbs[i].mv_diff_qpel, he_sbs[i].mv_diff_qpel,
                                dec_sbs[i].is_intra ? 3u * sizeof(int16_t) : 4u * sizeof(int16_t)) != 0 ||
                    std::memcmp(dec_sbs[i].q, he_sbs[i].q, sizeof(he_sbs[i].q)) != 0) {
                    alf_ok = false;
                }
            }
            rep.he_alf_roundtrip_ok = alf_ok;

            // Re-seed slot 0 with `f0` before Section 3 hardware microsecond profiles!
            (void)enc.upload_seed_slot_yuv(0u, W, H, f0_y, f0_cb, f0_cr, W, CW);
        }

        // ----------------------------------------------------------------------
        // 3) Measure full 1920x1080 hardware microsecond per-stage GPU profile
        // ----------------------------------------------------------------------
        rep.profile = enc.profile_stages_us(10, 30);
        {
            // Real-content profiles: slot 0 still holds `f0`, `f1` is the current frame (combo_a15 pair).
            UllcMetalProfileFrame rf{};
            rf.y = f1_y; rf.cb = f1_cb; rf.cr = f1_cr; rf.y_stride = W; rf.uv_stride = CW;
            rf.target_frame_bytes = 35'000'000u / (60u * 8u);   // 72,916 B
            rep.profile_real35 = enc.profile_stages_us(10, 30, &rf);
            rf.target_frame_bytes = 65'000'000u / (60u * 8u);   // 135,416 B
            rep.profile_real65 = enc.profile_stages_us(10, 30, &rf);

            // Gate M6.2 clock metrology: A = invariant clock ceiling, B = real 60.00 fps cadence (+ pre-ignition).
            rf.target_frame_bytes = 35'000'000u / (60u * 8u);
            rep.profile_peak35 = enc.profile_stages_us(10, 60, &rf, UllcMetalProfileClock::SustainedPeak);
            rep.paced60_plain  = enc.profile_paced_us(&rf, 180, 1.0e6 / 60.0, 0.0);
            rep.paced60_pulse  = enc.profile_paced_us(&rf, 180, 1.0e6 / 60.0, 750.0);
            rf.target_frame_bytes = 65'000'000u / (60u * 8u);
            rep.profile_peak65 = enc.profile_stages_us(10, 60, &rf, UllcMetalProfileClock::SustainedPeak);
        }

        // ----------------------------------------------------------------------
        // 4) `T34`: adversarial `k3_obmc_pred` MV fields vs. CPU normative OBMC (overwrites all slots!)
        // ----------------------------------------------------------------------
        rep.k3_adv_cases       = 48;
        rep.k3_adv_mismatching = enc.verify_k3_adversarial_parity(0xC0FFEE11u, rep.k3_adv_cases, rep.k3_adv_max_err);
        enc.delta_solver_check(rep.delta_check_frames, rep.delta_check_max_abs, rep.delta_check_over1);

        rep.passed = (rep.max_err_unpack_420f   == 0) &&
                     (rep.max_err_obmc_combo    == 0) &&
                     (rep.max_err_edct_combo    == 0) &&
                     (rep.max_err_recon_combo   == 0) &&
                     (rep.metal_fnv1a_combo     == rep.cpu_fnv1a_combo) &&
                     (rep.max_err_obmc_shear48  == 0) &&
                     (rep.max_err_recon_shear48 == 0) &&
                     (rep.metal_fnv1a_shear48   == rep.cpu_fnv1a_shear48) &&
                     (rep.max_err_recon_he      == 0) &&
                     (rep.metal_fnv1a_he        == rep.cpu_fnv1a_he) &&
                     rep.he_alf_roundtrip_ok &&
                     shear_mv_lock_ok &&
                     (rep.k3_adv_mismatching    == 0) &&
                     (rep.k3_adv_max_err        == 0) &&
                     (rep.delta_check_over1     == 0u);

        char buf[3584]{};
        std::snprintf(
            buf, sizeof(buf),
            "[%s] T30 Silicon Parity & Profile on '%s' (simdWidth=%u, Apple7=%d, real_combo_a15=%d)\n"
            "  combo_a15 1080p: '420f'_err=%d LSB | OBMC_err=%d LSB | E-DCT_err=%d LSB | Recon+Deblock_err=%d LSB\n"
            "                   Metal_FNV1a=0x%016llx == CPU_FNV1a=0x%016llx\n"
            "  T17 +-48px shear: mv_lock=%s | OBMC_err=%d LSB | Recon+Deblock_err=%d LSB\n"
            "                    Metal_FNV1a=0x%016llx == CPU_FNV1a=0x%016llx\n"
            "  LU13 1080p HE   : Recon+bS0_Deblock_err=%d LSB | ALF_rANS4_roundtrip=%s\n"
            "                    Metal_FNV1a=0x%016llx == CPU_FNV1a=0x%016llx\n"
            "  1080p GPU Stage Profile (p50 hardware GPUEndTime - GPUStartTime):\n"
            "    k0_unpack_420f   = %7.1f us | k1_pyr4_coarse_me = %7.1f us | k2_me_fine      = %7.1f us\n"
            "    k3_obmc_pred     = %7.1f us | k4_edct_only      = %7.1f us | k5_probe_1/4    = %7.1f us (1/8: %.1f us)\n"
            "    k6_quant_b0(540) = %7.1f us | k6_quant_rest     = %7.1f us | k7_recon_deblock= %7.1f us\n"
            "    Fused Dual-CB    : cb0=%.1f us + cb1a=%.1f us + cb1b=%.1f us => total_gpu=%.1f us (b0_wall=%.1f us, total_wall=%.1f us)\n"
            "  1080p real combo_a15 @ 35 Mbps (72,916 B): k3=%.1f us | k4=%.1f us | k6_rest=%.1f us | k7=%.1f us => total_gpu=%.1f us (total_wall=%.1f us)\n"
            "  1080p real combo_a15 @ 65 Mbps (135,416 B): k3=%.1f us | k4=%.1f us | k6_rest=%.1f us | k7=%.1f us => total_gpu=%.1f us (total_wall=%.1f us)\n"
            "  T34 k3 adversarial MV fields: %d cases, %d mismatching, max_err=%d LSB",
            rep.passed ? "PASS" : "FAIL",
            rep.device_name.c_str(),
            rep.simd_width,
            rep.apple7_family ? 1 : 0,
            rep.used_real_combo_a15 ? 1 : 0,
            rep.max_err_unpack_420f,
            rep.max_err_obmc_combo,
            rep.max_err_edct_combo,
            rep.max_err_recon_combo,
            static_cast<unsigned long long>(rep.metal_fnv1a_combo),
            static_cast<unsigned long long>(rep.cpu_fnv1a_combo),
            shear_mv_lock_ok ? "OK" : "FAIL",
            rep.max_err_obmc_shear48,
            rep.max_err_recon_shear48,
            static_cast<unsigned long long>(rep.metal_fnv1a_shear48),
            static_cast<unsigned long long>(rep.cpu_fnv1a_shear48),
            rep.max_err_recon_he,
            rep.he_alf_roundtrip_ok ? "OK" : "FAIL",
            static_cast<unsigned long long>(rep.metal_fnv1a_he),
            static_cast<unsigned long long>(rep.cpu_fnv1a_he),
            rep.profile.k0_unpack_420f_us,
            rep.profile.k1_pyr4_coarse_me_us,
            rep.profile.k2_me_fine_us,
            rep.profile.k3_obmc_pred_us,
            rep.profile.k4_edct_only_us,
            rep.profile.k5_probe_q4_us,
            rep.profile.k5_probe_q8_us,
            rep.profile.k6_quant_b0_us,
            rep.profile.k6_quant_rest_us,
            rep.profile.k7_recon_deblock_us,
            rep.profile.fused_cb0_gpu_us,
            rep.profile.fused_cb1a_gpu_us,
            rep.profile.fused_cb1b_gpu_us,
            rep.profile.fused_total_gpu_us,
            rep.profile.fused_b0_wall_us,
            rep.profile.fused_total_wall_us,
            rep.profile_real35.k3_obmc_pred_us, rep.profile_real35.k4_edct_only_us,
            rep.profile_real35.k6_quant_rest_us, rep.profile_real35.k7_recon_deblock_us,
            rep.profile_real35.fused_total_gpu_us, rep.profile_real35.fused_total_wall_us,
            rep.profile_real65.k3_obmc_pred_us, rep.profile_real65.k4_edct_only_us,
            rep.profile_real65.k6_quant_rest_us, rep.profile_real65.k7_recon_deblock_us,
            rep.profile_real65.fused_total_gpu_us, rep.profile_real65.fused_total_wall_us,
            rep.k3_adv_cases, rep.k3_adv_mismatching, rep.k3_adv_max_err);
        rep.summary_text = buf;

        const auto& pa = rep.profile_peak35;
        const auto& pb = rep.profile_peak65;
        auto sum_k = [](const UllcMetalStageProfile& p) {
            return p.k0_unpack_420f_us + p.k1_pyr4_coarse_me_us + p.k2_me_fine_us + p.k3_obmc_pred_us +
                   p.k4_edct_only_us + p.k5_probe_q4_us + p.k6_quant_b0_us + p.k6_quant_rest_us + p.k7_recon_deblock_us;
        };
        auto paced_line = [&](const char* tag, const UllcMetalPacedProfile& q) {
            // Peak reference: the same k0..k5 chain submitted with no GPU idle gap (depth 1, gap 0).
            const double clk = (q.cb0_p50_us > 0.0) ? (pa.cb0_chain_gap_us[0] / q.cb0_p50_us) : 0.0;
            char ln[512]{};
            std::snprintf(ln, sizeof(ln),
                "    B %-12s x%d: tx_crit p50=%.1f p95=%.1f us | total_gpu p50=%.1f p95=%.1f us | cb0=%.1f us"
                " | span p50=%.1f us | clock~%.0f%% of peak (k4_eq=%.1f us) | wall p50=%.1f us, overruns=%d\n",
                tag, q.frames, q.crit_p50_us, q.crit_p95_us, q.total_p50_us, q.total_p95_us, q.cb0_p50_us, q.span_p50_us,
                100.0 * clk, (clk > 0.0) ? pa.k4_edct_only_us / clk : 0.0, q.wall_p50_us, q.overruns);
            return std::string(ln);
        };
        char cbuf[3072]{};
        std::snprintf(cbuf, sizeof(cbuf),
            "\n  Gate M6.2 clock metrology (real combo_a15, fused 3-CB cb0[k0..k5] + cb1a[k6a] + cb1b[k6b,k7a..c]):\n"
            "    A SustainedPeak 35M (pre-heat %.0f ms, stages pipelined <=3 CB in flight):\n"
            "      k0=%.1f k1=%.1f k2=%.1f k3=%.1f k4=%.1f k5=%.1f k6_b0=%.1f k6_rest=%.1f k7=%.1f => sum_k=%.1f us\n"
            "      fused x%d back-to-back: cb0=%.1f cb1a=%.1f cb1b=%.1f | tx_crit p50=%.1f p95=%.1f | total_gpu p50=%.1f p95=%.1f us | span p50=%.1f us | GPU busy %.0f%%\n"
            "      cb0 chain as 1 pipelined CB: k0..k3=%.1f | k0..k4=%.1f | k0..k5 serial=%.1f concurrent+barriers=%.1f split=%.1f | depth1=%.1f depth2=%.1f us\n"
            "      cb0 chain depth1 + CPU idle gap 0/0.1/0.3/1/3 ms: %.1f / %.1f / %.1f / %.1f / %.1f us\n"
            "    A SustainedPeak 65M: k3=%.1f k4=%.1f k7=%.1f sum_k=%.1f us | fused tx_crit p50=%.1f | total_gpu p50=%.1f p95=%.1f us | span p50=%.1f us\n",
            pa.preheat_ms,
            pa.k0_unpack_420f_us, pa.k1_pyr4_coarse_me_us, pa.k2_me_fine_us, pa.k3_obmc_pred_us, pa.k4_edct_only_us,
            pa.k5_probe_q4_us, pa.k6_quant_b0_us, pa.k6_quant_rest_us, pa.k7_recon_deblock_us, sum_k(pa),
            pa.fused_frames, pa.fused_cb0_gpu_us, pa.fused_cb1a_gpu_us, pa.fused_cb1b_gpu_us,
            pa.fused_crit_gpu_us, pa.fused_crit_p95_us, pa.fused_total_gpu_us, pa.fused_total_p95_us, pa.fused_span_us, pa.gpu_busy_pct,
            pa.cb0_prefix_k0_k3_us, pa.cb0_prefix_k0_k4_us,
            pa.cb0_chain_serial_us, pa.cb0_chain_concurrent_us, pa.cb0_chain_split_us,
            pa.cb0_chain_depth1_us, pa.cb0_chain_depth2_us,
            pa.cb0_chain_gap_us[0], pa.cb0_chain_gap_us[1], pa.cb0_chain_gap_us[2], pa.cb0_chain_gap_us[3], pa.cb0_chain_gap_us[4],
            pb.k3_obmc_pred_us, pb.k4_edct_only_us, pb.k7_recon_deblock_us, sum_k(pb),
            pb.fused_crit_gpu_us, pb.fused_total_gpu_us, pb.fused_total_p95_us, pb.fused_span_us);
        rep.summary_text += cbuf;
        rep.summary_text += paced_line("plain", rep.paced60_plain);
        rep.summary_text += paced_line("pulse-750us", rep.paced60_pulse);
        char dbuf[256]{};
        std::snprintf(dbuf, sizeof(dbuf),
            "  k5b GPU Δ* solve vs CPU reference: %llu frames, max|Δgpu-Δcpu|=%u q4, frames with |diff|>1: %llu\n",
            static_cast<unsigned long long>(rep.delta_check_frames), rep.delta_check_max_abs,
            static_cast<unsigned long long>(rep.delta_check_over1));
        rep.summary_text += dbuf;
        if (!rep.summary_text.empty() && rep.summary_text.back() == '\n') rep.summary_text.pop_back();
    }
    return rep;
}

} // namespace ullc

#endif // defined(__APPLE__)
