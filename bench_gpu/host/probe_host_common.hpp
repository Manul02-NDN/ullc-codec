#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ullc/delta_solver.hpp"
#include "ullc/types.hpp"

namespace ullc::bench {

inline constexpr uint32_t kSbCols        = 1920u / 32u; // 60
inline constexpr uint32_t kSbRows        = 1088u / 16u; // 68
inline constexpr uint32_t kTotalSb       = kSbCols * kSbRows; // 4080 workgroups @ 1080p
inline constexpr size_t   kTotalCoeffs   = static_cast<size_t>(kTotalSb) * 768u; // 3,133,440 int16 (6.27 MB)
inline constexpr uint32_t kProbeStripes  = 32u;
inline constexpr uint32_t kStripeStrideU32 = 16u; // 64 bytes = 1 cache line per stripe
inline constexpr size_t   kProbeBufWords = static_cast<size_t>(kProbeStripes) * kStripeStrideU32; // 512 uint32 = 2048 B

// Identical std140 / Metal constant layout (672 bytes)
struct alignas(16) ProbeParamsHost {
    uint32_t dims[4];                // sb_cols, sb_rows, bit_depth, stripe_mask (31u or 0u)
    uint32_t inv_delta_y_q16[6][4];  // [p][lay], .w = DC 0.75 * d_Y
    uint32_t delta_y_q4[6][4];       // [p][lay], .w = DC 0.75 * d_Y
    uint32_t inv_delta_uv_q16[6][4]; // [p][lay] {1.35, 1.55, 1.80} * d_Y
    uint32_t delta_uv_q4[6][4];      // [p][lay]
    uint32_t xi_theta_q16[4];        // xi_L0, xi_L1, xi_L2, theta_q16 (2621u == 0.04)
    float    lambda_fdct_y[8];       // [0..5] active
    float    lambda_fdct_uv[8];      // [0..5] active
    uint32_t rans_lut[16][4];        // [s_bin 0..15][ctx 0..3] packed affine geometric rANS LUT
    uint32_t freq_rank[4][4];        // 64 packed uint8 radial frequency ranks
};

inline std::array<int, 64> build_freq_order() {
    std::array<int, 64> order{};
    for (int i = 0; i < 64; ++i) order[static_cast<size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [](int a, int b) {
        const int ua = a / 8, va = a % 8, ub = b / 8, vb = b % 8;
        const int da = ua * ua + va * va, db = ub * ub + vb * vb;
        return (da != db) ? (da < db) : (a < b);
    });
    return order;
}

inline void fill_probe_params(ProbeParamsHost& params,
                              const std::array<uint16_t, kProbeCount>& grid_px_q4,
                              uint32_t stripe_mask,
                              uint32_t sb_cols = kSbCols,
                              uint32_t sb_rows = kSbRows) {
    std::memset(&params, 0, sizeof(ProbeParamsHost));
    params.dims[0] = sb_cols;
    params.dims[1] = sb_rows;
    params.dims[2] = 8u;
    params.dims[3] = stripe_mask;

    params.xi_theta_q16[0] = 17039u; // 0.26 in Q16
    params.xi_theta_q16[1] = 14418u; // 0.22 in Q16
    params.xi_theta_q16[2] = 12452u; // 0.19 in Q16
    params.xi_theta_q16[3] = kDefaultCentroidThetaQ16; // 2621u == 0.04

    // In 8-bit E-DCT (`prec = 2`, unnormalized butterfly gain = 8), 1.0 pixel step == 32.0 in E-DCT domain!
    static constexpr double kYMul[3]  = {0.85, 1.00, 1.20};
    static constexpr double kUvMul[3] = {1.35, 1.55, 1.80};
    for (size_t p = 0; p < kProbeCount; ++p) {
        const double d_px   = static_cast<double>(grid_px_q4[p]) / 16.0;
        const double d_freq = 32.0 * d_px;
        for (size_t lay = 0; lay < 3u; ++lay) {
            const uint32_t dy_q4  = static_cast<uint32_t>(std::clamp(std::llround(d_freq * kYMul[lay]  * 16.0), 16LL, 65535LL));
            const uint32_t duv_q4 = static_cast<uint32_t>(std::clamp(std::llround(d_freq * kUvMul[lay] * 16.0), 16LL, 65535LL));
            params.delta_y_q4[p][lay]       = dy_q4;
            params.inv_delta_y_q16[p][lay]  = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(dy_q4))));
            params.delta_uv_q4[p][lay]      = duv_q4;
            params.inv_delta_uv_q16[p][lay] = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(duv_q4))));
        }
        const uint32_t dc_q4 = static_cast<uint32_t>(std::clamp(std::llround(d_freq * 0.75 * 16.0), 16LL, 65535LL));
        params.delta_y_q4[p][3]      = dc_q4;
        params.inv_delta_y_q16[p][3] = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(dc_q4))));

        params.lambda_fdct_y[p]  = static_cast<float>(0.085 * d_freq * d_freq);
        params.lambda_fdct_uv[p] = static_cast<float>(0.085 * (1.55 * d_freq) * (1.55 * d_freq));
    }

    // Populate 256-byte UBO affine geometric rANS LUT matching StaticRansRom (4096-sum frequency table)
    static constexpr double kCtxMul[4] = {0.55, 0.95, 1.45, 2.20};
    for (int s = 0; s < 16; ++s) {
        const double base_mean = std::max(0.02, (1.35 * static_cast<double>(1u << s)) / 32.0);
        for (int c = 0; c < 4; ++c) {
            const double mu    = base_mean * kCtxMul[c];
            const double theta = std::clamp(mu / (1.0 + mu), 0.002, 0.965);
            double raw_p[33]{}, p_cur = 1.0 - theta, rem = 1.0;
            for (int a = 0; a < 32; ++a) { raw_p[a] = p_cur; rem -= p_cur; p_cur *= theta; }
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
            params.rans_lut[s][c] = c0_q7 | (slope_q7 << 11u) | (esc_q6 << 22u);
        }
    }

    // Pack 64 uint8 radial frequency positions: rank(0..63) -> pos = r*8 + c (0..63) directly!
    const auto order = build_freq_order();
    uint32_t* flat_rk = &params.freq_rank[0][0];
    for (int w = 0; w < 16; ++w) {
        flat_rk[w] = static_cast<uint32_t>(order[static_cast<size_t>(w * 4 + 0)])
                   | (static_cast<uint32_t>(order[static_cast<size_t>(w * 4 + 1)]) << 8u)
                   | (static_cast<uint32_t>(order[static_cast<size_t>(w * 4 + 2)]) << 16u)
                   | (static_cast<uint32_t>(order[static_cast<size_t>(w * 4 + 3)]) << 24u);
    }
}

// Natural camera-like 2D AR(1) + Laplacian photon-noise spatial residual (smooth omega^-3 spectrum, zero shelves!)
inline void build_natural_ar1_spatial_residual(int16_t* dst) {
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u01 = [&]() -> double {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        const uint64_t v = rng * 2685821657736338717ull;
        return (static_cast<double>((v >> 11) & 0x1FFFFFFFFFFFFFull) + 0.5) * (1.0 / 9007199254740992.0);
    };
    auto laplacian = [&](double scale) -> double {
        const double u = next_u01() - 0.5;
        return (u < 0.0) ? (scale * std::log(1.0 + 2.0 * u)) : (-scale * std::log(1.0 - 2.0 * u));
    };

    for (uint32_t sb = 0; sb < kTotalSb; ++sb) {
        const uint32_t sbx = sb % kSbCols, sby = sb / kSbCols;
        // Spatially varying texture activity across frame (like studio foreground + smoother backdrop)
        const double activity = 0.55 + 1.35 * (0.5 + 0.5 * std::sin(0.11 * sbx + 0.17 * sby));
        int16_t* base = dst + static_cast<size_t>(sb) * 768u;
        for (int b = 0; b < 12; ++b) {
            const bool is_uv = (b >= 8);
            const double rho = is_uv ? 0.82 : 0.74;
            const double scale = (is_uv ? 0.75 : 2.15) * activity;
            double blk[8][8]{};
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) {
                    const double pred = (r > 0 && c > 0) ? (0.5 * rho * (blk[r - 1][c] + blk[r][c - 1]))
                                      : ((r > 0) ? (rho * blk[r - 1][c]) : ((c > 0) ? (rho * blk[r][c - 1]) : 0.0));
                    const double photon = laplacian(0.85); // Uncorrelated sensor shot noise floor
                    blk[r][c] = pred + laplacian(scale) + photon;
                    base[b * 64 + r * 8 + c] = static_cast<int16_t>(std::clamp(std::llround(blk[r][c]), -255LL, 255LL));
                }
            }
        }
    }
}

inline bool load_spatial_residual_bin(const std::string& path, int16_t* dst) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    const size_t got = std::fread(dst, sizeof(int16_t), kTotalCoeffs, fp);
    std::fclose(fp);
    return got == kTotalCoeffs;
}

inline void reduce_probe_stripes(const uint32_t* stripes_ptr,
                                 uint32_t num_active_stripes,
                                 std::array<uint32_t, kProbeCount>& out_bits) {
    out_bits.fill(0u);
    for (uint32_t s = 0; s < num_active_stripes; ++s) {
        const uint32_t* row = stripes_ptr + s * kStripeStrideU32;
        for (size_t p = 0; p < kProbeCount; ++p) {
            out_bits[p] += row[p];
        }
    }
}

inline void reduce_probe_stripes_dual(const uint32_t* stripes_ptr,
                                      uint32_t num_active_stripes,
                                      std::array<uint32_t, kProbeCount>& out_all_bits,
                                      std::array<uint32_t, kProbeCount>& out_u0u1_bits) {
    out_all_bits.fill(0u);
    out_u0u1_bits.fill(0u);
    for (uint32_t s = 0; s < num_active_stripes; ++s) {
        const uint32_t* row = stripes_ptr + s * kStripeStrideU32;
        for (size_t p = 0; p < kProbeCount; ++p) {
            out_all_bits[p]  += row[p];
            out_u0u1_bits[p] += row[6u + p];
        }
    }
}

// Verifies 0-LSB bit-exact parity between GPU shader `CoeffOut` and CPU `libullc::forward_edct8x8`
inline int verify_gpu_edct_bit_exact(const int16_t* spatial_in, const int16_t* gpu_edct_out, uint32_t check_sbs = 256u) {
    const auto order = build_freq_order();
    int max_abs_diff = 0;
    const uint32_t step = std::max(1u, kTotalSb / check_sbs);
    for (uint32_t sb = 0; sb < kTotalSb; sb += step) {
        const int16_t* sp = spatial_in   + static_cast<size_t>(sb) * 768u;
        const int16_t* gp = gpu_edct_out + static_cast<size_t>(sb) * 768u;
        int16_t blk_c[12][64];
        for (int b = 0; b < 12; ++b) {
            forward_edct8x8(sp + b * 64, blk_c[b], 8);
        }
        for (int g = 0; g < 16; ++g) {
            for (int f = 0; f < 4; ++f) {
                for (int b = 0; b < 8; ++b) {
                    const int d = std::abs(static_cast<int>(gp[g * 32 + f * 8 + b]) - static_cast<int>(blk_c[b][order[g * 4 + f]]));
                    if (d > max_abs_diff) max_abs_diff = d;
                }
            }
        }
        for (int g = 0; g < 8; ++g) {
            for (int f = 0; f < 8; ++f) {
                for (int b = 0; b < 4; ++b) {
                    const int d = std::abs(static_cast<int>(gp[(16 + g) * 32 + f * 4 + b]) - static_cast<int>(blk_c[8 + b][order[g * 8 + f]]));
                    if (d > max_abs_diff) max_abs_diff = d;
                }
            }
        }
    }
    return max_abs_diff;
}

inline double percentile_us(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(
        v.size() - 1u,
        static_cast<size_t>(std::llround((p / 100.0) * static_cast<double>(v.size() - 1u))));
    return v[idx];
}

} // namespace ullc::bench
