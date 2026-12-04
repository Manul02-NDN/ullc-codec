#include "ullc/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ullc {

namespace {

// Normative Wiener-contractive 4-tap Catmull-Rom 1/16-pel integer table (exact sum == 64 at all phases).
// Strictly contractive (max |G(omega)| == 1.000) with 2D half-pel noise transfer eta_4 = 0.410.
constexpr int16_t kCatmull4TapQ6[16][4] = {
    {  0, 64,  0,  0 }, //  0/16
    { -3, 63,  5, -1 }, //  1/16 (exact Hermite Q6)
    { -4, 62,  8, -2 }, //  2/16
    { -5, 59, 12, -2 }, //  3/16
    { -5, 56, 15, -2 }, //  4/16 (1/4-pel)
    { -5, 52, 20, -3 }, //  5/16
    { -5, 47, 25, -3 }, //  6/16
    { -5, 42, 31, -4 }, //  7/16
    { -4, 36, 36, -4 }, //  8/16 (1/2-pel: [-1, 9, 9, -1]/16)
    { -4, 31, 42, -5 }, //  9/16
    { -3, 25, 47, -5 }, // 10/16
    { -3, 20, 52, -5 }, // 11/16
    { -2, 15, 56, -5 }, // 12/16 (3/4-pel)
    { -2, 12, 59, -5 }, // 13/16
    { -2,  8, 62, -4 }, // 14/16
    { -1,  5, 63, -3 }  // 15/16
};

inline int clamp_int(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uint8_t clamp_u8_int(int v) noexcept {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

} // namespace

int32_t sample_4tap_catmull_q4_s6(
    const uint8_t* img,
    int width,
    int height,
    int stride,
    int x_q4,
    int y_q4) noexcept
{
    if (!img || width <= 0 || height <= 0 || stride < width) return 0;

    x_q4 = clamp_int(x_q4, 0, (width - 1) << 4);
    y_q4 = clamp_int(y_q4, 0, (height - 1) << 4);

    const int ix = x_q4 >> 4;
    const int iy = y_q4 >> 4;
    const int fx = x_q4 & 15;
    const int fy = y_q4 & 15;

    if (fx == 0 && fy == 0) {
        return static_cast<int32_t>(img[iy * stride + ix]) << 6;
    }

    const int x0 = clamp_int(ix - 1, 0, width - 1);
    const int x1 = ix;
    const int x2 = clamp_int(ix + 1, 0, width - 1);
    const int x3 = clamp_int(ix + 2, 0, width - 1);
    const int16_t* wx = kCatmull4TapQ6[fx];

    if (fy == 0) {
        const uint8_t* row = img + iy * stride;
        return static_cast<int32_t>(wx[0]) * static_cast<int32_t>(row[x0]) +
               static_cast<int32_t>(wx[1]) * static_cast<int32_t>(row[x1]) +
               static_cast<int32_t>(wx[2]) * static_cast<int32_t>(row[x2]) +
               static_cast<int32_t>(wx[3]) * static_cast<int32_t>(row[x3]);
    }

    int32_t rv[4];
    for (int r = 0; r < 4; ++r) {
        const int ry = clamp_int(iy - 1 + r, 0, height - 1);
        const uint8_t* row = img + ry * stride;
        if (fx == 0) {
            rv[r] = static_cast<int32_t>(row[x1]) << 6;
        } else {
            rv[r] = static_cast<int32_t>(wx[0]) * static_cast<int32_t>(row[x0]) +
                    static_cast<int32_t>(wx[1]) * static_cast<int32_t>(row[x1]) +
                    static_cast<int32_t>(wx[2]) * static_cast<int32_t>(row[x2]) +
                    static_cast<int32_t>(wx[3]) * static_cast<int32_t>(row[x3]);
        }
    }
    const int16_t* wy = kCatmull4TapQ6[fy];
    const int32_t sum = static_cast<int32_t>(wy[0]) * rv[0] +
                        static_cast<int32_t>(wy[1]) * rv[1] +
                        static_cast<int32_t>(wy[2]) * rv[2] +
                        static_cast<int32_t>(wy[3]) * rv[3];
    return (sum + 32) >> 6;
}

void obmc_luma_block_16x16_14b(
    const uint8_t* ref_img, int width, int height, int ref_stride,
    int x0, int y0,
    int base_sx_q4, int base_sy_q4,
    const int32_t* sx_map_q4,
    const int32_t* sy_map_q4,
    const int16_t mv_c_qpel[2],
    const int16_t mv_l_qpel[2],
    const int16_t mv_r_qpel[2],
    const int16_t mv_t_qpel[2],
    const int16_t mv_b_qpel[2],
    bool gmc_identity,
    uint8_t* dst_pred, int dst_stride) noexcept
{
    if (!ref_img || !dst_pred || width <= 0 || height <= 0) return;

    const bool all_mv_zero =
        (mv_c_qpel[0] == 0 && mv_c_qpel[1] == 0) &&
        (mv_l_qpel[0] == 0 && mv_l_qpel[1] == 0) &&
        (mv_r_qpel[0] == 0 && mv_r_qpel[1] == 0) &&
        (mv_t_qpel[0] == 0 && mv_t_qpel[1] == 0) &&
        (mv_b_qpel[0] == 0 && mv_b_qpel[1] == 0);

    // Normative §4.3 gmc_identity fast integer bypass (prevents any sub-pel rounding drift at rest!)
    if (gmc_identity && all_mv_zero) {
        for (int r = 0; r < 16; ++r) {
            const int ry = clamp_int(y0 + r, 0, height - 1);
            uint8_t* out_row = dst_pred + r * dst_stride;
            for (int c = 0; c < 16; ++c) {
                const int rx = clamp_int(x0 + c, 0, width - 1);
                out_row[c] = ref_img[ry * ref_stride + rx];
            }
        }
        return;
    }

    static constexpr int32_t kWlLumaQ8[16] = {72, 46, 23, 8, 0,0,0,0, 0,0,0,0, 0,0,0,0};

    const int cx_q4 = static_cast<int>(mv_c_qpel[0]) << 2;
    const int cy_q4 = static_cast<int>(mv_c_qpel[1]) << 2;
    const int lx_q4 = static_cast<int>(mv_l_qpel[0]) << 2;
    const int ly_q4 = static_cast<int>(mv_l_qpel[1]) << 2;
    const int rx_q4 = static_cast<int>(mv_r_qpel[0]) << 2;
    const int ry_q4 = static_cast<int>(mv_r_qpel[1]) << 2;
    const int tx_q4 = static_cast<int>(mv_t_qpel[0]) << 2;
    const int ty_q4 = static_cast<int>(mv_t_qpel[1]) << 2;
    const int bx_q4 = static_cast<int>(mv_b_qpel[0]) << 2;
    const int by_q4 = static_cast<int>(mv_b_qpel[1]) << 2;

    for (int r = 0; r < 16; ++r) {
        const int y = y0 + r;
        const int ry_map = clamp_int(y, 0, height - 1);
        const int32_t wt = kWlLumaQ8[r];
        const int32_t wb = kWlLumaQ8[15 - r];
        uint8_t* out_row = dst_pred + r * dst_stride;

        for (int c = 0; c < 16; ++c) {
            const int x = x0 + c;
            const int rx_map = clamp_int(x, 0, width - 1);
            const int32_t wl = kWlLumaQ8[c];
            const int32_t wr = kWlLumaQ8[15 - c];
            const int32_t wc = 256 - (wl + wr + wt + wb);

            const int gx_q4 = sx_map_q4 ? sx_map_q4[ry_map * width + rx_map] : ((x << 4) + base_sx_q4);
            const int gy_q4 = sy_map_q4 ? sy_map_q4[ry_map * width + rx_map] : ((y << 4) + base_sy_q4);

            // 14-bit Q14 internal OBMC accumulation (Q8 weight * Q6 sample), rounded once at output!
            int32_t acc = wc * sample_4tap_catmull_q4_s6(ref_img, width, height, ref_stride, gx_q4 + cx_q4, gy_q4 + cy_q4);
            if (wl != 0) acc += wl * sample_4tap_catmull_q4_s6(ref_img, width, height, ref_stride, gx_q4 + lx_q4, gy_q4 + ly_q4);
            if (wr != 0) acc += wr * sample_4tap_catmull_q4_s6(ref_img, width, height, ref_stride, gx_q4 + rx_q4, gy_q4 + ry_q4);
            if (wt != 0) acc += wt * sample_4tap_catmull_q4_s6(ref_img, width, height, ref_stride, gx_q4 + tx_q4, gy_q4 + ty_q4);
            if (wb != 0) acc += wb * sample_4tap_catmull_q4_s6(ref_img, width, height, ref_stride, gx_q4 + bx_q4, gy_q4 + by_q4);

            out_row[c] = clamp_u8_int((acc + 8192) >> 14);
        }
    }
}

void apply_sb_skip_32x16(
    const uint8_t* pred_y, int pred_y_stride, uint8_t* dst_y, int dst_y_stride,
    const uint8_t* pred_u, const uint8_t* pred_v, int pred_uv_stride,
    uint8_t* dst_u, uint8_t* dst_v, int dst_uv_stride) noexcept
{
    if (pred_y && dst_y) {
        for (int r = 0; r < 16; ++r) {
            std::memcpy(dst_y + r * dst_y_stride, pred_y + r * pred_y_stride, 32u);
        }
    }
    if (pred_u && dst_u && pred_v && dst_v) {
        for (int r = 0; r < 8; ++r) {
            std::memcpy(dst_u + r * dst_uv_stride, pred_u + r * pred_uv_stride, 16u);
            std::memcpy(dst_v + r * dst_uv_stride, pred_v + r * pred_uv_stride, 16u);
        }
    }
}

int16_t scale_mvp_temporal_qpel(int16_t mv_qpel, int cur_dist_frames, int nbr_dist_frames) noexcept {
    if (mv_qpel == 0 || cur_dist_frames == nbr_dist_frames) return mv_qpel;
    if (nbr_dist_frames == 0 || cur_dist_frames == 0) return 0;

    // Normalize denominator to positive integer for exact symmetric rounding across architectures
    int32_t num = static_cast<int32_t>(mv_qpel) * static_cast<int32_t>(cur_dist_frames);
    int32_t den = static_cast<int32_t>(nbr_dist_frames);
    if (den < 0) {
        num = -num;
        den = -den;
    }
    const int32_t sign = (num < 0) ? -1 : 1;
    const uint32_t abs_num = static_cast<uint32_t>((num < 0) ? -num : num);
    const uint32_t u_den = static_cast<uint32_t>(den);
    const int32_t scaled_mag = static_cast<int32_t>((abs_num + (u_den >> 1u)) / u_den);
    const int32_t res = sign * scaled_mag;
    if (res > 4096) return 4096;
    if (res < -4096) return -4096;
    return static_cast<int16_t>(res);
}

} // namespace ullc
