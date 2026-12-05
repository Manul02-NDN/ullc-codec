#include <metal_stdlib>
using namespace metal;

// ULLC v12.2 (§4.6) — Apple Metal Fused 32x16 Superblock Normative 2D Integer E-DCT + 6-Point R(Δ) Probe
// Bit-exact twin of `obmc_fdct_probe.comp` (2D integer Loeffler E-DCT + 256B UBO rANS LUT + 32-stripe atomics).

struct ProbeParamsMetal {
    uint4  dims;              // x = sb_cols, y = sb_rows, z = bit_depth, w = stripe_mask (31u default, 0u single-line)
    uint4  inv_delta_y_q16[6];// .xyz = Luma L0/L1/L2, .w = DC 0.75*Δ_Y 1/Δ in Q16
    uint4  delta_y_q4[6];     // .xyz = Luma L0/L1/L2, .w = DC 0.75*Δ_Y Δ in Q4
    uint4  inv_delta_uv_q16[6];// .xyz = Chroma {1.35, 1.55, 1.80}*Δ_Y 1/Δ in Q16
    uint4  delta_uv_q4[6];    // .xyz = Chroma {1.35, 1.55, 1.80}*Δ_Y Δ in Q4
    uint4  xi_theta_q16;      // .xyz = xi_q16 {0.26, 0.22, 0.19}, .w = theta_q16 (2621u == 0.04)
    float  lambda_fdct_y[8];  // [0..5] active
    float  lambda_fdct_uv[8]; // [0..5] active
    uint4  rans_lut[16];      // 64 packed entries [s_bin 0..15][ctx 0..3]
    uint4  freq_rank[4];      // 64 packed uint8 radial frequency ranks
};

inline uint msb_u32(uint x) {
    return (x == 0u) ? 0u : (31u - clz(x));
}

inline void fdct8_1d_msl(int x0, int x1, int x2, int x3, int x4, int x5, int x6, int x7,
                         thread int& y0, thread int& y1, thread int& y2, thread int& y3,
                         thread int& y4, thread int& y5, thread int& y6, thread int& y7) {
    constexpr int kW1 = 11363, kW3 = 9633, kW5 = 6436, kW6 = 4433, kS6 = 10703, kW7 = 2260;
    int s07 = x0 + x7, d07 = x0 - x7;
    int s16 = x1 + x6, d16 = x1 - x6;
    int s25 = x2 + x5, d25 = x2 - x5;
    int s34 = x3 + x4, d34 = x3 - x4;

    int e0 = s07 + s34, e3 = s07 - s34;
    int e1 = s16 + s25, e2 = s16 - s25;

    y0 = e0 + e1;
    y4 = e0 - e1;
    y2 = (e2 * kW6 + e3 * kS6 + 4096) >> 13;
    y6 = (e3 * kW6 - e2 * kS6 + 4096) >> 13;

    y1 = (d07 * kW1 + d16 * kW3 + d25 * kW5 + d34 * kW7 + 4096) >> 13;
    y3 = (d07 * kW3 - d16 * kW7 - d25 * kW1 - d34 * kW5 + 4096) >> 13;
    y5 = (d07 * kW5 - d16 * kW1 + d25 * kW7 + d34 * kW3 + 4096) >> 13;
    y7 = (d07 * kW7 - d16 * kW5 + d25 * kW3 - d34 * kW1 + 4096) >> 13;
}

inline uint lookup_freq_rank_msl(constant ProbeParamsMetal& u, uint pos) {
    uint word = u.freq_rank[pos >> 4u][(pos >> 2u) & 3u];
    return (word >> ((pos & 3u) * 8u)) & 0xFFu;
}

inline int quant_deadzone_msl(int c, uint inv_delta_q16, uint xi_q16) {
    if (c == 0) return 0;
    int sgn = (c < 0) ? -1 : 1;
    uint mag = uint(abs(c));
    uint q = (mag * inv_delta_q16 + xi_q16) >> 16u;
    return sgn * int(min(q, 32767u));
}

inline int dequant_centroid_msl(int q, uint delta_q4, uint theta_q16) {
    if (q == 0) return 0;
    int sgn = (q < 0) ? -1 : 1;
    uint mag = uint(abs(q));
    uint r = (((mag << 16u) + theta_q16) * delta_q4 + (1u << 19u)) >> 20u;
    return sgn * int(min(r, 32767u));
}

inline uint codelen_rans_q8_msl(constant ProbeParamsMetal& u, uint s_bin, uint ctx, uint a) {
    uint packed = u.rans_lut[s_bin][ctx];
    uint c0_q8  = (packed & 0x7FFu) << 1u;
    if (a == 0u) return c0_q8;
    if (a < 32u) {
        uint slope_q8 = ((packed >> 11u) & 0x7FFu) << 1u;
        return c0_q8 + a * slope_q8 + 256u;
    }
    uint esc_q8 = (packed >> 22u) << 2u;
    uint eg_bits = 2u * msb_u32(a - 31u) + 2u;
    return esc_q8 + (eg_bits << 8u);
}

kernel void obmc_fdct_probe_32x16(
    device const short*       in_res           [[buffer(0)]],
    device short*             out_coeffs       [[buffer(1)]],
    device atomic_uint*       global_stripes   [[buffer(2)]],
    constant ProbeParamsMetal& u               [[buffer(3)]],
    uint                      wg_id            [[threadgroup_position_in_grid]],
    uint                      tid              [[thread_index_in_threadgroup]],
    uint                      simd_id          [[simdgroup_index_in_threadgroup]],
    uint                      hw_lane          [[thread_index_in_simdgroup]],
    uint                      simd_width       [[threads_per_simdgroup]])
{
    uint total_sb = u.dims.x * u.dims.y;
    if (wg_id >= total_sb) return;

    threadgroup int   s_blk[12][65];
    threadgroup short s_coeffs[24][32];
    threadgroup uint  s_rank_of_pos[64];
    threadgroup uint  s_cluster_bits_q8[4][6];
    threadgroup uint  s_cluster_nz_mask[4][6];

    // u.freq_rank stores pos_of_rank(tid); invert into s_rank_of_pos during initial load barrier!
    s_rank_of_pos[lookup_freq_rank_msl(u, tid)] = tid;

    uint sb_base = wg_id * 768u;
    int  prec    = clamp(10 - int(u.dims.z), 0, 2);

    for (uint k = 0u; k < 12u; ++k) {
        uint lin = k * 64u + tid;
        s_blk[lin >> 6u][lin & 63u] = int(in_res[sb_base + lin]) << prec;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row_id = tid; row_id < 96u; row_id += 64u) {
        uint blk = row_id >> 3u;
        uint ro  = (row_id & 7u) * 8u;
        int y0, y1, y2, y3, y4, y5, y6, y7;
        fdct8_1d_msl(s_blk[blk][ro + 0u], s_blk[blk][ro + 1u], s_blk[blk][ro + 2u], s_blk[blk][ro + 3u],
                     s_blk[blk][ro + 4u], s_blk[blk][ro + 5u], s_blk[blk][ro + 6u], s_blk[blk][ro + 7u],
                     y0, y1, y2, y3, y4, y5, y6, y7);
        s_blk[blk][ro + 0u] = y0; s_blk[blk][ro + 1u] = y1; s_blk[blk][ro + 2u] = y2; s_blk[blk][ro + 3u] = y3;
        s_blk[blk][ro + 4u] = y4; s_blk[blk][ro + 5u] = y5; s_blk[blk][ro + 6u] = y6; s_blk[blk][ro + 7u] = y7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col_id = tid; col_id < 96u; col_id += 64u) {
        uint blk = col_id >> 3u;
        uint c   = col_id & 7u;
        int y[8];
        fdct8_1d_msl(s_blk[blk][0u * 8u + c], s_blk[blk][1u * 8u + c],
                     s_blk[blk][2u * 8u + c], s_blk[blk][3u * 8u + c],
                     s_blk[blk][4u * 8u + c], s_blk[blk][5u * 8u + c],
                     s_blk[blk][6u * 8u + c], s_blk[blk][7u * 8u + c],
                     y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]);
        for (uint r = 0u; r < 8u; ++r) {
            short val  = short(clamp(y[r], -32767, 32767));
            uint  rank = s_rank_of_pos[r * 8u + c];
            if (blk < 8u) {
                s_coeffs[rank >> 2u][((rank & 3u) << 3u) + blk] = val;
            } else {
                s_coeffs[16u + (rank >> 3u)][((rank & 7u) << 2u) + (blk - 8u)] = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 12u; ++k) {
        uint lin = k * 64u + tid;
        out_coeffs[sb_base + lin] = s_coeffs[lin >> 5u][lin & 31u];
    }

    uint stripe_mask = u.dims.w & 0xFFu;
    uint sub_shift   = (u.dims.w >> 8u) & 0xFFu;
    uint frame_phase = (u.dims.w >> 16u) & 7u;
    if (sub_shift > 0u) {
        uint sbx = wg_id % u.dims.x;
        uint sby = wg_id / u.dims.x;
        uint row_perm = ((sby & 1u) << 1u) ^ ((sby >> 1u) & 1u);
        bool keep_probe = false;
        if (sub_shift == 2u) {
            keep_probe = ((sbx & 3u) == ((row_perm + frame_phase) & 3u));
        } else {
            uint rp = sby >> 1u;
            uint p4 = ((rp * 3u) + frame_phase) & 3u;
            keep_probe = ((sby & 1u) == 0u) ? ((sbx & 7u) == p4) : ((sbx & 7u) == (4u + p4));
        }
        if (!keep_probe) return;
    }

    uint sub_lane     = hw_lane & 15u;
    uint cluster_base = hw_lane & ~15u;
    uint cluster_id   = (simd_id * (simd_width >> 4u)) + (hw_lane >> 4u);

    ushort left_lane = ushort(cluster_base | ((sub_lane - 1u) & 15u));
    ushort top_lane  = ushort(cluster_base | ((sub_lane - 4u) & 15u));
    uint   r         = sub_lane >> 2u;
    uint   pc        = sub_lane & 3u;

    uint cluster_bits_q8[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    uint cluster_nz[6]      = {0u, 0u, 0u, 0u, 0u, 0u};

    for (uint iter = 0u; iter < 6u; ++iter) {
        uint g      = iter * 4u + cluster_id;
        bool is_uv  = (g >= 16u);
        uint lay    = is_uv ? ((g == 16u) ? 0u : ((g < 20u) ? 1u : 2u))
                            : ((g < 2u)   ? 0u : ((g < 8u)  ? 1u : 2u));
        bool is_dc  = (g == 0u && r == 0u);
        bool can_rdo_zero = is_uv ? (g >= 17u) : (g >= 2u);

        int   c0      = int(s_coeffs[g][2u * sub_lane]);
        int   c1      = int(s_coeffs[g][2u * sub_lane + 1u]);
        float e0_zero = float(c0) * float(c0) + float(c1) * float(c1);
        uint  xi_q16  = u.xi_theta_q16[lay];

        for (uint p = 0u; p < 6u; ++p) {
            uint inv_d = is_uv ? u.inv_delta_uv_q16[p][lay] : (is_dc ? u.inv_delta_y_q16[p].w : u.inv_delta_y_q16[p][lay]);
            uint dq4   = is_uv ? u.delta_uv_q4[p][lay]      : (is_dc ? u.delta_y_q4[p].w      : u.delta_y_q4[p][lay]);

            int  q0 = quant_deadzone_msl(c0, inv_d, xi_q16);
            int  q1 = quant_deadzone_msl(c1, inv_d, xi_q16);
            uint a0 = uint(abs(q0));
            uint a1 = uint(abs(q1));

            uint sum_a = a0 + a1;
            uint max_a = max(a0, a1);
            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                sum_a += simd_shuffle_xor(sum_a, mask);
                max_a  = max(max_a, simd_shuffle_xor(max_a, mask));
            }

            if (simd_all(sum_a == 0u)) {
                if (sub_lane == 0u) {
                    for (uint rem = p; rem < 6u; ++rem) cluster_bits_q8[rem] += 256u;
                }
                break;
            }

            uint a0_16   = min(a0, 0xFFFFu);
            uint a1_16   = min(a1, 0xFFFFu);
            uint sh_left = simd_shuffle(a1_16, left_lane);
            uint sh_top  = simd_shuffle((a1_16 << 16u) | a0_16, top_lane);

            uint  pair_bits_q8 = 0u;
            float gain_ssd     = 0.0f;
            bool  bypass       = (max_a >= (1u << (u.dims.z + 2u))) || (sum_a > 2048u);

            if (sum_a > 0u) {
                if (bypass) {
                    uint w = msb_u32(max_a) + 1u;
                    if (sub_lane == 0u) pair_bits_q8 = (4u + 32u * (w + 1u)) << 8u;
                } else {
                    uint s_bin = min(msb_u32(sum_a), 15u);
                    uint left0 = (pc > 0u) ? sh_left : 0u;
                    uint top_p = (r  > 0u) ? sh_top  : 0u;
                    uint ctx0  = min(msb_u32(1u + left0 + (top_p & 0xFFFFu)), 3u);
                    uint ctx1  = min(msb_u32(1u + a0_16 + (top_p >> 16u)),    3u);
                    pair_bits_q8 = codelen_rans_q8_msl(u, s_bin, ctx0, a0) + codelen_rans_q8_msl(u, s_bin, ctx1, a1);
                }

                int   d0 = c0 - dequant_centroid_msl(q0, dq4, u.xi_theta_q16.w);
                int   d1 = c1 - dequant_centroid_msl(q1, dq4, u.xi_theta_q16.w);
                gain_ssd = e0_zero - (float(d0) * float(d0) + float(d1) * float(d1));
            }

            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                pair_bits_q8 += simd_shuffle_xor(pair_bits_q8, mask);
                gain_ssd     += simd_shuffle_xor(gain_ssd, mask);
            }

            if (sub_lane == 0u) {
                uint total_grp_q8 = 256u;
                bool kept = false;
                if (sum_a > 0u) {
                    total_grp_q8 = pair_bits_q8 + (7u << 8u);
                    float net_bits = float(total_grp_q8 - 256u) * (1.0f / 256.0f);
                    float lam = is_uv ? u.lambda_fdct_uv[p] : u.lambda_fdct_y[p];
                    if (can_rdo_zero && gain_ssd <= lam * net_bits) {
                        total_grp_q8 = 256u;
                    } else {
                        kept = true;
                    }
                }
                cluster_bits_q8[p] += total_grp_q8;
                if (kept) cluster_nz[p] = 1u;
            }
        }
    }

    if (sub_lane == 0u) {
        for (uint p = 0u; p < 6u; ++p) {
            s_cluster_bits_q8[cluster_id][p] = cluster_bits_q8[p];
            s_cluster_nz_mask[cluster_id][p] = cluster_nz[p];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 6u) {
        uint any_nz = s_cluster_nz_mask[0][tid] | s_cluster_nz_mask[1][tid]
                    | s_cluster_nz_mask[2][tid] | s_cluster_nz_mask[3][tid];
        uint wg_bits_q8 = (any_nz == 0u)
                        ? 256u
                        : (256u + s_cluster_bits_q8[0][tid] + s_cluster_bits_q8[1][tid]
                                + s_cluster_bits_q8[2][tid] + s_cluster_bits_q8[3][tid]);
        uint stripe_base = (wg_id & stripe_mask) * 16u;
        atomic_fetch_add_explicit(&global_stripes[stripe_base + tid], ((wg_bits_q8 + 128u) >> 8u) << sub_shift, memory_order_relaxed);
    }
}
