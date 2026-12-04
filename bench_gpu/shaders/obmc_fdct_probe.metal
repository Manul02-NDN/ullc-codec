#include <metal_stdlib>
using namespace metal;

// ULLC v12.1 (§4.6) — Apple Metal 32x16 Superblock 2D FDCT + 16-Lane 6-Point R(Δ) Probe
// Uses convergent simd_all() + half-simdgroup simd_shuffle_xor(val, {8,4,2,1}) on Apple A15 / M-series.

struct ProbeParamsMetal {
    uint4  dims;             // x = sb_cols, y = sb_rows, z = bit_depth
    uint4  inv_delta_q16[6]; // Per-layer 1/Δ in Q16
    uint4  delta_q4[6];      // Per-layer Δ in Q4
    uint4  xi_theta_q16;     // x..z = xi_q16, w = theta_q16
    float  lambda_fdct[8];   // [0..5] active
    uint   scale_hdr_q8[64]; // >= 512u
};

inline uint msb_u32(uint x) {
    return (x == 0u) ? 0u : (31u - clz(x));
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

inline uint select_scale_or_bypass_msl(uint sum_a, uint max_a, uint bit_depth) {
    if (max_a >= (1u << (bit_depth + 2u)) || sum_a > 2048u) return 63u;
    return min(msb_u32(max(1u, sum_a)) * 4u, 62u);
}

inline uint codelen_lookup_q8_msl(uint s, uint ctx, uint a) {
    if (a == 0u) return 192u + (ctx << 4u);
    uint mag_bits = msb_u32(a) + 1u;
    uint scale_shift = s >> 3u;
    uint body_bits = max(1u, (mag_bits > scale_shift) ? (mag_bits - scale_shift + 1u) : 1u);
    return (body_bits + 1u) << 8u;
}

kernel void obmc_fdct_probe_32x16(
    device const short*       in_coeffs        [[buffer(0)]],
    device short*             out_coeffs       [[buffer(1)]],
    device atomic_uint*       global_probe_bits[[buffer(2)]],
    constant ProbeParamsMetal& u               [[buffer(3)]],
    uint                      wg_id            [[threadgroup_position_in_grid]],
    uint                      tid              [[thread_index_in_threadgroup]],
    uint                      simd_id          [[simdgroup_index_in_threadgroup]],
    uint                      hw_lane          [[thread_index_in_simdgroup]],
    uint                      simd_width       [[threads_per_simdgroup]])
{
    uint total_sb = u.dims.x * u.dims.y;
    if (wg_id >= total_sb) return;

    threadgroup short s_coeffs[24][32];
    threadgroup uint  s_cluster_bits_q8[4][6];

    uint sb_base = wg_id * 768u;
    for (uint k = 0u; k < 12u; ++k) {
        uint lin = tid + k * 64u;
        short v = in_coeffs[sb_base + lin];
        s_coeffs[lin >> 5u][lin & 31u] = v;
        out_coeffs[sb_base + lin] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_lane     = hw_lane & 15u;
    uint cluster_base = hw_lane & ~15u;
    uint cluster_id   = (simd_id * (simd_width >> 4u)) + (hw_lane >> 4u);

    ushort left_lane = ushort(cluster_base | ((sub_lane - 1u) & 15u));
    ushort top_lane  = ushort(cluster_base | ((sub_lane - 4u) & 15u));
    uint   r         = sub_lane >> 2u;
    uint   pc        = sub_lane & 3u;

    uint cluster_bits_q8[6] = {0u, 0u, 0u, 0u, 0u, 0u};

    for (uint iter = 0u; iter < 6u; ++iter) {
        uint g   = iter * 4u + cluster_id;
        uint lay = (g < 3u) ? 0u : ((g < 12u) ? 1u : 2u);
        int  c0  = int(s_coeffs[g][2u * sub_lane]);
        int  c1  = int(s_coeffs[g][2u * sub_lane + 1u]);
        float e0_zero = float(c0 * c0) + float(c1 * c1);
        uint xi_q16   = u.xi_theta_q16[lay];

        for (uint p = 0u; p < 6u; ++p) {
            int  q0 = quant_deadzone_msl(c0, u.inv_delta_q16[p][lay], xi_q16);
            int  q1 = quant_deadzone_msl(c1, u.inv_delta_q16[p][lay], xi_q16);
            uint a0 = uint(abs(q0));
            uint a1 = uint(abs(q1));

            uint sum_a = a0 + a1;
            uint max_a = max(a0, a1);
            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                sum_a += simd_shuffle_xor(sum_a, mask);
                max_a  = max(max_a, simd_shuffle_xor(max_a, mask));
            }

            // Convergent SIMD early-exit compliant with Metal Shading Language Spec §6.9.2
            if (simd_all(sum_a == 0u)) {
                if (sub_lane == 0u) cluster_bits_q8[p] += 256u;
                continue;
            }

            uint a0_16   = min(a0, 0xFFFFu);
            uint a1_16   = min(a1, 0xFFFFu);
            uint sh_left = simd_shuffle(a1_16, left_lane);
            uint sh_top  = simd_shuffle((a1_16 << 16u) | a0_16, top_lane);

            uint  pair_bits_q8 = 0u;
            float gain_ssd     = 0.0f;
            uint  s            = 0u;

            if (sum_a > 0u) {
                s = select_scale_or_bypass_msl(sum_a, max_a, u.dims.z);
                if (s == 63u) {
                    uint w = msb_u32(max_a) + 1u;
                    if (sub_lane == 0u) pair_bits_q8 = (4u + 32u * (w + 1u)) << 8u;
                } else {
                    uint left0 = (pc > 0u) ? sh_left : 0u;
                    uint top_p = (r  > 0u) ? sh_top  : 0u;
                    uint ctx0  = min(msb_u32(1u + left0 + (top_p & 0xFFFFu)), 3u);
                    uint ctx1  = min(msb_u32(1u + a0_16 + (top_p >> 16u)),    3u);
                    pair_bits_q8 = codelen_lookup_q8_msl(s, ctx0, a0) + codelen_lookup_q8_msl(s, ctx1, a1);
                }

                int d0 = c0 - dequant_centroid_msl(q0, u.delta_q4[p][lay], u.xi_theta_q16.w);
                int d1 = c1 - dequant_centroid_msl(q1, u.delta_q4[p][lay], u.xi_theta_q16.w);
                gain_ssd = e0_zero - (float(d0 * d0) + float(d1 * d1));
            }

            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                pair_bits_q8 += simd_shuffle_xor(pair_bits_q8, mask);
                gain_ssd     += simd_shuffle_xor(gain_ssd, mask);
            }

            if (sub_lane == 0u) {
                uint total_grp_q8 = 256u;
                if (sum_a > 0u) {
                    total_grp_q8 = pair_bits_q8 + u.scale_hdr_q8[s];
                    float net_bits = float(total_grp_q8 - 256u) * (1.0f / 256.0f);
                    if (g >= 3u && gain_ssd <= u.lambda_fdct[p] * net_bits) {
                        total_grp_q8 = 256u;
                    }
                }
                cluster_bits_q8[p] += total_grp_q8;
            }
        }
    }

    if (sub_lane == 0u) {
        for (uint p = 0u; p < 6u; ++p) {
            s_cluster_bits_q8[cluster_id][p] = cluster_bits_q8[p];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 6u) {
        uint wg_bits_q8 = s_cluster_bits_q8[0][tid] + s_cluster_bits_q8[1][tid]
                        + s_cluster_bits_q8[2][tid] + s_cluster_bits_q8[3][tid];
        atomic_fetch_add_explicit(&global_probe_bits[tid], (wg_bits_q8 + 128u) >> 8u, memory_order_relaxed);
    }
}
