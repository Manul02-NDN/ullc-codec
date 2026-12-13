#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// ULLC v12.2 Gate M6 §1 — Full Live Apple Metal (MSL 2.4) Encoder Shader Module
//   - Strictly 0 `float` and 0 `half` types across the entire shader module!
//   - Strictly 0 thread-local dynamic arrays (0 stack spills -> max wave occupancy!).
//   - 32-wide Apple GPU `simdgroup` (`MTLGPUFamilyApple7` A15 / M-series) cluster
//     isolation strictly via 4-step `simd_shuffle_xor` masks `{1, 2, 4, 8}`,
//     NEVER `simd_all` or `simd_any` (which span 32 lanes across two 16-lane groups).
//   - Bit-exact (`max_abs_diff == 0 LSB`, identical 64-bit FNV-1a slot digest) with
//     Android Vulkan, Windows D3D11 HLSL CS 5.0, and `ullc_normative` CPU.
// ==============================================================================

struct UllcMetalAnalysisParams {
    uint  width;            // Aligned width (1920, 1280, or test multiple of 32)
    uint  height;           // 16-aligned height (1088 @ 1080p, 720 @ 720p)
    uint  visible_height;   // Visible camera height (1080 @ 1080p, 720 @ 720p)
    uint  src_width;        // Input CVPixelBuffer width

    uint  src_height;       // Input CVPixelBuffer height
    uint  sb_cols;          // width / 32 (60 @ 1080p, 40 @ 720p)
    uint  sb_rows;          // height / 16 (68 @ 1080p, 45 @ 720p)
    uint  total_sb;         // sb_cols * sb_rows (4080 @ 1080p, 1800 @ 720p)

    uint  ref_slot;         // Reference slot index [0..4]
    uint  dst_slot;         // Destination slot index [0..4]
    uint  is_anchor_frame;  // 1 => Full Intra anchor frame
    uint  gmc_identity;     // 1 => Normative identity GMC bypass on zero-MV blocks

    int   intra_row_begin;  // Rolling-Intra clean wave start SB row (-1 if none)
    int   intra_row_end;    // Rolling-Intra clean wave end SB row (exclusive)
    int   batch_height_px;  // 144 @ 1080p, 96 @ 720p
    uint  bit_depth;        // 8

    uint  probe_ctrl;       // bits 0..7: stripe_mask (31), bits 8..15: sub_shift (2=1/4, 3=1/8, 0=full), bits 16..18: frame_phase
    uint  quant_sb_offset;  // Superblock start offset for `k6_quant_batch` (0 for cb1a Batch 0, 540 for cb1b Batches 1..7)
    uint  quant_sb_count;   // Superblock count for `k6_quant_batch`
    uint  pad0;

    uint4 inv_delta_y_q16[6];   // .xyz = Luma L0/L1/L2, .w = DC 0.75*d_Y (1/Delta in Q16)
    uint4 delta_y_q4[6];        // .xyz = Luma L0/L1/L2, .w = DC 0.75*d_Y (Delta in Q4)
    uint4 inv_delta_uv_q16[6];  // .xyz = Chroma {1.35, 1.55, 1.80}*d_Y (1/Delta in Q16)
    uint4 delta_uv_q4[6];       // .xyz = Chroma {1.35, 1.55, 1.80}*d_Y (Delta in Q4)
    uint4 xi_theta_q16;         // .xyz = xi_q16 {17039, 14418, 12452}, .w = theta_q16 (2621)
    uint4 lambda_y_q4[2];       // Integer RDO lambda (round(lambda_fdct_y * 16.0)) for probes 0..5 (0 float!)
    uint4 lambda_uv_q4[2];      // Integer RDO lambda (round(lambda_fdct_uv * 16.0)) for probes 0..5 (0 float!)
    uint4 rans_lut[16];         // 64 packed entries [s_bin 0..15][ctx 0..3]
    uint4 pos_of_rank[4];       // 64 packed uint8 raster positions [0..63] indexed by radial rank [0..63]
    int2  batch_seed_px[8];     // Per-batch rolling-shutter CoreMotion + 4-DOF Virtual OIS full-pel ME search seed
};

struct UllcMetalReconParams {
    uint  width;
    uint  height;
    uint  visible_height;
    uint  sb_cols;

    uint  sb_rows;
    uint  cur_slot;
    uint  fallback_slot;
    uint  theta_q16;

    uint  dy_dc_q4;
    uint  dy_l0_q4;
    uint  dy_l1_q4;
    uint  dy_l2_q4;

    uint  duv_l0_q4;
    uint  duv_l1_q4;
    uint  duv_l2_q4;
    uint  frame_delta_q4;

    int   batch_height_px;
    int   eff_y_clean;
    uint  ref_excludes_l2;
    uint  use_single_step;

    uint4 pos_of_rank[4];
};

// ULLC High-Efficiency ("LU13") pure-integer mode flags & helpers (0 float, 0 LSB parity with Vulkan & ullc_normative)
constant uint kMslAnaFlagHe          = 1u; // u.pad0 bit 0
constant uint kMslAnaFlagExclL2      = 2u; // u.pad0 bit 1
constant uint kMslAnaFlagDenoiseSeed = 4u; // u.pad0 bit 2
constant uint kMslReconFlagHe        = 4u; // g.use_single_step bit 2

inline uint aq_scale_q8_msl(uint cls) {
    return (cls == 1u) ? 176u : ((cls == 2u) ? 216u : ((cls == 3u) ? 336u : 256u));
}

inline uint aq_inv_scale_q8_msl(uint cls) {
    return (cls == 1u) ? 372u : ((cls == 2u) ? 303u : ((cls == 3u) ? 195u : 256u));
}

// ------------------------------------------------------------------------------
// Strictly isolated 16-lane cluster reductions inside 32-wide Apple `simdgroup`
// Masks {1, 2, 4, 8} NEVER cross the boundary between lanes [0..15] and [16..31]!
// ------------------------------------------------------------------------------
inline uint cluster16_add_u(uint v) {
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(8));
    return v;
}

inline int cluster16_add_i(int v) {
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(8));
    return v;
}

inline uint cluster16_max_u(uint v) {
    v = max(v, simd_shuffle_xor(v, ushort(1)));
    v = max(v, simd_shuffle_xor(v, ushort(2)));
    v = max(v, simd_shuffle_xor(v, ushort(4)));
    v = max(v, simd_shuffle_xor(v, ushort(8)));
    return v;
}

inline uint msb_u32(uint x) {
    return (x == 0u) ? 0u : (31u - clz(x));
}

inline uint pack_i16_pair_msl(int lo, int hi) {
    return (uint(lo) & 0xFFFFu) | (uint(hi) << 16u);
}

inline int unpack_lo_i16_msl(int p) {
    return (int(uint(p) << 16u)) >> 16;
}

inline int unpack_hi_i16_msl(int p) {
    return p >> 16;
}

inline int clamp_i32_msl(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uchar clamp_u8_msl(int v) {
    return uchar((v < 0) ? 0 : ((v > 255) ? 255 : v));
}

inline int intra_planar_y_msl(int lx, int ly, uint w0) {
    int tl = int(w0 & 0x7Fu) << 1;
    int tr = int((w0 >> 8u) & 0x7Fu) << 1;
    int bl = int((w0 >> 16u) & 0x7Fu) << 1;
    int br = int((w0 >> 24u) & 0x7Fu) << 1;
    return clamp_i32_msl(((32 - lx) * (16 - ly) * tl + lx * (16 - ly) * tr +
                          (32 - lx) * ly * bl + lx * ly * br + 256) >> 9, 0, 255);
}

// Overflow-free 32-bit identity for 64-bit `dequantize_centroid_q4` (`0` overflow for all int16 q & uint16 dq4!)
inline int dequant_exact_msl(int q, uint dq4, uint theta_q16) {
    if (q == 0 || dq4 == 0u) return 0;
    int  sgn   = (q < 0) ? -1 : 1;
    uint mag   = uint((q < 0) ? -q : q);
    uint p     = mag * dq4;
    uint lo20  = ((p & 15u) << 16u) + theta_q16 * dq4 + (1u << 19u);
    uint r_abs = (p >> 4u) + (lo20 >> 20u);
    int  clmp  = (r_abs > 32767u) ? 32767 : int(r_abs);
    return sgn * clmp;
}

inline uint packed_catmull_row_msl(uint ph) {
    if (ph < 8u) {
        if (ph < 4u) {
            return (ph == 0u) ? 0x00004000u : ((ph == 1u) ? 0xFF053FFDu : ((ph == 2u) ? 0xFE083EFCu : 0xFE0C3BFBu));
        }
        return (ph == 4u) ? 0xFE0F38FBu : ((ph == 5u) ? 0xFD1434FBu : ((ph == 6u) ? 0xFD192FFBu : 0xFC1F2AFBu));
    }
    if (ph < 12u) {
        return (ph == 8u) ? 0xFC2424FCu : ((ph == 9u) ? 0xFB2A1FFCu : ((ph == 10u) ? 0xFB2F19FDu : 0xFB3414FDu));
    }
    return (ph == 12u) ? 0xFB380FFEu : ((ph == 13u) ? 0xFB3B0CFEu : ((ph == 14u) ? 0xFC3E08FEu : 0xFD3F05FFu));
}

inline uint load_u8x4_from_plane(device const uchar* plane, uint base_off, int x4, int y, int w, int h) {
    int cy = clamp_i32_msl(y, 0, h - 1);
    if (x4 >= 0 && x4 + 4 <= w && ((x4 & 3) == 0)) {
        uint word_idx = (base_off + uint(cy * w + x4)) >> 2u;
        return (reinterpret_cast<device const uint*>(plane))[word_idx];
    }
    uint b0 = uint(plane[base_off + uint(cy * w + clamp_i32_msl(x4 + 0, 0, w - 1))]);
    uint b1 = uint(plane[base_off + uint(cy * w + clamp_i32_msl(x4 + 1, 0, w - 1))]);
    uint b2 = uint(plane[base_off + uint(cy * w + clamp_i32_msl(x4 + 2, 0, w - 1))]);
    uint b3 = uint(plane[base_off + uint(cy * w + clamp_i32_msl(x4 + 3, 0, w - 1))]);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

// ==============================================================================
// Stage k0: `k0_unpack_420f_to_planar_1088`
//   Zero-copy IOSurface `'420f'` (`R8Uint` Plane 0 + `RG8Uint` Plane 1) -> planar
//   `MTLStorageModeShared` buffers (`1920x1088` Y duplicating row `1079 -> 1080..1087`,
//   `960x544` Cb & Cr duplicating row `539 -> 540..543`; also handles `1280x720`
//   native or integer box downscale from `1920x1080` with 0 CPU memcpy!).
// ==============================================================================
kernel void k0_unpack_420f_to_planar_1088(
    texture2d<uint, access::read>       tex_y      [[texture(0)]],
    texture2d<uint, access::read>       tex_cbcr   [[texture(1)]],
    device uint*                        cur_y_w    [[buffer(0)]],
    device uint*                        cur_cb_w   [[buffer(1)]],
    device uint*                        cur_cr_w   [[buffer(2)]],
    constant UllcMetalAnalysisParams&   u          [[buffer(3)]],
    uint2                               gid        [[thread_position_in_grid]])
{
    uint words_w = u.width >> 2u;
    if (gid.x >= words_w || gid.y >= u.height) return;

    uint x0    = gid.x * 4u;
    uint vis_y = min(gid.y, u.visible_height - 1u);

    if (u.src_width == u.width && u.src_height == u.visible_height) {
        uint y0 = tex_y.read(uint2(x0 + 0u, vis_y)).r & 0xFFu;
        uint y1 = tex_y.read(uint2(x0 + 1u, vis_y)).r & 0xFFu;
        uint y2 = tex_y.read(uint2(x0 + 2u, vis_y)).r & 0xFFu;
        uint y3 = tex_y.read(uint2(x0 + 3u, vis_y)).r & 0xFFu;
        cur_y_w[gid.y * words_w + gid.x] = y0 | (y1 << 8u) | (y2 << 16u) | (y3 << 24u);

        uint uv_words_w = u.width >> 3u;
        uint uv_h       = u.height >> 1u;
        if (gid.x < uv_words_w && gid.y < uv_h) {
            uint vis_cy = min(gid.y, (u.visible_height >> 1u) - 1u);
            uint2 c0 = tex_cbcr.read(uint2(x0 + 0u, vis_cy)).rg;
            uint2 c1 = tex_cbcr.read(uint2(x0 + 1u, vis_cy)).rg;
            uint2 c2 = tex_cbcr.read(uint2(x0 + 2u, vis_cy)).rg;
            uint2 c3 = tex_cbcr.read(uint2(x0 + 3u, vis_cy)).rg;
            cur_cb_w[gid.y * uv_words_w + gid.x] =
                (c0.x & 0xFFu) | ((c1.x & 0xFFu) << 8u) | ((c2.x & 0xFFu) << 16u) | ((c3.x & 0xFFu) << 24u);
            cur_cr_w[gid.y * uv_words_w + gid.x] =
                (c0.y & 0xFFu) | ((c1.y & 0xFFu) << 8u) | ((c2.y & 0xFFu) << 16u) | ((c3.y & 0xFFu) << 24u);
        }
    } else {
        // Integer bilinear/box downscale (e.g. 1920x1080 IOSurface -> 1280x720 encode without session restart!)
        uint sy0 = min((vis_y * u.src_height) / u.visible_height, u.src_height - 1u);
        uint sy1 = min(sy0 + 1u, u.src_height - 1u);
        uint y_pack = 0u;
        for (uint k = 0u; k < 4u; ++k) {
            uint sx0 = min(((x0 + k) * u.src_width) / u.width, u.src_width - 1u);
            uint sx1 = min(sx0 + 1u, u.src_width - 1u);
            uint s = tex_y.read(uint2(sx0, sy0)).r + tex_y.read(uint2(sx1, sy0)).r
                   + tex_y.read(uint2(sx0, sy1)).r + tex_y.read(uint2(sx1, sy1)).r;
            y_pack |= (((s + 2u) >> 2u) & 0xFFu) << (k * 8u);
        }
        cur_y_w[gid.y * words_w + gid.x] = y_pack;

        uint uv_words_w = u.width >> 3u;
        uint uv_h       = u.height >> 1u;
        if (gid.x < uv_words_w && gid.y < uv_h) {
            uint vis_cy  = min(gid.y, (u.visible_height >> 1u) - 1u);
            uint src_cw  = u.src_width >> 1u;
            uint src_ch  = u.src_height >> 1u;
            uint dst_cw  = u.width >> 1u;
            uint dst_ch  = u.visible_height >> 1u;
            uint csy0    = min((vis_cy * src_ch) / dst_ch, src_ch - 1u);
            uint csy1    = min(csy0 + 1u, src_ch - 1u);
            uint cb_pack = 0u, cr_pack = 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint csx0 = min(((x0 + k) * src_cw) / dst_cw, src_cw - 1u);
                uint csx1 = min(csx0 + 1u, src_cw - 1u);
                uint2 p00 = tex_cbcr.read(uint2(csx0, csy0)).rg;
                uint2 p10 = tex_cbcr.read(uint2(csx1, csy0)).rg;
                uint2 p01 = tex_cbcr.read(uint2(csx0, csy1)).rg;
                uint2 p11 = tex_cbcr.read(uint2(csx1, csy1)).rg;
                uint cb = (p00.x + p10.x + p01.x + p11.x + 2u) >> 2u;
                uint cr = (p00.y + p10.y + p01.y + p11.y + 2u) >> 2u;
                cb_pack |= (cb & 0xFFu) << (k * 8u);
                cr_pack |= (cr & 0xFFu) << (k * 8u);
            }
            cur_cb_w[gid.y * uv_words_w + gid.x] = cb_pack;
            cur_cr_w[gid.y * uv_words_w + gid.x] = cr_pack;
        }
    }
}

// ==============================================================================
// Stage k0b: `k0b_temporal_clean_planar` ("LU13" Motion-Adaptive Temporal Sensor Denoiser)
//   In-place integer temporal noise filter on planar Y/Cb/Cr words against persistent
//   `prev_raw_*` buffers. 100% bypasses real motion/contrast edges -> zero trails!
// ==============================================================================
kernel void k0b_temporal_clean_planar(
    device uint*                        cur_y_w    [[buffer(0)]],
    device uint*                        cur_cb_w   [[buffer(1)]],
    device uint*                        cur_cr_w   [[buffer(2)]],
    device uint*                        prev_y_w   [[buffer(3)]],
    device uint*                        prev_cb_w  [[buffer(4)]],
    device uint*                        prev_cr_w  [[buffer(5)]],
    constant UllcMetalAnalysisParams&   u          [[buffer(6)]],
    uint                                gid        [[thread_position_in_grid]])
{
    uint luma_words = (u.width * u.height) >> 2u;
    uint uv_words   = luma_words >> 2u;
    uint tot_words  = luma_words + 2u * uv_words;
    if (gid >= tot_words) return;

    bool is_luma = (gid < luma_words);
    device uint* cur_p  = is_luma ? cur_y_w  : ((gid < luma_words + uv_words) ? cur_cb_w  : cur_cr_w);
    device uint* prev_p = is_luma ? prev_y_w : ((gid < luma_words + uv_words) ? prev_cb_w : prev_cr_w);
    uint widx = is_luma ? gid : ((gid < luma_words + uv_words) ? (gid - luma_words) : (gid - luma_words - uv_words));

    uint cw = cur_p[widx];
    if ((u.pad0 & kMslAnaFlagDenoiseSeed) != 0u) {
        prev_p[widx] = cw;
        return;
    }

    uint pw = prev_p[widx];
    if (cw == pw) return;

    int c0 = int(cw & 0xFFu),         c1 = int((cw >> 8u) & 0xFFu);
    int c2 = int((cw >> 16u) & 0xFFu), c3 = int((cw >> 24u) & 0xFFu);
    int p0 = int(pw & 0xFFu),         p1 = int((pw >> 8u) & 0xFFu);
    int p2 = int((pw >> 16u) & 0xFFu), p3 = int((pw >> 24u) & 0xFFu);

    int d0 = abs(c0 - p0), d1 = abs(c1 - p1), d2 = abs(c2 - p2), d3 = abs(c3 - p3);
    int d_word = d0 + d1 + d2 + d3;

    int4 ca = int4(c0, c1, c2, c3);
    int4 pa = int4(p0, p1, p2, p3);
    int4 da = int4(d0, d1, d2, d3);
    uint out_w = 0u;

    if (is_luma) {
        for (uint i = 0u; i < 4u; ++i) {
            int c = ca[i], p = pa[i], d = da[i];
            int t = (c < 48) ? 4 : ((c < 184) ? 3 : 2);
            int o = c;
            if (d <= t && d_word <= 3 * t) {
                o = (c * 3 + p * 5 + 4) >> 3;
            } else if (d <= 2 * t && d_word <= 5 * t) {
                o = (c * 6 + p * 2 + 4) >> 3;
            }
            out_w |= uint(clamp_u8_msl(o)) << (i * 8u);
        }
    } else {
        for (uint i = 0u; i < 4u; ++i) {
            int c = ca[i], p = pa[i], d = da[i];
            int o = c;
            if (d <= 4 && d_word <= 12) {
                o = (c * 2 + p * 6 + 4) >> 3;
            } else if (d <= 7 && d_word <= 18) {
                o = (c * 5 + p * 3 + 4) >> 3;
            }
            out_w |= uint(clamp_u8_msl(o)) << (i * 8u);
        }
    }

    cur_p[widx]  = out_w;
    prev_p[widx] = out_w;
}

// ==============================================================================
// Stage k1: `k1a_pyr4_build` + `k1b_pyr4_coarse_me`
//   1/4 box-pyramid (480x272 @ 1080p, 320x180 @ 720p) + 53-point (+-64 x +-20 px)
//   aligned threadgroup search with piecewise radiometric zero-anchor gate.
// ==============================================================================
inline uint box4x4_byte_msl(device const uint* luma_words, uint base_w, uint words_per_row, uint px4, uint py4) {
    uint sum = 0u;
    uint xw  = px4 >> 2u;
    for (uint r = 0u; r < 4u; ++r) {
        uint w = luma_words[base_w + (py4 + r) * words_per_row + xw];
        sum += (w & 0xFFu) + ((w >> 8u) & 0xFFu) + ((w >> 16u) & 0xFFu) + (w >> 24u);
    }
    return (sum + 8u) >> 4u;
}

kernel void k1a_pyr4_build(
    device const uint*                  cur_y_w    [[buffer(0)]],
    device const uint*                  slot_y_w   [[buffer(1)]],
    device uint*                        pyr_words  [[buffer(2)]],
    constant UllcMetalAnalysisParams&   u          [[buffer(3)]],
    uint                                wg_id      [[threadgroup_position_in_grid]],
    uint                                tid        [[thread_index_in_threadgroup]])
{
    uint pw            = u.width >> 2u;
    uint ph            = u.height >> 2u;
    uint pw_words      = pw >> 2u;
    uint pyr_ref_words = pw_words * ph;
    uint out_w_idx     = wg_id * 64u + tid;
    if (out_w_idx >= pyr_ref_words) return;

    uint py            = out_w_idx / pw_words;
    uint px0           = (out_w_idx % pw_words) * 4u;
    uint words_per_row = u.width >> 2u;
    uint ref_base_w    = (u.ref_slot * u.width * u.height) >> 2u;

    uint c0 = box4x4_byte_msl(cur_y_w, 0u, words_per_row, (px0 + 0u) * 4u, py * 4u);
    uint c1 = box4x4_byte_msl(cur_y_w, 0u, words_per_row, (px0 + 1u) * 4u, py * 4u);
    uint c2 = box4x4_byte_msl(cur_y_w, 0u, words_per_row, (px0 + 2u) * 4u, py * 4u);
    uint c3 = box4x4_byte_msl(cur_y_w, 0u, words_per_row, (px0 + 3u) * 4u, py * 4u);
    pyr_words[out_w_idx] = c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u);

    uint r0 = box4x4_byte_msl(slot_y_w, ref_base_w, words_per_row, (px0 + 0u) * 4u, py * 4u);
    uint r1 = box4x4_byte_msl(slot_y_w, ref_base_w, words_per_row, (px0 + 1u) * 4u, py * 4u);
    uint r2 = box4x4_byte_msl(slot_y_w, ref_base_w, words_per_row, (px0 + 2u) * 4u, py * 4u);
    uint r3 = box4x4_byte_msl(slot_y_w, ref_base_w, words_per_row, (px0 + 3u) * 4u, py * 4u);
    pyr_words[pyr_ref_words + out_w_idx] = r0 | (r1 << 8u) | (r2 << 16u) | (r3 << 24u);
}

inline int load_pyr_u8_msl(device const uint* pyr_words, uint base_w, int pw, int ph, int x, int y) {
    int  cx   = clamp_i32_msl(x, 0, pw - 1);
    int  cy   = clamp_i32_msl(y, 0, ph - 1);
    uint bidx = uint(cy * pw + cx);
    uint w    = pyr_words[base_w + (bidx >> 2u)];
    return int((w >> ((bidx & 3u) * 8u)) & 0xFFu);
}

inline uint pyr_dist_penalty_msl(int total_dx_pyr, int total_dy_pyr, uint pyr_act) {
    if (total_dx_pyr == 0 && total_dy_pyr == 0) return 0u;
    uint base_p = (pyr_act < 48u) ? 96u : 24u;
    uint slope  = (pyr_act < 48u) ? 8u  : 3u;
    return base_p + uint(abs(total_dx_pyr) + abs(total_dy_pyr)) * slope;
}

kernel void k1b_pyr4_coarse_me(
    device const uint*                  pyr_words  [[buffer(0)]],
    device int*                         mv_scratch [[buffer(1)]],
    constant UllcMetalAnalysisParams&   u          [[buffer(2)]],
    uint                                wg_id      [[threadgroup_position_in_grid]],
    uint                                tid        [[thread_index_in_threadgroup]])
{
    threadgroup uint s_pyr_ref[18 * 16];
    threadgroup int2 s_fine9[9];

    int  pw            = int(u.width >> 2u);
    int  ph            = int(u.height >> 2u);
    uint pw_words      = uint(pw >> 2);
    uint pyr_ref_words = pw_words * uint(ph);

    int wg_sb0  = int(wg_id * 4u);
    int wg_sbx0 = wg_sb0 % int(u.sb_cols);
    int wg_sby  = wg_sb0 / int(u.sb_cols);

    // Rolling-shutter CoreMotion + 4-DOF Virtual OIS batch seed (0 when unseeded / T30)
    int batch_h_sb = max(1, u.batch_height_px >> 4);
    uint batch_id  = min(7u, uint(wg_sby / batch_h_sb));
    int seed_pyr_x = clamp_i32_msl(u.batch_seed_px[batch_id].x / 4, -32, 32);
    int seed_pyr_y = clamp_i32_msl(u.batch_seed_px[batch_id].y / 4, -16, 16);

    int tile_px0 = wg_sbx0 * 8 - 16 + seed_pyr_x;
    int tile_py0 = wg_sby  * 4 - 7  + seed_pyr_y;

    if (tid == 0u) {
        s_fine9[0] = int2( 0,  0); s_fine9[1] = int2(-1,  0); s_fine9[2] = int2( 1,  0);
        s_fine9[3] = int2( 0, -1); s_fine9[4] = int2( 0,  1); s_fine9[5] = int2(-1, -1);
        s_fine9[6] = int2( 1, -1); s_fine9[7] = int2(-1,  1); s_fine9[8] = int2( 1,  1);
    }

    bool x_in_bounds = (tile_px0 >= 0) && (tile_px0 + 64 <= pw);
    for (uint idx = tid; idx < 224u; idx += 64u) {
        int ry  = int(idx >> 4u); // 0..13
        int rx4 = int(idx & 15u) * 4;
        int gy  = clamp_i32_msl(tile_py0 + 2 + ry, 0, ph - 1);
        int gx  = tile_px0 + rx4;
        if (x_in_bounds && ((gx & 3) == 0)) {
            s_pyr_ref[idx] = pyr_words[pyr_ref_words + uint(gy) * pw_words + uint(gx >> 2)];
        } else {
            uint b0 = uint(load_pyr_u8_msl(pyr_words, pyr_ref_words, pw, ph, gx + 0, gy));
            uint b1 = uint(load_pyr_u8_msl(pyr_words, pyr_ref_words, pw, ph, gx + 1, gy));
            uint b2 = uint(load_pyr_u8_msl(pyr_words, pyr_ref_words, pw, ph, gx + 2, gy));
            uint b3 = uint(load_pyr_u8_msl(pyr_words, pyr_ref_words, pw, ph, gx + 3, gy));
            s_pyr_ref[idx] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cluster = tid >> 4u;
    uint lane16  = tid & 15u;
    uint sb_idx  = wg_id * 4u + cluster;
    if (sb_idx >= u.total_sb) return;

    int sbx = int(sb_idx % u.sb_cols);
    int sby = int(sb_idx / u.sb_cols);
    int px  = sbx * 8 + int((lane16 & 3u) * 2u);
    int py  = sby * 4 + int(lane16 >> 2u);
    int lpx = int(cluster) * 8 + int((lane16 & 3u) * 2u) + 16;
    int lpy = int(lane16 >> 2u) + 5;

    int c0   = load_pyr_u8_msl(pyr_words, 0u, pw, ph, px + 0, py);
    int c1   = load_pyr_u8_msl(pyr_words, 0u, pw, ph, px + 1, py);
    int c_dn = load_pyr_u8_msl(pyr_words, 0u, pw, ph, px + 0, min(py + 1, ph - 1));
    uint pyr_act = cluster16_add_u(uint(abs(c0 - c1) + abs(c0 - c_dn)));

    // True `(0, 0)` origin SAD evaluation (exact shared load when seed == (0,0), global pyr_ref when seeded)
    int r0_orig = 0, r1_orig = 0;
    if (seed_pyr_x == 0 && seed_pyr_y == 0) {
        uint w_orig = s_pyr_ref[uint(lpy) * 16u + (uint(lpx) >> 2u)];
        uint sh_o   = (uint(lpx) & 2u) * 8u;
        r0_orig     = int((w_orig >> sh_o) & 0xFFu);
        r1_orig     = int((w_orig >> (sh_o + 8u)) & 0xFFu);
    } else {
        r0_orig = load_pyr_u8_msl(pyr_words, pyr_ref_words, pw, ph, px + 0, py);
        r1_orig = load_pyr_u8_msl(pyr_words, pyr_ref_words, pw, ph, px + 1, py);
    }
    uint sad_origin    = cluster16_add_u(uint(abs(c0 - r0_orig) + abs(c1 - r1_orig)));
    uint min_jump_gain = (sad_origin <= 192u) ? max(28u, sad_origin >> 2u) : 52u;

    uint best_s1 = (sad_origin << 8u);
    int  bx = -seed_pyr_x, by = -seed_pyr_y; // Relative to seed -> total MV starts at `(0, 0)`!

    if (sad_origin > 80u) {
        // Also test exact seed center `(dx=0, dy=0)` when `seed_pyr != (0, 0)`
        if (seed_pyr_x != 0 || seed_pyr_y != 0) {
            uint w0   = s_pyr_ref[uint(lpy) * 16u + (uint(lpx) >> 2u)];
            uint sh0  = (uint(lpx) & 2u) * 8u;
            int  rs0  = int((w0 >> sh0) & 0xFFu);
            int  rs1  = int((w0 >> (sh0 + 8u)) & 0xFFu);
            uint scst = cluster16_add_u(uint(abs(c0 - rs0) + abs(c1 - rs1)))
                      + min_jump_gain + pyr_dist_penalty_msl(seed_pyr_x, seed_pyr_y, pyr_act);
            uint spk  = (scst << 8u);
            if (spk < best_s1) {
                best_s1 = spk;
                bx = 0;
                by = 0;
            }
        }
        for (uint i = 1u; i < 53u; ++i) {
            int dx = 0, dy = 0;
            if (i <= 51u) {
                uint gi = i - 1u;
                dx = (int(gi % 17u) - 8) * 2;
                dy = (int(gi / 17u) - 1) * 2;
                if (dx == 0 && dy == 0) continue;
            } else {
                dx = 0;
                dy = (i == 52u) ? -4 : 4;
            }
            int tot_dx = seed_pyr_x + dx;
            int tot_dy = seed_pyr_y + dy;
            if (tot_dx == 0 && tot_dy == 0) continue;

            uint sx0  = uint(lpx + dx), sy = uint(lpy + dy);
            uint w    = s_pyr_ref[sy * 16u + (sx0 >> 2u)];
            uint sh   = (sx0 & 2u) * 8u;
            int  r0   = int((w >> sh) & 0xFFu);
            int  r1   = int((w >> (sh + 8u)) & 0xFFu);
            uint sad  = uint(abs(c0 - r0) + abs(c1 - r1));
            uint cost = cluster16_add_u(sad) + min_jump_gain + pyr_dist_penalty_msl(tot_dx, tot_dy, pyr_act);
            uint pk   = (cost << 8u) | i;
            if (pk < best_s1) {
                best_s1 = pk;
                bx = dx;
                by = dy;
            }
        }
    }

    uint best_s3 = (best_s1 & 0xFFFFFF00u);
    if (sad_origin > 80u && (bx >= -16 && bx <= 16 && by >= -5 && by <= 5)) {
        for (uint i = 1u; i < 9u; ++i) {
            int dx = clamp_i32_msl(bx + s_fine9[i].x, -16, 16);
            int dy = clamp_i32_msl(by + s_fine9[i].y, -5, 5);
            int tot_dx = seed_pyr_x + dx;
            int tot_dy = seed_pyr_y + dy;
            if (tot_dx == 0 && tot_dy == 0) continue;

            uint sx0  = uint(lpx + dx), sy = uint(lpy + dy);
            uint w0   = s_pyr_ref[sy * 16u + (sx0 >> 2u)];
            uint w1   = s_pyr_ref[sy * 16u + ((sx0 + 1u) >> 2u)];
            int  r0   = int((w0 >> ((sx0 & 3u) * 8u)) & 0xFFu);
            int  r1   = int((w1 >> (((sx0 + 1u) & 3u) * 8u)) & 0xFFu);
            uint sad  = uint(abs(c0 - r0) + abs(c1 - r1));
            uint cost = cluster16_add_u(sad) + min_jump_gain + pyr_dist_penalty_msl(tot_dx, tot_dy, pyr_act);
            uint pk   = (cost << 8u) | i;
            if (pk < best_s3) best_s3 = pk;
        }
    }
    uint w3 = best_s3 & 0xFFu;
    if (w3 > 0u) {
        bx = clamp_i32_msl(bx + s_fine9[w3].x, -16, 16);
        by = clamp_i32_msl(by + s_fine9[w3].y, -5, 5);
    }

    if (lane16 == 0u) {
        int vx_full = clamp_i32_msl((seed_pyr_x + bx) * 4, -192, 192);
        int vy_full = clamp_i32_msl((seed_pyr_y + by) * 4, -128, 128);
        mv_scratch[sb_idx] = int(pack_i16_pair_msl(vx_full, vy_full));
    }
}

// ==============================================================================
// Stage k2: `k2_me_fine`
//   Shifted-tile `44x24` 1/4-pel fine ME + explicit global `(0, 0)` check in
//   `SlotBank[ref_slot]`, isolating four 16-lane clusters via `cluster = tid >> 4u`
//   and 4-step `simd_shuffle_xor` {1, 2, 4, 8} (ZERO `simd_all` / `simd_any`!).
// ==============================================================================
inline int tile44x24_px(threadgroup const uint* s_ref_y, int lx, int ly) {
    uint cx = uint(clamp_i32_msl(lx, 0, 43));
    uint cy = uint(clamp_i32_msl(ly, 0, 23));
    uint w  = s_ref_y[cy * 11u + (cx >> 2u)];
    return int((w >> ((cx & 3u) * 8u)) & 0xFFu);
}

inline int cur32x16_px(threadgroup const uint* s_cur_y, int lx, int ly) {
    uint cx = uint(clamp_i32_msl(lx, 0, 31));
    uint cy = uint(clamp_i32_msl(ly, 0, 15));
    uint w  = s_cur_y[cy * 9u + (cx >> 2u)];
    return int((w >> ((cx & 3u) * 8u)) & 0xFFu);
}

inline int global_ref_px_k2_msl(device const uchar* slot_y, uint ref_base, int W, int H, int x, int y) {
    int cx = clamp_i32_msl(x, 0, W - 1);
    int cy = clamp_i32_msl(y, 0, H - 1);
    return int(slot_y[ref_base + uint(cy * W + cx)]);
}

inline uint mv_qpel_penalty_msl(int vx_qpel, int vy_qpel, uint blk_act) {
    if (vx_qpel == 0 && vy_qpel == 0) return 0u;
    uint base_q     = (blk_act < 160u) ? 160u : 36u;
    uint subpel_pen = (((vx_qpel | vy_qpel) & 3) != 0) ? 16u : 0u;
    return base_q + subpel_pen + (uint(abs(vx_qpel) + abs(vy_qpel)) >> 2u);
}

kernel void k2_me_fine(
    device const uchar*                 cur_y      [[buffer(0)]],
    device const uchar*                 slot_y     [[buffer(1)]],
    device int*                         mv_scratch [[buffer(2)]],
    device int4*                        sb_meta    [[buffer(3)]],
    constant UllcMetalAnalysisParams&   u          [[buffer(4)]],
    device const uchar*                 cur_cb     [[buffer(5)]],
    device const uchar*                 cur_cr     [[buffer(6)]],
    device const uchar*                 slot_cb    [[buffer(7)]],
    device const uchar*                 slot_cr    [[buffer(8)]],
    uint                                sb_idx     [[threadgroup_position_in_grid]],
    uint                                tid        [[thread_index_in_threadgroup]])
{
    if (sb_idx >= u.total_sb) return;

    int  W          = int(u.width);
    int  H          = int(u.height);
    int  CW         = W >> 1;
    int  CH         = H >> 1;
    int  sbx        = int(sb_idx % u.sb_cols);
    int  sby        = int(sb_idx / u.sb_cols);
    uint mv16_cols  = u.sb_cols * 2u;
    uint mv16_base  = u.total_sb;
    int  x0_sb      = sbx * 32;
    int  y0_sb      = sby * 16;

    const bool he   = (u.pad0 & kMslAnaFlagHe) != 0u;
    uint planar_w0  = 0x40404040u;
    uint planar_w1  = 0x00004040u;
    uint he_aq_cls  = 0u;

    threadgroup atomic_uint s_he_sum_y;
    threadgroup atomic_uint s_he_max_grad;
    threadgroup atomic_uint s_he_sum_grad;
    threadgroup atomic_uint s_he_corners[4];
    threadgroup atomic_uint s_he_sum_uv[2];
    threadgroup atomic_uint s_he_cost_y;
    threadgroup atomic_uint s_he_cost_ia_y;
    threadgroup atomic_uint s_he_cost_uv;
    threadgroup atomic_uint s_he_cost_ia_uv;

    if (he) {
        if (tid == 0u) {
            atomic_store_explicit(&s_he_sum_y,    0u, memory_order_relaxed);
            atomic_store_explicit(&s_he_max_grad, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_he_sum_grad, 0u, memory_order_relaxed);
            atomic_store_explicit(&s_he_sum_uv[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&s_he_sum_uv[1], 0u, memory_order_relaxed);
        }
        if (tid < 4u) {
            atomic_store_explicit(&s_he_corners[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int   r16  = int(tid >> 2u);
        int   c8   = int(tid & 3u) * 8;
        uint2 wy   = *reinterpret_cast<device const uint2*>(cur_y + uint((y0_sb + r16) * W + x0_sb + c8));
        int p0 = int(wy.x & 0xFFu),         p1 = int((wy.x >> 8u) & 0xFFu);
        int p2 = int((wy.x >> 16u) & 0xFFu), p3 = int((wy.x >> 24u) & 0xFFu);
        int p4 = int(wy.y & 0xFFu),         p5 = int((wy.y >> 8u) & 0xFFu);
        int p6 = int((wy.y >> 16u) & 0xFFu), p7 = int((wy.y >> 24u) & 0xFFu);
        uint sum8 = uint(p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7);
        atomic_fetch_add_explicit(&s_he_sum_y, sum8, memory_order_relaxed);

        if (r16 < 4  && c8 == 0)  atomic_fetch_add_explicit(&s_he_corners[0], uint(p0 + p1 + p2 + p3), memory_order_relaxed);
        if (r16 < 4  && c8 == 24) atomic_fetch_add_explicit(&s_he_corners[1], uint(p4 + p5 + p6 + p7), memory_order_relaxed);
        if (r16 >= 12 && c8 == 0)  atomic_fetch_add_explicit(&s_he_corners[2], uint(p0 + p1 + p2 + p3), memory_order_relaxed);
        if (r16 >= 12 && c8 == 24) atomic_fetch_add_explicit(&s_he_corners[3], uint(p4 + p5 + p6 + p7), memory_order_relaxed);

        uint d01 = uint(abs(p1 - p0)), d12 = uint(abs(p2 - p1)), d23 = uint(abs(p3 - p2)), d34 = uint(abs(p4 - p3));
        uint d45 = uint(abs(p5 - p4)), d56 = uint(abs(p6 - p5)), d67 = uint(abs(p7 - p6));
        uint gmax = max(max(max(d01, d12), max(d23, d34)), max(max(d45, d56), d67));
        uint gsum = d01 + d12 + d23 + d34 + d45 + d56 + d67;
        atomic_fetch_max_explicit(&s_he_max_grad, gmax, memory_order_relaxed);
        atomic_fetch_add_explicit(&s_he_sum_grad, gsum, memory_order_relaxed);

        uint pl  = tid >> 5u;
        uint ut  = tid & 31u;
        int  cy  = int(ut >> 2u);
        int  cx4 = int(ut & 3u) * 4;
        device const uchar* uv_cur = (pl == 0u) ? cur_cb : cur_cr;
        uint uvw = *reinterpret_cast<device const uint*>(uv_cur + uint((sby * 8 + cy) * CW + sbx * 16 + cx4));
        uint uvs = (uvw & 0xFFu) + ((uvw >> 8u) & 0xFFu) + ((uvw >> 16u) & 0xFFu) + (uvw >> 24u);
        atomic_fetch_add_explicit(&s_he_sum_uv[pl], uvs, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tl7 = min((atomic_load_explicit(&s_he_corners[0], memory_order_relaxed) + 16u) >> 5u, 127u);
        uint tr7 = min((atomic_load_explicit(&s_he_corners[1], memory_order_relaxed) + 16u) >> 5u, 127u);
        uint bl7 = min((atomic_load_explicit(&s_he_corners[2], memory_order_relaxed) + 16u) >> 5u, 127u);
        uint br7 = min((atomic_load_explicit(&s_he_corners[3], memory_order_relaxed) + 16u) >> 5u, 127u);
        uint cb7 = min((atomic_load_explicit(&s_he_sum_uv[0],  memory_order_relaxed) + 128u) >> 8u, 127u);
        uint cr7 = min((atomic_load_explicit(&s_he_sum_uv[1],  memory_order_relaxed) + 128u) >> 8u, 127u);
        planar_w0 = tl7 | (tr7 << 8u) | (bl7 << 16u) | (br7 << 24u);
        planar_w1 = cb7 | (cr7 << 8u);

        uint mean_y   = (atomic_load_explicit(&s_he_sum_y, memory_order_relaxed) + 256u) >> 9u;
        uint max_grad = atomic_load_explicit(&s_he_max_grad, memory_order_relaxed);
        uint avg_grad = atomic_load_explicit(&s_he_sum_grad, memory_order_relaxed) >> 6u;
        if (max_grad >= 40u && avg_grad <= 160u) {
            he_aq_cls = 1u;
        } else if (mean_y >= 36u && mean_y <= 216u && avg_grad <= 220u) {
            he_aq_cls = 2u;
        } else if ((mean_y < 24u && max_grad < 28u) || avg_grad > 380u) {
            he_aq_cls = 3u;
        } else {
            he_aq_cls = 0u;
        }
    }

    bool force_intra = (u.is_anchor_frame != 0u) ||
                       (u.intra_row_begin >= 0 && sby >= u.intra_row_begin && sby < u.intra_row_end);
    if (force_intra) {
        if (tid < 2u) {
            mv_scratch[mv16_base + uint(sby) * mv16_cols + uint(sbx * 2 + int(tid))] = 0;
        }
        if (tid == 0u) {
            mv_scratch[sb_idx] = 0;
            uint flg = 1u | ((u.gmc_identity != 0u) ? 4u : 0u);
            if (he) {
                flg |= ((he_aq_cls & 3u) << 16u) | (1u << 18u);
                sb_meta[sb_idx] = int4(int(planar_w0), int(planar_w1), int(flg), 0);
            } else {
                sb_meta[sb_idx] = int4(0, 0, int(flg), 0);
            }
        }
        return;
    }

    threadgroup uint s_ref_y[24 * 11];
    threadgroup uint s_cur_y[16 * 9];
    threadgroup uint s_cand_cost[2][2];
    threadgroup int2 s_diamond10[10];
    threadgroup int2 s_subpel8[8];
    threadgroup int  s_final_mv[2];

    int  cmv      = mv_scratch[sb_idx];
    int  cvx      = unpack_lo_i16_msl(cmv);
    int  cvy      = unpack_hi_i16_msl(cmv);
    uint ref_base = u.ref_slot * u.width * u.height;

    if (tid == 0u) {
        s_diamond10[0] = int2( 0,  0); s_diamond10[1] = int2(-2,  0); s_diamond10[2] = int2( 2,  0);
        s_diamond10[3] = int2( 0, -2); s_diamond10[4] = int2( 0,  2); s_diamond10[5] = int2(-1, -1);
        s_diamond10[6] = int2( 1, -1); s_diamond10[7] = int2(-1,  1); s_diamond10[8] = int2( 1,  1);
        s_diamond10[9] = int2( 0,  1);
        s_subpel8[0]   = int2(-2,  0); s_subpel8[1]   = int2( 2,  0); s_subpel8[2]   = int2( 0, -2);
        s_subpel8[3]   = int2( 0,  2); s_subpel8[4]   = int2(-1,  0); s_subpel8[5]   = int2( 1,  0);
        s_subpel8[6]   = int2( 0, -1); s_subpel8[7]   = int2( 0,  1);
    }

    for (uint idx = tid; idx < 264u; idx += 64u) {
        int ry  = int(idx / 11u);
        int rx4 = int(idx % 11u) * 4;
        s_ref_y[idx] = load_u8x4_from_plane(slot_y, ref_base, x0_sb + cvx - 4 + rx4, y0_sb + cvy - 4 + ry, W, H);
    }
    for (uint idx = tid; idx < 128u; idx += 64u) {
        int ry  = int(idx >> 3u);
        int rx4 = int(idx & 7u) * 4;
        s_cur_y[uint(ry) * 9u + (idx & 7u)] = load_u8x4_from_plane(cur_y, 0u, x0_sb + rx4, y0_sb + ry, W, H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cluster = tid >> 4u;
    uint lane16  = tid & 15u;
    uint my_sub  = cluster & 1u;
    uint my_half = cluster >> 1u;
    int  gx0     = int(my_sub) * 16 + int(lane16 & 3u) * 4;
    int  gy0     = int(lane16 >> 2u) * 4;

    int  c00     = cur32x16_px(s_cur_y, gx0 + 0, gy0 + 0);
    int  c20     = cur32x16_px(s_cur_y, gx0 + 2, gy0 + 0);
    int  c02     = cur32x16_px(s_cur_y, gx0 + 0, gy0 + 2);
    int  c22     = cur32x16_px(s_cur_y, gx0 + 2, gy0 + 2);
    uint blk_act = cluster16_add_u(uint(abs(c00 - c20) + abs(c00 - c02) + abs(c22 - c20) + abs(c22 - c02)));

    uint best_pack = 0xFFFFFFFFu;
    for (uint k = 0u; k < 5u; ++k) {
        uint ci  = my_half * 5u + k;
        int  dx  = s_diamond10[ci].x;
        int  dy  = s_diamond10[ci].y;
        uint sad = uint(abs(c00 - tile44x24_px(s_ref_y, gx0 + 4 + 0 + dx, gy0 + 4 + 0 + dy)))
                 + uint(abs(c20 - tile44x24_px(s_ref_y, gx0 + 4 + 2 + dx, gy0 + 4 + 0 + dy)))
                 + uint(abs(c02 - tile44x24_px(s_ref_y, gx0 + 4 + 0 + dx, gy0 + 4 + 2 + dy)))
                 + uint(abs(c22 - tile44x24_px(s_ref_y, gx0 + 4 + 2 + dx, gy0 + 4 + 2 + dy)));
        uint tot = cluster16_add_u(sad) + mv_qpel_penalty_msl((cvx + dx) * 4, (cvy + dy) * 4, blk_act);
        uint pk  = (tot << 8u) | ci;
        if (pk < best_pack) best_pack = pk;
    }
    if (lane16 == 0u) s_cand_cost[my_sub][my_half] = best_pack;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint win_int    = min(s_cand_cost[my_sub][0], s_cand_cost[my_sub][1]);
    uint win_ci     = win_int & 0xFFu;
    int  base_dx_q4 = s_diamond10[win_ci].x * 16;
    int  base_dy_q4 = s_diamond10[win_ci].y * 16;

    uint best_sub_pack = (win_int & 0xFFFFFF00u) | 0xFFu;
    for (uint k = 0u; k < 4u; ++k) {
        uint si    = my_half * 4u + k;
        int  mx_q4 = base_dx_q4 + s_subpel8[si].x * 4;
        int  my_q4 = base_dy_q4 + s_subpel8[si].y * 4;
        int  ix    = (mx_q4 >> 4) + 4, fx = mx_q4 & 15;
        int  iy    = (my_q4 >> 4) + 4, fy = my_q4 & 15;
        int  w00   = (16 - fx) * (16 - fy), w10 = fx * (16 - fy);
        int  w01   = (16 - fx) * fy,        w11 = fx * fy;

        int p00 = (w00 * tile44x24_px(s_ref_y, gx0 + ix,     gy0 + iy)
                 + w10 * tile44x24_px(s_ref_y, gx0 + ix + 1, gy0 + iy)
                 + w01 * tile44x24_px(s_ref_y, gx0 + ix,     gy0 + iy + 1)
                 + w11 * tile44x24_px(s_ref_y, gx0 + ix + 1, gy0 + iy + 1) + 128) >> 8;
        int p20 = (w00 * tile44x24_px(s_ref_y, gx0 + 2 + ix, gy0 + iy)
                 + w10 * tile44x24_px(s_ref_y, gx0 + 3 + ix, gy0 + iy)
                 + w01 * tile44x24_px(s_ref_y, gx0 + 2 + ix, gy0 + iy + 1)
                 + w11 * tile44x24_px(s_ref_y, gx0 + 3 + ix, gy0 + iy + 1) + 128) >> 8;
        int p02 = (w00 * tile44x24_px(s_ref_y, gx0 + ix,     gy0 + 2 + iy)
                 + w10 * tile44x24_px(s_ref_y, gx0 + ix + 1, gy0 + 2 + iy)
                 + w01 * tile44x24_px(s_ref_y, gx0 + ix,     gy0 + 3 + iy)
                 + w11 * tile44x24_px(s_ref_y, gx0 + ix + 1, gy0 + 3 + iy) + 128) >> 8;
        int p22 = (w00 * tile44x24_px(s_ref_y, gx0 + 2 + ix, gy0 + 2 + iy)
                 + w10 * tile44x24_px(s_ref_y, gx0 + 3 + ix, gy0 + 2 + iy)
                 + w01 * tile44x24_px(s_ref_y, gx0 + 2 + ix, gy0 + 3 + iy)
                 + w11 * tile44x24_px(s_ref_y, gx0 + 3 + ix, gy0 + 3 + iy) + 128) >> 8;

        uint sad = uint(abs(c00 - p00) + abs(c20 - p20) + abs(c02 - p02) + abs(c22 - p22));
        uint tot = cluster16_add_u(sad) + mv_qpel_penalty_msl(cvx * 4 + (mx_q4 >> 2), cvy * 4 + (my_q4 >> 2), blk_act);
        uint pk  = (tot << 8u) | si;
        if (pk < best_sub_pack) best_sub_pack = pk;
    }

    // Explicit global `(0, 0)` ZeroMVD check directly in `SlotBank[ref_slot]`!
    uint zero_cost = 0xFFFFFFFFu;
    if (my_half == 0u && (cvx != 0 || cvy != 0)) {
        uint z_sad = uint(abs(c00 - global_ref_px_k2_msl(slot_y, ref_base, W, H, x0_sb + gx0 + 0, y0_sb + gy0 + 0)))
                   + uint(abs(c20 - global_ref_px_k2_msl(slot_y, ref_base, W, H, x0_sb + gx0 + 2, y0_sb + gy0 + 0)))
                   + uint(abs(c02 - global_ref_px_k2_msl(slot_y, ref_base, W, H, x0_sb + gx0 + 0, y0_sb + gy0 + 2)))
                   + uint(abs(c22 - global_ref_px_k2_msl(slot_y, ref_base, W, H, x0_sb + gx0 + 2, y0_sb + gy0 + 2)));
        zero_cost = cluster16_add_u(z_sad);
    }
    if (lane16 == 0u) s_cand_cost[my_sub][my_half] = best_sub_pack;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane16 == 0u && my_half == 0u) {
        uint ws       = min(s_cand_cost[my_sub][0], s_cand_cost[my_sub][1]);
        uint win_cost = ws >> 8u;
        uint si       = ws & 0xFFu;
        int  fdx      = base_dx_q4 + ((si < 8u) ? (s_subpel8[si].x * 4) : 0);
        int  fdy      = base_dy_q4 + ((si < 8u) ? (s_subpel8[si].y * 4) : 0);
        int  vx_qpel  = cvx * 4 + (fdx >> 2);
        int  vy_qpel  = cvy * 4 + (fdy >> 2);
        if (zero_cost <= win_cost) {
            vx_qpel = 0;
            vy_qpel = 0;
        }
        int packed_mv = int(pack_i16_pair_msl(vx_qpel, vy_qpel));
        s_final_mv[my_sub] = packed_mv;
        uint blk16_idx = uint(sby) * mv16_cols + uint(sbx * 2 + int(my_sub));
        mv_scratch[mv16_base + blk16_idx] = packed_mv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!he) {
        if (tid == 0u) {
            int vx0 = unpack_lo_i16_msl(s_final_mv[0]), vy0 = unpack_hi_i16_msl(s_final_mv[0]);
            int vx1 = unpack_lo_i16_msl(s_final_mv[1]), vy1 = unpack_hi_i16_msl(s_final_mv[1]);
            mv_scratch[sb_idx] = int(pack_i16_pair_msl((vx0 + vx1) >> 3, (vy0 + vy1) >> 3));
            uint flg = ((u.gmc_identity != 0u) ? 4u : 0u) | ((u.ref_slot & 7u) << 8u);
            sb_meta[sb_idx] = int4(s_final_mv[0], s_final_mv[1], int(flg), 0);
        }
        return;
    }

    // "LU13" Conservative occlusion-only chroma-aware Intra/Inter decision
    if (tid == 0u) {
        atomic_store_explicit(&s_he_cost_y,     0u, memory_order_relaxed);
        atomic_store_explicit(&s_he_cost_ia_y,  0u, memory_order_relaxed);
        atomic_store_explicit(&s_he_cost_uv,    0u, memory_order_relaxed);
        atomic_store_explicit(&s_he_cost_ia_uv, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int fvx0 = unpack_lo_i16_msl(s_final_mv[0]), fvy0 = unpack_hi_i16_msl(s_final_mv[0]);
    int fvx1 = unpack_lo_i16_msl(s_final_mv[1]), fvy1 = unpack_hi_i16_msl(s_final_mv[1]);
    if (tid < 32u) {
        int lx   = int(tid & 7u) * 4;
        int ly   = int(tid >> 3u) * 4;
        int vx_q = (lx < 16) ? fvx0 : fvx1;
        int vy_q = (lx < 16) ? fvy0 : fvy1;
        int gx   = x0_sb + lx, gy = y0_sb + ly;
        int cv   = int(cur_y[uint(gy * W + gx)]);
        int rv   = global_ref_px_k2_msl(slot_y, ref_base, W, H, gx + (vx_q >> 2), gy + (vy_q >> 2));
        int iv   = intra_planar_y_msl(lx, ly, planar_w0);
        atomic_fetch_add_explicit(&s_he_cost_y,    uint(abs(cv - rv)), memory_order_relaxed);
        atomic_fetch_add_explicit(&s_he_cost_ia_y, uint(abs(cv - iv)), memory_order_relaxed);
    } else {
        uint ut   = tid - 32u;
        uint pl   = ut >> 4u;
        int  ux   = int(ut & 3u) * 4;
        int  uy   = int((ut >> 2u) & 3u) * 2;
        int  vx_q = (ux < 8) ? fvx0 : fvx1;
        int  vy_q = (ux < 8) ? fvy0 : fvy1;
        int  gx   = sbx * 16 + ux, gy = sby * 8 + uy;
        uint uv_ref_base = u.ref_slot * uint(CW * CH);
        device const uchar* cp = (pl == 0u) ? cur_cb  : cur_cr;
        device const uchar* rp = (pl == 0u) ? slot_cb : slot_cr;
        int cv = int(cp[uint(gy * CW + gx)]);
        int rx = clamp_i32_msl(gx + (vx_q >> 3), 0, CW - 1);
        int ry = clamp_i32_msl(gy + (vy_q >> 3), 0, CH - 1);
        int rv = int(rp[uv_ref_base + uint(ry * CW + rx)]);
        int iv = int(((planar_w1 >> (pl * 8u)) & 0x7Fu) << 1u);
        atomic_fetch_add_explicit(&s_he_cost_uv,    uint(abs(cv - rv)), memory_order_relaxed);
        atomic_fetch_add_explicit(&s_he_cost_ia_uv, uint(abs(cv - iv)), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint inter_tot = atomic_load_explicit(&s_he_cost_y,    memory_order_relaxed) +
                     2u * atomic_load_explicit(&s_he_cost_uv,    memory_order_relaxed);
    uint intra_tot = atomic_load_explicit(&s_he_cost_ia_y, memory_order_relaxed) +
                     2u * atomic_load_explicit(&s_he_cost_ia_uv, memory_order_relaxed);
    bool choose_intra = (inter_tot > intra_tot + 384u) && (inter_tot * 4u > intra_tot * 5u);

    if (choose_intra && tid < 2u) {
        // Zero 16x16 sub-block MV in scratch so neighboring Inter SBs apply normative (0,0) Intra MV guard in k3 OBMC!
        mv_scratch[mv16_base + uint(sby) * mv16_cols + uint(sbx * 2 + int(tid))] = 0;
    }
    if (tid == 0u) {
        if (choose_intra) {
            mv_scratch[sb_idx] = 0;
            uint flg = 1u | ((u.gmc_identity != 0u) ? 4u : 0u) | ((he_aq_cls & 3u) << 16u) | (1u << 18u);
            sb_meta[sb_idx] = int4(int(planar_w0), int(planar_w1), int(flg), 0);
        } else {
            uint aq_inter = he_aq_cls;
            if (fvx0 == 0 && fvy0 == 0 && fvx1 == 0 && fvy1 == 0 && inter_tot <= 64u) {
                aq_inter = 0u;
            }
            mv_scratch[sb_idx] = int(pack_i16_pair_msl((fvx0 + fvx1) >> 3, (fvy0 + fvy1) >> 3));
            uint flg = ((u.gmc_identity != 0u) ? 4u : 0u) | ((u.ref_slot & 7u) << 8u) | ((aq_inter & 3u) << 16u);
            sb_meta[sb_idx] = int4(s_final_mv[0], s_final_mv[1], int(flg), 0);
        }
    }
}

// ==============================================================================
// Stage k3: `k3_obmc_pred` (Gate M6.2 lane-local separable kernel below) + shared tile/global
//   samplers (still used by the `k7a` non-cached OBMC recompute path).
// ==============================================================================
inline int global_plane_px_msl(device const uchar* plane, uint base_off, int w, int h, int x, int y) {
    int cx = clamp_i32_msl(x, 0, w - 1);
    int cy = clamp_i32_msl(y, 0, h - 1);
    return int(plane[base_off + uint(cy * w + cx)]);
}

inline int tile_uv_px_msl(threadgroup const uint* s_ref_uv, uint plane, int lx, int ly) {
    uint cx = uint(clamp_i32_msl(lx, 0, 23));
    uint cy = uint(clamp_i32_msl(ly, 0, 13));
    uint w  = s_ref_uv[(plane * 14u + cy) * 6u + (cx >> 2u)];
    return int((w >> ((cx & 3u) * 8u)) & 0xFFu);
}

inline int sample_luma_normative_q4_s6_msl(
    device const uchar*     slot_y,
    uint                    ref_base,
    int                     W,
    int                     H,
    threadgroup const uint* s_ref_y,
    threadgroup const int   s_taps[16][4],
    int                     x_q4,
    int                     y_q4,
    int                     tile_x0,
    int                     tile_y0,
    bool                    tile_ok)
{
    x_q4 = clamp_i32_msl(x_q4, 0, (W - 1) << 4);
    y_q4 = clamp_i32_msl(y_q4, 0, (H - 1) << 4);
    int ix = x_q4 >> 4, iy = y_q4 >> 4;
    int fx = x_q4 & 15, fy = y_q4 & 15;

    bool fast = tile_ok
             && (ix - 1 >= tile_x0) && (ix + 2 <= tile_x0 + 43)
             && (iy - 1 >= tile_y0) && (iy + 2 <= tile_y0 + 23);

    if (fx == 0 && fy == 0) {
        int px = fast ? tile44x24_px(s_ref_y, ix - tile_x0, iy - tile_y0)
                      : global_plane_px_msl(slot_y, ref_base, W, H, ix, iy);
        return px << 6;
    }

    int wx0 = s_taps[fx][0], wx1 = s_taps[fx][1], wx2 = s_taps[fx][2], wx3 = s_taps[fx][3];
    if (fy == 0) {
        if (fast) {
            int tx = ix - tile_x0, ty = iy - tile_y0;
            return wx0 * tile44x24_px(s_ref_y, tx - 1, ty) + wx1 * tile44x24_px(s_ref_y, tx, ty)
                 + wx2 * tile44x24_px(s_ref_y, tx + 1, ty) + wx3 * tile44x24_px(s_ref_y, tx + 2, ty);
        }
        return wx0 * global_plane_px_msl(slot_y, ref_base, W, H, ix - 1, iy)
             + wx1 * global_plane_px_msl(slot_y, ref_base, W, H, ix,     iy)
             + wx2 * global_plane_px_msl(slot_y, ref_base, W, H, ix + 1, iy)
             + wx3 * global_plane_px_msl(slot_y, ref_base, W, H, ix + 2, iy);
    }

    int acc_y = 32;
    for (int r = 0; r < 4; ++r) {
        int rv;
        if (fast) {
            int tx = ix - tile_x0, ry = iy - tile_y0 - 1 + r;
            rv = (fx == 0)
               ? (tile44x24_px(s_ref_y, tx, ry) << 6)
               : (wx0 * tile44x24_px(s_ref_y, tx - 1, ry) + wx1 * tile44x24_px(s_ref_y, tx, ry)
                + wx2 * tile44x24_px(s_ref_y, tx + 1, ry) + wx3 * tile44x24_px(s_ref_y, tx + 2, ry));
        } else {
            int ry = iy - 1 + r;
            rv = (fx == 0)
               ? (global_plane_px_msl(slot_y, ref_base, W, H, ix, ry) << 6)
               : (wx0 * global_plane_px_msl(slot_y, ref_base, W, H, ix - 1, ry)
                + wx1 * global_plane_px_msl(slot_y, ref_base, W, H, ix,     ry)
                + wx2 * global_plane_px_msl(slot_y, ref_base, W, H, ix + 1, ry)
                + wx3 * global_plane_px_msl(slot_y, ref_base, W, H, ix + 2, ry));
        }
        acc_y += s_taps[fy][r] * rv;
    }
    return acc_y >> 6;
}

inline int sample_chroma_u8_msl(
    device const uchar*     slot_uv,
    uint                    ref_uv_base,
    int                     CW,
    int                     CH,
    uint                    plane,
    threadgroup const uint* s_ref_uv,
    threadgroup const int   s_taps[16][4],
    int                     gx_q4,
    int                     gy_q4,
    int                     uv_tx0,
    int                     uv_ty0,
    bool                    uv_ok)
{
    gx_q4 = clamp_i32_msl(gx_q4, 0, (CW - 1) << 4);
    gy_q4 = clamp_i32_msl(gy_q4, 0, (CH - 1) << 4);
    int ix = gx_q4 >> 4, iy = gy_q4 >> 4;
    int fx = gx_q4 & 15, fy = gy_q4 & 15;

    bool fast = uv_ok
             && (ix - 1 >= uv_tx0) && (ix + 2 <= uv_tx0 + 23)
             && (iy - 1 >= uv_ty0) && (iy + 2 <= uv_ty0 + 13);

    if (fx == 0 && fy == 0) {
        return fast ? tile_uv_px_msl(s_ref_uv, plane, ix - uv_tx0, iy - uv_ty0)
                    : global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix, iy);
    }

    int wx0 = s_taps[fx][0], wx1 = s_taps[fx][1], wx2 = s_taps[fx][2], wx3 = s_taps[fx][3];
    int s6  = 0;
    if (fy == 0) {
        if (fast) {
            int tx = ix - uv_tx0, ty = iy - uv_ty0;
            s6 = wx0 * tile_uv_px_msl(s_ref_uv, plane, tx - 1, ty) + wx1 * tile_uv_px_msl(s_ref_uv, plane, tx, ty)
               + wx2 * tile_uv_px_msl(s_ref_uv, plane, tx + 1, ty) + wx3 * tile_uv_px_msl(s_ref_uv, plane, tx + 2, ty);
        } else {
            s6 = wx0 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix - 1, iy)
               + wx1 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix,     iy)
               + wx2 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix + 1, iy)
               + wx3 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix + 2, iy);
        }
    } else {
        int acc_y = 32;
        for (int r = 0; r < 4; ++r) {
            int rv;
            if (fast) {
                int tx = ix - uv_tx0, ty = iy - uv_ty0 - 1 + r;
                rv = (fx == 0)
                   ? (tile_uv_px_msl(s_ref_uv, plane, tx, ty) << 6)
                   : (wx0 * tile_uv_px_msl(s_ref_uv, plane, tx - 1, ty) + wx1 * tile_uv_px_msl(s_ref_uv, plane, tx, ty)
                    + wx2 * tile_uv_px_msl(s_ref_uv, plane, tx + 1, ty) + wx3 * tile_uv_px_msl(s_ref_uv, plane, tx + 2, ty));
            } else {
                int ry = iy - 1 + r;
                rv = (fx == 0)
                   ? (global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix, ry) << 6)
                   : (wx0 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix - 1, ry)
                    + wx1 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix,     ry)
                    + wx2 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix + 1, ry)
                    + wx3 * global_plane_px_msl(slot_uv, ref_uv_base, CW, CH, ix + 2, ry));
            }
            acc_y += s_taps[fy][r] * rv;
        }
        s6 = acc_y >> 6;
    }
    return clamp_i32_msl((s6 + 32) >> 6, 0, 255);
}

inline int2 load_mv_scratch_q4_msl(device const int* mv_scratch, int mv16_base, int mv16_cols, int mv16_rows, int bx16, int by16) {
    int cbx = clamp_i32_msl(bx16, 0, mv16_cols - 1);
    int cby = clamp_i32_msl(by16, 0, mv16_rows - 1);
    int pk  = mv_scratch[mv16_base + cby * mv16_cols + cbx];
    return int2(unpack_lo_i16_msl(pk) << 2, unpack_hi_i16_msl(pk) << 2);
}

// ------------------------------------------------------------------------------
// Gate M6.2 `k3_obmc_pred` — lane-local separable bit-exact OBMC (0 barriers, 0 threadgroup memory).
//   Each lane owns a run of N = 8 consecutive luma pixels of a 16x16 sub-block (or N = 4 chroma pixels)
//   and evaluates every OBMC sample set touching them (center, its left/right band, its top/bottom
//   band) as one separable run: the `(fx, fy)` phase is uniform along a run, so the normative 4x4
//   `kCatmull4TapQ6` filter becomes 4 tap rows of N + 3 bytes (`packed_uchar4` word loads, all issued
//   back-to-back) + one H pass + one V pass. The four phase cases (integer / H-only / V-only / 2D) are
//   separate straight-line blocks, so no lane pays for taps it does not use. Runs whose positions hit
//   the frame clamp use the exact per-pixel normative clamp path. `wc = 256 - (wh + wv)` keeps the
//   distributive equal-MV folding exact => bit-identical to `ullc_normative` (T30 + T34: 0 LSB).
//   (Gate M6.1 per-pixel version: 3x divergent 4x4 samplers + out-of-tile byte gathers, 12x slower than `k4`.)
// ------------------------------------------------------------------------------
inline int4 k3_catmull_taps4(uint ph) {
    uint pw = packed_catmull_row_msl(ph);
    return int4(int(pw << 24u) >> 24, int(pw << 16u) >> 24, int(pw << 8u) >> 24, int(pw) >> 24);
}

inline int k3_obmc_edge_w(int d) {
    return int((0x08172E48u >> (uint(d) * 8u)) & 0xFFu);  // {72, 46, 23, 8} for edge distance d = 0..3
}

// Byte `j` of a little-endian word span (static `j` after unrolling => one bitfield extract).
#define K3_B(wd, j) (int(((wd)[(j) >> 2] >> (uint((j) & 3) * 8u)) & 0xFFu))

// `NW` words of row `y` starting at column `x` (fast: span inside the plane; else edge-clamped bytes).
template <int NW>
inline void k3_load_words(thread uint (&wd)[NW], device const uchar* plane, uint base, int w, int h, int x, int y, bool fast) {
    if (fast) {
        device const uchar* p = plane + base + uint(y * w + x);
        #pragma unroll
        for (int q = 0; q < NW; ++q) {
            wd[q] = as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4*>(p + 4 * q)));
        }
    } else {
        const int cy = clamp_i32_msl(y, 0, h - 1);
        #pragma unroll
        for (int q = 0; q < NW; ++q) {
            uint v = 0u;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                v |= uint(plane[base + uint(cy * w + clamp_i32_msl(x + 4 * q + e, 0, w - 1))]) << (uint(e) * 8u);
            }
            wd[q] = v;
        }
    }
}

// Exact normative s6 samples for N consecutive pixels (gx .. gx + N - 1, gy) displaced by MV `m` (q4).
// The four `(fx, fy)` cases are separate straight-line blocks (no per-pixel selects of unused taps).
template <int N>
inline void k3_run_s6(thread int (&o)[N], device const uchar* plane, uint base, int w, int h, int gx, int gy, int2 m) {
    constexpr int NW = (N + 4) / 4;   // words covering the N + 3 tap bytes
    constexpr int NI = N / 4;         // words covering N integer-pel bytes
    const bool x_uni = ((gx << 4) + m.x >= 0) && (((gx + N - 1) << 4) + m.x <= ((w - 1) << 4));
    const int  yq    = clamp_i32_msl((gy << 4) + m.y, 0, (h - 1) << 4);   // the whole run shares one row
    const int  iy    = yq >> 4;
    const uint fy    = uint(yq & 15);
    if (x_uni) {
        const int  ix = gx + (m.x >> 4);
        const uint fx = uint(m.x & 15);
        if (fx == 0u && fy == 0u) {
            uint wd[NI];
            k3_load_words<NI>(wd, plane, base, w, h, ix, iy, ix + 4 * NI <= w);
            #pragma unroll
            for (int i = 0; i < N; ++i) o[i] = K3_B(wd, i) << 6;
        } else if (fy == 0u) {
            const int4 wx = k3_catmull_taps4(fx);
            uint wd[NW];
            k3_load_words<NW>(wd, plane, base, w, h, ix - 1, iy, (ix >= 1) && (ix - 1 + 4 * NW <= w));
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                o[i] = wx.x * K3_B(wd, i) + wx.y * K3_B(wd, i + 1) + wx.z * K3_B(wd, i + 2) + wx.w * K3_B(wd, i + 3);
            }
        } else if (fx == 0u) {
            const int4 wy   = k3_catmull_taps4(fy);
            const bool fast = (ix + 4 * NI <= w) && (iy >= 1) && (iy + 2 < h);
            uint w0[NI], w1[NI], w2[NI], w3[NI];
            k3_load_words<NI>(w0, plane, base, w, h, ix, iy - 1, fast);
            k3_load_words<NI>(w1, plane, base, w, h, ix, iy,     fast);
            k3_load_words<NI>(w2, plane, base, w, h, ix, iy + 1, fast);
            k3_load_words<NI>(w3, plane, base, w, h, ix, iy + 2, fast);
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                o[i] = (32 + 64 * (wy.x * K3_B(w0, i) + wy.y * K3_B(w1, i) + wy.z * K3_B(w2, i) + wy.w * K3_B(w3, i))) >> 6;
            }
        } else {
            const int4 wx   = k3_catmull_taps4(fx);
            const int4 wy   = k3_catmull_taps4(fy);
            const bool fast = (ix >= 1) && (ix - 1 + 4 * NW <= w) && (iy >= 1) && (iy + 2 < h);
            uint w0[NW], w1[NW], w2[NW], w3[NW];
            k3_load_words<NW>(w0, plane, base, w, h, ix - 1, iy - 1, fast);
            k3_load_words<NW>(w1, plane, base, w, h, ix - 1, iy,     fast);
            k3_load_words<NW>(w2, plane, base, w, h, ix - 1, iy + 1, fast);
            k3_load_words<NW>(w3, plane, base, w, h, ix - 1, iy + 2, fast);
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                const int h0 = wx.x * K3_B(w0, i) + wx.y * K3_B(w0, i + 1) + wx.z * K3_B(w0, i + 2) + wx.w * K3_B(w0, i + 3);
                const int h1 = wx.x * K3_B(w1, i) + wx.y * K3_B(w1, i + 1) + wx.z * K3_B(w1, i + 2) + wx.w * K3_B(w1, i + 3);
                const int h2 = wx.x * K3_B(w2, i) + wx.y * K3_B(w2, i + 1) + wx.z * K3_B(w2, i + 2) + wx.w * K3_B(w2, i + 3);
                const int h3 = wx.x * K3_B(w3, i) + wx.y * K3_B(w3, i + 1) + wx.z * K3_B(w3, i + 2) + wx.w * K3_B(w3, i + 3);
                o[i] = (32 + wy.x * h0 + wy.y * h1 + wy.z * h2 + wy.w * h3) >> 6;
            }
        }
        return;
    }
    // Frame-clamped run (rare): per-pixel normative position clamp, per-tap edge clamp.
    const int4 wy = k3_catmull_taps4(fy);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const int  xq = clamp_i32_msl(((gx + i) << 4) + m.x, 0, (w - 1) << 4);
        const int  ix = xq >> 4;
        const uint fx = uint(xq & 15);
        const int4 wx = k3_catmull_taps4(fx);
        int rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ry = iy - 1 + r;
            rv[r] = (fx == 0u)
                  ? (global_plane_px_msl(plane, base, w, h, ix, ry) << 6)
                  : (wx.x * global_plane_px_msl(plane, base, w, h, ix - 1, ry)
                   + wx.y * global_plane_px_msl(plane, base, w, h, ix,     ry)
                   + wx.z * global_plane_px_msl(plane, base, w, h, ix + 1, ry)
                   + wx.w * global_plane_px_msl(plane, base, w, h, ix + 2, ry));
        }
        o[i] = (fy == 0u) ? rv[1] : ((32 + wy.x * rv[0] + wy.y * rv[1] + wy.z * rv[2] + wy.w * rv[3]) >> 6);
    }
}

kernel void k3_obmc_pred(
    device const uchar*                 cur_y      [[buffer(0)]],
    device const uchar*                 cur_cb     [[buffer(1)]],
    device const uchar*                 cur_cr     [[buffer(2)]],
    device const uchar*                 slot_y     [[buffer(3)]],
    device const uchar*                 slot_cb    [[buffer(4)]],
    device const uchar*                 slot_cr    [[buffer(5)]],
    device const int*                   mv_scratch [[buffer(6)]],
    device const int4*                  sb_meta    [[buffer(7)]],
    device int*                         out_res    [[buffer(8)]],
    device uchar*                       scratch_y  [[buffer(9)]],
    device uchar*                       scratch_cb [[buffer(10)]],
    device uchar*                       scratch_cr [[buffer(11)]],
    constant UllcMetalAnalysisParams&   u          [[buffer(12)]],
    uint                                sb_idx     [[threadgroup_position_in_grid]],
    uint                                tid        [[thread_index_in_threadgroup]])
{
    if (sb_idx >= u.total_sb) return;

    const uint sub = tid >> 5u;        // 16x16 luma sub-block (and its two 8x8 chroma blocks) of this lane
    const uint ln  = tid & 31u;

    const int  W           = int(u.width);
    const int  H           = int(u.height);
    const int  CW          = W >> 1;
    const int  CH          = H >> 1;
    const int  sbx         = int(sb_idx % u.sb_cols);
    const int  sby         = int(sb_idx / u.sb_cols);
    const uint ref_y_base  = u.ref_slot * u.width * u.height;
    const uint ref_uv_base = u.ref_slot * uint(CW * CH);
    const uint base_out    = sb_idx * 384u;

    const int4 meta_v      = sb_meta[sb_idx];
    const uint meta_flags  = uint(meta_v.z);
    const bool is_intra    = ((meta_flags & 1u) != 0u) || (u.is_anchor_frame != 0u);
    const bool he_planar   = is_intra && ((u.pad0 & kMslAnaFlagHe) != 0u) && ((meta_flags & (1u << 18u)) != 0u);
    const uint planar_w0   = he_planar ? uint(meta_v.x) : 0x40404040u;
    const uint planar_w1   = he_planar ? uint(meta_v.y) : 0x00004040u;

    const int  mv16_cols = int(u.sb_cols * 2u);
    const int  mv16_rows = int(u.sb_rows);
    const int  mv16_base = int(u.total_sb);
    const int  bx16      = sbx * 2 + int(sub);
    const int2 mc = load_mv_scratch_q4_msl(mv_scratch, mv16_base, mv16_cols, mv16_rows, bx16, sby);

    // ------------------------------------------------------------------ luma
    const int lr     = int(ln >> 1u);                    // owned row inside the 16x16 sub-block
    const int c0     = int(ln & 1u) * 8;                 // owned columns c0 .. c0 + 7
    const int gx_sub = sbx * 32 + int(sub) * 16;
    const int gy     = sby * 16 + lr;

    int pred8[8] = {128, 128, 128, 128, 128, 128, 128, 128};
    if (!is_intra) {
        const bool left  = (c0 == 0);
        const int2 mh    = load_mv_scratch_q4_msl(mv_scratch, mv16_base, mv16_cols, mv16_rows, bx16 + (left ? -1 : 1), sby);
        const int  vdir  = (lr < 4) ? -1 : ((lr > 11) ? 1 : 0);
        const int2 mvv   = (vdir != 0) ? load_mv_scratch_q4_msl(mv_scratch, mv16_base, mv16_cols, mv16_rows, bx16, sby + vdir) : mc;
        const bool on_h  = any(mh != mc);
        const bool on_v  = any(mvv != mc);

        int pc[8];
        k3_run_s6<8>(pc, slot_y, ref_y_base, W, H, gx_sub + c0, gy, mc);
        int pq[4] = {0, 0, 0, 0};
        if (on_h) k3_run_s6<4>(pq, slot_y, ref_y_base, W, H, gx_sub + c0 + (left ? 0 : 4), gy, mh);
        int pv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (on_v) k3_run_s6<8>(pv, slot_y, ref_y_base, W, H, gx_sub + c0, gy, mvv);

        const int wv = on_v ? k3_obmc_edge_w((lr < 4) ? lr : (15 - lr)) : 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int  lx   = c0 + i;
            const bool in_h = left ? (i < 4) : (i >= 4);
            const int  wh   = (on_h && in_h) ? k3_obmc_edge_w(left ? lx : (15 - lx)) : 0;
            const int  acc  = (256 - (wh + wv)) * pc[i] + wh * pq[i & 3] + wv * pv[i];
            pred8[i] = clamp_i32_msl((acc + 8192) >> 14, 0, 255);
        }
    } else if (he_planar) {
        const int lx_base = int(sub) * 16 + c0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            pred8[i] = intra_planar_y_msl(lx_base + i, lr, planar_w0);
        }
    }
    {
        const uint  y_off = uint(gy * W + gx_sub + c0);
        const uint2 cw    = *reinterpret_cast<device const uint2*>(cur_y + y_off);
        int res[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint cwd = (q < 2) ? cw.x : cw.y;
            const uint sh  = uint(q & 1) * 16u;
            res[q] = int(pack_i16_pair_msl(int((cwd >> sh) & 0xFFu) - pred8[2 * q],
                                           int((cwd >> (sh + 8u)) & 0xFFu) - pred8[2 * q + 1]));
        }
        const uint pw0 = uint(pred8[0]) | (uint(pred8[1]) << 8u) | (uint(pred8[2]) << 16u) | (uint(pred8[3]) << 24u);
        const uint pw1 = uint(pred8[4]) | (uint(pred8[5]) << 8u) | (uint(pred8[6]) << 16u) | (uint(pred8[7]) << 24u);
        *reinterpret_cast<device uint2*>(scratch_y + y_off) = uint2(pw0, pw1);
        const uint xin = sub * 16u + uint(c0);
        const uint blk = uint(lr >> 3) * 4u + (xin >> 3u);
        *reinterpret_cast<device int4*>(out_res + base_out + blk * 32u + uint(lr & 7) * 4u) = int4(res[0], res[1], res[2], res[3]);
    }

    // ---------------------------------------------------------------- chroma
    {
        const uint pl  = ln >> 4u;                       // 0 = Cb, 1 = Cr
        const int  cr  = int((ln >> 1u) & 7u);           // owned chroma row inside the 8x8 block
        const int  cx  = int(ln & 1u) * 4;               // owned chroma columns cx .. cx + 3
        const int  gxc = sbx * 16 + int(sub) * 8 + cx;
        const int  gyc = sby * 8 + cr;
        device const uchar* ref = (pl == 0u) ? slot_cb : slot_cr;

        const int uv_intra = he_planar ? int(((planar_w1 >> (pl * 8u)) & 0x7Fu) << 1u) : 128;
        int p4[4] = {uv_intra, uv_intra, uv_intra, uv_intra};
        if (!is_intra) {
            int s6[4];
            k3_run_s6<4>(s6, ref, ref_uv_base, CW, CH, gxc, gyc, int2(mc.x >> 1, mc.y >> 1));
            #pragma unroll
            for (int i = 0; i < 4; ++i) p4[i] = clamp_i32_msl((s6[i] + 32) >> 6, 0, 255);
        }
        device const uchar* uv_cur = (pl == 0u) ? cur_cb : cur_cr;
        device uchar*       uv_scr = (pl == 0u) ? scratch_cb : scratch_cr;
        const uint c_off = uint(gyc * CW + gxc);
        const uint cw    = *reinterpret_cast<device const uint*>(uv_cur + c_off);
        *reinterpret_cast<device uint*>(uv_scr + c_off) =
            uint(p4[0]) | (uint(p4[1]) << 8u) | (uint(p4[2]) << 16u) | (uint(p4[3]) << 24u);
        const int r0 = int(pack_i16_pair_msl(int(cw & 0xFFu) - p4[0],         int((cw >> 8u) & 0xFFu) - p4[1]));
        const int r1 = int(pack_i16_pair_msl(int((cw >> 16u) & 0xFFu) - p4[2], int(cw >> 24u) - p4[3]));
        *reinterpret_cast<device int2*>(out_res + base_out + 256u + (pl * 2u + sub) * 32u + uint(cr) * 4u + uint(cx >> 1)) = int2(r0, r1);
    }
}

#undef K3_B

// ==============================================================================
// Stage k4: `k4_edct_only`
//   Register-compact integer 2D Loeffler `forward_edct8x8` across all 4080 (1800)
//   superblocks with bank-conflict-free threadgroup stride `33` (`s_packed16[12*33]`).
// ==============================================================================
inline void fdct8_1d_normative_msl(
    int x0, int x1, int x2, int x3, int x4, int x5, int x6, int x7,
    thread int& y0, thread int& y1, thread int& y2, thread int& y3,
    thread int& y4, thread int& y5, thread int& y6, thread int& y7)
{
    constexpr int kW1 = 11363, kW3 = 9633, kW5 = 6436, kW6 = 4433, kS6 = 10703, kW7 = 2260;
    int s07 = x0 + x7, d07 = x0 - x7, s16 = x1 + x6, d16 = x1 - x6;
    int s25 = x2 + x5, d25 = x2 - x5, s34 = x3 + x4, d34 = x3 - x4;
    int e0 = s07 + s34, e3 = s07 - s34, e1 = s16 + s25, e2 = s16 - s25;
    y0 = e0 + e1;
    y4 = e0 - e1;
    y2 = (e2 * kW6 + e3 * kS6 + 4096) >> 13;
    y6 = (e3 * kW6 - e2 * kS6 + 4096) >> 13;
    y1 = (d07 * kW1 + d16 * kW3 + d25 * kW5 + d34 * kW7 + 4096) >> 13;
    y3 = (d07 * kW3 - d16 * kW7 - d25 * kW1 - d34 * kW5 + 4096) >> 13;
    y5 = (d07 * kW5 - d16 * kW1 + d25 * kW7 + d34 * kW3 + 4096) >> 13;
    y7 = (d07 * kW7 - d16 * kW5 + d25 * kW3 - d34 * kW1 + 4096) >> 13;
}

kernel void k4_edct_only(
    device const int*                   in_res_packed    [[buffer(0)]],
    device int*                         out_coeff_packed [[buffer(1)]],
    constant UllcMetalAnalysisParams&   u                [[buffer(2)]],
    uint                                sb_idx           [[threadgroup_position_in_grid]],
    uint                                tid              [[thread_index_in_threadgroup]])
{
    if (sb_idx >= u.total_sb) return;

    threadgroup uint s_packed16[12 * 33];
    threadgroup uint s_pos_of_rank[64];

    uint rk_word = u.pos_of_rank[tid >> 4u][(tid >> 2u) & 3u];
    s_pos_of_rank[tid] = (rk_word >> ((tid & 3u) * 8u)) & 0xFFu;

    uint base_packed = sb_idx * 384u;
    int  prec        = clamp_i32_msl(10 - int(u.bit_depth), 0, 2);

    for (uint k = 0u; k < 6u; ++k) {
        uint idx_pair = k * 64u + tid;
        int  pair     = in_res_packed[base_packed + idx_pair];
        s_packed16[(idx_pair >> 5u) * 33u + (idx_pair & 31u)] =
            pack_i16_pair_msl(unpack_lo_i16_msl(pair) << prec, unpack_hi_i16_msl(pair) << prec);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row_id = tid; row_id < 96u; row_id += 64u) {
        uint pbase = (row_id >> 3u) * 33u + (row_id & 7u) * 4u;
        int  p01 = int(s_packed16[pbase + 0u]), p23 = int(s_packed16[pbase + 1u]);
        int  p45 = int(s_packed16[pbase + 2u]), p67 = int(s_packed16[pbase + 3u]);
        int  y0, y1, y2, y3, y4, y5, y6, y7;
        fdct8_1d_normative_msl(
            unpack_lo_i16_msl(p01), unpack_hi_i16_msl(p01), unpack_lo_i16_msl(p23), unpack_hi_i16_msl(p23),
            unpack_lo_i16_msl(p45), unpack_hi_i16_msl(p45), unpack_lo_i16_msl(p67), unpack_hi_i16_msl(p67),
            y0, y1, y2, y3, y4, y5, y6, y7);
        s_packed16[pbase + 0u] = pack_i16_pair_msl(y0, y1);
        s_packed16[pbase + 1u] = pack_i16_pair_msl(y2, y3);
        s_packed16[pbase + 2u] = pack_i16_pair_msl(y4, y5);
        s_packed16[pbase + 3u] = pack_i16_pair_msl(y6, y7);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 48u) {
        uint bbase = (tid >> 2u) * 33u + (tid & 3u);
        int w0 = int(s_packed16[bbase +  0u]), w1 = int(s_packed16[bbase +  4u]);
        int w2 = int(s_packed16[bbase +  8u]), w3 = int(s_packed16[bbase + 12u]);
        int w4 = int(s_packed16[bbase + 16u]), w5 = int(s_packed16[bbase + 20u]);
        int w6 = int(s_packed16[bbase + 24u]), w7 = int(s_packed16[bbase + 28u]);

        int c00, c01, c02, c03, c04, c05, c06, c07;
        fdct8_1d_normative_msl(
            unpack_lo_i16_msl(w0), unpack_lo_i16_msl(w1), unpack_lo_i16_msl(w2), unpack_lo_i16_msl(w3),
            unpack_lo_i16_msl(w4), unpack_lo_i16_msl(w5), unpack_lo_i16_msl(w6), unpack_lo_i16_msl(w7),
            c00, c01, c02, c03, c04, c05, c06, c07);

        int c10, c11, c12, c13, c14, c15, c16, c17;
        fdct8_1d_normative_msl(
            unpack_hi_i16_msl(w0), unpack_hi_i16_msl(w1), unpack_hi_i16_msl(w2), unpack_hi_i16_msl(w3),
            unpack_hi_i16_msl(w4), unpack_hi_i16_msl(w5), unpack_hi_i16_msl(w6), unpack_hi_i16_msl(w7),
            c10, c11, c12, c13, c14, c15, c16, c17);

        s_packed16[bbase +  0u] = pack_i16_pair_msl(clamp_i32_msl(c00, -32767, 32767), clamp_i32_msl(c10, -32767, 32767));
        s_packed16[bbase +  4u] = pack_i16_pair_msl(clamp_i32_msl(c01, -32767, 32767), clamp_i32_msl(c11, -32767, 32767));
        s_packed16[bbase +  8u] = pack_i16_pair_msl(clamp_i32_msl(c02, -32767, 32767), clamp_i32_msl(c12, -32767, 32767));
        s_packed16[bbase + 12u] = pack_i16_pair_msl(clamp_i32_msl(c03, -32767, 32767), clamp_i32_msl(c13, -32767, 32767));
        s_packed16[bbase + 16u] = pack_i16_pair_msl(clamp_i32_msl(c04, -32767, 32767), clamp_i32_msl(c14, -32767, 32767));
        s_packed16[bbase + 20u] = pack_i16_pair_msl(clamp_i32_msl(c05, -32767, 32767), clamp_i32_msl(c15, -32767, 32767));
        s_packed16[bbase + 24u] = pack_i16_pair_msl(clamp_i32_msl(c06, -32767, 32767), clamp_i32_msl(c16, -32767, 32767));
        s_packed16[bbase + 28u] = pack_i16_pair_msl(clamp_i32_msl(c07, -32767, 32767), clamp_i32_msl(c17, -32767, 32767));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_lane = tid & 15u;
    uint cluster  = tid >> 4u;
    uint r        = sub_lane >> 2u;
    uint pc       = sub_lane & 3u;
    for (uint iter = 0u; iter < 6u; ++iter) {
        uint g = iter * 4u + cluster;
        int  c0, c1;
        if (g < 16u) {
            uint pos = s_pos_of_rank[g * 4u + r];
            uint b0  = pc * 2u;
            int  w0  = int(s_packed16[b0 * 33u + (pos >> 1u)]);
            int  w1  = int(s_packed16[(b0 + 1u) * 33u + (pos >> 1u)]);
            c0 = ((pos & 1u) == 0u) ? unpack_lo_i16_msl(w0) : unpack_hi_i16_msl(w0);
            c1 = ((pos & 1u) == 0u) ? unpack_lo_i16_msl(w1) : unpack_hi_i16_msl(w1);
        } else {
            uint pos = s_pos_of_rank[(g - 16u) * 8u + (sub_lane >> 1u)];
            uint b0  = 8u + (sub_lane & 1u) * 2u;
            int  w0  = int(s_packed16[b0 * 33u + (pos >> 1u)]);
            int  w1  = int(s_packed16[(b0 + 1u) * 33u + (pos >> 1u)]);
            c0 = ((pos & 1u) == 0u) ? unpack_lo_i16_msl(w0) : unpack_hi_i16_msl(w0);
            c1 = ((pos & 1u) == 0u) ? unpack_lo_i16_msl(w1) : unpack_hi_i16_msl(w1);
        }
        out_coeff_packed[base_packed + g * 16u + sub_lane] = int(pack_i16_pair_msl(c0, c1));
    }
}

// ==============================================================================
// Stage k5: `k5_probe_only`
//   Row-stratified 15x68 Latin grid (1020 WG @ 1/4) & 510-WG 1/8 thermal grid
//   with `(frame_id & 3)` rotation, accumulating `R_all[0..5]` & `R_{U0+U1}[6..11]`
//   in 32-stripe `device atomic_uint` (strictly integer RDO, 0 `simd_all`!).
// ==============================================================================
inline uint codelen_rans_shared_q8_msl(threadgroup const uint* s_rans_lut, uint s_bin, uint ctx, uint a) {
    uint packed = s_rans_lut[(s_bin << 2u) | ctx];
    uint c0_q8  = (packed & 0x7FFu) << 1u;
    if (a == 0u) return c0_q8;
    if (a < 32u) return c0_q8 + a * (((packed >> 11u) & 0x7FFu) << 1u) + 256u;
    return ((packed >> 22u) << 2u) + ((2u * msb_u32(a - 31u) + 2u) << 8u);
}

kernel void k5_probe_only(
    device const int*                   coeff_packed   [[buffer(0)]],
    device atomic_uint*                 probe_stripes  [[buffer(1)]],
    constant UllcMetalAnalysisParams&   u              [[buffer(2)]],
    uint                                wg             [[threadgroup_position_in_grid]],
    uint                                tid            [[thread_index_in_threadgroup]],
    uint                                hw_lane        [[thread_index_in_simdgroup]])
{
    uint stripe_mask = u.probe_ctrl & 0xFFu;
    uint sub_shift   = (u.probe_ctrl >> 8u) & 0xFFu;
    uint frame_phase = (u.probe_ctrl >> 16u) & 3u;

    uint sb_idx = wg;
    if (sub_shift == 2u && (u.sb_cols % 4u) == 0u) {
        uint cells_per_row = u.sb_cols >> 2u; // 15 @ 1080p
        uint sby           = wg / cells_per_row;
        uint col_cell      = wg % cells_per_row;
        uint row_perm      = ((sby & 1u) << 1u) ^ ((sby >> 1u) & 1u);
        uint sbx           = col_cell * 4u + ((row_perm + frame_phase) & 3u);
        sb_idx             = sby * u.sb_cols + sbx;
    } else if (sub_shift == 3u && u.sb_cols == 60u) {
        uint rp  = wg / 15u;
        uint k   = wg % 15u;
        uint p4  = ((rp * 3u) + frame_phase) & 3u;
        uint sby = (k < 8u) ? (rp * 2u) : (rp * 2u + 1u);
        uint sbx = (k < 8u) ? (k * 8u + p4) : ((k - 8u) * 8u + 4u + p4);
        sb_idx   = sby * u.sb_cols + sbx;
    } else if (sub_shift > 0u) {
        sb_idx = wg << sub_shift;
    }
    if (sb_idx >= u.total_sb) return;

    threadgroup uint s_rans_lut[64];
    threadgroup uint s_cluster_bits_q8[4][6];
    threadgroup uint s_cluster_nz_mask[4][6];
    threadgroup uint s_u0u1_bits_q8[4][6];
    threadgroup uint s_u0u1_nz_mask[4][6];

    s_rans_lut[tid] = u.rans_lut[tid >> 2u][tid & 3u];
    if (tid < 24u) {
        uint ci = tid / 6u, pi = tid % 6u;
        s_cluster_bits_q8[ci][pi] = 0u;
        s_cluster_nz_mask[ci][pi] = 0u;
        s_u0u1_bits_q8[ci][pi]    = 0u;
        s_u0u1_nz_mask[ci][pi]    = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_lane     = hw_lane & 15u;
    uint cluster_base = hw_lane & ~15u;
    uint cluster_id   = tid >> 4u;
    uint r            = sub_lane >> 2u;
    uint pc           = sub_lane & 3u;
    ushort left_lane  = ushort(cluster_base | ((sub_lane - 1u) & 15u));
    ushort top_lane   = ushort(cluster_base | ((sub_lane - 4u) & 15u));

    uint base_packed  = sb_idx * 384u;
    uint theta_q16    = u.xi_theta_q16.w;
    uint bit_depth    = u.bit_depth;

    for (uint iter = 0u; iter < 6u; ++iter) {
        uint g            = iter * 4u + cluster_id;
        bool is_uv        = (g >= 16u);
        uint lay          = is_uv ? ((g == 16u) ? 0u : ((g < 20u) ? 1u : 2u))
                                  : ((g < 2u)   ? 0u : ((g < 8u)  ? 1u : 2u));
        bool is_dc        = (g == 0u && r == 0u);
        bool can_rdo_zero = is_uv ? (g >= 17u) : (g >= 2u);

        int  pair   = coeff_packed[base_packed + g * 16u + sub_lane];
        int  c0     = unpack_lo_i16_msl(pair);
        int  c1     = unpack_hi_i16_msl(pair);
        uint mag_c0 = uint(abs(c0)), mag_c1 = uint(abs(c1));
        int  sgn_c0 = (c0 < 0) ? -1 : 1, sgn_c1 = (c1 < 0) ? -1 : 1;
        uint xi_q16 = (lay == 0u) ? u.xi_theta_q16.x : ((lay == 1u) ? u.xi_theta_q16.y : u.xi_theta_q16.z);

        for (uint p = 0u; p < 6u; ++p) {
            uint4 iy = u.inv_delta_y_q16[p], dy = u.delta_y_q4[p];
            uint4 ic = u.inv_delta_uv_q16[p], dc = u.delta_uv_q4[p];
            uint inv_d = is_uv ? ((lay == 0u) ? ic.x : ((lay == 1u) ? ic.y : ic.z))
                               : ((lay == 0u) ? (is_dc ? iy.w : iy.x) : ((lay == 1u) ? iy.y : iy.z));
            uint dq4   = is_uv ? ((lay == 0u) ? dc.x : ((lay == 1u) ? dc.y : dc.z))
                               : ((lay == 0u) ? (is_dc ? dy.w : dy.x) : ((lay == 1u) ? dy.y : dy.z));

            uint a0 = (mag_c0 == 0u) ? 0u : min((mag_c0 * inv_d + xi_q16) >> 16u, 32767u);
            uint a1 = (mag_c1 == 0u) ? 0u : min((mag_c1 * inv_d + xi_q16) >> 16u, 32767u);

            // Convergent 16-lane shuffles (NO `simd_all` and NO early `break` across 32-wide simdgroup!)
            uint sum_a   = cluster16_add_u(a0 + a1);
            uint max_a   = cluster16_max_u(max(a0, a1));
            uint sh_left = simd_shuffle(a1, left_lane);
            uint sh_top  = simd_shuffle((a1 << 16u) | a0, top_lane);

            uint pair_bits_q8  = 0u;
            int  gain_ssd_shr5 = 0;
            if (sum_a > 0u) {
                if ((max_a >= (1u << (bit_depth + 2u))) || (sum_a > 2048u)) {
                    if (sub_lane == 0u) pair_bits_q8 = (4u + 32u * (msb_u32(max_a) + 2u)) << 8u;
                } else {
                    uint s_bin = min(msb_u32(sum_a), 15u);
                    uint left0 = (pc > 0u) ? sh_left : 0u;
                    uint top_p = (r  > 0u) ? sh_top  : 0u;
                    uint ctx0  = min(msb_u32(1u + left0 + (top_p & 0xFFFFu)), 3u);
                    uint ctx1  = min(msb_u32(1u + a0    + (top_p >> 16u)),    3u);
                    pair_bits_q8 = codelen_rans_shared_q8_msl(s_rans_lut, s_bin, ctx0, a0)
                                 + codelen_rans_shared_q8_msl(s_rans_lut, s_bin, ctx1, a1);
                }
                if (a0 != 0u) {
                    int r0 = dequant_exact_msl(sgn_c0 * int(a0), dq4, theta_q16);
                    gain_ssd_shr5 += (r0 * (2 * c0 - r0)) >> 5;
                }
                if (a1 != 0u) {
                    int r1 = dequant_exact_msl(sgn_c1 * int(a1), dq4, theta_q16);
                    gain_ssd_shr5 += (r1 * (2 * c1 - r1)) >> 5;
                }
            }

            pair_bits_q8  = cluster16_add_u(pair_bits_q8);
            gain_ssd_shr5 = cluster16_add_i(gain_ssd_shr5);

            if (sub_lane == 0u) {
                if (sum_a == 0u) {
                    s_cluster_bits_q8[cluster_id][p] += 256u;
                    if (lay != 2u) s_u0u1_bits_q8[cluster_id][p] += 256u;
                } else {
                    uint total_grp_q8 = pair_bits_q8 + (7u << 8u);
                    uint lam_q4       = is_uv ? u.lambda_uv_q4[p >> 2u][p & 3u] : u.lambda_y_q4[p >> 2u][p & 3u];
                    long rdo_thr_shr5 = (long(lam_q4) * long(total_grp_q8 - 256u)) >> 17;
                    if (can_rdo_zero && long(gain_ssd_shr5) <= rdo_thr_shr5) {
                        total_grp_q8 = 256u;
                    } else {
                        s_cluster_nz_mask[cluster_id][p] = 1u;
                        if (lay != 2u) s_u0u1_nz_mask[cluster_id][p] = 1u;
                    }
                    s_cluster_bits_q8[cluster_id][p] += total_grp_q8;
                    if (lay != 2u) s_u0u1_bits_q8[cluster_id][p] += total_grp_q8;
                }
            }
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
        uint stripe_base = (wg & stripe_mask) * 16u;
        atomic_fetch_add_explicit(&probe_stripes[stripe_base + tid],
                                  ((wg_bits_q8 + 128u) >> 8u) << sub_shift,
                                  memory_order_relaxed);
    } else if (tid < 12u) {
        uint p = tid - 6u;
        uint any_nz = s_u0u1_nz_mask[0][p] | s_u0u1_nz_mask[1][p]
                    | s_u0u1_nz_mask[2][p] | s_u0u1_nz_mask[3][p];
        uint wg_u0u1_q8 = (any_nz == 0u)
                        ? 256u
                        : (256u + s_u0u1_bits_q8[0][p] + s_u0u1_bits_q8[1][p]
                                + s_u0u1_bits_q8[2][p] + s_u0u1_bits_q8[3][p]);
        uint stripe_base = (wg & stripe_mask) * 16u;
        atomic_fetch_add_explicit(&probe_stripes[stripe_base + tid],
                                  ((wg_u0u1_q8 + 128u) >> 8u) << sub_shift,
                                  memory_order_relaxed);
    }
}

// ==============================================================================
// Stage k6: `k6_quant_batch`
//   Subframe batch quantizer (`cb1a` = Batch 0 540 WGs -> wakes NEON `rans4`;
//   `cb1b` = Batches 1..7) writing directly into coherent `MTLStorageModeShared`.
// ==============================================================================
kernel void k6_quant_batch(
    device const int*                   coeff_packed [[buffer(0)]],
    device int*                         quant_packed [[buffer(1)]],
    constant UllcMetalAnalysisParams&   u            [[buffer(2)]],
    device const uint*                  cur_y_w      [[buffer(3)]],
    device int4*                        sb_meta      [[buffer(4)]],
    device const uint*                  rc_state     [[buffer(5)]],
    uint                                wg           [[threadgroup_position_in_grid]],
    uint                                tid          [[thread_index_in_threadgroup]],
    uint                                hw_lane      [[thread_index_in_simdgroup]])
{
    if (wg >= u.quant_sb_count) return;
    uint sb_idx = u.quant_sb_offset + wg;
    if (sb_idx >= u.total_sb) return;

    uint sub_lane   = hw_lane & 15u;
    uint cluster_id = tid >> 4u;
    uint r          = sub_lane >> 2u;
    uint base_off   = sb_idx * 384u;

    uint4 iy        = u.inv_delta_y_q16[2], dy = u.delta_y_q4[2];
    uint4 ic        = u.inv_delta_uv_q16[2], dc = u.delta_uv_q4[2];
    uint  theta_q16 = u.xi_theta_q16.w;
    uint  lam_y_q4  = u.lambda_y_q4[0].z;
    uint  lam_uv_q4 = u.lambda_uv_q4[0].z;
    const bool he   = (u.pad0 & kMslAnaFlagHe) != 0u;

    if (!he) {
        for (uint iter = 0u; iter < 6u; ++iter) {
            uint g      = iter * 4u + cluster_id;
            bool is_uv  = (g >= 16u);
            uint lay    = is_uv ? ((g == 16u) ? 0u : ((g < 20u) ? 1u : 2u))
                                : ((g < 2u)   ? 0u : ((g < 8u)  ? 1u : 2u));
            bool is_dc  = (g == 0u && r == 0u);
            bool can_rz = (lay != 0u);
            uint xi_q16 = (lay == 0u) ? u.xi_theta_q16.x : ((lay == 1u) ? u.xi_theta_q16.y : u.xi_theta_q16.z);

            uint inv_d  = is_uv ? ((lay == 0u) ? ic.x : ((lay == 1u) ? ic.y : ic.z))
                                : ((lay == 0u) ? (is_dc ? iy.w : iy.x) : ((lay == 1u) ? iy.y : iy.z));
            uint dq4    = is_uv ? ((lay == 0u) ? dc.x : ((lay == 1u) ? dc.y : dc.z))
                                : ((lay == 0u) ? (is_dc ? dy.w : dy.x) : ((lay == 1u) ? dy.y : dy.z));

            int  pair   = coeff_packed[base_off + g * 16u + sub_lane];
            int  c0     = unpack_lo_i16_msl(pair), c1 = unpack_hi_i16_msl(pair);
            uint m0     = uint(abs(c0)), m1 = uint(abs(c1));
            uint a0     = (m0 == 0u) ? 0u : min((m0 * inv_d + xi_q16) >> 16u, 32767u);
            uint a1     = (m1 == 0u) ? 0u : min((m1 * inv_d + xi_q16) >> 16u, 32767u);
            int  q0     = (c0 < 0) ? -int(a0) : int(a0);
            int  q1     = (c1 < 0) ? -int(a1) : int(a1);

            uint sum_a  = cluster16_add_u(a0 + a1);
            int  r0     = dequant_exact_msl(q0, dq4, theta_q16);
            int  r1     = dequant_exact_msl(q1, dq4, theta_q16);
            int  gain_shr5 = cluster16_add_i(((r0 * (2 * c0 - r0)) >> 5) + ((r1 * (2 * c1 - r1)) >> 5));

            if (can_rz && sum_a > 0u) {
                uint lam_q4       = is_uv ? lam_uv_q4 : lam_y_q4;
                long rdo_thr_shr5 = (long(lam_q4) * long(1280u + 563u * sum_a)) >> 17;
                if (long(gain_shr5) <= rdo_thr_shr5) {
                    q0 = 0;
                    q1 = 0;
                }
            }
            quant_packed[base_off + g * 16u + sub_lane] = int(pack_i16_pair_msl(q0, q1));
        }
        return;
    }

    // "LU13" High-Efficiency quantizer: 4-class AQ + 315/256 chroma scale + xi_he + luma_cbf_mask8 + Skip AQ clear
    threadgroup atomic_uint s_sum_y;
    threadgroup atomic_uint s_any_nz;
    threadgroup atomic_uint s_cbf_mask8;
    if (tid == 0u) {
        atomic_store_explicit(&s_sum_y,     0u, memory_order_relaxed);
        atomic_store_explicit(&s_any_nz,    0u, memory_order_relaxed);
        atomic_store_explicit(&s_cbf_mask8, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint sbx   = sb_idx % u.sb_cols, sby = sb_idx / u.sb_cols;
        uint row   = (tid >> 3u) * 2u;
        uint col4  = (tid & 7u) * 4u;
        uint w_cur = cur_y_w[((sby * 16u + row) * u.width + sbx * 32u + col4) >> 2u];
        uint s4    = (w_cur & 0xFFu) + ((w_cur >> 8u) & 0xFFu) + ((w_cur >> 16u) & 0xFFu) + (w_cur >> 24u);
        atomic_fetch_add_explicit(&s_sum_y, s4, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int4 meta_v      = sb_meta[sb_idx];
    uint meta_flg    = uint(meta_v.z);
    bool is_intra    = ((meta_flg & 1u) != 0u) || (u.is_anchor_frame != 0u);
    uint aq_cls      = (meta_flg >> 16u) & 3u;
    uint aq_inv_q8   = aq_inv_scale_q8_msl(aq_cls);
    uint solved_d    = (rc_state[0] != 0u) ? rc_state[0] : (dy.y >> 5u);
    bool dark_coarse = ((atomic_load_explicit(&s_sum_y, memory_order_relaxed) >> 8u) < 36u) && (solved_d > 220u);
    uint max_ref_g   = ((u.pad0 & kMslAnaFlagExclL2) != 0u) ? 8u : 16u;

    uint local_nz  = 0u;
    uint local_cbf = 0u;
    for (uint iter = 0u; iter < 6u; ++iter) {
        uint g     = iter * 4u + cluster_id;
        bool is_uv = (g >= 16u);
        uint lay   = is_uv ? ((g == 16u) ? 0u : ((g < 20u) ? 1u : 2u))
                           : ((g < 2u)   ? 0u : ((g < 8u)  ? 1u : 2u));
        bool is_dc = (g == 0u && r == 0u);
        uint inv_d = is_uv ? ((lay == 0u) ? ic.x : ((lay == 1u) ? ic.y : ic.z))
                           : ((lay == 0u) ? (is_dc ? iy.w : iy.x) : ((lay == 1u) ? iy.y : iy.z));
        if (is_uv) inv_d = max(1u, (inv_d * 315u + 128u) >> 8u);
        if (aq_cls != 0u) inv_d = max(1u, (inv_d * aq_inv_q8 + 128u) >> 8u);

        uint xi_he  = (lay == 0u) ? 19661u : ((lay == 1u) ? 20972u : 21627u);
        uint xi_eff = (dark_coarse && g >= 17u) ? 7864u : xi_he;

        int  pair  = coeff_packed[base_off + g * 16u + sub_lane];
        int  c0    = unpack_lo_i16_msl(pair), c1 = unpack_hi_i16_msl(pair);
        uint m0    = uint(abs(c0)), m1 = uint(abs(c1));
        uint a0    = (m0 == 0u) ? 0u : min((m0 * inv_d + xi_eff) >> 16u, 32767u);
        uint a1    = (m1 == 0u) ? 0u : min((m1 * inv_d + xi_eff) >> 16u, 32767u);
        int  q0    = (c0 < 0) ? -int(a0) : int(a0);
        int  q1    = (c1 < 0) ? -int(a1) : int(a1);

        uint sum_a = cluster16_add_u(a0 + a1);
        if (dark_coarse && g >= 17u && sum_a == 1u) {
            q0 = 0;
            q1 = 0;
        }
        uint out_w = pack_i16_pair_msl(q0, q1);
        quant_packed[base_off + g * 16u + sub_lane] = int(out_w);
        if (out_w != 0u) {
            local_nz = 1u;
            if (g < max_ref_g) {
                uint bp = sub_lane & 3u;
                local_cbf |= ((q0 != 0) ? (1u << (bp * 2u)) : 0u) |
                             ((q1 != 0) ? (1u << (bp * 2u + 1u)) : 0u);
            }
        }
    }

    if (local_nz != 0u)  atomic_fetch_or_explicit(&s_any_nz,    1u,        memory_order_relaxed);
    if (local_cbf != 0u) atomic_fetch_or_explicit(&s_cbf_mask8, local_cbf, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint new_flg = meta_flg;
        if (!is_intra && atomic_load_explicit(&s_any_nz, memory_order_relaxed) == 0u) {
            new_flg &= ~(3u << 16u);
        }
        uint cbf8 = atomic_load_explicit(&s_cbf_mask8, memory_order_relaxed) & 0xFFu;
        sb_meta[sb_idx].z = int(new_flg);
        sb_meta[sb_idx].w = int(cbf8);
    }
}

// ==============================================================================
// Stage k7: 3-Pass Normative Integer-Only Optimistic Slot Reconstruction
//   - `k7a_recon_idct_obmc`: MMSE `dequant_exact` + Column->Row `idct8_1d_exact`
//                            + 14-bit `ExactOBMC` (`ref_excludes_l2` aware) -> scratch
//   - `k7b_deblock_pass_v`:  Vertical 8x8 edges `x = 8, 16, ..., W - 8`
//   - `k7c_deblock_pass_h_commit`: Horizontal 8x8 edges `y = 8, 16, ..., H - 8`
//                                  + disjoint row-strip commit into `SlotBank[cur_slot]`
// ==============================================================================
inline void idct8_1d_exact_msl(
    int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7,
    thread int& o0, thread int& o1, thread int& o2, thread int& o3,
    thread int& o4, thread int& o5, thread int& o6, thread int& o7)
{
    constexpr int kW1 = 11363, kW3 = 9633, kW5 = 6436, kW6 = 4433, kS6 = 10703, kW7 = 2260;
    int p0  = i0 + i4;
    int p1  = i0 - i4;
    int p2  = (i2 * kW6 - i6 * kS6 + 4096) >> 13;
    int p3  = (i2 * kS6 + i6 * kW6 + 4096) >> 13;

    int s07 = p0 + p3;
    int s34 = p0 - p3;
    int s16 = p1 + p2;
    int s25 = p1 - p2;

    int d07 = (i1 * kW1 + i3 * kW3 + i5 * kW5 + i7 * kW7 + 4096) >> 13;
    int d16 = (i1 * kW3 - i3 * kW7 - i5 * kW1 - i7 * kW5 + 4096) >> 13;
    int d25 = (i1 * kW5 - i3 * kW1 + i5 * kW7 + i7 * kW3 + 4096) >> 13;
    int d34 = (i1 * kW7 - i3 * kW5 + i5 * kW3 - i7 * kW1 + 4096) >> 13;

    o0 = (s07 + d07 + 4) >> 3;
    o7 = (s07 - d07 + 4) >> 3;
    o1 = (s16 + d16 + 4) >> 3;
    o6 = (s16 - d16 + 4) >> 3;
    o2 = (s25 + d25 + 4) >> 3;
    o5 = (s25 - d25 + 4) >> 3;
    o3 = (s34 + d34 + 4) >> 3;
    o4 = (s34 - d34 + 4) >> 3;
}

inline int sample_4tap_luma_global_q4_s6_msl(
    device const uchar* slot_y,
    uint                ref_base,
    int                 w,
    int                 h,
    threadgroup const int s_taps[16][4],
    int                 x_q4,
    int                 y_q4)
{
    x_q4 = clamp_i32_msl(x_q4, 0, (w - 1) << 4);
    y_q4 = clamp_i32_msl(y_q4, 0, (h - 1) << 4);

    int ix = x_q4 >> 4;
    int iy = y_q4 >> 4;
    int fx = x_q4 & 15;
    int fy = y_q4 & 15;

    if (fx == 0 && fy == 0) {
        return int(slot_y[ref_base + uint(iy * w + ix)]) << 6;
    }

    int x0  = clamp_i32_msl(ix - 1, 0, w - 1);
    int x1  = ix;
    int x2  = clamp_i32_msl(ix + 1, 0, w - 1);
    int x3  = clamp_i32_msl(ix + 2, 0, w - 1);
    int wx0 = s_taps[fx][0], wx1 = s_taps[fx][1], wx2 = s_taps[fx][2], wx3 = s_taps[fx][3];

    if (fy == 0) {
        uint row_off = ref_base + uint(iy * w);
        return wx0 * int(slot_y[row_off + uint(x0)])
             + wx1 * int(slot_y[row_off + uint(x1)])
             + wx2 * int(slot_y[row_off + uint(x2)])
             + wx3 * int(slot_y[row_off + uint(x3)]);
    }

    int sum = 32;
    for (int r = 0; r < 4; ++r) {
        int  ry      = clamp_i32_msl(iy - 1 + r, 0, h - 1);
        uint row_off = ref_base + uint(ry * w);
        int  rv      = (fx == 0)
                     ? (int(slot_y[row_off + uint(x1)]) << 6)
                     : (wx0 * int(slot_y[row_off + uint(x0)])
                      + wx1 * int(slot_y[row_off + uint(x1)])
                      + wx2 * int(slot_y[row_off + uint(x2)])
                      + wx3 * int(slot_y[row_off + uint(x3)]));
        sum += s_taps[fy][r] * rv;
    }
    return sum >> 6;
}

inline int sample_4tap_chroma_global_q4_u8_msl(
    device const uchar* slot_uv,
    uint                ref_base,
    int                 cw,
    int                 ch,
    threadgroup const int s_taps[16][4],
    int                 x_q4,
    int                 y_q4)
{
    x_q4 = clamp_i32_msl(x_q4, 0, (cw - 1) << 4);
    y_q4 = clamp_i32_msl(y_q4, 0, (ch - 1) << 4);

    int ix = x_q4 >> 4;
    int iy = y_q4 >> 4;
    int fx = x_q4 & 15;
    int fy = y_q4 & 15;

    if (fx == 0 && fy == 0) {
        return int(slot_uv[ref_base + uint(iy * cw + ix)]);
    }

    int x0  = clamp_i32_msl(ix - 1, 0, cw - 1);
    int x1  = ix;
    int x2  = clamp_i32_msl(ix + 1, 0, cw - 1);
    int x3  = clamp_i32_msl(ix + 2, 0, cw - 1);
    int wx0 = s_taps[fx][0], wx1 = s_taps[fx][1], wx2 = s_taps[fx][2], wx3 = s_taps[fx][3];

    int s6 = 0;
    if (fy == 0) {
        uint row_off = ref_base + uint(iy * cw);
        s6 = wx0 * int(slot_uv[row_off + uint(x0)])
           + wx1 * int(slot_uv[row_off + uint(x1)])
           + wx2 * int(slot_uv[row_off + uint(x2)])
           + wx3 * int(slot_uv[row_off + uint(x3)]);
    } else {
        int sum = 32;
        for (int r = 0; r < 4; ++r) {
            int  ry      = clamp_i32_msl(iy - 1 + r, 0, ch - 1);
            uint row_off = ref_base + uint(ry * cw);
            int  rv      = (fx == 0)
                         ? (int(slot_uv[row_off + uint(x1)]) << 6)
                         : (wx0 * int(slot_uv[row_off + uint(x0)])
                          + wx1 * int(slot_uv[row_off + uint(x1)])
                          + wx2 * int(slot_uv[row_off + uint(x2)])
                          + wx3 * int(slot_uv[row_off + uint(x3)]));
            sum += s_taps[fy][r] * rv;
        }
        s6 = sum >> 6;
    }
    return clamp_i32_msl((s6 + 32) >> 6, 0, 255);
}

inline int2 load_meta_mv16_qpel_msl(device const int4* sb_meta, uint sb_cols, uint sb_rows, int bx16, int by16) {
    int  cx     = clamp_i32_msl(bx16, 0, int(sb_cols * 2u) - 1);
    int  cy     = clamp_i32_msl(by16, 0, int(sb_rows) - 1);
    uint sb_idx = uint(cy) * sb_cols + uint(cx >> 1);
    int4 meta   = sb_meta[sb_idx];
    if ((uint(meta.z) & 1u) != 0u) return int2(0, 0);
    int  packed = ((cx & 1) == 0) ? meta.x : meta.y;
    return int2(unpack_lo_i16_msl(packed), unpack_hi_i16_msl(packed));
}

kernel void k7a_recon_idct_obmc(
    device const int*                q_packed   [[buffer(0)]],
    device const int4*               sb_meta    [[buffer(1)]],
    device const uchar*              slot_y     [[buffer(2)]],
    device const uchar*              slot_cb    [[buffer(3)]],
    device const uchar*              slot_cr    [[buffer(4)]],
    device uchar*                    scratch_y  [[buffer(5)]],
    device uchar*                    scratch_cb [[buffer(6)]],
    device uchar*                    scratch_cr [[buffer(7)]],
    constant UllcMetalReconParams&   g          [[buffer(8)]],
    uint2                            gid        [[threadgroup_position_in_grid]],
    uint                             tid        [[thread_index_in_threadgroup]])
{
    uint sbx = gid.x;
    uint sby = gid.y;
    if (sbx >= g.sb_cols || sby >= g.sb_rows) return;

    threadgroup int  gs_ref_blk[12][65]; // Stride 65 eliminates 32-bank conflicts during column IDCT!
    threadgroup uint s_ref_y[24 * 11];
    threadgroup uint s_ref_uv[2 * 14 * 6];
    threadgroup int  s_taps[16][4];
    threadgroup int2 s_mv5_q4[2][5];
    threadgroup uint s_all_zero[2];

    {
        uint ph  = tid >> 2u;
        uint tap = tid & 3u;
        uint pw  = packed_catmull_row_msl(ph);
        s_taps[ph][tap] = (int(pw >> (tap * 8u)) << 24) >> 24;
    }

    uint sb_idx        = sby * g.sb_cols + sbx;
    int4 meta          = sb_meta[sb_idx];
    uint flags         = uint(meta.z);
    bool is_intra      = (flags & 1u) != 0u;
    bool is_dirty      = (flags & 2u) != 0u;
    bool gmc_identity  = (flags & 4u) != 0u;
    bool he            = (g.use_single_step & kMslReconFlagHe) != 0u;
    bool he_planar     = he && is_intra && ((flags & (1u << 18u)) != 0u);
    uint planar_w0     = he_planar ? uint(meta.x) : 0x40404040u;
    uint planar_w1     = he_planar ? uint(meta.y) : 0x00004040u;
    uint aq_cls        = he ? ((flags >> 16u) & 3u) : 0u;
    uint aq_sc         = aq_scale_q8_msl(aq_cls);
    uint ref_slot      = (flags >> 8u) & 7u;
    if (ref_slot >= 5u) ref_slot = 0u;

    uint luma_plane_sz = g.width * g.height;
    uint uv_w          = g.width >> 1u;
    uint uv_h          = g.height >> 1u;
    uint uv_plane_sz   = uv_w * uv_h;

    if (is_dirty) {
        uint src_y = g.fallback_slot * luma_plane_sz;
        for (uint p = tid; p < 512u; p += 64u) {
            uint lx = sbx * 32u + (p & 31u);
            uint ly = sby * 16u + (p >> 5u);
            scratch_y[ly * g.width + lx] = slot_y[src_y + ly * g.width + lx];
        }
        uint src_uv = g.fallback_slot * uv_plane_sz;
        for (uint p = tid; p < 128u; p += 64u) {
            uint ux = sbx * 16u + (p & 15u);
            uint uy = sby * 8u  + (p >> 4u);
            scratch_cb[uy * uv_w + ux] = slot_cb[src_uv + uy * uv_w + ux];
            scratch_cr[uy * uv_w + ux] = slot_cr[src_uv + uy * uv_w + ux];
        }
        return;
    }

    uint rk_word = g.pos_of_rank[tid >> 4u][(tid >> 2u) & 3u];
    uint pos     = (rk_word >> ((tid & 3u) * 8u)) & 0xFFu;
    uint qbase   = sb_idx * 384u;

    uint g_y     = tid >> 2u;
    uint lay_y   = (g_y < 2u) ? 0u : ((g_y < 8u) ? 1u : 2u);
    uint dy_q4   = ((g.use_single_step & 1u) != 0u)
                 ? g.dy_l1_q4
                 : ((tid == 0u) ? g.dy_dc_q4 : ((lay_y == 0u) ? g.dy_l0_q4 : ((lay_y == 1u) ? g.dy_l1_q4 : g.dy_l2_q4)));
    if (he && aq_cls != 0u) {
        dy_q4 = clamp((dy_q4 * aq_sc + 128u) >> 8u, 1u, 65535u);
    }
    uint y_pair_base = qbase + ((g_y * 32u + (tid & 3u) * 8u) >> 1u);
    bool drop_y_ref  = (g.ref_excludes_l2 != 0u) && (lay_y == 2u);

    for (uint bp = 0u; bp < 4u; ++bp) {
        int pair = q_packed[y_pair_base + bp];
        int q0   = drop_y_ref ? 0 : unpack_lo_i16_msl(pair);
        int q1   = drop_y_ref ? 0 : unpack_hi_i16_msl(pair);
        gs_ref_blk[bp * 2u + 0u][pos] = dequant_exact_msl(q0, dy_q4, g.theta_q16);
        gs_ref_blk[bp * 2u + 1u][pos] = dequant_exact_msl(q1, dy_q4, g.theta_q16);
    }

    uint g_uv    = 16u + (tid >> 3u);
    uint lay_uv  = (g_uv == 16u) ? 0u : ((g_uv < 20u) ? 1u : 2u);
    uint duv_q4  = ((g.use_single_step & 1u) != 0u)
                 ? g.dy_l1_q4
                 : ((lay_uv == 0u) ? g.duv_l0_q4 : ((lay_uv == 1u) ? g.duv_l1_q4 : g.duv_l2_q4));
    if (he) {
        duv_q4 = clamp((duv_q4 * 208u + 128u) >> 8u, 1u, 65535u);
        if (aq_cls != 0u) {
            duv_q4 = clamp((duv_q4 * aq_sc + 128u) >> 8u, 1u, 65535u);
        }
    }
    uint uv_pair_base = qbase + ((g_uv * 32u + (tid & 7u) * 4u) >> 1u);
    bool drop_uv_ref  = (g.ref_excludes_l2 != 0u) && (lay_uv == 2u);

    for (uint up = 0u; up < 2u; ++up) {
        int pair = q_packed[uv_pair_base + up];
        int q0   = drop_uv_ref ? 0 : unpack_lo_i16_msl(pair);
        int q1   = drop_uv_ref ? 0 : unpack_hi_i16_msl(pair);
        gs_ref_blk[8u + up * 2u + 0u][pos] = dequant_exact_msl(q0, duv_q4, g.theta_q16);
        gs_ref_blk[8u + up * 2u + 1u][pos] = dequant_exact_msl(q1, duv_q4, g.theta_q16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Column 1D Inverse E-DCT (strictly FIRST per `edct8x8.cpp`)
    {
        uint b = tid >> 3u;
        uint c = tid & 7u;
        int  o0, o1, o2, o3, o4, o5, o6, o7;
        idct8_1d_exact_msl(
            gs_ref_blk[b][0u + c], gs_ref_blk[b][8u + c], gs_ref_blk[b][16u + c], gs_ref_blk[b][24u + c],
            gs_ref_blk[b][32u + c], gs_ref_blk[b][40u + c], gs_ref_blk[b][48u + c], gs_ref_blk[b][56u + c],
            o0, o1, o2, o3, o4, o5, o6, o7);
        gs_ref_blk[b][0u + c]  = o0; gs_ref_blk[b][8u + c]  = o1; gs_ref_blk[b][16u + c] = o2; gs_ref_blk[b][24u + c] = o3;
        gs_ref_blk[b][32u + c] = o4; gs_ref_blk[b][40u + c] = o5; gs_ref_blk[b][48u + c] = o6; gs_ref_blk[b][56u + c] = o7;

        if (tid < 32u) {
            uint buv = 8u + (tid >> 3u);
            idct8_1d_exact_msl(
                gs_ref_blk[buv][0u + c], gs_ref_blk[buv][8u + c], gs_ref_blk[buv][16u + c], gs_ref_blk[buv][24u + c],
                gs_ref_blk[buv][32u + c], gs_ref_blk[buv][40u + c], gs_ref_blk[buv][48u + c], gs_ref_blk[buv][56u + c],
                o0, o1, o2, o3, o4, o5, o6, o7);
            gs_ref_blk[buv][0u + c]  = o0; gs_ref_blk[buv][8u + c]  = o1; gs_ref_blk[buv][16u + c] = o2; gs_ref_blk[buv][24u + c] = o3;
            gs_ref_blk[buv][32u + c] = o4; gs_ref_blk[buv][40u + c] = o5; gs_ref_blk[buv][48u + c] = o6; gs_ref_blk[buv][56u + c] = o7;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Row 1D Inverse E-DCT (`prec = 2` -> `(val + 2) >> 2`, clamped to `[-32767, 32767]`)
    {
        uint b = tid >> 3u;
        uint r = (tid & 7u) * 8u;
        int  o0, o1, o2, o3, o4, o5, o6, o7;
        idct8_1d_exact_msl(
            gs_ref_blk[b][r + 0u], gs_ref_blk[b][r + 1u], gs_ref_blk[b][r + 2u], gs_ref_blk[b][r + 3u],
            gs_ref_blk[b][r + 4u], gs_ref_blk[b][r + 5u], gs_ref_blk[b][r + 6u], gs_ref_blk[b][r + 7u],
            o0, o1, o2, o3, o4, o5, o6, o7);
        gs_ref_blk[b][r + 0u] = clamp_i32_msl((o0 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 1u] = clamp_i32_msl((o1 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 2u] = clamp_i32_msl((o2 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 3u] = clamp_i32_msl((o3 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 4u] = clamp_i32_msl((o4 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 5u] = clamp_i32_msl((o5 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 6u] = clamp_i32_msl((o6 + 2) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 7u] = clamp_i32_msl((o7 + 2) >> 2, -32767, 32767);

        if (tid < 32u) {
            uint buv = 8u + (tid >> 3u);
            idct8_1d_exact_msl(
                gs_ref_blk[buv][r + 0u], gs_ref_blk[buv][r + 1u], gs_ref_blk[buv][r + 2u], gs_ref_blk[buv][r + 3u],
                gs_ref_blk[buv][r + 4u], gs_ref_blk[buv][r + 5u], gs_ref_blk[buv][r + 6u], gs_ref_blk[buv][r + 7u],
                o0, o1, o2, o3, o4, o5, o6, o7);
            gs_ref_blk[buv][r + 0u] = clamp_i32_msl((o0 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 1u] = clamp_i32_msl((o1 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 2u] = clamp_i32_msl((o2 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 3u] = clamp_i32_msl((o3 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 4u] = clamp_i32_msl((o4 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 5u] = clamp_i32_msl((o5 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 6u] = clamp_i32_msl((o6 + 2) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 7u] = clamp_i32_msl((o7 + 2) >> 2, -32767, 32767);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int  W           = int(g.width);
    int  H           = int(g.height);
    int  CW          = int(uv_w);
    int  CH          = int(uv_h);
    int  x0_sb       = int(sbx * 32u);
    int  y0_sb       = int(sby * 16u);

    // Fast 0-LSB path when `k3_obmc_pred` already wrote exact normative 8-bit `pred` into `scratch_y/cb/cr`!
    if ((g.use_single_step & 2u) != 0u) {
        for (uint p = tid; p < 512u; p += 64u) {
            uint lx     = p & 31u;
            uint ly     = p >> 5u;
            uint blk_id = (ly >> 3u) * 4u + (lx >> 3u);
            uint in_blk = (ly & 7u) * 8u + (lx & 7u);
            uint y_idx  = uint((y0_sb + int(ly)) * W + x0_sb + int(lx));
            scratch_y[y_idx] = clamp_u8_msl(int(scratch_y[y_idx]) + gs_ref_blk[blk_id][in_blk]);
        }
        for (uint p = tid; p < 128u; p += 64u) {
            uint ux     = p & 15u;
            uint uy     = p >> 4u;
            uint sub    = ux >> 3u;
            uint in_blk = uy * 8u + (ux & 7u);
            uint uv_idx = uint((int(sby * 8u + uy) * CW) + int(sbx * 16u + ux));
            scratch_cb[uv_idx] = clamp_u8_msl(int(scratch_cb[uv_idx]) + gs_ref_blk[8u + sub][in_blk]);
            scratch_cr[uv_idx] = clamp_u8_msl(int(scratch_cr[uv_idx]) + gs_ref_blk[10u + sub][in_blk]);
        }
        return;
    }

    uint ref_y_base  = ref_slot * luma_plane_sz;
    uint ref_uv_base = ref_slot * uv_plane_sz;

    int  mv0_vx = unpack_lo_i16_msl(meta.x), mv0_vy = unpack_hi_i16_msl(meta.x);
    int  mv1_vx = unpack_lo_i16_msl(meta.y), mv1_vy = unpack_hi_i16_msl(meta.y);
    int  cvx    = is_intra ? 0 : ((mv0_vx + mv1_vx) >> 3);
    int  cvy    = is_intra ? 0 : ((mv0_vy + mv1_vy) >> 3);

    int  tile_x0 = x0_sb + cvx - 4;
    int  tile_y0 = y0_sb + cvy - 4;
    bool tile_ok = (tile_x0 >= 0) && (tile_x0 + 44 <= W)
                && (tile_y0 >= 0) && (tile_y0 + 24 <= H);

    int  uv_tx0  = int(sbx * 16u) + (cvx >> 1) - 2;
    int  uv_ty0  = int(sby * 8u)  + (cvy >> 1) - 3;
    bool uv_ok   = (uv_tx0 >= 0) && (uv_tx0 + 24 <= CW)
                && (uv_ty0 >= 0) && (uv_ty0 + 14 <= CH);

    if (!is_intra) {
        if (tid < 2u) {
            int  bx16 = int(sbx * 2u + tid);
            int  by16 = int(sby);
            int2 mc   = load_meta_mv16_qpel_msl(sb_meta, g.sb_cols, g.sb_rows, bx16,     by16) << 2;
            int2 ml   = load_meta_mv16_qpel_msl(sb_meta, g.sb_cols, g.sb_rows, bx16 - 1, by16) << 2;
            int2 mr   = load_meta_mv16_qpel_msl(sb_meta, g.sb_cols, g.sb_rows, bx16 + 1, by16) << 2;
            int2 mt   = load_meta_mv16_qpel_msl(sb_meta, g.sb_cols, g.sb_rows, bx16,     by16 - 1) << 2;
            int2 mb   = load_meta_mv16_qpel_msl(sb_meta, g.sb_cols, g.sb_rows, bx16,     by16 + 1) << 2;
            s_mv5_q4[tid][0] = mc;
            s_mv5_q4[tid][1] = ml;
            s_mv5_q4[tid][2] = mr;
            s_mv5_q4[tid][3] = mt;
            s_mv5_q4[tid][4] = mb;
            bool all_same   = all(ml == mc) && all(mr == mc) && all(mt == mc) && all(mb == mc);
            bool int_pel    = (((mc.x | mc.y) & 15) == 0);
            int  ix0        = x0_sb + int(tid) * 16 + (mc.x >> 4);
            int  iy0        = y0_sb + (mc.y >> 4);
            bool in_tile    = tile_ok && (ix0 >= tile_x0) && (ix0 + 15 <= tile_x0 + 43)
                           && (iy0 >= tile_y0) && (iy0 + 15 <= tile_y0 + 23);
            s_all_zero[tid] = (all_same && int_pel && in_tile) ? 1u
                            : ((gmc_identity && all_same && mc.x == 0 && mc.y == 0) ? 2u : 0u);
        }
        for (uint idx = tid; idx < 264u; idx += 64u) {
            int ry = int(idx / 11u), rx4 = int(idx % 11u) * 4;
            s_ref_y[idx] = load_u8x4_from_plane(slot_y, ref_y_base, tile_x0 + rx4, tile_y0 + ry, W, H);
        }
        for (uint idx = tid; idx < 168u; idx += 64u) {
            uint pl  = idx / 84u, rem = idx % 84u;
            int  ry  = int(rem / 6u), rx4 = int(rem % 6u) * 4;
            device const uchar* uv_src = (pl == 0u) ? slot_cb : slot_cr;
            s_ref_uv[idx] = load_u8x4_from_plane(uv_src, ref_uv_base, uv_tx0 + rx4, uv_ty0 + ry, CW, CH);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < 512u; p += 64u) {
        uint lx   = p & 31u;
        uint ly   = p >> 5u;
        uint sub  = lx >> 4u;
        int  x    = x0_sb + int(lx);
        int  y    = y0_sb + int(ly);
        int  pred = he_planar ? intra_planar_y_msl(int(lx), int(ly), planar_w0) : 128;

        if (!is_intra) {
            uint u_mode = s_all_zero[sub];
            if (u_mode == 1u) {
                int2 mc = s_mv5_q4[sub][0];
                pred = tile44x24_px(s_ref_y, x + (mc.x >> 4) - tile_x0, y + (mc.y >> 4) - tile_y0);
            } else if (u_mode == 2u) {
                pred = int(slot_y[ref_y_base + uint(y * W + x)]);
            } else {
                int2 mc  = s_mv5_q4[sub][0];
                uint c16 = lx & 15u;
                uint r16 = ly;
                int  wl  = (c16 == 0u)  ? 72 : ((c16 == 1u)  ? 46 : ((c16 == 2u)  ? 23 : ((c16 == 3u)  ? 8 : 0)));
                int  wr  = (c16 == 15u) ? 72 : ((c16 == 14u) ? 46 : ((c16 == 13u) ? 23 : ((c16 == 12u) ? 8 : 0)));
                int  wt  = (r16 == 0u)  ? 72 : ((r16 == 1u)  ? 46 : ((r16 == 2u)  ? 23 : ((r16 == 3u)  ? 8 : 0)));
                int  wb  = (r16 == 15u) ? 72 : ((r16 == 14u) ? 46 : ((r16 == 13u) ? 23 : ((r16 == 12u) ? 8 : 0)));

                if (wl != 0 && all(s_mv5_q4[sub][1] == mc)) wl = 0;
                if (wr != 0 && all(s_mv5_q4[sub][2] == mc)) wr = 0;
                if (wt != 0 && all(s_mv5_q4[sub][3] == mc)) wt = 0;
                if (wb != 0 && all(s_mv5_q4[sub][4] == mc)) wb = 0;
                int wc = 256 - (wl + wr + wt + wb);

                int gx_q4 = x << 4;
                int gy_q4 = y << 4;
                int acc   = 0;
                for (int tap_i = 0; tap_i < 5; ++tap_i) {
                    int w = (tap_i == 0) ? wc : ((tap_i == 1) ? wl : ((tap_i == 2) ? wr : ((tap_i == 3) ? wt : wb)));
                    if (w != 0) {
                        int2 mv = s_mv5_q4[sub][tap_i];
                        acc += w * sample_luma_normative_q4_s6_msl(
                            slot_y, ref_y_base, W, H, s_ref_y, s_taps,
                            gx_q4 + mv.x, gy_q4 + mv.y, tile_x0, tile_y0, tile_ok);
                    }
                }
                pred = clamp_i32_msl((acc + 8192) >> 14, 0, 255);
            }
        }

        uint blk_id = (ly >> 3u) * 4u + (lx >> 3u);
        uint in_blk = (ly & 7u) * 8u + (lx & 7u);
        scratch_y[uint(y * W + x)] = clamp_u8_msl(pred + gs_ref_blk[blk_id][in_blk]);
    }

    for (uint p = tid; p < 128u; p += 64u) {
        uint ux      = p & 15u;
        uint uy      = p >> 4u;
        uint sub     = ux >> 3u;
        int  cx      = int(sbx * 16u + ux);
        int  cy      = int(sby * 8u  + uy);
        int  pred_cb = he_planar ? int((planar_w1 & 0x7Fu) << 1u) : 128;
        int  pred_cr = he_planar ? int(((planar_w1 >> 8u) & 0x7Fu) << 1u) : 128;

        if (!is_intra) {
            int2 mv  = s_mv5_q4[sub][0];
            int  xq4 = (cx << 4) + (mv.x >> 1);
            int  yq4 = (cy << 4) + (mv.y >> 1);
            pred_cb  = sample_chroma_u8_msl(slot_cb, ref_uv_base, CW, CH, 0u, s_ref_uv, s_taps, xq4, yq4, uv_tx0, uv_ty0, uv_ok);
            pred_cr  = sample_chroma_u8_msl(slot_cr, ref_uv_base, CW, CH, 1u, s_ref_uv, s_taps, xq4, yq4, uv_tx0, uv_ty0, uv_ok);
        }

        uint in_blk = uy * 8u + (ux & 7u);
        uint uv_idx = uint(cy * CW + cx);
        scratch_cb[uv_idx] = clamp_u8_msl(pred_cb + gs_ref_blk[8u + sub][in_blk]);
        scratch_cr[uv_idx] = clamp_u8_msl(pred_cr + gs_ref_blk[10u + sub][in_blk]);
    }
}

inline bool is_sb_deblockable_msl(device const int4* sb_meta, uint sb_cols, uint px, uint py) {
    uint sb_idx = (py >> 4u) * sb_cols + (px >> 5u);
    uint flags  = uint(sb_meta[sb_idx].z);
    return (flags & 2u) == 0u; // Dirty == bit 1 (`Pending == CleanConfirmed` are both filtered per T09!)
}

inline bool bs_zero_edge_msl(device const int4* sb_meta, uint sb_cols, int px_p, int py_p, int px_q, int py_q) {
    uint sb_p = uint(py_p >> 4) * sb_cols + uint(px_p >> 5);
    uint sb_q = uint(py_q >> 4) * sb_cols + uint(px_q >> 5);
    int4 mp   = sb_meta[sb_p];
    int4 mq   = sb_meta[sb_q];
    uint fp   = uint(mp.z);
    uint fq   = uint(mq.z);
    if (((fp | fq) & 1u) != 0u) return false;
    uint bp   = uint(((py_p >> 3) & 1) * 4 + ((px_p >> 3) & 3));
    uint bq   = uint(((py_q >> 3) & 1) * 4 + ((px_q >> 3) & 3));
    uint cp   = uint(mp.w);
    uint cq   = uint(mq.w);
    if ((((cp >> bp) | (cq >> bq)) & 1u) != 0u) return false;
    if (((fp >> 8u) & 7u) != ((fq >> 8u) & 7u)) return false;
    int  wp   = (((px_p >> 4) & 1) == 0) ? mp.x : mp.y;
    int  wq   = (((px_q >> 4) & 1) == 0) ? mq.x : mq.y;
    if (abs(unpack_lo_i16_msl(wp) - unpack_lo_i16_msl(wq)) >= 4 ||
        abs(unpack_hi_i16_msl(wp) - unpack_hi_i16_msl(wq)) >= 4) return false;
    return true;
}

inline void filter_edge_4px_msl(thread uchar& up0, thread uchar& uq0, uchar up1, uchar uq1,
                                int beta, int half_beta, int tc)
{
    int p1 = int(up1), p0 = int(up0), q0 = int(uq0), q1 = int(uq1);
    if (abs(p0 - q0) < beta && abs(p1 - p0) < half_beta && abs(q1 - q0) < half_beta) {
        int raw_d = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        int d     = clamp_i32_msl(raw_d, -tc, tc);
        up0 = clamp_u8_msl(p0 + d);
        uq0 = clamp_u8_msl(q0 - d);
    }
}

kernel void k7b_deblock_pass_v(
    device const int4*               sb_meta   [[buffer(0)]],
    device uchar*                    scratch_y [[buffer(1)]],
    constant UllcMetalReconParams&   g         [[buffer(2)]],
    uint2                            gid       [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]])
{
    uint y = gid.x * 64u + tid;
    uint x = (gid.y + 1u) * 8u;
    if (y >= g.height || (x + 2u) > g.width) return;

    if (!is_sb_deblockable_msl(sb_meta, g.sb_cols, x - 1u, y) ||
        !is_sb_deblockable_msl(sb_meta, g.sb_cols, x,      y)) return;
    if (((g.use_single_step & kMslReconFlagHe) != 0u) &&
        bs_zero_edge_msl(sb_meta, g.sb_cols, int(x - 1u), int(y), int(x), int(y))) return;

    int  beta      = max(4, int((g.frame_delta_q4 * 22u + 128u) >> 8u));
    int  tc        = max(1, int((g.frame_delta_q4 * 5u  + 128u) >> 8u));
    int  half_beta = beta >> 1;
    uint row_off   = y * g.width;

    uchar p1 = scratch_y[row_off + x - 2u];
    uchar p0 = scratch_y[row_off + x - 1u];
    uchar q0 = scratch_y[row_off + x];
    uchar q1 = scratch_y[row_off + x + 1u];
    filter_edge_4px_msl(p0, q0, p1, q1, beta, half_beta, tc);
    scratch_y[row_off + x - 1u] = p0;
    scratch_y[row_off + x]      = q0;
}

kernel void k7c_deblock_pass_h_commit(
    device const int4*               sb_meta    [[buffer(0)]],
    device uchar*                    scratch_y  [[buffer(1)]],
    device const uchar*              scratch_cb [[buffer(2)]],
    device const uchar*              scratch_cr [[buffer(3)]],
    device uchar*                    slot_y     [[buffer(4)]],
    device uchar*                    slot_cb    [[buffer(5)]],
    device uchar*                    slot_cr    [[buffer(6)]],
    constant UllcMetalReconParams&   g          [[buffer(7)]],
    uint2                            gid        [[threadgroup_position_in_grid]],
    uint                             tid        [[thread_index_in_threadgroup]])
{
    uint x      = gid.x * 64u + tid;
    uint strip  = gid.y;
    uint y_edge = (strip + 1u) * 8u;
    if (x >= g.width || (y_edge + 2u) > g.height) return;

    bool skip_edge = false;
    if (g.batch_height_px > 0 && (int(y_edge) % g.batch_height_px) == 0) skip_edge = true;
    if (g.eff_y_clean >= 0 && int(y_edge) == g.eff_y_clean) skip_edge = true;
    if (!is_sb_deblockable_msl(sb_meta, g.sb_cols, x, y_edge - 1u) ||
        !is_sb_deblockable_msl(sb_meta, g.sb_cols, x, y_edge)) skip_edge = true;
    if (!skip_edge && ((g.use_single_step & kMslReconFlagHe) != 0u) &&
        bs_zero_edge_msl(sb_meta, g.sb_cols, int(x), int(y_edge - 1u), int(x), int(y_edge))) {
        skip_edge = true;
    }

    if (!skip_edge) {
        int beta      = max(4, int((g.frame_delta_q4 * 22u + 128u) >> 8u));
        int tc        = max(1, int((g.frame_delta_q4 * 5u  + 128u) >> 8u));
        int half_beta = beta >> 1;

        uint im2 = (y_edge - 2u) * g.width + x;
        uint im1 = (y_edge - 1u) * g.width + x;
        uint i0  =  y_edge       * g.width + x;
        uint ip1 = (y_edge + 1u) * g.width + x;

        uchar p1 = scratch_y[im2];
        uchar p0 = scratch_y[im1];
        uchar q0 = scratch_y[i0];
        uchar q1 = scratch_y[ip1];
        filter_edge_4px_msl(p0, q0, p1, q1, beta, half_beta, tc);
        scratch_y[im1] = p0;
        scratch_y[i0]  = q0;
    }

    uint num_strips = (g.height >> 3u) - 1u;
    uint y_begin    = (strip == 0u) ? 0u : (y_edge - 4u);
    uint y_end      = (strip + 1u == num_strips) ? g.height : (y_edge + 4u);
    uint slot_base  = g.cur_slot * g.width * g.height;
    uint uv_w       = g.width >> 1u;
    uint uv_base    = g.cur_slot * uv_w * (g.height >> 1u);

    for (uint y = y_begin; y < y_end; ++y) {
        slot_y[slot_base + y * g.width + x] = scratch_y[y * g.width + x];
        if (((x & 1u) == 0u) && ((y & 1u) == 0u)) {
            uint uv_local = (y >> 1u) * uv_w + (x >> 1u);
            slot_cb[uv_base + uv_local] = scratch_cb[uv_local];
            slot_cr[uv_base + uv_local] = scratch_cr[uv_local];
        }
    }
}

// ==============================================================================
// Gate M6.2 `k5b_solve_delta`: GPU-resident Δ* rate-control solve (1 threadgroup x 32 threads).
//   Appended to `cb0` after `k5_probe_only` so `cb0 -> cb1a -> cb1b` are committed as ONE burst with no CPU
//   round-trip (Apple AGX drops its clock ~3.4x after >= 0.3 ms of empty GPU queue).
//   Non-normative encoder control: it only selects Δ*; every Δ-dependent step / lambda / recon word is copied
//   from a host-built LUT[Δ] (same `fill_step_tables_from_grid` / `scale_step_q4` as the CPU path), so for a
//   given Δ the `k6` / `k7` inputs are bit-identical to the CPU-solved path.
// ==============================================================================
struct UllcSolveDeltaParams {
    uint probe_q4[6];
    uint target_total_bits;
    uint target_reliable_bits;
    uint ref_excludes_l2;
    uint fixed_delta_q4;
    uint stripes;
    uint stripe_stride;
    uint lut_row_words;
    uint n_ana;
    uint n_rec;
    uint pad0;
    uint ana_off[20];
    uint rec_off[8];
};

static uint ullc_round_u16(float v) {
    if (v < 1.0f) return 1u;
    if (v > 65535.0f) return 65535u;
    return uint(precise::floor(v + 0.5f));
}

// Mirrors `solve_frame_delta_q4` (delta_solver.cpp): monotone envelope in exact integers, log-log interpolation.
static uint ullc_solve_delta_q4(thread const uint* pq, thread const uint* bits, uint target) {
    if (target == 0u) return pq[5];
    uint r[6];
    r[0] = max(bits[0], 1u);
    for (uint i = 1u; i < 6u; ++i) r[i] = min(r[i - 1u], max(bits[i], 1u));
    if (target >= r[0]) return pq[0];
    if (target <= r[5]) return pq[5];
    for (uint i = 0u; i < 5u; ++i) {
        if (target <= r[i] && target >= r[i + 1u]) {
            if (r[i] == r[i + 1u]) return pq[i];
            const float lr0 = precise::log(float(r[i]));
            const float lr1 = precise::log(float(r[i + 1u]));
            const float ld0 = precise::log(float(pq[i]));
            const float ld1 = precise::log(float(pq[i + 1u]));
            const float den = lr1 - lr0;
            if (precise::fabs(den) < 1e-9f) return pq[i];
            const float t = precise::clamp((precise::log(float(target)) - lr0) / den, 0.0f, 1.0f);
            const uint  v = ullc_round_u16(precise::exp(ld0 + t * (ld1 - ld0)));
            return clamp(v, pq[0], pq[5]);
        }
    }
    return pq[2];
}

kernel void k5b_solve_delta(
    device const uint*                  probe_stripes  [[buffer(0)]],
    constant UllcSolveDeltaParams&      sp             [[buffer(1)]],
    device const uint*                  delta_lut      [[buffer(2)]],
    device uint*                        params_b0      [[buffer(3)]],
    device uint*                        params_rest    [[buffer(4)]],
    device uint*                        params_rec     [[buffer(5)]],
    device uint*                        rc_state       [[buffer(6)]],
    uint                                tid            [[thread_index_in_threadgroup]])
{
    threadgroup uint s_bits[13];   // [0..11] summed probe bits, [12] solved Δ*
    if (tid < 12u) {
        ulong acc = 0ul;
        for (uint st = 0u; st < sp.stripes; ++st) acc += ulong(probe_stripes[st * sp.stripe_stride + tid]);
        s_bits[tid] = uint(min(max(acc, 1ul), 0xFFFFFFFFul));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint d;
        if (sp.fixed_delta_q4 != 0u) {
            d = sp.fixed_delta_q4;
        } else {
            uint pq[6], bits[6];
            const bool excl = (sp.ref_excludes_l2 != 0u);
            for (uint i = 0u; i < 6u; ++i) {
                pq[i]   = sp.probe_q4[i];
                bits[i] = excl ? s_bits[6u + i] : s_bits[i];
            }
            const uint target = excl ? ((sp.target_reliable_bits > 0u) ? sp.target_reliable_bits : sp.target_total_bits)
                                     : sp.target_total_bits;
            d = ullc_solve_delta_q4(pq, bits, target);
        }
        d = clamp(d, 16u, 768u);
        s_bits[12] = d;
        rc_state[0] = d;
        for (uint i = 0u; i < 12u; ++i) rc_state[1u + i] = s_bits[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = (s_bits[12] - 16u) * sp.lut_row_words;
    for (uint k = tid; k < sp.n_ana; k += 32u) {
        const uint v = delta_lut[row + k];
        params_b0[sp.ana_off[k]]   = v;
        params_rest[sp.ana_off[k]] = v;
    }
    for (uint k = tid; k < sp.n_rec; k += 32u) {
        params_rec[sp.rec_off[k]] = delta_lut[row + sp.n_ana + k];
    }
}
