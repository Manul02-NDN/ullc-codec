#pragma once
// Auto-generated from bench_gpu/shaders/hlsl/ullc_recon_cs50.hlsl (chunked < 8 KB for MSVC C2026)
namespace ullc::detail {
inline constexpr const char kUllcReconCs50Hlsl[] =
R"HLSL(// ==============================================================================
// ULLC v12.2 Normative Integer-Only 3-Pass Decoder Reconstruction — HLSL CS 5.0
//   Strictly bit-exact (`max_abs_diff == 0 LSB` & identical 64-bit FNV-1a slot hash)
//   with `ullc_normative` (`edct8x8`, `dequant`, `interp_obmc`, `deblock8x8`) on AMD GCN/RDNA
//   & NVIDIA/Intel D3D11 GPUs.
//
//   Mandatory HLSL CS 5.0 Determinism Rules (`Gate M5 Audit §3`):
//     1) Every signed right shift explicitly casts its dividend `((int)(expr)) >> k`
//        so `fxc` never promotes mixed expressions to logical `ushr`.
//     2) Exact 32-bit decomposition of 64-bit MMSE centroid dequantization (`0` overflow).
//     3) Three separate `Dispatch()` calls separated by global D3D11 UAV barriers:
//          Pass 1: `cs_recon_idct_obmc`       (Dequant + Col->Row E-IDCT + 14-bit ExactOBMC)
//          Pass 2: `cs_deblock_pass_v`        (Vertical 8x8 edges x = 8, 16, ..., W - 8)
//          Pass 3: `cs_deblock_pass_h_to_bgra`(Horizontal 8x8 edges y = 8, 16, ... + BT.709 BGRA8)
// ==============================================================================

cbuffer UllcReconParams : register(b0) {
    uint g_width;             // Aligned width (e.g. 1920)
    uint g_height;            // Aligned height multiple of 16 (e.g. 1088)
    uint g_visible_height;    // Display height (e.g. 1080)
    uint g_sb_cols;           // width / 32 (e.g. 60)

    uint g_sb_rows;           // height / 16 (e.g. 68)
    uint g_cur_slot;          // Destination slot index [0..4]
    uint g_fallback_slot;     // Concealment slot index [0..4] for Dirty SBs
    uint g_theta_q16;         // 2621u (0.04 Laplacian MMSE centroid)

    uint g_dy_dc_q4;          // scale_step_q4(delta_q4 * 32, 192)
    uint g_dy_l0_q4;          // scale_step_q4(delta_q4 * 32, 218)
    uint g_dy_l1_q4;          // scale_step_q4(delta_q4 * 32, 256)
    uint g_dy_l2_q4;          // scale_step_q4(delta_q4 * 32, 307)

    uint g_duv_l0_q4;         // scale_step_q4(delta_q4 * 32, 346)
    uint g_duv_l1_q4;         // scale_step_q4(delta_q4 * 32, 397)
    uint g_duv_l2_q4;         // scale_step_q4(delta_q4 * 32, 461)
    uint g_frame_delta_q4;    // Raw pixel step Q4 for deblocking beta/tc

    int  g_batch_height_px;   // Batch height in px (e.g. 144) — horizontal deblock isolation
    int  g_eff_y_clean;       // Rolling Intra wave boundary — horizontal deblock isolation (T08)
    uint g_ref_excludes_l2;   // 1 => Reference slot omits L2 (`T14`), Display keeps surviving L2
    uint g_use_single_step;   // 1 => Uniform `g_dy_l1_q4` across all 64 coeffs (for flat-step T09/T14 modes)

    uint4 g_pos_of_rank[4];   // 64 packed uint8 raster positions [0..63] indexed by radial rank [0..63]
};

StructuredBuffer<int>  g_q_packed : register(t0); // 384 packed int16 pairs (768 coeffs) per superblock
StructuredBuffer<int4> g_sb_meta  : register(t1); // .x=mv0_packed, .y=mv1_packed, .z=flags|(ref_slot<<8), .w=0

// 5-slot persistent reference planes in VRAM + double-buffered scratch reconstruction plane (`u_scratch_y/cb/cr`)
// so Pass 1 OBMC NEVER suffers an in-place UAV read-after-write hazard even when `cur_slot == ref_slot`!
RWStructuredBuffer<uint>    u_slot_luma : register(u0); // 5 * width * height (read-only during Pass 1, updated in Pass 3!)
RWStructuredBuffer<uint>    u_slot_cb   : register(u1); // 5 * (width/2) * (height/2)
RWStructuredBuffer<uint>    u_slot_cr   : register(u2); // 5 * (width/2) * (height/2)
RWStructuredBuffer<uint>    u_disp_luma : register(u3); // width * height display Luma (includes L2 even when ref_excludes_l2=1)
RWTexture2D<unorm float4>   u_out_bgra  : register(u4); // Output BGRA8 texture
RWStructuredBuffer<uint>    u_scratch_y : register(u5); // width * height scratch Luma for current frame
RWStructuredBuffer<uint>    u_scratch_cb: register(u6); // (width/2)*(height/2) scratch Cb
RWStructuredBuffer<uint>    u_scratch_cr: register(u7); // (width/2)*(height/2) scratch Cr

static const int kCatmull4TapQ6[16][4] = {
    {  0, 64,  0,  0 },
    { -3, 63,  5, -1 },
    { -4, 62,  8, -2 },
    { -5, 59, 12, -2 },
    { -5, 56, 15, -2 },
    { -5, 52, 20, -3 },
    { -5, 47, 25, -3 },
    { -5, 42, 31, -4 },
    { -4, 36, 36, -4 },
    { -4, 31, 42, -5 },
    { -3, 25, 47, -5 },
    { -3, 20, 52, -5 },
    { -2, 15, 56, -5 },
    { -2, 12, 59, -5 },
    { -2,  8, 62, -4 },
    { -1,  5, 63, -3 }
};

static const int kWlLumaQ8[16] = {
    72, 46, 23, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static const uint kAqScaleQ8[4] = {
    256u, 176u, 216u, 336u
};

int unpack_lo_i16(int p) { return ((int)(p << 16)) >> 16; }
int unpack_hi_i16(int p) { return ((int)p) >> 16; }

int clamp_i32(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

uint clamp_u8_i32(int v) {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return (uint)v;
}

uint unpack_rank_pos(uint rk) {
    uint vec_idx  = rk >> 4u;
    uint comp_idx = (rk >> 2u) & 3u;
    uint byte_sh  = (rk & 3u) * 8u;
    uint word     = g_pos_of_rank[vec_idx][comp_idx];
    return (word >> byte_sh) & 0xFFu;
}

// Exact 32-bit identity for 64-bit `dequantize_centroid_q4` (zero 32-bit overflow!)
int dequant_exact_cs50(int q, uint dq4, uint theta_q16) {
    if (q == 0 || dq4 == 0u) return 0;
    int  sgn   = (q < 0) ? -1 : 1;
    uint mag   = (uint)((q < 0) ? -q : q);
    uint p     = mag * dq4;
    uint lo20  = ((p & 15u) << 16u) + theta_q16 * dq4 + (1u << 19u);
    uint r_abs = (p >> 4u) + (lo20 >> 20u);
    int  clmp  = (r_abs > 32767u) ? 32767 : (int)r_abs;
    return sgn * clmp;
}

void idct8_1d_exact(int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7,
                    out int o0, out int o1, out int o2, out int o3,
                    out int o4, out int o5, out int o6, out int o7)
{
    const int kW1 = 11363, kW3 = 9633, kW5 = 6436, kW6 = 4433, kS6 = 10703, kW7 = 2260;
    int p0 = i0 + i4;
    int p1 = i0 - i4;
    int p2 = ((int)(i2 * kW6 - i6 * kS6 + 4096)) >> 13;
    int p3 = ((int)(i2 * kS6 + i6 * kW6 + 4096)) >> 13;

    int s07 = p0 + p3;
    int s34 = p0 - p3;
    int s16 = p1 + p2;
    int s25 = p1 - p2;

    int d07 = ((int)(i1 * kW1 + i3 * kW3 + i5 * kW5 + i7 * kW7 + 4096)) >> 13;
    int d16 = ((int)(i1 * kW3 - i3 * kW7 - i5 * kW1 - i7 * kW5 + 4096)) >> 13;
    int d25 = ((int)(i1 * kW5 - i3 * kW1 + i5 * kW7 + i7 * kW3 + 4096)) >> 13;
    int d34 = ((int)(i1 * kW7 - i3 * kW5 + i5 * kW3 - i7 * kW1 + 4096)) >> 13;

    o0 = ((int)(s07 + d07 + 4)) >> 3;
    o7 = ((int)(s07 - d07 + 4)) >> 3;
    o1 = ((int)(s16 + d16 + 4)) >> 3;
    o6 = ((int)(s16 - d16 + 4)) >> 3;
    o2 = ((int)(s25 + d25 + 4)) >> 3;
    o5 = ((int)(s25 - d25 + 4)) >> 3;
    o3 = ((int)(s34 + d34 + 4)) >> 3;
    o4 = ((int)(s34 - d34 + 4)) >> 3;
}

int sample_4tap_luma_q4_s6(uint ref_base, int w, int h, int x_q4, int y_q4) {
    x_q4 = clamp_i32(x_q4, 0, (w - 1) << 4);
    y_q4 = clamp_i32(y_q4, 0, (h - 1) << 4);

    int ix = ((int)x_q4) >> 4;
)HLSL"
R"HLSL(    int iy = ((int)y_q4) >> 4;
    int fx = x_q4 & 15;
    int fy = y_q4 & 15;

    if (fx == 0 && fy == 0) {
        return ((int)u_slot_luma[ref_base + (uint)(iy * w + ix)]) << 6;
    }

    int x0 = clamp_i32(ix - 1, 0, w - 1);
    int x1 = ix;
    int x2 = clamp_i32(ix + 1, 0, w - 1);
    int x3 = clamp_i32(ix + 2, 0, w - 1);
    int wx0 = kCatmull4TapQ6[fx][0];
    int wx1 = kCatmull4TapQ6[fx][1];
    int wx2 = kCatmull4TapQ6[fx][2];
    int wx3 = kCatmull4TapQ6[fx][3];

    if (fy == 0) {
        uint row_off = ref_base + (uint)(iy * w);
        return wx0 * (int)u_slot_luma[row_off + (uint)x0] +
               wx1 * (int)u_slot_luma[row_off + (uint)x1] +
               wx2 * (int)u_slot_luma[row_off + (uint)x2] +
               wx3 * (int)u_slot_luma[row_off + (uint)x3];
    }

    int rv[4];
    [unroll]
    for (int r = 0; r < 4; ++r) {
        int ry = clamp_i32(iy - 1 + r, 0, h - 1);
        uint row_off = ref_base + (uint)(ry * w);
        if (fx == 0) {
            rv[r] = ((int)u_slot_luma[row_off + (uint)x1]) << 6;
        } else {
            rv[r] = wx0 * (int)u_slot_luma[row_off + (uint)x0] +
                    wx1 * (int)u_slot_luma[row_off + (uint)x1] +
                    wx2 * (int)u_slot_luma[row_off + (uint)x2] +
                    wx3 * (int)u_slot_luma[row_off + (uint)x3];
        }
    }
    int sum = kCatmull4TapQ6[fy][0] * rv[0] +
              kCatmull4TapQ6[fy][1] * rv[1] +
              kCatmull4TapQ6[fy][2] * rv[2] +
              kCatmull4TapQ6[fy][3] * rv[3];
    return ((int)(sum + 32)) >> 6;
}

int sample_4tap_chroma_q4_u8(RWStructuredBuffer<uint> plane, uint ref_base, int cw, int ch, int x_q4, int y_q4) {
    x_q4 = clamp_i32(x_q4, 0, (cw - 1) << 4);
    y_q4 = clamp_i32(y_q4, 0, (ch - 1) << 4);

    int ix = ((int)x_q4) >> 4;
    int iy = ((int)y_q4) >> 4;
    int fx = x_q4 & 15;
    int fy = y_q4 & 15;

    if (fx == 0 && fy == 0) {
        return (int)plane[ref_base + (uint)(iy * cw + ix)];
    }

    int x0 = clamp_i32(ix - 1, 0, cw - 1);
    int x1 = ix;
    int x2 = clamp_i32(ix + 1, 0, cw - 1);
    int x3 = clamp_i32(ix + 2, 0, cw - 1);
    int wx0 = kCatmull4TapQ6[fx][0];
    int wx1 = kCatmull4TapQ6[fx][1];
    int wx2 = kCatmull4TapQ6[fx][2];
    int wx3 = kCatmull4TapQ6[fx][3];

    int s6 = 0;
    if (fy == 0) {
        uint row_off = ref_base + (uint)(iy * cw);
        s6 = wx0 * (int)plane[row_off + (uint)x0] +
             wx1 * (int)plane[row_off + (uint)x1] +
             wx2 * (int)plane[row_off + (uint)x2] +
             wx3 * (int)plane[row_off + (uint)x3];
    } else {
        int rv[4];
        [unroll]
        for (int r = 0; r < 4; ++r) {
            int ry = clamp_i32(iy - 1 + r, 0, ch - 1);
            uint row_off = ref_base + (uint)(ry * cw);
            if (fx == 0) {
                rv[r] = ((int)plane[row_off + (uint)x1]) << 6;
            } else {
                rv[r] = wx0 * (int)plane[row_off + (uint)x0] +
                        wx1 * (int)plane[row_off + (uint)x1] +
                        wx2 * (int)plane[row_off + (uint)x2] +
                        wx3 * (int)plane[row_off + (uint)x3];
            }
        }
        int sum = kCatmull4TapQ6[fy][0] * rv[0] +
                  kCatmull4TapQ6[fy][1] * rv[1] +
                  kCatmull4TapQ6[fy][2] * rv[2] +
                  kCatmull4TapQ6[fy][3] * rv[3];
        s6 = ((int)(sum + 32)) >> 6;
    }
    return clamp_i32(((int)(s6 + 32)) >> 6, 0, 255);
}

int intra_planar_y_cs50(uint lx, uint ly, uint pw0) {
    int tl = ((int)(pw0 & 0x7Fu)) << 1;
    int tr = ((int)((pw0 >> 8u) & 0x7Fu)) << 1;
    int bl = ((int)((pw0 >> 16u) & 0x7Fu)) << 1;
    int br = ((int)((pw0 >> 24u) & 0x7Fu)) << 1;
    int ix = (int)lx;
    int iy = (int)ly;
    int v  = ((int)((32 - ix) * (16 - iy) * tl + ix * (16 - iy) * tr +
                    (32 - ix) * iy * bl + ix * iy * br + 256)) >> 9;
    return clamp_i32(v, 0, 255);
}

int2 load_mv16_qpel(int bx16, int by16) {
    int cx = clamp_i32(bx16, 0, (int)(g_sb_cols * 2u) - 1);
    int cy = clamp_i32(by16, 0, (int)g_sb_rows - 1);
    uint sb_idx = (uint)cy * g_sb_cols + (uint)(cx >> 1);
    int4 meta   = g_sb_meta[sb_idx];
    if ((meta.z & 3) != 0) return int2(0, 0);
    int packed  = ((cx & 1) == 0) ? meta.x : meta.y;
    return int2(unpack_lo_i16(packed), unpack_hi_i16(packed));
}

groupshared int gs_ref_blk[12][64];
groupshared int gs_dsp_blk[8][64];

// ==============================================================================
// Pass 1: `cs_recon_idct_obmc` — Dispatch(sb_cols, sb_rows, 1) with [numthreads(64, 1, 1)]
// ==============================================================================
[numthreads(64, 1, 1)]
void cs_recon_idct_obmc(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID)
{
    uint sbx = gid.x;
    uint sby = gid.y;
    if (sbx >= g_sb_cols || sby >= g_sb_rows) return;

    uint tid    = tid3.x; // [0..63] = frequency rank `rk`!
    uint sb_idx = sby * g_sb_cols + sbx;
    int4 meta   = g_sb_meta[sb_idx];
    uint flags  = (uint)meta.z;

    bool is_intra     = (flags & 1u) != 0u;
    bool is_dirty     = (flags & 2u) != 0u;
    bool gmc_identity = (flags & 4u) != 0u;
    bool he_mode      = (g_ref_excludes_l2 & 4u) != 0u;
    uint aq_cls       = he_mode ? ((flags >> 16u) & 3u) : 0u;
    bool he_planar    = he_mode && is_intra && (((flags >> 18u) & 1u) != 0u);
    uint pw0          = he_planar ? (uint)meta.x : 0x40404040u;
    uint pw1          = he_planar ? (uint)meta.y : 0x00004040u;
    uint ref_slot     = (flags >> 8u) & 7u;
    if (ref_slot >= 5u) ref_slot = 0u;

    uint luma_plane_sz = g_width * g_height;
    uint uv_w          = g_width >> 1u;
    uint uv_h          = g_height >> 1u;
    uint uv_plane_sz   = uv_w * uv_h;

    if (is_dirty) {
        // Genuinely lost superblock (`state == Dirty`): copy fallback clean slot (0 residual) into scratch
        uint src_y  = g_fallback_slot * luma_plane_sz;
        for (uint p = tid; p < 512u; p += 64u) {
            uint lx = sbx * 32u + (p & 31u);
            uint ly = sby * 16u + (p >> 5u);
            uint v  = u_slot_luma[src_y + ly * g_width + lx];
            u_scratch_y[ly * g_width + lx] = v;
            u_disp_luma[ly * g_width + lx] = v;
        }
        uint src_uv = g_fallback_slot * uv_plane_sz;
        for (uint p = tid; p < 128u; p += 64u) {
            uint ux = sbx * 16u + (p & 15u);
            uint uy = sby * 8u  + (p >> 4u);
            u_scratch_cb[uy * uv_w + ux] = u_slot_cb[src_uv + uy * uv_w + ux];
            u_scratch_cr[uy * uv_w + ux] = u_slot_cr[src_uv + uy * uv_w + ux];
        }
        return;
    }

    // 1) Unpack & dequantize all 12 8x8 blocks (thread `tid` handles radial rank `rk = tid` across blocks!)
    uint pos   = unpack_rank_pos(tid);
    uint qbase = sb_idx * 384u;

    // Luma blocks `b = 0..7`: `q_idx = (rk >> 2) * 32 + (rk & 3) * 8 + b`
    uint g_y   = tid >> 2u;
    uint lay_y = (g_y < 2u) ? 0u : ((g_y < 8u) ? 1u : 2u);
    uint dy_q4 = (g_use_single_step != 0u)
)HLSL"
R"HLSL(                     ? g_dy_l1_q4
                     : ((tid == 0u) ? g_dy_dc_q4 : ((lay_y == 0u) ? g_dy_l0_q4 : ((lay_y == 1u) ? g_dy_l1_q4 : g_dy_l2_q4)));
    if (he_mode && g_use_single_step == 0u && aq_cls != 0u) {
        dy_q4 = max(1u, (dy_q4 * kAqScaleQ8[aq_cls] + 128u) >> 8u);
    }
    uint y_pair_base = qbase + ((g_y * 32u + (tid & 3u) * 8u) >> 1u);

    [unroll]
    for (uint bp = 0u; bp < 4u; ++bp) {
        int pair = g_q_packed[y_pair_base + bp];
        int q0   = unpack_lo_i16(pair);
        int q1   = unpack_hi_i16(pair);
        int dq0  = dequant_exact_cs50(q0, dy_q4, g_theta_q16);
        int dq1  = dequant_exact_cs50(q1, dy_q4, g_theta_q16);
        gs_dsp_blk[bp * 2u + 0u][pos] = dq0;
        gs_dsp_blk[bp * 2u + 1u][pos] = dq1;
        bool drop_ref = ((g_ref_excludes_l2 & 1u) != 0u) && (lay_y == 2u);
        gs_ref_blk[bp * 2u + 0u][pos] = drop_ref ? 0 : dq0;
        gs_ref_blk[bp * 2u + 1u][pos] = drop_ref ? 0 : dq1;
    }

    // Chroma blocks `b_uv = 0..3` (`8..11`): `q_idx = (16 + (rk >> 3)) * 32 + (rk & 7) * 4 + b_uv`
    uint g_uv   = 16u + (tid >> 3u);
    uint lay_uv = (g_uv == 16u) ? 0u : ((g_uv < 20u) ? 1u : 2u);
    uint duv_q4 = (g_use_single_step != 0u)
                      ? g_dy_l1_q4
                      : ((lay_uv == 0u) ? g_duv_l0_q4 : ((lay_uv == 1u) ? g_duv_l1_q4 : g_duv_l2_q4));
    if (he_mode && g_use_single_step == 0u) {
        duv_q4 = max(1u, (duv_q4 * 208u + 128u) >> 8u);
        if (aq_cls != 0u) {
            duv_q4 = max(1u, (duv_q4 * kAqScaleQ8[aq_cls] + 128u) >> 8u);
        }
    }
    uint uv_pair_base = qbase + ((g_uv * 32u + (tid & 7u) * 4u) >> 1u);
    bool drop_uv_ref  = ((g_ref_excludes_l2 & 1u) != 0u) && (lay_uv == 2u);

    [unroll]
    for (uint up = 0u; up < 2u; ++up) {
        int pair = g_q_packed[uv_pair_base + up];
        int q0   = drop_uv_ref ? 0 : unpack_lo_i16(pair);
        int q1   = drop_uv_ref ? 0 : unpack_hi_i16(pair);
        gs_ref_blk[8u + up * 2u + 0u][pos] = dequant_exact_cs50(q0, duv_q4, g_theta_q16);
        gs_ref_blk[8u + up * 2u + 1u][pos] = dequant_exact_cs50(q1, duv_q4, g_theta_q16);
    }
    GroupMemoryBarrierWithGroupSync();

    // 2) Column 1D Inverse E-DCT (`edct8x8.cpp` strictly executes Columns FIRST!)
    //    `tid < 64`: map `b = tid >> 3` (`0..7`), `c = tid & 7` (`0..7`)
    {
        uint b = tid >> 3u;
        uint c = tid & 7u;
        int o0, o1, o2, o3, o4, o5, o6, o7;
        idct8_1d_exact(gs_ref_blk[b][0u + c], gs_ref_blk[b][8u + c], gs_ref_blk[b][16u + c], gs_ref_blk[b][24u + c],
                       gs_ref_blk[b][32u + c], gs_ref_blk[b][40u + c], gs_ref_blk[b][48u + c], gs_ref_blk[b][56u + c],
                       o0, o1, o2, o3, o4, o5, o6, o7);
        gs_ref_blk[b][0u + c] = o0; gs_ref_blk[b][8u + c]  = o1; gs_ref_blk[b][16u + c] = o2; gs_ref_blk[b][24u + c] = o3;
        gs_ref_blk[b][32u + c]= o4; gs_ref_blk[b][40u + c] = o5; gs_ref_blk[b][48u + c] = o6; gs_ref_blk[b][56u + c] = o7;

        idct8_1d_exact(gs_dsp_blk[b][0u + c], gs_dsp_blk[b][8u + c], gs_dsp_blk[b][16u + c], gs_dsp_blk[b][24u + c],
                       gs_dsp_blk[b][32u + c], gs_dsp_blk[b][40u + c], gs_dsp_blk[b][48u + c], gs_dsp_blk[b][56u + c],
                       o0, o1, o2, o3, o4, o5, o6, o7);
        gs_dsp_blk[b][0u + c] = o0; gs_dsp_blk[b][8u + c]  = o1; gs_dsp_blk[b][16u + c] = o2; gs_dsp_blk[b][24u + c] = o3;
        gs_dsp_blk[b][32u + c]= o4; gs_dsp_blk[b][40u + c] = o5; gs_dsp_blk[b][48u + c] = o6; gs_dsp_blk[b][56u + c] = o7;

        if (tid < 32u) {
            uint buv = 8u + (tid >> 3u);
            idct8_1d_exact(gs_ref_blk[buv][0u + c], gs_ref_blk[buv][8u + c], gs_ref_blk[buv][16u + c], gs_ref_blk[buv][24u + c],
                           gs_ref_blk[buv][32u + c], gs_ref_blk[buv][40u + c], gs_ref_blk[buv][48u + c], gs_ref_blk[buv][56u + c],
                           o0, o1, o2, o3, o4, o5, o6, o7);
            gs_ref_blk[buv][0u + c] = o0; gs_ref_blk[buv][8u + c]  = o1; gs_ref_blk[buv][16u + c] = o2; gs_ref_blk[buv][24u + c] = o3;
            gs_ref_blk[buv][32u + c]= o4; gs_ref_blk[buv][40u + c] = o5; gs_ref_blk[buv][48u + c] = o6; gs_ref_blk[buv][56u + c] = o7;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 3) Row 1D Inverse E-DCT (`prec = 2` -> `((int)(val + 2)) >> 2`, clamped to `[-32767, 32767]`)
    {
        uint b = tid >> 3u;
        uint r = (tid & 7u) * 8u;
        int o0, o1, o2, o3, o4, o5, o6, o7;
        idct8_1d_exact(gs_ref_blk[b][r + 0u], gs_ref_blk[b][r + 1u], gs_ref_blk[b][r + 2u], gs_ref_blk[b][r + 3u],
                       gs_ref_blk[b][r + 4u], gs_ref_blk[b][r + 5u], gs_ref_blk[b][r + 6u], gs_ref_blk[b][r + 7u],
                       o0, o1, o2, o3, o4, o5, o6, o7);
        gs_ref_blk[b][r + 0u] = clamp_i32(((int)(o0 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 1u] = clamp_i32(((int)(o1 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 2u] = clamp_i32(((int)(o2 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 3u] = clamp_i32(((int)(o3 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 4u] = clamp_i32(((int)(o4 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 5u] = clamp_i32(((int)(o5 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 6u] = clamp_i32(((int)(o6 + 2)) >> 2, -32767, 32767);
        gs_ref_blk[b][r + 7u] = clamp_i32(((int)(o7 + 2)) >> 2, -32767, 32767);

        idct8_1d_exact(gs_dsp_blk[b][r + 0u], gs_dsp_blk[b][r + 1u], gs_dsp_blk[b][r + 2u], gs_dsp_blk[b][r + 3u],
                       gs_dsp_blk[b][r + 4u], gs_dsp_blk[b][r + 5u], gs_dsp_blk[b][r + 6u], gs_dsp_blk[b][r + 7u],
                       o0, o1, o2, o3, o4, o5, o6, o7);
        gs_dsp_blk[b][r + 0u] = clamp_i32(((int)(o0 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 1u] = clamp_i32(((int)(o1 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 2u] = clamp_i32(((int)(o2 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 3u] = clamp_i32(((int)(o3 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 4u] = clamp_i32(((int)(o4 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 5u] = clamp_i32(((int)(o5 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 6u] = clamp_i32(((int)(o6 + 2)) >> 2, -32767, 32767);
        gs_dsp_blk[b][r + 7u] = clamp_i32(((int)(o7 + 2)) >> 2, -32767, 32767);

        if (tid < 32u) {
            uint buv = 8u + (tid >> 3u);
            idct8_1d_exact(gs_ref_blk[buv][r + 0u], gs_ref_blk[buv][r + 1u], gs_ref_blk[buv][r + 2u], gs_ref_blk[buv][r + 3u],
                           gs_ref_blk[buv][r + 4u], gs_ref_blk[buv][r + 5u], gs_ref_blk[buv][r + 6u], gs_ref_blk[buv][r + 7u],
                           o0, o1, o2, o3, o4, o5, o6, o7);
            gs_ref_blk[buv][r + 0u] = clamp_i32(((int)(o0 + 2)) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 1u] = clamp_i32(((int)(o1 + 2)) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 2u] = clamp_i32(((int)(o2 + 2)) >> 2, -32767, 32767);
)HLSL"
R"HLSL(            gs_ref_blk[buv][r + 3u] = clamp_i32(((int)(o3 + 2)) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 4u] = clamp_i32(((int)(o4 + 2)) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 5u] = clamp_i32(((int)(o5 + 2)) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 6u] = clamp_i32(((int)(o6 + 2)) >> 2, -32767, 32767);
            gs_ref_blk[buv][r + 7u] = clamp_i32(((int)(o7 + 2)) >> 2, -32767, 32767);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 4) 14-Bit `obmc_luma_block_16x16_14b` + Residual Add across all 512 Luma pixels (8 px/thread)
    uint ref_y_base = ref_slot * luma_plane_sz;
    uint cur_y_base = g_cur_slot * luma_plane_sz;
    int  W          = (int)g_width;
    int  H          = (int)g_height;

    for (uint p = tid; p < 512u; p += 64u) {
        uint lx   = p & 31u;
        uint ly   = p >> 5u;
        uint sub  = lx >> 4u; // 0 = left 16x16, 1 = right 16x16
        int  x    = (int)(sbx * 32u + lx);
        int  y    = (int)(sby * 16u + ly);
        int  pred = 128;

        if (!is_intra) {
            int  bx16 = (int)(sbx * 2u + sub);
            int  by16 = (int)sby;
            int2 mc   = load_mv16_qpel(bx16,     by16);
            int2 ml   = load_mv16_qpel(bx16 - 1, by16);
            int2 mr   = load_mv16_qpel(bx16 + 1, by16);
            int2 mt   = load_mv16_qpel(bx16,     by16 - 1);
            int2 mb   = load_mv16_qpel(bx16,     by16 + 1);

            bool all_z = (mc.x == 0 && mc.y == 0) && (ml.x == 0 && ml.y == 0) &&
                         (mr.x == 0 && mr.y == 0) && (mt.x == 0 && mt.y == 0) &&
                         (mb.x == 0 && mb.y == 0);
            if (gmc_identity && all_z) {
                pred = (int)u_slot_luma[ref_y_base + (uint)(y * W + x)];
            } else {
                uint c16 = lx & 15u;
                uint r16 = ly;
                int  wl  = kWlLumaQ8[c16];
                int  wr  = kWlLumaQ8[15u - c16];
                int  wt  = kWlLumaQ8[r16];
                int  wb  = kWlLumaQ8[15u - r16];
                int  wc  = 256 - (wl + wr + wt + wb);

                int gx_q4 = x << 4;
                int gy_q4 = y << 4;
                int acc   = wc * sample_4tap_luma_q4_s6(ref_y_base, W, H, gx_q4 + (mc.x << 2), gy_q4 + (mc.y << 2));
                if (wl != 0) acc += wl * sample_4tap_luma_q4_s6(ref_y_base, W, H, gx_q4 + (ml.x << 2), gy_q4 + (ml.y << 2));
                if (wr != 0) acc += wr * sample_4tap_luma_q4_s6(ref_y_base, W, H, gx_q4 + (mr.x << 2), gy_q4 + (mr.y << 2));
                if (wt != 0) acc += wt * sample_4tap_luma_q4_s6(ref_y_base, W, H, gx_q4 + (mt.x << 2), gy_q4 + (mt.y << 2));
                if (wb != 0) acc += wb * sample_4tap_luma_q4_s6(ref_y_base, W, H, gx_q4 + (mb.x << 2), gy_q4 + (mb.y << 2));
                pred = (int)clamp_u8_i32(((int)(acc + 8192)) >> 14);
            }
        } else if (he_planar) {
            pred = intra_planar_y_cs50(lx, ly, pw0);
        }

        uint blk_id  = (ly >> 3u) * 4u + (lx >> 3u);
        uint in_blk  = (ly & 7u) * 8u + (lx & 7u);
        uint rec_ref = clamp_u8_i32(pred + gs_ref_blk[blk_id][in_blk]);
        uint rec_dsp = clamp_u8_i32(pred + gs_dsp_blk[blk_id][in_blk]);
        uint idx_px  = (uint)(y * W + x);
        u_scratch_y[idx_px] = rec_ref;
        u_disp_luma[idx_px] = rec_dsp;
    }

    // 5) Chroma Cb & Cr (`16x8` each = 128 px, 2 px/thread)
    uint ref_uv_base = ref_slot * uv_plane_sz;
    int  CW          = (int)uv_w;
    int  CH          = (int)uv_h;
    for (uint p = tid; p < 128u; p += 64u) {
        uint ux  = p & 15u;
        uint uy  = p >> 4u;
        uint sub = ux >> 3u;
        int  cx  = (int)(sbx * 16u + ux);
        int  cy  = (int)(sby * 8u  + uy);

        int pred_cb = 128, pred_cr = 128;
        if (!is_intra) {
            int2 mv   = load_mv16_qpel((int)(sbx * 2u + sub), (int)sby);
            int  xq4  = (cx << 4) + (mv.x << 1); // Luma 1/4-pel == Chroma 1/8-pel == 2/16-pel
            int  yq4  = (cy << 4) + (mv.y << 1);
            pred_cb   = sample_4tap_chroma_q4_u8(u_slot_cb, ref_uv_base, CW, CH, xq4, yq4);
            pred_cr   = sample_4tap_chroma_q4_u8(u_slot_cr, ref_uv_base, CW, CH, xq4, yq4);
        } else if (he_planar) {
            pred_cb = ((int)(pw1 & 0x7Fu)) << 1;
            pred_cr = ((int)((pw1 >> 8u) & 0x7Fu)) << 1;
        }

        uint in_blk = uy * 8u + (ux & 7u);
        uint uv_idx = (uint)(cy * CW + cx);
        u_scratch_cb[uv_idx] = clamp_u8_i32(pred_cb + gs_ref_blk[8u + sub][in_blk]);
        u_scratch_cr[uv_idx] = clamp_u8_i32(pred_cr + gs_ref_blk[10u + sub][in_blk]);
    }
}

bool is_sb_deblockable_at(uint px, uint py) {
    uint sb_idx = (py >> 4u) * g_sb_cols + (px >> 5u);
    uint flags  = (uint)g_sb_meta[sb_idx].z;
    return (flags & 2u) == 0u; // Dirty == bit 1 (`Pending == CleanConfirmed` are both deblockable per T09!)
}

bool bs_zero_edge_cs50(uint px_p, uint py_p, uint px_q, uint py_q, bool use_disp_cbf) {
    uint sb_p = (py_p >> 4u) * g_sb_cols + (px_p >> 5u);
    uint sb_q = (py_q >> 4u) * g_sb_cols + (px_q >> 5u);
    int4 mp   = g_sb_meta[sb_p];
    int4 mq   = g_sb_meta[sb_q];
    uint fp   = (uint)mp.z;
    uint fq   = (uint)mq.z;
    if (((fp | fq) & 1u) != 0u) return false;
    uint sh = use_disp_cbf ? 8u : 0u;
    uint cp = (((uint)mp.w) >> sh) & 0xFFu;
    uint cq = (((uint)mq.w) >> sh) & 0xFFu;
    uint bp = ((py_p >> 3u) & 1u) * 4u + ((px_p >> 3u) & 3u);
    uint bq = ((py_q >> 3u) & 1u) * 4u + ((px_q >> 3u) & 3u);
    if ((((cp >> bp) | (cq >> bq)) & 1u) != 0u) return false;
    if (((fp >> 8u) & 7u) != ((fq >> 8u) & 7u)) return false;
    int wp = (((px_p >> 4u) & 1u) == 0u) ? mp.x : mp.y;
    int wq = (((px_q >> 4u) & 1u) == 0u) ? mq.x : mq.y;
    if (abs(unpack_lo_i16(wp) - unpack_lo_i16(wq)) >= 4 ||
        abs(unpack_hi_i16(wp) - unpack_hi_i16(wq)) >= 4) return false;
    return true;
}

void filter_edge_4px(inout uint up0, inout uint uq0, uint up1, uint uq1, int beta, int half_beta, int tc) {
    int p1 = (int)up1, p0 = (int)up0, q0 = (int)uq0, q1 = (int)uq1;
    if (abs(p0 - q0) < beta && abs(p1 - p0) < half_beta && abs(q1 - q0) < half_beta) {
        int raw_d = ((int)(9 * (q0 - p0) - 3 * (q1 - p1) + 8)) >> 4;
        int d     = clamp_i32(raw_d, -tc, tc);
        up0 = clamp_u8_i32(p0 + d);
        uq0 = clamp_u8_i32(q0 - d);
    }
}

// ==============================================================================
// Pass 2 (Strictly FIRST deblock pass): Vertical 8x8 edges `x = 8, 16, ..., W - 8`
//   Dispatch((height + 63) / 64, (width / 8) - 1, 1) with [numthreads(64, 1, 1)]
//   Different `gid.y` edges are 8 pixels apart ({6,7,8,9} vs {14,15,16,17}) => 100% disjoint!
// ==============================================================================
[numthreads(64, 1, 1)]
void cs_deblock_pass_v(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID)
{
    uint y = gid.x * 64u + tid3.x;
    uint x = (gid.y + 1u) * 8u;
    if (y >= g_height || (x + 2u) > g_width) return;

)HLSL"
R"HLSL(    if (!is_sb_deblockable_at(x - 1u, y) || !is_sb_deblockable_at(x, y)) return;

    int beta      = max(4, (int)((g_frame_delta_q4 * 22u + 128u) >> 8u));
    int tc        = max(1, (int)((g_frame_delta_q4 * 5u  + 128u) >> 8u));
    int half_beta = beta >> 1;
    bool he_mode  = (g_ref_excludes_l2 & 4u) != 0u;

    uint row_ref = y * g_width;
    if (!he_mode || !bs_zero_edge_cs50(x - 1u, y, x, y, false)) {
        uint p1 = u_scratch_y[row_ref + x - 2u];
        uint p0 = u_scratch_y[row_ref + x - 1u];
        uint q0 = u_scratch_y[row_ref + x];
        uint q1 = u_scratch_y[row_ref + x + 1u];
        filter_edge_4px(p0, q0, p1, q1, beta, half_beta, tc);
        u_scratch_y[row_ref + x - 1u] = p0;
        u_scratch_y[row_ref + x]      = q0;
    }

    if ((g_ref_excludes_l2 & 1u) != 0u) {
        if (!he_mode || !bs_zero_edge_cs50(x - 1u, y, x, y, true)) {
            uint row_dsp = y * g_width;
            uint p1 = u_disp_luma[row_dsp + x - 2u];
            uint p0 = u_disp_luma[row_dsp + x - 1u];
            uint q0 = u_disp_luma[row_dsp + x];
            uint q1 = u_disp_luma[row_dsp + x + 1u];
            filter_edge_4px(p0, q0, p1, q1, beta, half_beta, tc);
            u_disp_luma[row_dsp + x - 1u] = p0;
            u_disp_luma[row_dsp + x]      = q0;
        }
    } else {
        uint row_dsp = y * g_width;
        u_disp_luma[row_dsp + x - 1u] = u_scratch_y[row_ref + x - 1u];
        u_disp_luma[row_dsp + x]      = u_scratch_y[row_ref + x];
    }
}

// ==============================================================================
// Pass 3 (Strictly SECOND deblock pass + Zero-Copy BT.709 BGRA8 Output):
//   Horizontal 8x8 edges `y = 8, 16, ..., H - 8` + disjoint row-strip BGRA8 write!
//   Dispatch((width + 63) / 64, (height / 8) - 1, 1) with [numthreads(64, 1, 1)]
// ==============================================================================
[numthreads(64, 1, 1)]
void cs_deblock_pass_h_to_bgra(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID)
{
    uint x      = gid.x * 64u + tid3.x;
    uint strip  = gid.y;
    uint y_edge = (strip + 1u) * 8u;
    bool valid_thread = (x < g_width) && ((y_edge + 2u) <= g_height);
    bool he_mode      = (g_ref_excludes_l2 & 4u) != 0u;
    bool excl_l2      = (g_ref_excludes_l2 & 1u) != 0u;

    if (valid_thread) {
        bool skip_edge = false;
        if (g_batch_height_px > 0 && ((int)y_edge % g_batch_height_px) == 0) skip_edge = true;
        if (g_eff_y_clean >= 0 && (int)y_edge == g_eff_y_clean) skip_edge = true;
        if (!is_sb_deblockable_at(x, y_edge - 1u) || !is_sb_deblockable_at(x, y_edge)) skip_edge = true;

        if (!skip_edge) {
            int beta      = max(4, (int)((g_frame_delta_q4 * 22u + 128u) >> 8u));
            int tc        = max(1, (int)((g_frame_delta_q4 * 5u  + 128u) >> 8u));
            int half_beta = beta >> 1;

            uint im2 = (y_edge - 2u) * g_width + x;
            uint im1 = (y_edge - 1u) * g_width + x;
            uint i0  =  y_edge       * g_width + x;
            uint ip1 = (y_edge + 1u) * g_width + x;

            if (!he_mode || !bs_zero_edge_cs50(x, y_edge - 1u, x, y_edge, false)) {
                uint p1 = u_scratch_y[im2];
                uint p0 = u_scratch_y[im1];
                uint q0 = u_scratch_y[i0];
                uint q1 = u_scratch_y[ip1];
                filter_edge_4px(p0, q0, p1, q1, beta, half_beta, tc);
                u_scratch_y[im1] = p0;
                u_scratch_y[i0]  = q0;
                if (!excl_l2) {
                    u_disp_luma[im1] = p0;
                    u_disp_luma[i0]  = q0;
                }
            }

            if (excl_l2 && (!he_mode || !bs_zero_edge_cs50(x, y_edge - 1u, x, y_edge, true))) {
                uint dp1 = u_disp_luma[im2];
                uint dp0 = u_disp_luma[im1];
                uint dq0 = u_disp_luma[i0];
                uint dq1 = u_disp_luma[ip1];
                filter_edge_4px(dp0, dq0, dp1, dq1, beta, half_beta, tc);
                u_disp_luma[im1] = dp0;
                u_disp_luma[i0]  = dq0;
            }
        }
    }
    DeviceMemoryBarrierWithGroupSync();
    if (!valid_thread) return;

    // Commit finished disjoint strip `y in [y_begin .. y_end)` into `u_slot_luma/cb/cr[g_cur_slot]` & emit BT.709 BGRA8!
    uint slot_base    = g_cur_slot * g_width * g_height;
    bool skip_slot_wb = (g_ref_excludes_l2 & 2u) != 0u;
    uint num_strips   = (g_height >> 3u) - 1u;
    uint y_begin      = (strip == 0u) ? 0u : (y_edge - 4u);
    uint y_end        = (strip + 1u == num_strips) ? g_height : (y_edge + 4u);
    uint uv_w         = g_width >> 1u;
    uint uv_base      = g_cur_slot * uv_w * (g_height >> 1u);

    for (uint y = y_begin; y < y_end; ++y) {
        uint ref_px = u_scratch_y[y * g_width + x];
        if (!skip_slot_wb) {
            u_slot_luma[slot_base + y * g_width + x] = ref_px;
        }

        uint uv_local = (y >> 1u) * uv_w + (x >> 1u);
        uint cb_u8    = u_scratch_cb[uv_local];
        uint cr_u8    = u_scratch_cr[uv_local];
        if (!skip_slot_wb && ((x & 1u) == 0u) && ((y & 1u) == 0u)) {
            u_slot_cb[uv_base + uv_local] = cb_u8;
            u_slot_cr[uv_base + uv_local] = cr_u8;
        }

        if (y < g_visible_height) {
            int yv = (int)(excl_l2 ? u_disp_luma[y * g_width + x] : ref_px);
            int r8 = 0, g8 = 0, b8 = 0;

            if (!he_mode) {
                int cb = (int)cb_u8 - 128;
                int cr = (int)cr_u8 - 128;
                r8 = clamp_i32(yv + (((int)(403 * cr + 128)) >> 8), 0, 255);
                g8 = clamp_i32(yv - (((int)(48 * cb + 120 * cr + 128)) >> 8), 0, 255);
                b8 = clamp_i32(yv + (((int)(475 * cb + 128)) >> 8), 0, 255);
            } else {
                // Display-only ULLC-HE clarity pipeline (strictly after bit-exact reference slot writeback!):
                //  1) 12-bit Q4 4:2:0 -> 4:4:4 bilinear chroma interpolation (eliminates 2x2 color blockiness)
                //  2) Halo-free contrast-adaptive micro-detail (ULLC-CAS)
                //  3) Zero-bias 2x2 sub-LSB ordered dither (eliminates 8-bit gradient banding, 0 noise on exact levels)
                uint uv_vis_h = max(1u, g_visible_height >> 1u);
                uint cx_near  = x >> 1u;
                uint cy_near  = min(y >> 1u, uv_vis_h - 1u);
                uint cx_far   = (uint)clamp_i32((int)cx_near + (((x & 1u) != 0u) ? 1 : -1), 0, (int)uv_w - 1);
                uint cy_far   = (uint)clamp_i32((int)cy_near + (((y & 1u) != 0u) ? 1 : -1), 0, (int)uv_vis_h - 1);

                uint i00 = cy_near * uv_w + cx_near;
                uint i10 = cy_near * uv_w + cx_far;
                uint i01 = cy_far  * uv_w + cx_near;
                uint i11 = cy_far  * uv_w + cx_far;

                int cb_q4 = 9 * (int)u_scratch_cb[i00] + 3 * (int)u_scratch_cb[i10] +
                            3 * (int)u_scratch_cb[i01] +     (int)u_scratch_cb[i11] - 2048;
)HLSL"
R"HLSL(                int cr_q4 = 9 * (int)u_scratch_cr[i00] + 3 * (int)u_scratch_cr[i10] +
                            3 * (int)u_scratch_cr[i01] +     (int)u_scratch_cr[i11] - 2048;

                bool on_h_edge = (y == (y_edge - 1u)) || (y == y_edge);
                uint wg_x0 = gid.x * 64u;
                uint wg_x1 = min(wg_x0 + 63u, g_width - 1u);
                uint x_w   = on_h_edge ? ((x > wg_x0) ? (x - 1u) : x) : ((x > 0u) ? (x - 1u) : 0u);
                uint x_e   = on_h_edge ? ((x < wg_x1) ? (x + 1u) : x) : ((x + 1u < g_width) ? (x + 1u) : (g_width - 1u));
                uint y_n   = (y > 0u) ? (y - 1u) : 0u;
                uint y_s   = (y + 1u < g_visible_height) ? (y + 1u) : (g_visible_height - 1u);

                int yN = (int)(excl_l2 ? u_disp_luma[y_n * g_width + x] : u_scratch_y[y_n * g_width + x]);
                int yS = (int)(excl_l2 ? u_disp_luma[y_s * g_width + x] : u_scratch_y[y_s * g_width + x]);
                int yW = (int)(excl_l2 ? u_disp_luma[y * g_width + x_w] : u_scratch_y[y * g_width + x_w]);
                int yE = (int)(excl_l2 ? u_disp_luma[y * g_width + x_e] : u_scratch_y[y * g_width + x_e]);

                int mn       = min(yv, min(min(yN, yS), min(yW, yE)));
                int mx       = max(yv, max(max(yN, yS), max(yW, yE)));
                int headroom = min(mn, 255 - mx);
                int lap      = 4 * yv - (yN + yS + yW + yE);
                int sharp    = (abs(lap) <= 4) ? 0 : clamp_i32(((int)(lap * headroom * 24)) >> 12, -4, 4);
                int y_q12    = clamp_i32(yv + sharp, 0, 255) << 12;

                int dither = ((int)((x & 1u) ^ ((y & 1u) << 1u))) * 1024 - 1536;
                r8 = clamp_i32(((int)(y_q12 + 403 * cr_q4 + 2048 + dither)) >> 12, 0, 255);
                g8 = clamp_i32(((int)(y_q12 - 48 * cb_q4 - 120 * cr_q4 + 2048 + dither)) >> 12, 0, 255);
                b8 = clamp_i32(((int)(y_q12 + 475 * cb_q4 + 2048 + dither)) >> 12, 0, 255);
            }
            u_out_bgra[uint2(x, y)] = float4((float)r8 / 255.0f, (float)g8 / 255.0f, (float)b8 / 255.0f, 1.0f);
        }
    }
}
)HLSL"
;
} // namespace ullc::detail
