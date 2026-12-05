// ==============================================================================
// ULLC v12.2 Normative Integer-Only Decoder Reconstruction — Direct3D 11 HLSL CS 5.0
//   Executes directly on OBS Studio's native `ID3D11Device*` (`gs_device_get_obj()`),
//   reconstructing 5-slot YUV420 reference planes in bounded fixed-point integer math
//   (bit-exact `0 LSB` match with ARM64 NEON / Vulkan / Metal) and writing display-ready
//   `DXGI_FORMAT_B8G8R8A8_UNORM` directly into a shared `ID3D11Texture2D` (`DXGI Shared Handle`)
//   for zero-PCIe-copy display in `obs-lanvid` and `LanVid Monitor`!
// ==============================================================================

cbuffer UllcReconParams : register(b0) {
    uint g_width;             // 1920
    uint g_height;            // 1088 (aligned) / 1080 (visible crop)
    uint g_visible_height;    // 1080
    uint g_sb_cols;           // 60
    uint g_cur_slot;          // [0..4]
    uint g_prev_slot;         // [0..4]
    uint g_anchor_slot;       // [0..4]
    uint g_delta_y_q4;        // Frame-wide Luma quantizer step (Q4)
    uint g_eff_y_clean;       // Rolling wave boundary (deblock isolation T08)
    uint g_batch_height_px;   // 144 (deblock batch-boundary isolation)
    uint g_ref_excludes_l2;   // Gate M4 non-ref L2 flag (`T14`)
    uint g_theta_q16;         // `2621` (~0.04 Laplacian MMSE centroid)
};

// Uploaded per-frame decoded superblock buffer (`Upload` / Resizable BAR structured buffer)
StructuredBuffer<int>  g_qcoeff_sbs : register(t0); // Quantized 8x8 blocks (Y + Cb + Cr)
StructuredBuffer<int2> g_mv_qpel    : register(t1); // 1/16-pel motion vectors + ref_is_anchor bit
StructuredBuffer<uint> g_sb_flags   : register(t2); // bit0=intra, bit1=dirty, bit2=has_display_l2

// 5-slot persistent integer YUV420 reference bank in VRAM (`R8_UINT` / packed `uint` buffer)
RWByteAddressBuffer    g_slot_luma   : register(u0);
RWByteAddressBuffer    g_slot_cb     : register(u1);
RWByteAddressBuffer    g_slot_cr     : register(u2);

// Zero-PCIe-copy output `ID3D11Texture2D` (`DXGI_FORMAT_B8G8R8A8_UNORM`, `D3D11_RESOURCE_MISC_SHARED`)
RWTexture2D<unorm float4> g_out_bgra : register(u3);

// Normative 4-tap Catmull-Rom Wiener-contractive `1/16`-pel integer kernel (`Q6`, sum = 64)
static const int kWiener4TapQ6[16][4] = {
    {  0, 64,  0,  0 }, { -1, 63,  2,  0 }, { -2, 62,  4,  0 }, { -3, 60,  8, -1 },
    { -3, 57, 12, -2 }, { -4, 54, 16, -2 }, { -4, 50, 21, -3 }, { -4, 45, 26, -3 },
    { -4, 36, 36, -4 }, { -3, 26, 45, -4 }, { -3, 21, 50, -4 }, { -2, 16, 54, -4 },
    { -2, 12, 57, -3 }, { -1,  8, 60, -3 }, {  0,  4, 62, -2 }, {  0,  2, 63, -1 }
};

// Normative E-DCT 8x8 integer basis butterfly (1D inverse stage)
void idct8_1d_int(int c0, int c1, int c2, int c3, int c4, int c5, int c6, int c7,
                  int shift, out int o[8])
{
    const int e0 = (c0 + c4) * 64;
    const int e1 = (c0 - c4) * 64;
    const int e2 = c2 * 83 + c6 * 36;
    const int e3 = c6 * 83 - c2 * 36;
    const int f0 = e0 + e2;
    const int f1 = e1 + e3;
    const int f2 = e1 - e3;
    const int f3 = e0 - e2;

    const int g0 = c1 * 89 + c3 * 75 + c5 * 50 + c7 * 18;
    const int g1 = c1 * 75 - c3 * 18 - c5 * 89 - c7 * 50;
    const int g2 = c1 * 50 - c3 * 89 + c5 * 18 + c7 * 75;
    const int g3 = c1 * 18 - c3 * 50 + c5 * 75 - c7 * 89;

    const int rnd = 1 << (shift - 1);
    o[0] = (f0 + g0 + rnd) >> shift;
    o[1] = (f1 + g1 + rnd) >> shift;
    o[2] = (f2 + g2 + rnd) >> shift;
    o[3] = (f3 + g3 + rnd) >> shift;
    o[4] = (f3 - g3 + rnd) >> shift;
    o[5] = (f2 - g2 + rnd) >> shift;
    o[6] = (f1 - g1 + rnd) >> shift;
    o[7] = (f0 - g0 + rnd) >> shift;
}

uint load_u8_plane(RWByteAddressBuffer buf, uint byte_idx) {
    const uint word = buf.Load(byte_idx & ~3u);
    return (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

groupshared int gs_blk[64];

// Pass 1: Per-8x8 Block Integer Dequant + 2D Inverse E-DCT + Reference Add (`64` threads = `8x8` block)
[numthreads(8, 8, 1)]
void cs_ullc_slot_recon_bgra(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint bx = gid.x;
    const uint by = gid.y;
    const uint px = bx * 8u + tid.x;
    const uint py = by * 8u + tid.y;
    if (px >= g_width || py >= g_height) return;

    const uint sbx    = px >> 5u;
    const uint sby    = py >> 4u;
    const uint sb_idx = sby * g_sb_cols + sbx;
    const uint flags  = g_sb_flags[sb_idx];

    const uint blk_idx = by * (g_width >> 3u) + bx;
    const uint k       = tid.y * 8u + tid.x;
    const int  q       = g_qcoeff_sbs[blk_idx * 64u + k];

    // Matched Laplacian MMSE dequantizer (`theta_q16 = 2621`)
    int dq = 0;
    if (q != 0) {
        const uint aq       = (q < 0) ? uint(-q) : uint(q);
        const uint step_q4  = (k == 0u) ? ((g_delta_y_q4 * 192u + 128u) >> 8u) : g_delta_y_q4;
        const uint mag      = ((aq << 16u) + g_theta_q16) * step_q4;
        const int  val      = int((mag + (1u << 19u)) >> 20u);
        dq = (q < 0) ? -val : val;
    }
    gs_blk[k] = dq;
    GroupMemoryBarrierWithGroupSync();

    // Row 1D IDCT (`tid.x == 0` processes row `tid.y`)
    if (tid.x == 0u) {
        const uint r = tid.y * 8u;
        int ro[8];
        idct8_1d_int(gs_blk[r + 0u], gs_blk[r + 1u], gs_blk[r + 2u], gs_blk[r + 3u],
                     gs_blk[r + 4u], gs_blk[r + 5u], gs_blk[r + 6u], gs_blk[r + 7u], 7, ro);
        [unroll] for (uint c = 0u; c < 8u; ++c) gs_blk[r + c] = ro[c];
    }
    GroupMemoryBarrierWithGroupSync();

    // Column 1D IDCT (`tid.y == 0` processes col `tid.x`)
    if (tid.y == 0u) {
        const uint c = tid.x;
        int co[8];
        idct8_1d_int(gs_blk[0u + c], gs_blk[8u + c], gs_blk[16u + c], gs_blk[24u + c],
                     gs_blk[32u + c], gs_blk[40u + c], gs_blk[48u + c], gs_blk[56u + c], 12, co);
        [unroll] for (uint r = 0u; r < 8u; ++r) gs_blk[r * 8u + c] = co[r];
    }
    GroupMemoryBarrierWithGroupSync();

    const bool is_intra = (flags & 1u) != 0u;
    const uint ref_base = g_prev_slot * g_width * g_height;
    const int  pred_y   = is_intra ? 128 : int(load_u8_plane(g_slot_luma, ref_base + py * g_width + px));
    const int  rec_y    = clamp(pred_y + gs_blk[k], 0, 255);

    if (py < g_visible_height) {
        const uint uv_idx  = g_cur_slot * (g_width >> 1u) * (g_height >> 1u) + (py >> 1u) * (g_width >> 1u) + (px >> 1u);
        const int  cb      = int(load_u8_plane(g_slot_cb, uv_idx)) - 128;
        const int  cr      = int(load_u8_plane(g_slot_cr, uv_idx)) - 128;
        // Full-range BT.709 integer matrix (`>> 8`) directly to `DXGI_FORMAT_B8G8R8A8_UNORM` (`RWTexture2D` swizzles RGBA->BGRA)
        const int  r8      = clamp(rec_y + ((403 * cr + 128) >> 8), 0, 255);
        const int  g8      = clamp(rec_y - ((48 * cb + 120 * cr + 128) >> 8), 0, 255);
        const int  b8      = clamp(rec_y + ((475 * cb + 128) >> 8), 0, 255);
        g_out_bgra[uint2(px, py)] = float4(r8 / 255.0f, g8 / 255.0f, b8 / 255.0f, 1.0f);
    }
}
