// Shared bindings of the Gate M8 full-GPU Vulkan TX encoder (Vulkan 1.1, SPIR-V 1.1, integer pixel path).
// None of these stages uses subgroup operations: results do not depend on the device's subgroup size.
#extension GL_EXT_control_flow_attributes : enable

layout(push_constant) uniform TxPush {
    uint width;          // multiple of 32
    uint height;         // multiple of 16 (1088 or 720)
    uint sb_cols;
    uint sb_rows;
    uint ref_slot;
    uint dst_slot;
    uint sb_offset;      // k6 sub-range
    uint sb_count;
    int  eff_y_clean;    // -1 on anchors
    int  batch_height;
    uint flags;          // bit 0 anchor, bit 1 ref_excludes_l2
    uint target_bits;    // already selected for ref_excludes_l2 by the host
    uint fixed_delta_q4; // non-zero => skip the solve
    uint probe_q4[6];
} pc;

const uint kFlagAnchor     = 1u;
const uint kFlagExclL2     = 2u;
const uint kFlagHe         = 4u; // ULLC High-Efficiency ("LU13") profile
const uint kFlagThermalEco = 8u; // Thermal-throttled GPU Eco ME mode (halves ME ALU/fetch under SEVERE/CRITICAL)

const uint kAqScaleQ8[4]    = uint[4](256u, 176u, 216u, 336u);
const uint kAqInvScaleQ8[4] = uint[4](256u, 372u, 303u, 195u);

int intra_planar_y(int lx, int ly, uint w0) {
    int tl = int(w0 & 0x7Fu) << 1;
    int tr = int((w0 >> 8u) & 0x7Fu) << 1;
    int bl = int((w0 >> 16u) & 0x7Fu) << 1;
    int br = int((w0 >> 24u) & 0x7Fu) << 1;
    return clamp(((32 - lx) * (16 - ly) * tl + lx * (16 - ly) * tr +
                  (32 - lx) * ly * bl + lx * ly * br + 256) >> 9, 0, 255);
}

// QuantizedSuperblock: w0 = mv0 (x, y), w1 = mv1 (x, y), w2 = ref_slot | is_intra << 8, w3.. = 768 int16 coefficients
const uint kQsbWords = 387u;
const uint kQsbCoeff = 3u;

// Frame state written by k5b: [0] delta*, [1..12] summed probe bits, [16..31] LUT[delta*]
const uint kStLut    = 16u;
// LUT row: [0..2] inv luma L0..L2, [3] inv luma DC, [4..6] inv chroma, [7] delta, [8] luma DC step, [9..11] luma steps,
// [12..14] chroma steps
const uint kLutWords = 16u;

int  lo16(uint p) { return (int(p) << 16) >> 16; }
int  hi16(uint p) { return int(p) >> 16; }
uint pack16(int lo, int hi) { return (uint(lo) & 0xFFFFu) | (uint(hi) << 16u); }
uint frame_bytes() { return (pc.width * pc.height * 3u) >> 1u; }
