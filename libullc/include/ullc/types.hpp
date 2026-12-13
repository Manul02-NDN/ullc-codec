#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ullc {

inline constexpr int kSuperblockW        = 32;
inline constexpr int kSuperblockH        = 16;
inline constexpr int kBlocksPerSbY       = 8;
inline constexpr int kBlocksPerSbChroma  = 4;
inline constexpr int kTotalBlocksPerSb   = 12;
inline constexpr int kGroupSize          = 32; // 8x4 subband group
inline constexpr int kGroupsPerSb        = 24; // 0..2 = L0, 3..11 = L1, 12..23 = L2
inline constexpr int kProbeCount         = 6;
inline constexpr int kReferenceSlotCount = 5;
inline constexpr int kFdctParsevalGain   = 64; // Unnormalized 2D 8x8 butterfly energy gain

// ULLC v12.2 frozen normative quantization & Anchor-Slot Stepping constants
inline constexpr uint16_t kDefaultCentroidThetaQ16 = 2621u; // theta = 0.04 in Q16 (matched Laplacian MMSE centroid)
inline constexpr uint16_t kDcStepScaleQ8           = 192u;  // 0.75 * delta_Y for (0,0) DC coefficient
inline constexpr std::array<uint16_t, 3> kLumaLayerScaleQ8   = {218u, 256u, 307u}; // {0.85, 1.00, 1.20} in Q8
inline constexpr std::array<uint16_t, 3> kChromaLayerScaleQ8 = {346u, 397u, 461u}; // {1.35, 1.55, 1.80} in Q8
inline constexpr int      kAnchorPeriodFrames      = 8;     // Whole-frame Anchor-Slot Stepping period K = 8
inline constexpr uint16_t kAnchorStepScaleQ8       = 210u;  // 0.82 * delta* on anchor frames

// ULLC High-Efficiency ("LU13") integer perceptual AQ & chroma refinement constants (0 FP, 0 LSB TX == RX)
inline constexpr std::array<uint16_t, 4> kAqClassScaleQ8    = {256u, 176u, 216u, 336u}; // {1.00, 0.6875, 0.84375, 1.3125} in Q8
inline constexpr std::array<uint16_t, 4> kAqClassInvScaleQ8 = {256u, 372u, 303u, 195u}; // round(65536 / kAqClassScaleQ8)
inline constexpr uint16_t kHeChromaRefineQ8                 = 208u;                     // 0.8125x -> chroma {1.10, 1.26, 1.46}
inline constexpr uint16_t kHeChromaInvRefineQ8              = 315u;                     // round(65536 / 208)

constexpr uint16_t scale_aq_step_q4(uint16_t step_q4, uint8_t aq_class) noexcept {
    const uint32_t cls = static_cast<uint32_t>(aq_class) & 3u;
    if (cls == 0u) return step_q4;
    const uint32_t scaled = (static_cast<uint32_t>(step_q4) * kAqClassScaleQ8[cls] + 128u) >> 8u;
    return static_cast<uint16_t>((scaled < 1u) ? 1u : ((scaled > 65535u) ? 65535u : scaled));
}

constexpr uint16_t refine_he_chroma_step_q4(uint16_t duv_q4) noexcept {
    const uint32_t scaled = (static_cast<uint32_t>(duv_q4) * kHeChromaRefineQ8 + 128u) >> 8u;
    return static_cast<uint16_t>((scaled < 1u) ? 1u : ((scaled > 65535u) ? 65535u : scaled));
}

// Pure-integer 4-corner bilinear planar intra predictor for 32x16 luma superblock (power-of-2 >> 9, 0 FP, 0 LSB)
constexpr uint8_t intra_planar_luma_px(int lx, int ly, uint8_t tl7, uint8_t tr7, uint8_t bl7, uint8_t br7) noexcept {
    const int tl = static_cast<int>(tl7 & 0x7Fu) << 1;
    const int tr = static_cast<int>(tr7 & 0x7Fu) << 1;
    const int bl = static_cast<int>(bl7 & 0x7Fu) << 1;
    const int br = static_cast<int>(br7 & 0x7Fu) << 1;
    const int v  = ((32 - lx) * (16 - ly) * tl + lx * (16 - ly) * tr +
                    (32 - lx) * ly * bl + lx * ly * br + 256) >> 9;
    return static_cast<uint8_t>((v < 0) ? 0 : ((v > 255) ? 255 : v));
}

struct alignas(4) QuantizedSuperblock;

enum class SubbandLayer : uint8_t {
    L0_Base   = 0, // Y groups 0..1 + UV group 16 (3 groups, never RDO-zeroed; DSCP CS6 / AC_VO)
    L1_Mid    = 1, // Y groups 2..7 + UV groups 17..19 (9 groups; DSCP CS4 / AC_VI)
    L2_Detail = 2  // Y groups 8..15 + UV groups 20..23 (12 groups; DSCP CS0 / AC_BE)
};

constexpr SubbandLayer group_layer(uint32_t group_idx) noexcept {
    if (group_idx >= 16u) {
        if (group_idx == 16u) return SubbandLayer::L0_Base;
        if (group_idx < 20u)  return SubbandLayer::L1_Mid;
        return SubbandLayer::L2_Detail;
    }
    if (group_idx < 2u) return SubbandLayer::L0_Base;
    if (group_idx < 8u) return SubbandLayer::L1_Mid;
    return SubbandLayer::L2_Detail;
}

// Normative integer-only 8x8 E-DCT / IDCT (prec = 10 - bit_depth, saturated to [-32767, +32767])
void forward_edct8x8(const int16_t* residual64, int16_t* coeff64, int bit_depth = 8) noexcept;
void inverse_edct8x8(const int16_t* coeff64, int16_t* recon_residual64, int bit_depth = 8) noexcept;

// Normative integer-only step scaler, deadzone quantizer & matched MMSE centroid dequantizer ([-32767, +32767])
uint16_t scale_step_q4(uint16_t base_delta_q4, uint16_t scale_q8) noexcept;
int16_t quantize_deadzone_q4(int16_t coeff, uint16_t delta_q4, uint16_t deadzone_xi_q16) noexcept;
int16_t dequantize_centroid_q4(int16_t q, uint16_t delta_q4, uint16_t centroid_theta_q16 = kDefaultCentroidThetaQ16) noexcept;

// Normative 4-tap Wiener-contractive 1/16-pel sampler (Q6 output [0..16320]), 14-bit OBMC, sb_skip, and temporal MVP scaling
int32_t sample_4tap_catmull_q4_s6(const uint8_t* img, int width, int height, int stride, int x_q4, int y_q4) noexcept;

void obmc_luma_block_16x16_14b(
    const uint8_t* ref_img, int width, int height, int ref_stride,
    int x0, int y0,
    int base_sx_q4, int base_sy_q4, // 1/16-pel GMC base coordinate at (x0, y0) when linear/translational, or 0
    const int32_t* sx_map_q4,       // optional per-pixel 1/16-pel GMC X map (width * height); nullptr uses (x<<4)+base_sx_q4
    const int32_t* sy_map_q4,       // optional per-pixel 1/16-pel GMC Y map (width * height); nullptr uses (y<<4)+base_sy_q4
    const int16_t mv_c_qpel[2],     // center 16x16 MV in 1/4-pel
    const int16_t mv_l_qpel[2],     // left neighbor MV in 1/4-pel
    const int16_t mv_r_qpel[2],     // right neighbor MV in 1/4-pel
    const int16_t mv_t_qpel[2],     // top neighbor MV in 1/4-pel
    const int16_t mv_b_qpel[2],     // bottom neighbor MV in 1/4-pel
    bool gmc_identity,              // when true and all 5 MVs == (0,0), executes exact integer pixel copy
    uint8_t* dst_pred, int dst_stride
) noexcept;

void apply_sb_skip_32x16(
    const uint8_t* pred_y, int pred_y_stride, uint8_t* dst_y, int dst_y_stride,
    const uint8_t* pred_u, const uint8_t* pred_v, int pred_uv_stride,
    uint8_t* dst_u, uint8_t* dst_v, int dst_uv_stride
) noexcept;

int16_t scale_mvp_temporal_qpel(int16_t mv_qpel, int cur_dist_frames, int nbr_dist_frames) noexcept;

// Normative 5-slot reference bank & deterministic 64-bit FNV-1a slot hash
enum class SuperblockCleanState : uint8_t {
    Dirty          = 0,
    Pending        = 1,
    CleanConfirmed = 2
};

class ReferenceSlotBank {
public:
    ReferenceSlotBank(int width, int height);

    int width() const noexcept { return width_; }
    int height() const noexcept { return height_; }
    int superblock_cols() const noexcept { return sb_cols_; }
    int superblock_rows() const noexcept { return sb_rows_; }
    int superblock_count() const noexcept { return sb_cols_ * sb_rows_; }

    SuperblockCleanState state(int slot, int sb_idx) const noexcept;
    void set_state_direct(int slot, int sb_idx, SuperblockCleanState st) noexcept;
    void mark_sent_pending(int slot, int sb_idx) noexcept;
    void apply_ack_mask(int slot, std::span<const uint8_t> bitmask_le) noexcept;
    void invalidate_slot(int slot) noexcept;

    // Gate M6 §2.1 Normative AWDL Radio-Excursion Immunity — Clean Slot Pinning (`T31`):
    //   1) `is_slot_fully_clean_confirmed(slot)` is true iff all superblocks in `slot` are `CleanConfirmed`.
    //   2) When `last_confirmed_slot_` is the sole remaining `CleanConfirmed` slot (or the latest confirmed anchor),
    //      `select_write_slot()` pins it against overwrite so up to 100+ consecutive unacknowledged frames during
    //      an iOS `awdl0` off-channel excursion cycle purely through the remaining 4 slots (`{0..4} \ {pinned}`).
    //   3) Upon exit from blackout / receiver loss report, the encoder immediately references `last_confirmed_slot()`
    //      with temporal MV distance `cur_fid - slot_frame_id(last_confirmed_slot())` -> 1-frame recovery, 0 IDR!
    bool is_slot_fully_clean_confirmed(int slot) const noexcept;
    int  count_clean_confirmed_slots() const noexcept;
    int  last_confirmed_slot() const noexcept { return last_confirmed_slot_; }
    int  pinned_clean_slot() const noexcept;
    uint32_t slot_frame_id(int slot) const noexcept;
    uint16_t slot_hash16(int slot) const noexcept;

    void record_encoded_slot(int slot, uint32_t frame_id, uint16_t fnv1a_hash16 = 0u) noexcept;
    bool confirm_slot_ack(int slot,
                          uint32_t acked_frame_id,
                          std::span<const uint8_t> ack_slot_mask = {},
                          uint16_t rx_fnv1a_hash16 = 0u,
                          bool verify_hash16 = false) noexcept;
    int  select_write_slot(int& rr_cursor, int active_ref_slot = -1) const noexcept;

    // Bit-exact 64-bit FNV-1a digest over reconstructed planar YUV buffer of a slot (+ 16-bit fold for C(t) ACK)
    static uint64_t fnv1a_hash64(std::span<const uint8_t> bytes) noexcept;
    static constexpr uint16_t fold_fnv1a_hash16(uint64_t h64) noexcept {
        const uint64_t x = h64 ^ (h64 >> 32u);
        return static_cast<uint16_t>((x ^ (x >> 16u)) & 0xFFFFu);
    }

private:
    int width_   = 0;
    int height_  = 0;
    int sb_cols_ = 0;
    int sb_rows_ = 0;
    int last_confirmed_slot_ = -1;
    std::array<uint32_t, kReferenceSlotCount> slot_frame_id_{};
    std::array<uint16_t, kReferenceSlotCount> slot_hash16_{};
    std::array<SuperblockCleanState, kReferenceSlotCount * 8192> states_{};
};

// Normative 2-tap integer 8x8 in-loop deblocking with strict isolation invariants (v12.2 §4.7):
//  1) Strict execution order: Pass V (vertical edges x = 8, 16, ...) -> Pass H (horizontal edges y = 8, 16, ...)
//  2) Zero horizontal filtering across batch boundaries (y % batch_height_px == 0)
//  3) Zero filtering (d = 0) across wave boundary y == eff_y_clean and across any genuinely lost superblock
//     (state == Dirty; T08), while filtering Pending == CleanConfirmed during C(t) feedback blackouts (T09).
void deblock_8x8_luma_normative(
    uint8_t* img,
    int width,
    int height,
    int stride,
    uint16_t frame_delta_q4,
    int batch_height_px,
    int eff_y_clean = -1,
    const ReferenceSlotBank* slot_bank = nullptr,
    int slot_idx = 0
) noexcept;

// ULLC High-Efficiency ("LU13") normative deblocking with pure-integer Boundary Strength (bS == 0) gate:
// Skips 8x8 boundary filtering (d = 0) when both adjacent 8x8 blocks are Inter, share the same ref_slot,
// have zero quantized luma coefficients (CBF == 0), and have continuous motion vectors (|dMV_x| < 4 && |dMV_y| < 4 qpel).
// Eliminates 60 Hz iterative reference-slot erosion on static detail while remaining 100% bit-exact (0 FP, 0 LSB).
void deblock_8x8_luma_normative_he(
    uint8_t* img,
    int width,
    int height,
    int stride,
    uint16_t frame_delta_q4,
    int batch_height_px,
    int eff_y_clean,
    std::span<const QuantizedSuperblock> frame_sbs,
    bool ref_excludes_l2,
    const ReferenceSlotBank* slot_bank = nullptr,
    int slot_idx = 0
) noexcept;

} // namespace ullc
