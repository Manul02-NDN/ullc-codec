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

enum class SubbandLayer : uint8_t {
    L0_Base   = 0, // Groups 0..2 (never RDO-zeroed)
    L1_Mid    = 1, // Groups 3..11
    L2_Detail = 2  // Groups 12..23
};

constexpr SubbandLayer group_layer(uint32_t group_idx) noexcept {
    if (group_idx < 3u) return SubbandLayer::L0_Base;
    if (group_idx < 12u) return SubbandLayer::L1_Mid;
    return SubbandLayer::L2_Detail;
}

// Normative integer-only 8x8 E-DCT / IDCT (prec = 10 - bit_depth, saturated to [-32767, +32767])
void forward_edct8x8(const int16_t* residual64, int16_t* coeff64, int bit_depth = 8) noexcept;
void inverse_edct8x8(const int16_t* coeff64, int16_t* recon_residual64, int bit_depth = 8) noexcept;

// Normative integer-only deadzone quantizer & centroid dequantizer (clamped to [-32767, +32767])
int16_t quantize_deadzone_q4(int16_t coeff, uint16_t delta_q4, uint16_t deadzone_xi_q16) noexcept;
int16_t dequantize_centroid_q4(int16_t q, uint16_t delta_q4, uint16_t centroid_theta_q16 = 0) noexcept;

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
    void mark_sent_pending(int slot, int sb_idx) noexcept;
    void apply_ack_mask(int slot, std::span<const uint8_t> bitmask_le) noexcept;
    void invalidate_slot(int slot) noexcept;

    // Bit-exact 64-bit FNV-1a digest over reconstructed planar YUV buffer of a slot
    static uint64_t fnv1a_hash64(std::span<const uint8_t> bytes) noexcept;

private:
    int width_   = 0;
    int height_  = 0;
    int sb_cols_ = 0;
    int sb_rows_ = 0;
    std::array<SuperblockCleanState, kReferenceSlotCount * 8192> states_{};
};

} // namespace ullc
