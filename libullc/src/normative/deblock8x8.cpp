#include "ullc/types.hpp"

#include <algorithm>
#include <cstdint>

namespace ullc {

namespace {

inline int clamp_i32(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uint8_t clamp_u8_i32(int v) noexcept {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

inline int iabs32(int v) noexcept {
    return (v < 0) ? -v : v;
}

// Strict distributed-state rule (Gate M3 / T09):
// Disable filtering (d = 0) EXCLUSIVELY for genuinely lost/corrupted superblocks (Dirty).
// Optimistically reconstructed sent superblocks in state `Pending` (during C(t) feedback blackout
// when forward video packets reach the PC decoder) MUST be filtered identically to `CleanConfirmed`
// so phone encoder and PC decoder reference slots never drift along superblock borders!
inline bool is_sb_deblockable(const ReferenceSlotBank* bank, int slot_idx, int sb_cols, int x, int y) noexcept {
    if (!bank) return true;
    const int sb_x = x >> 5; // x / 32
    const int sb_y = y >> 4; // y / 16
    return bank->state(slot_idx, sb_y * sb_cols + sb_x) != SuperblockCleanState::Dirty;
}

} // namespace

void deblock_8x8_luma_normative(
    uint8_t* img,
    int width,
    int height,
    int stride,
    uint16_t frame_delta_q4,
    int batch_height_px,
    int eff_y_clean,
    const ReferenceSlotBank* slot_bank,
    int slot_idx) noexcept
{
    if (!img || width < 16 || height < 16 || stride < width) return;

    // Strictly integer-derived thresholds from frame_delta_q4 (1.0 px == 16 in Q4):
    //   beta = max(4, round(1.375 * delta_px)) = max(4, (delta_q4 * 22 + 128) >> 8)
    //   tc   = max(1, round(0.3125 * delta_px)) = max(1, (delta_q4 * 5 + 128) >> 8)
    const int beta = std::max(4, static_cast<int>((static_cast<uint32_t>(frame_delta_q4) * 22u + 128u) >> 8u));
    const int tc   = std::max(1, static_cast<int>((static_cast<uint32_t>(frame_delta_q4) * 5u  + 128u) >> 8u));
    const int half_beta = beta >> 1;
    const int sb_cols = (width + kSuperblockW - 1) / kSuperblockW;

    // -------------------------------------------------------------------------
    // Pass 1 (Strictly FIRST): Vertical 8x8 edges (x = 8, 16, ..., width - 8)
    // Unconditionally disabled (d = 0) if either adjacent superblock (x - 1 or x)
    // is not CleanConfirmed (T08 zero error-bleed invariant).
    // -------------------------------------------------------------------------
    for (int y = 0; y < height; ++y) {
        uint8_t* row = img + y * stride;
        for (int x = 8; x + 2 <= width; x += 8) {
            if (slot_bank &&
                (!is_sb_deblockable(slot_bank, slot_idx, sb_cols, x - 1, y) ||
                 !is_sb_deblockable(slot_bank, slot_idx, sb_cols, x, y))) {
                continue;
            }
            const int p1 = static_cast<int>(row[x - 2]);
            const int p0 = static_cast<int>(row[x - 1]);
            const int q0 = static_cast<int>(row[x]);
            const int q1 = static_cast<int>(row[x + 1]);

            if (iabs32(p0 - q0) < beta &&
                iabs32(p1 - p0) < half_beta &&
                iabs32(q1 - q0) < half_beta) {
                const int raw_d = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
                const int d = clamp_i32(raw_d, -tc, tc);
                row[x - 1] = clamp_u8_i32(p0 + d);
                row[x]     = clamp_u8_i32(q0 - d);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Pass 2 (Strictly SECOND): Horizontal 8x8 edges (y = 8, 16, ..., height - 8)
    // Unconditionally disabled (d = 0) across batch boundaries (y % batch_height_px == 0),
    // across the rolling wave boundary (y == eff_y_clean), and whenever either adjacent
    // superblock (y - 1 or y) is not CleanConfirmed (T08 zero error-bleed invariant).
    // -------------------------------------------------------------------------
    for (int y = 8; y + 2 <= height; y += 8) {
        if (batch_height_px > 0 && (y % batch_height_px) == 0) {
            continue;
        }
        if (eff_y_clean >= 0 && y == eff_y_clean) {
            continue;
        }

        uint8_t* rm2 = img + (y - 2) * stride;
        uint8_t* rm1 = img + (y - 1) * stride;
        uint8_t* r0  = img + y       * stride;
        uint8_t* rp1 = img + (y + 1) * stride;

        for (int x = 0; x < width; ++x) {
            if (slot_bank &&
                (!is_sb_deblockable(slot_bank, slot_idx, sb_cols, x, y - 1) ||
                 !is_sb_deblockable(slot_bank, slot_idx, sb_cols, x, y))) {
                continue;
            }
            const int p1 = static_cast<int>(rm2[x]);
            const int p0 = static_cast<int>(rm1[x]);
            const int q0 = static_cast<int>(r0[x]);
            const int q1 = static_cast<int>(rp1[x]);

            if (iabs32(p0 - q0) < beta &&
                iabs32(p1 - p0) < half_beta &&
                iabs32(q1 - q0) < half_beta) {
                const int raw_d = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
                const int d = clamp_i32(raw_d, -tc, tc);
                rm1[x] = clamp_u8_i32(p0 + d);
                r0[x]  = clamp_u8_i32(q0 - d);
            }
        }
    }
}

} // namespace ullc
