#include "ullc/types.hpp"

#include <algorithm>

namespace ullc {

ReferenceSlotBank::ReferenceSlotBank(int width, int height)
    : width_(std::max(0, width)),
      height_(std::max(0, height)),
      sb_cols_((std::max(0, width) + kSuperblockW - 1) / kSuperblockW),
      sb_rows_((std::max(0, height) + kSuperblockH - 1) / kSuperblockH) {
    states_.fill(SuperblockCleanState::Dirty);
}

SuperblockCleanState ReferenceSlotBank::state(int slot, int sb_idx) const noexcept {
    const int total = superblock_count();
    if (slot < 0 || slot >= kReferenceSlotCount || sb_idx < 0 || sb_idx >= total || total > 8192) {
        return SuperblockCleanState::Dirty;
    }
    return states_[static_cast<size_t>(slot) * 8192u + static_cast<size_t>(sb_idx)];
}

void ReferenceSlotBank::set_state_direct(int slot, int sb_idx, SuperblockCleanState st) noexcept {
    const int total = superblock_count();
    if (slot < 0 || slot >= kReferenceSlotCount || sb_idx < 0 || sb_idx >= total || total > 8192) {
        return;
    }
    states_[static_cast<size_t>(slot) * 8192u + static_cast<size_t>(sb_idx)] = st;
}

void ReferenceSlotBank::mark_sent_pending(int slot, int sb_idx) noexcept {
    const int total = superblock_count();
    if (slot < 0 || slot >= kReferenceSlotCount || sb_idx < 0 || sb_idx >= total || total > 8192) {
        return;
    }
    states_[static_cast<size_t>(slot) * 8192u + static_cast<size_t>(sb_idx)] = SuperblockCleanState::Pending;
}

void ReferenceSlotBank::apply_ack_mask(int slot, std::span<const uint8_t> bitmask_le) noexcept {
    const int total = std::min(superblock_count(), 8192);
    if (slot < 0 || slot >= kReferenceSlotCount || total <= 0) return;

    const size_t base = static_cast<size_t>(slot) * 8192u;
    for (int sb = 0; sb < total; ++sb) {
        const size_t byte_idx = static_cast<size_t>(sb >> 3);
        if (byte_idx >= bitmask_le.size()) break;
        const uint8_t bit = static_cast<uint8_t>(1u << (sb & 7));
        if ((bitmask_le[byte_idx] & bit) != 0u) {
            states_[base + static_cast<size_t>(sb)] = SuperblockCleanState::CleanConfirmed;
        } else if (states_[base + static_cast<size_t>(sb)] == SuperblockCleanState::Pending) {
            states_[base + static_cast<size_t>(sb)] = SuperblockCleanState::Dirty;
        }
    }
}

void ReferenceSlotBank::invalidate_slot(int slot) noexcept {
    if (slot < 0 || slot >= kReferenceSlotCount) return;
    const size_t base = static_cast<size_t>(slot) * 8192u;
    for (size_t i = 0; i < 8192u; ++i) {
        states_[base + i] = SuperblockCleanState::Dirty;
    }
}

uint64_t ReferenceSlotBank::fnv1a_hash64(std::span<const uint8_t> bytes) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t b : bytes) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ull;
    }
    return h;
}

} // namespace ullc
