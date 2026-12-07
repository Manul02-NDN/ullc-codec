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
    slot_frame_id_[static_cast<size_t>(slot)] = 0u;
    slot_hash16_[static_cast<size_t>(slot)]   = 0u;
    if (last_confirmed_slot_ == slot) {
        last_confirmed_slot_ = -1;
        uint32_t best_fid = 0u;
        for (int s = 0; s < kReferenceSlotCount; ++s) {
            if (is_slot_fully_clean_confirmed(s) && slot_frame_id_[static_cast<size_t>(s)] >= best_fid) {
                best_fid = slot_frame_id_[static_cast<size_t>(s)];
                last_confirmed_slot_ = s;
            }
        }
    }
}

bool ReferenceSlotBank::is_slot_fully_clean_confirmed(int slot) const noexcept {
    const int total = std::min(superblock_count(), 8192);
    if (slot < 0 || slot >= kReferenceSlotCount || total <= 0) return false;
    const size_t base = static_cast<size_t>(slot) * 8192u;
    for (int sb = 0; sb < total; ++sb) {
        if (states_[base + static_cast<size_t>(sb)] != SuperblockCleanState::CleanConfirmed) {
            return false;
        }
    }
    return true;
}

int ReferenceSlotBank::count_clean_confirmed_slots() const noexcept {
    int cnt = 0;
    for (int s = 0; s < kReferenceSlotCount; ++s) {
        if (is_slot_fully_clean_confirmed(s)) ++cnt;
    }
    return cnt;
}

int ReferenceSlotBank::pinned_clean_slot() const noexcept {
    if (last_confirmed_slot_ >= 0 && is_slot_fully_clean_confirmed(last_confirmed_slot_)) {
        return last_confirmed_slot_;
    }
    for (int s = 0; s < kReferenceSlotCount; ++s) {
        if (is_slot_fully_clean_confirmed(s)) return s;
    }
    return -1;
}

uint32_t ReferenceSlotBank::slot_frame_id(int slot) const noexcept {
    if (slot < 0 || slot >= kReferenceSlotCount) return 0u;
    return slot_frame_id_[static_cast<size_t>(slot)];
}

uint16_t ReferenceSlotBank::slot_hash16(int slot) const noexcept {
    if (slot < 0 || slot >= kReferenceSlotCount) return 0u;
    return slot_hash16_[static_cast<size_t>(slot)];
}

void ReferenceSlotBank::record_encoded_slot(int slot, uint32_t frame_id, uint16_t fnv1a_hash16) noexcept {
    const int total = std::min(superblock_count(), 8192);
    if (slot < 0 || slot >= kReferenceSlotCount || total <= 0) return;
    const size_t base = static_cast<size_t>(slot) * 8192u;
    for (int sb = 0; sb < total; ++sb) {
        states_[base + static_cast<size_t>(sb)] = SuperblockCleanState::Pending;
    }
    slot_frame_id_[static_cast<size_t>(slot)] = frame_id;
    slot_hash16_[static_cast<size_t>(slot)]   = fnv1a_hash16;
    if (last_confirmed_slot_ == slot) {
        last_confirmed_slot_ = -1;
        uint32_t best_fid = 0u;
        for (int s = 0; s < kReferenceSlotCount; ++s) {
            if (s != slot && is_slot_fully_clean_confirmed(s) &&
                slot_frame_id_[static_cast<size_t>(s)] >= best_fid) {
                best_fid = slot_frame_id_[static_cast<size_t>(s)];
                last_confirmed_slot_ = s;
            }
        }
    }
}

bool ReferenceSlotBank::confirm_slot_ack(int slot,
                                         uint32_t acked_frame_id,
                                         std::span<const uint8_t> ack_slot_mask,
                                         uint16_t rx_fnv1a_hash16,
                                         bool verify_hash16) noexcept {
    const int total = std::min(superblock_count(), 8192);
    if (slot < 0 || slot >= kReferenceSlotCount || total <= 0) return false;
    const uint32_t cur_fid = slot_frame_id_[static_cast<size_t>(slot)];
    if (acked_frame_id != 0u && cur_fid != 0u && cur_fid != acked_frame_id) {
        return false; // Stale ACK for a slot already reused by a newer Pending frame
    }
    if (verify_hash16 && slot_hash16_[static_cast<size_t>(slot)] != rx_fnv1a_hash16) {
        invalidate_slot(slot);
        return false;
    }

    if (ack_slot_mask.empty()) {
        const size_t base = static_cast<size_t>(slot) * 8192u;
        for (int sb = 0; sb < total; ++sb) {
            states_[base + static_cast<size_t>(sb)] = SuperblockCleanState::CleanConfirmed;
        }
    } else {
        apply_ack_mask(slot, ack_slot_mask);
    }

    if (acked_frame_id != 0u) {
        slot_frame_id_[static_cast<size_t>(slot)] = acked_frame_id;
    }

    if (is_slot_fully_clean_confirmed(slot)) {
        if (last_confirmed_slot_ < 0 ||
            !is_slot_fully_clean_confirmed(last_confirmed_slot_) ||
            slot_frame_id_[static_cast<size_t>(slot)] >= slot_frame_id_[static_cast<size_t>(last_confirmed_slot_)]) {
            last_confirmed_slot_ = slot;
        }
        return true;
    }
    return false;
}

int ReferenceSlotBank::select_write_slot(int& rr_cursor, int active_ref_slot) const noexcept {
    const int pinned = pinned_clean_slot();
    // Pass 1: prefer unused / invalidated slots (`slot_frame_id_ == 0u`) that are neither `pinned` nor `active_ref_slot`
    for (int step = 0; step < kReferenceSlotCount; ++step) {
        const int cand = (rr_cursor + 1 + step) % kReferenceSlotCount;
        if (cand == pinned || cand == active_ref_slot) continue;
        if (slot_frame_id_[static_cast<size_t>(cand)] == 0u) {
            rr_cursor = cand;
            return cand;
        }
    }
    // Pass 2: evict the oldest non-pinned slot (`min slot_frame_id_`) so all 4 non-pinned slots act as a FIFO ring
    // while `pinned` (`last_confirmed_slot_`) & `active_ref_slot` are STRICTLY protected across 100+ blackout frames!
    int best_slot = -1;
    uint32_t oldest_fid = 0xFFFFFFFFu;
    for (int step = 0; step < kReferenceSlotCount; ++step) {
        const int cand = (rr_cursor + 1 + step) % kReferenceSlotCount;
        if (cand == pinned || cand == active_ref_slot) continue;
        const uint32_t cfid = slot_frame_id_[static_cast<size_t>(cand)];
        if (best_slot < 0 || cfid < oldest_fid) {
            oldest_fid = cfid;
            best_slot  = cand;
        }
    }
    if (best_slot >= 0) {
        rr_cursor = best_slot;
        return best_slot;
    }
    // Fallback (only reachable if bank was uninitialized and active_ref_slot == pinned is the only constraint)
    for (int step = 0; step < kReferenceSlotCount; ++step) {
        const int cand = (rr_cursor + 1 + step) % kReferenceSlotCount;
        if (cand != pinned) {
            rr_cursor = cand;
            return cand;
        }
    }
    rr_cursor = 0;
    return 0;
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
