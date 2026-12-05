#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ullc/types.hpp"

namespace ullc {

inline constexpr size_t   kAlfHeaderBytes      = 32u;
inline constexpr size_t   kAlfMaxPayloadBytes  = 1168u;
inline constexpr size_t   kAlfMaxDatagramBytes = kAlfHeaderBytes + kAlfMaxPayloadBytes; // 1200 B Wi-Fi MTU safe
inline constexpr uint32_t kAlfMagicVer         = 0x3231554Cu; // "LU12" little-endian

// Normative B=8 batch geometry for 1080p (1920x1088 = 60x68 = 4080 SBs):
// Batches 0..6 = 9 SB-rows (144 px = 540 SBs), Batch 7 = 5 SB-rows (80 px = 300 SBs).
// Every internal horizontal batch boundary y in {144, 288, ..., 1008} satisfies y % 144 == 0!
inline constexpr uint32_t kDefaultBatchCount    = 8u;
inline constexpr int      kDefaultBatchHeightPx = 144;

// IEEE 802.11e WMM / DiffServ DSCP codepoints per SoA subband layer (Gate M4 UEP):
//   L0_Base   -> DSCP CS6 (48, IP TOS 0xC0 -> 802.11 UP 6 AC_VO, strong RLC FEC)
//   L1_Mid    -> DSCP CS4 (32, IP TOS 0x80 -> 802.11 UP 4 AC_VI, light RLC FEC)
//   L2_Detail -> DSCP CS0 ( 0, IP TOS 0x00 -> 802.11 UP 0 AC_BE, 0% FEC Best-Effort)
constexpr uint8_t layer_dscp_codepoint(SubbandLayer layer) noexcept {
    switch (layer) {
        case SubbandLayer::L0_Base:   return 48u; // CS6
        case SubbandLayer::L1_Mid:    return 32u; // CS4
        case SubbandLayer::L2_Detail: return 0u;  // CS0
    }
    return 0u;
}

// `flags` byte layout inside AlfPacketHeader (offset 19):
//   bit  0    : is_anchor_frame
//   bits 1..2 : subband_layer (0 = L0_Base, 1 = L1_Mid, 2 = L2_Detail)
//   bits 3..5 : batch_active_layers_mask (bit 0 = L0, bit 1 = L1, bit 2 = L2 emitted in this batch)
//   bits 6..7 : wmm_queue_id (2 = AC_VO/CS6, 1 = AC_VI/CS4, 0 = AC_BE/CS0)
constexpr uint8_t pack_alf_flags(bool is_anchor, SubbandLayer layer, uint8_t active_layers_mask) noexcept {
    const uint32_t lay = static_cast<uint32_t>(layer) & 3u;
    const uint32_t wmm = (layer == SubbandLayer::L0_Base) ? 2u : ((layer == SubbandLayer::L1_Mid) ? 1u : 0u);
    const uint32_t act = static_cast<uint32_t>(active_layers_mask) & 7u;
    return static_cast<uint8_t>((is_anchor ? 1u : 0u) | (lay << 1u) | (act << 3u) | (wmm << 6u));
}

constexpr SubbandLayer unpack_alf_layer(uint8_t flags) noexcept {
    const uint8_t lay = (flags >> 1u) & 3u;
    return (lay == 0u) ? SubbandLayer::L0_Base : ((lay == 1u) ? SubbandLayer::L1_Mid : SubbandLayer::L2_Detail);
}

constexpr uint8_t unpack_alf_active_layers(uint8_t flags) noexcept {
    const uint8_t m = (flags >> 3u) & 7u;
    return (m != 0u) ? m : 7u;
}

// Exact 32-byte Application-Layer Framing (ALF) UDP packet header (SoA L0/L1/L2, Gate M3/M4)
struct AlfPacketHeader {
    uint32_t magic_ver        = kAlfMagicVer;
    uint32_t frame_id         = 0u;
    uint16_t sb_start         = 0u;
    uint16_t sb_count         = 0u;
    uint16_t frame_delta_q4   = 0u;
    int16_t  eff_y_clean      = -1;
    uint8_t  batch_id         = 0u;
    uint8_t  pkt_idx_in_layer = 0u;
    uint8_t  pkt_cnt_in_layer = 0u;
    uint8_t  flags            = 0u;
    uint16_t fwd_bytes        = 0u; // forward bitstream byte length inside payload
    uint16_t payload_bytes    = 0u; // total payload bytes (<= 1168)
    uint32_t rdo_rans_groups  = 0u; // count of non-bypass rANS-coded 8x4 groups in packet
    uint32_t fnv1a32          = 0u; // 32-bit FNV-1a integrity check over bytes [0..27] + payload
};
static_assert(sizeof(AlfPacketHeader) == kAlfHeaderBytes, "AlfPacketHeader must be exactly 32 bytes");

struct QuantizedSuperblock {
    int16_t mv_diff_qpel[4]{};
    uint8_t ref_slot = 0u;
    uint8_t is_intra = 0u;
    int16_t q[kGroupsPerSb * kGroupSize]{}; // 768 int16 quantized coefficients
};

struct AlfPacket {
    std::array<uint8_t, kAlfMaxDatagramBytes> bytes{};
    uint16_t size = 0u; // kAlfHeaderBytes + header.payload_bytes

    SubbandLayer layer() const noexcept { return unpack_alf_layer(bytes[19]); }
    uint8_t      dscp()  const noexcept { return layer_dscp_codepoint(layer()); }
    uint8_t      batch() const noexcept { return bytes[16]; }
};

// Tracks per-superblock arrival of independent SoA layers (L0, L1, L2) across out-of-order WMM UDP queues.
// A superblock becomes `CleanConfirmed` in `ReferenceSlotBank` iff all active layers of its batch arrived;
// if an unprotected `L2` (CS0) packet drops, `L0 + L1` still reconstruct visually hole-free video while
// keeping the slot state `Dirty` so encoder-decoder reference prediction never drifts!
struct AlfFrameRxTracker {
    std::array<uint8_t, 8192> sb_layer_rx_mask{};

    void reset() noexcept { sb_layer_rx_mask.fill(0u); }
    bool has_layer(size_t sb_idx, SubbandLayer lay) const noexcept {
        return ((sb_layer_rx_mask[sb_idx] >> static_cast<uint8_t>(lay)) & 1u) != 0u;
    }
};

// Zero-allocation C callback for intra-batch / packet-level parallel dispatch across big.LITTLE cores
using AlfParallelForFn = void (*)(void* pool_ctx, uint32_t task_count,
                                  void (*task_fn)(void* task_ctx, uint32_t task_idx),
                                  void* task_ctx) noexcept;

// Normative integer-only SoA Layer-Separated (L0 / L1 / L2) 4-way rANS + conditional `sb_skip` batch encoder.
// Emits separate self-decodable <= 1200 B ALF datagrams per subband layer (`layer_pkt_cnt[0..2]`),
// packing interior datagrams to ~98-99.8% of the 1200 B MTU in a single zero-retry pass!
// When `par_fn` is provided, parallelizes both SB preparation and individual packet rANS encoding inside the batch,
// producing 100% bit-identical wire packets as single-thread execution!
void encode_batch_rans4_alf(
    std::span<const QuantizedSuperblock> batch_sbs,
    uint32_t frame_id,
    uint8_t  batch_id,
    uint16_t sb_begin,
    uint16_t frame_delta_q4,
    int16_t  eff_y_clean,
    uint8_t  flags,
    uint8_t  bit_depth,
    std::vector<AlfPacket>& out_packets,
    AlfParallelForFn par_fn = nullptr,
    void* par_ctx = nullptr
);

// Decodes a single self-contained SoA ALF UDP datagram (`L0`, `L1`, or `L2`, in ANY arrival order!)
// into `out_frame_sbs[hdr.sb_start .. +hdr.sb_count)`, touching ONLY that layer's fields/subbands.
bool decode_alf_packet_rans4(
    std::span<const uint8_t> datagram,
    uint8_t bit_depth,
    std::span<QuantizedSuperblock> out_frame_sbs,
    ReferenceSlotBank* decoder_slot_bank = nullptr,
    int slot_idx = 0,
    AlfFrameRxTracker* rx_tracker = nullptr
) noexcept;

// Deterministic integer-only Gilbert-Elliott 2-state burst Wi-Fi packet-loss simulator (0 FP instructions!).
class GilbertElliottLossSim {
public:
    GilbertElliottLossSim(uint16_t p_good_to_bad_q16, uint16_t p_bad_to_good_q16, uint64_t seed = 0xD1B54A32D192ED03ull) noexcept
        : p_gb_(p_good_to_bad_q16), p_bg_(p_bad_to_good_q16), state_(seed ? seed : 1ull) {}

    bool drop_next_packet() noexcept {
        state_ ^= state_ >> 12u;
        state_ ^= state_ << 25u;
        state_ ^= state_ >> 27u;
        const uint16_t r_q16 = static_cast<uint16_t>((state_ * 2685821657736338717ull) >> 48u);
        if (!in_burst_) {
            if (r_q16 < p_gb_) in_burst_ = true;
        } else {
            if (r_q16 < p_bg_) in_burst_ = false;
        }
        return in_burst_;
    }

private:
    uint16_t p_gb_     = 0u;
    uint16_t p_bg_     = 0u;
    uint64_t state_    = 1ull;
    bool     in_burst_ = false;
};

} // namespace ullc
