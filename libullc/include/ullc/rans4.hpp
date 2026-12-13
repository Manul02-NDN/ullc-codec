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
inline constexpr uint32_t kAlfMagicVer         = 0x3231554Cu; // "LU12" little-endian (baseline v12.2)
inline constexpr uint32_t kAlfMagicVerHe       = 0x3331554Cu; // "LU13" little-endian (ULLC High-Efficiency profile)

inline constexpr uint32_t kDefaultBatchCount    = 8u;
inline constexpr int      kDefaultBatchHeightPx = 144;

// Input flag bits passed via `flags` parameter to `encode_batch_rans4_alf`:
inline constexpr uint8_t kAlfInFlagAnchor         = 0x01u; // bit 0: is_anchor_frame
inline constexpr uint8_t kAlfInFlagDropL2         = 0x02u; // bit 1 (encoder input only, never on the wire): emit no L2
                                                           // packets for this batch, exactly as if every L2 coefficient
                                                           // were zero (valid only with kAlfInFlagRefExcludesL2)
inline constexpr uint8_t kAlfInFlagHighEfficiency = 0x04u; // bit 2 (encoder input): emit "LU13" High-Efficiency bitstream
inline constexpr uint8_t kAlfInFlagRefExcludesL2  = 0x40u; // bit 6: non-reference L2 mode (0 Dirty SBs on CS0 loss!)
inline constexpr uint8_t kAlfInFlagPreviewOffAir  = 0x80u; // bit 7: 0 = ProgramOnAir (default), 1 = PreviewOffAir

enum class TallyState : uint8_t {
    PreviewOffAir = 0,
    ProgramOnAir  = 1
};

enum class DscpProfile : uint8_t {
    SafeAmpdu        = 0, // Default production: NACK/Ctrl->CS6(VO), ON-AIR U0+U1+ProactiveFEC->CS4(VI, 1 A-MPDU!), U2->CS0(BE)
    ExperimentalVoU0 = 1, // Gate M4 Burst Probe A/B test: ON-AIR U0+ProactiveFEC->CS6(VO), U1->CS4(VI), U2->CS0(BE)
    FlatCs4          = 2  // Gate M4 Burst Probe baseline: all ON-AIR video & proactive FEC -> CS4(VI)
};

enum class PacketRole : uint8_t {
    VideoSublayer        = 0, // Normal U0 / U1 / U2 video sublayer datagram
    ProactiveFecParity   = 1, // Scheduled in-batch / sliding GF(2^8) RLC parity (stays in CS4 behind U0+U1 in SafeAmpdu!)
    UrgentNackRetxOrCtrl = 2  // Reactive NACK-triggered repair or C(t) feedback control (<= 1-2%, CS6 AC_VO!)
};

// 2D `(Sublayer, Tally, PacketRole)` -> DiffServ DSCP codepoint (Gate M4 EDCA anti-inversion & A-MPDU policy):
//   1) `PreviewOffAir` cameras NEVER exceed CS4 (`U0/Repair -> CS4`, `U1 -> CS1(8)`, `U2 -> CS0(0)`), preventing 3 preview
//      streams from preempting the `ProgramOnAir` camera's main `U1` sublayer!
//   2) Proactive FEC parity (`PacketRole::ProactiveFecParity`) shares `CS4 (AC_VI)` with `U0 + U1` in `SafeAmpdu` so parity
//      packets are appended at the tail of the SAME `sendmmsg()` and SAME hardware `A-MPDU` instead of preempting their own
//      source packets via `AC_VO`! `CS6 (AC_VO)` is reserved strictly for reactive NACK retransmissions & `C(t)` control.
constexpr uint8_t select_wmm_dscp_role(SubbandLayer layer,
                                       TallyState tally = TallyState::ProgramOnAir,
                                       PacketRole role = PacketRole::VideoSublayer,
                                       DscpProfile profile = DscpProfile::SafeAmpdu) noexcept {
    if (tally == TallyState::PreviewOffAir) {
        if (role != PacketRole::VideoSublayer || layer == SubbandLayer::L0_Base) return 32u; // CS4 max for OFF-AIR!
        if (layer == SubbandLayer::L1_Mid) return 8u;                                        // CS1 (AC_BK)
        return 0u;                                                                           // CS0 (AC_BE)
    }
    if (role == PacketRole::UrgentNackRetxOrCtrl) return 48u; // CS6 (AC_VO) strictly for reactive NACK retx & C(t)!
    if (role == PacketRole::ProactiveFecParity) {
        return (profile == DscpProfile::ExperimentalVoU0) ? 48u : 32u; // SafeAmpdu & FlatCs4 keep proactive FEC in CS4!
    }
    if (profile == DscpProfile::FlatCs4) return 32u;
    if (profile == DscpProfile::ExperimentalVoU0) {
        if (layer == SubbandLayer::L0_Base) return 48u; // CS6
        if (layer == SubbandLayer::L1_Mid)  return 32u; // CS4
        return 0u;                                      // CS0
    }
    // SafeAmpdu default: U0 + U1 -> CS4 (AC_VI), U2 (L2) -> CS0 (AC_BE)
    return (layer == SubbandLayer::L2_Detail) ? 0u : 32u;
}

constexpr uint8_t select_wmm_dscp(SubbandLayer layer,
                                  TallyState tally = TallyState::ProgramOnAir,
                                  bool is_urgent_nack_or_ctrl = false,
                                  DscpProfile profile = DscpProfile::SafeAmpdu) noexcept {
    return select_wmm_dscp_role(
        layer, tally,
        is_urgent_nack_or_ctrl ? PacketRole::UrgentNackRetxOrCtrl : PacketRole::VideoSublayer,
        profile);
}

// `flags` byte layout inside AlfPacketHeader (offset 19):
//   bit  0    : is_anchor_frame
//   bits 1..2 : packet_sublayer (0 = U0_Base {hdr+MVs+g0+g16}, 1 = U1_Main {g1..g7+g17..19}, 2 = U2_Detail {L2})
//   bits 3..5 : batch_active_layers_mask (bit 0 = U0, bit 1 = U1, bit 2 = U2)
//   bit  6    : ref_excludes_l2 (1 => ReferenceSlotBank excludes U2/L2 on BOTH Phone & PC => 0 Dirty SBs on CS0 loss!)
//   bit  7    : tally_on_air    (1 => ProgramOnAir, 0 => PreviewOffAir)
constexpr uint8_t pack_alf_flags(bool is_anchor,
                                 SubbandLayer layer,
                                 uint8_t active_layers_mask,
                                 bool ref_excludes_l2 = false,
                                 bool tally_on_air = true) noexcept {
    const uint32_t lay = static_cast<uint32_t>(layer) & 3u;
    const uint32_t act = static_cast<uint32_t>(active_layers_mask) & 7u;
    return static_cast<uint8_t>((is_anchor ? 1u : 0u)
                              | (lay << 1u)
                              | (act << 3u)
                              | (ref_excludes_l2 ? 0x40u : 0u)
                              | (tally_on_air ? 0x80u : 0u));
}

constexpr SubbandLayer unpack_alf_layer(uint8_t flags) noexcept {
    const uint8_t lay = (flags >> 1u) & 3u;
    return (lay == 0u) ? SubbandLayer::L0_Base : ((lay == 1u) ? SubbandLayer::L1_Mid : SubbandLayer::L2_Detail);
}

constexpr uint8_t unpack_alf_active_layers(uint8_t flags) noexcept {
    const uint8_t m = (flags >> 3u) & 7u;
    return (m != 0u) ? m : 7u;
}

constexpr bool unpack_alf_ref_excludes_l2(uint8_t flags) noexcept {
    return (flags & 0x40u) != 0u;
}

constexpr TallyState unpack_alf_tally(uint8_t flags) noexcept {
    return ((flags & 0x80u) != 0u) ? TallyState::ProgramOnAir : TallyState::PreviewOffAir;
}

// Backward-compatible in-band packing of `dst_slot` (0..4) into `AlfPacketHeader::eff_y_clean` (`bytes[14..15]`):
//   - When `eff_y_clean < 0` (Anchor or "LU13" no-wave frame): wire = `-2 - (dst_slot & 7)` (`-2..-6`, still `< 0` for all deblockers!).
//     Legacy wire `-1` unpacks as `(eff_y_clean = -1, has_dst_slot = false)`.
//   - When `eff_y_clean >= 0` (always a 16-px row boundary, `(eff_y_clean & 15) == 0`): wire = `(eff_y_clean & ~15) | 8 | (dst_slot & 7)`.
//     Legacy wire with bit 3 == 0 unpacks as `(eff_y_clean = wire, has_dst_slot = false)`.
constexpr int16_t pack_alf_eff_y_and_dst_slot(int16_t eff_y_clean, uint8_t dst_slot) noexcept {
    const int ds = static_cast<int>(dst_slot) & 7;
    if (eff_y_clean < 0) {
        return static_cast<int16_t>(-2 - ds);
    }
    return static_cast<int16_t>((static_cast<int>(eff_y_clean) & ~15) | 8 | ds);
}

constexpr int16_t unpack_alf_eff_y_clean(int16_t wire_val,
                                         uint8_t* out_dst_slot = nullptr,
                                         bool* out_has_dst_slot = nullptr) noexcept {
    if (wire_val < 0) {
        if (wire_val <= -2 && wire_val >= -9) {
            if (out_has_dst_slot) *out_has_dst_slot = true;
            if (out_dst_slot) *out_dst_slot = static_cast<uint8_t>((-2 - static_cast<int>(wire_val)) % 5);
        } else if (out_has_dst_slot) {
            *out_has_dst_slot = false;
        }
        return -1;
    }
    const bool has_ds = ((static_cast<int>(wire_val) & 8) != 0);
    if (out_has_dst_slot) *out_has_dst_slot = has_ds;
    if (has_ds && out_dst_slot) {
        *out_dst_slot = static_cast<uint8_t>((static_cast<int>(wire_val) & 7) % 5);
    }
    return static_cast<int16_t>(static_cast<int>(wire_val) & ~15);
}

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
    uint16_t fwd_bytes        = 0u;
    uint16_t payload_bytes    = 0u;
    uint16_t rdo_rans_groups  = 0u; // [0..512] active rANS groups in this datagram
    uint16_t stream_id        = 0u; // Canonical camera stream identifier (receiver demuxes by stream_id, NEVER src_port!)
    uint32_t fnv1a32          = 0u;
};
static_assert(sizeof(AlfPacketHeader) == kAlfHeaderBytes, "AlfPacketHeader must be exactly 32 bytes");

// 387 little-endian 32-bit words: the Vulkan TX writes this struct directly from the GPU (explicit zero padding).
// In "LU13" High-Efficiency mode:
//   - `reserved[0]` bits 0..1: `aq_class` (0..3 -> Q8 step scale {256, 176, 216, 336})
//   - `reserved[0]` bit  2   : `he_planar_intra` (1 => on `is_intra != 0`, `mv_diff_qpel[0..2]` holds packed 7-bit
//                              corners `TL7|(TR7<<8)`, `BL7|(BR7<<8)`, `Cb7|(Cr7<<8)`)
//   - `reserved[1]`          : 8-bit `luma_cbf_mask8` (cached by GPU `k6` / CPU for `bS == 0` deblock gate)
struct alignas(4) QuantizedSuperblock {
    int16_t mv_diff_qpel[4]{};
    uint8_t ref_slot = 0u;
    uint8_t is_intra = 0u;
    uint8_t reserved[2]{};
    int16_t q[kGroupsPerSb * kGroupSize]{}; // 768 int16 quantized coefficients
};
static_assert(sizeof(QuantizedSuperblock) == 1548u);

constexpr uint8_t compute_sb_luma_cbf_mask8(const QuantizedSuperblock& qsb, bool ref_excludes_l2) noexcept {
    const uint32_t max_g = ref_excludes_l2 ? 8u : 16u;
    uint8_t mask = 0u;
    for (uint32_t g = 0u; g < max_g; ++g) {
        const int16_t* qg = &qsb.q[g * 32u];
        for (uint32_t f = 0u; f < 4u; ++f) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (qg[f * 8u + b] != 0) {
                    mask = static_cast<uint8_t>(mask | (1u << b));
                }
            }
        }
    }
    return mask;
}

struct AlfPacket {
    std::array<uint8_t, kAlfMaxDatagramBytes> bytes{};
    uint16_t size = 0u;

    SubbandLayer layer()           const noexcept { return unpack_alf_layer(bytes[19]); }
    bool         ref_excludes_l2() const noexcept { return unpack_alf_ref_excludes_l2(bytes[19]); }
    TallyState   tally()           const noexcept { return unpack_alf_tally(bytes[19]); }
    uint8_t dscp(DscpProfile prof = DscpProfile::SafeAmpdu,
                 PacketRole role = PacketRole::VideoSublayer) const noexcept {
        return select_wmm_dscp_role(layer(), tally(), role, prof);
    }
    uint8_t  batch()          const noexcept { return static_cast<uint8_t>(bytes[16] & 0x0Fu); }
    uint8_t  fec_gen_id()     const noexcept { return static_cast<uint8_t>((bytes[16] >> 4u) & 0x03u); }
    uint8_t  fec_seq_in_gen() const noexcept {
        const uint32_t rg = static_cast<uint32_t>(bytes[24]) | (static_cast<uint32_t>(bytes[25]) << 8u);
        return static_cast<uint8_t>(((rg >> 10u) & 0x3Fu) | ((static_cast<uint32_t>(bytes[16]) >> 6u) << 6u));
    }
    uint16_t stream_id() const noexcept {
        return static_cast<uint16_t>(static_cast<uint16_t>(bytes[26]) | (static_cast<uint16_t>(bytes[27]) << 8u));
    }
    uint32_t frame_id()  const noexcept {
        return static_cast<uint32_t>(bytes[4]) | (static_cast<uint32_t>(bytes[5]) << 8u)
             | (static_cast<uint32_t>(bytes[6]) << 16u) | (static_cast<uint32_t>(bytes[7]) << 24u);
    }
    uint8_t epoch_id() const noexcept {
        return static_cast<uint8_t>(((static_cast<uint32_t>(bytes[21]) >> 4u) & 0x0Fu) |
                                    ((static_cast<uint32_t>(bytes[23]) >> 4u) << 4u));
    }
    bool is_720p() const noexcept {
        return (bytes[21] & 0x08u) != 0u;
    }
};

constexpr uint8_t unpack_alf_epoch_id(std::span<const uint8_t> dgram) noexcept {
    if (dgram.size() < kAlfHeaderBytes) return 0u;
    return static_cast<uint8_t>(((static_cast<uint32_t>(dgram[21]) >> 4u) & 0x0Fu) |
                                ((static_cast<uint32_t>(dgram[23]) >> 4u) << 4u));
}

constexpr bool unpack_alf_is_720p(std::span<const uint8_t> dgram) noexcept {
    if (dgram.size() < kAlfHeaderBytes) return false;
    return (dgram[21] & 0x08u) != 0u;
}

struct AlfFrameRxTracker {
    std::array<uint8_t, 8192> sb_layer_rx_mask{};

    void reset() noexcept { sb_layer_rx_mask.fill(0u); }
    bool has_layer(size_t sb_idx, SubbandLayer lay) const noexcept {
        return ((sb_layer_rx_mask[sb_idx] >> static_cast<uint8_t>(lay)) & 1u) != 0u;
    }
};

using AlfParallelForFn = void (*)(void* pool_ctx, uint32_t task_count,
                                  void (*task_fn)(void* task_ctx, uint32_t task_idx),
                                  void* task_ctx) noexcept;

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

bool decode_alf_packet_rans4(
    std::span<const uint8_t> datagram,
    uint8_t bit_depth,
    std::span<QuantizedSuperblock> out_frame_sbs,
    ReferenceSlotBank* decoder_slot_bank = nullptr,
    int slot_idx = 0,
    AlfFrameRxTracker* rx_tracker = nullptr
) noexcept;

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
