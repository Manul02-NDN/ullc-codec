#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ullc/types.hpp"

namespace ullc {

inline constexpr size_t   kAlfHeaderBytes     = 32u;
inline constexpr size_t   kAlfMaxPayloadBytes = 1168u;
inline constexpr size_t   kAlfMaxDatagramBytes = kAlfHeaderBytes + kAlfMaxPayloadBytes; // 1200 B Wi-Fi MTU safe
inline constexpr uint32_t kAlfMagicVer        = 0x3231554Cu; // "LU12" little-endian

// Exact 32-byte Application-Layer Framing (ALF) UDP packet header (normative v12.2 / Gate M3)
struct AlfPacketHeader {
    uint32_t magic_ver        = kAlfMagicVer;
    uint32_t frame_id         = 0u;
    uint16_t sb_start         = 0u;
    uint16_t sb_count         = 0u;
    uint16_t frame_delta_q4   = 0u;
    int16_t  eff_y_clean      = -1;
    uint8_t  batch_id         = 0u;
    uint8_t  pkt_idx_in_batch = 0u;
    uint8_t  pkt_cnt_in_batch = 0u;
    uint8_t  flags            = 0u; // bit 0: is_anchor_frame, bits 1..3: primary ref slot
    uint16_t fwd_bytes        = 0u; // forward bitstream byte length inside payload
    uint16_t payload_bytes    = 0u; // total payload bytes (<= 1168)
    uint32_t rdo_rans_groups  = 0u; // count of non-bypass rANS-coded 8x4 groups in packet
    uint32_t fnv1a32          = 0u; // 32-bit FNV-1a integrity check over bytes [0..27] + payload
};
static_assert(sizeof(AlfPacketHeader) == kAlfHeaderBytes, "AlfPacketHeader must be exactly 32 bytes");

// Per-superblock (32x16) quantized input/output view for Gate M3 entropy coding & packetization:
//   - mv_diff_qpel[4]: (mdx0, mdy0, mdx1, mdy1) for the two 16x16 sub-blocks; all 0 => ZeroMVD == 1!
//   - coeffs_q[24 * 32 = 768]: quantized int16 E-DCT indices in normative group order (16 Y + 8 Cb/Cr)
struct QuantizedSuperblock {
    int16_t mv_diff_qpel[4]{};
    uint8_t ref_slot = 0u;
    uint8_t is_intra = 0u;
    int16_t q[kGroupsPerSb * kGroupSize]{}; // 768 int16 quantized coefficients
};

struct AlfPacket {
    std::array<uint8_t, kAlfMaxDatagramBytes> bytes{};
    uint16_t size = 0u; // kAlfHeaderBytes + header.payload_bytes
};

// Normative integer-only 4-way interleaved rANS + conditional `sb_skip` (inside ZeroMVD==1) batch encoder.
// Splits superblocks [sb_begin .. sb_begin + sb_count) of batch `batch_id` into self-decodable <= 1200 B ALF packets.
void encode_batch_rans4_alf(
    std::span<const QuantizedSuperblock> batch_sbs,
    uint32_t frame_id,
    uint8_t  batch_id,
    uint16_t sb_begin,
    uint16_t frame_delta_q4,
    int16_t  eff_y_clean,
    uint8_t  flags,
    uint8_t  bit_depth,
    std::vector<AlfPacket>& out_packets
);

// Decodes a single self-contained ALF UDP datagram into `out_frame_sbs[hdr.sb_start .. +hdr.sb_count)`,
// validating the 32-bit FNV-1a integrity digest and updating `slot_bank` (`CleanConfirmed` on decoder).
// Returns true iff packet header & digest are valid and bitstream decoded without bounds violation.
bool decode_alf_packet_rans4(
    std::span<const uint8_t> datagram,
    uint8_t bit_depth,
    std::span<QuantizedSuperblock> out_frame_sbs,
    ReferenceSlotBank* decoder_slot_bank = nullptr,
    int slot_idx = 0
) noexcept;

// Deterministic integer-only Gilbert-Elliott 2-state burst Wi-Fi packet-loss simulator (0 FP instructions!).
//   p_good_to_bad_q16 : transition probability G -> B in Q16 (e.g. 655u ~ 1.0% burst start rate)
//   p_bad_to_good_q16 : transition probability B -> G in Q16 (e.g. 16384u ~ mean burst length 4 packets)
class GilbertElliottLossSim {
public:
    GilbertElliottLossSim(uint16_t p_good_to_bad_q16, uint16_t p_bad_to_good_q16, uint64_t seed = 0xD1B54A32D192ED03ull) noexcept
        : p_gb_(p_good_to_bad_q16), p_bg_(p_bad_to_good_q16), state_(seed ? seed : 1ull) {}

    bool drop_next_packet() noexcept {
        // xorshift64* integer PRNG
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
