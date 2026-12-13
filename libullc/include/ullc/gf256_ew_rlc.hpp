#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ullc/rans4.hpp"

namespace ullc {

inline constexpr uint32_t kEwRlcMagicVer     = 0x31434546u; // "FEC1" little-endian
inline constexpr size_t   kEwRlcHeaderBytes  = 48u;         // 48-byte self-describing header w/ full 192-bit Cauchy col_mask[3]!
inline constexpr size_t   kEwRlcMaxCodeBytes = 2u + kAlfMaxDatagramBytes; // 1202 B: u16_le(true_len) + <=1200 B AlfPacket
inline constexpr size_t   kEwRlcMaxWireBytes = kEwRlcHeaderBytes + kEwRlcMaxCodeBytes; // 1250 B max (<=1190 B typical)
inline constexpr uint32_t kCauchyMaxSrc      = 192u; // Cauchy partition: 192 source columns [0..191] + 64 parity rows [192..255]
inline constexpr uint32_t kCauchyMaxParity   = 64u;
inline constexpr uint32_t kMaxFecGenerations = 4u;   // Up to 4 x 192 = 768 U0+U1 pkts/frame (>450 Mbps @ 60 fps)

enum class EwWindowKind : uint8_t {
    U0_Window     = 0, // Deep burst protection over recent W_0 U0_Base packets
    U01_Expanding = 1  // Expanding-window protection over recent W_01 (U0 U U1) packets (heals U1 CRC holes w/o NACK!)
};

// Runtime-configurable EW-RLC redundancy profile (locked after Topology A / Topology B radio Burst Probe):
struct EwRlcConfig {
    uint8_t w0_u0_window_pkts       = 24u; // W_0 sliding window over U0_Base pkts (0 extra header bits w/ 192-bit col_mask!)
    uint8_t w01_u0u1_window_pkts    = 64u; // W_01 expanding window over (U0 U U1) pkts (heals U1 MPDU CRC holes w/o NACK!)
    uint8_t u0_parities_per_batch   = 1u;  // Proactive W_0 parities emitted after each batch (CS4 AC_VI)
    uint8_t u01_period_batches      = 2u;  // Emit 1 W_01 (U0 U U1) parity every N batches (or mid-batch on >=W_01/2 pkts)
    uint8_t tail_flush_u0_parities  = 2u;  // Mandatory tail-flush W_0 parities after batch 7 & 192-pkt gen rollover (Invariant 2!)
    uint8_t tail_flush_u01_parities = 1u;  // Mandatory tail-flush W_01 parity after batch 7 & 192-pkt gen rollover
};

// 48-byte self-describing wire header (`bytes[16..39]` = 192-bit `col_mask[3]`) + Galois payload:
struct EwRlcRepairPacket {
    std::array<uint8_t, kEwRlcMaxWireBytes> bytes{};
    uint16_t size = 0u;

    EwWindowKind window_kind()   const noexcept { return ((bytes[14] & 1u) != 0u) ? EwWindowKind::U01_Expanding : EwWindowKind::U0_Window; }
    bool         is_tail_flush() const noexcept { return (bytes[14] & 2u) != 0u; }
    TallyState   tally()         const noexcept { return ((bytes[14] & 0x80u) != 0u) ? TallyState::ProgramOnAir : TallyState::PreviewOffAir; }
    uint8_t      dscp(DscpProfile prof = DscpProfile::SafeAmpdu) const noexcept {
        return select_wmm_dscp_role(SubbandLayer::L0_Base, tally(), PacketRole::ProactiveFecParity, prof);
    }
};

// Normative GF(2^8) primitives (primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 = 0x11D, 0 FP ops!):
uint8_t gf256_mul(uint8_t a, uint8_t b) noexcept;
uint8_t gf256_inv(uint8_t a) noexcept;

// Deterministic 192+64 Cauchy coefficient C_{m, y} = ( (192 + (m & 63)) ^ y )^{-1} in GF(2^8) (`y < 192` -> NEVER 0!):
uint8_t gf256_cauchy_coeff(uint8_t parity_id, uint8_t src_seq_in_gen) noexcept;

// Register-resident split 4-bit nibble SIMD multiply-accumulate: `dst[i] ^= gf256_mul(coeff, src[i])`
// Uses ARM64 NEON `vqtbl1q_u8` / x86_64 SSSE3 `_mm_shuffle_epi8` (0 L1D LUT lookups in inner loop, 0 FP instructions!).
void gf256_mul_add_region(uint8_t* dst, const uint8_t* src, uint8_t coeff, size_t len) noexcept;
void gf256_mul_scale_region(uint8_t* buf, uint8_t coeff, size_t len) noexcept;

// Stamps canonical `stream_id` and intra-frame FEC coordinates `(gen_id, seq_in_gen)` onto an `AlfPacket`
// and updates its trailing 32-bit FNV-1a wire digest.
void stamp_alf_stream_and_fec_tag(AlfPacket& pkt, uint16_t stream_id, uint8_t gen_id, uint8_t seq_in_gen) noexcept;

// Stamps 8-bit `epoch_id` (lens/resolution epoch) and `is_720p` (`1 = 1280x720`, `0 = 1920x1080`) into the unused
// upper bits (`bits 11..15`) of `fwd_bytes` & `payload_bytes` (`<= 1168 = 0x0490`) and updates `fnv1a32`.
// When `epoch_id == 0 && !is_720p`, wire bytes are 100% bit-identical to baseline v12.2.
void stamp_alf_epoch_and_res(AlfPacket& pkt, uint8_t epoch_id, bool is_720p) noexcept;

// Intra-Frame Causal Cauchy Expanding-Window RLC Encoder (Invariants 1..4):
class EwRlcEncoder {
public:
    explicit EwRlcEncoder(EwRlcConfig cfg = {}) noexcept : cfg_(cfg) {}

    void set_config(EwRlcConfig cfg) noexcept { cfg_ = cfg; }
    const EwRlcConfig& config() const noexcept { return cfg_; }

    void reset_frame(uint32_t frame_id, uint16_t stream_id = 0u) noexcept;

    // Tags `U0` & `U1` packets in `batch_pkts` with monotonic intra-frame Cauchy coordinates `(gen_id, seq_in_gen)`,
    // ingests their `[u16_le(true_len) || bytes]` Galois vectors, and appends proactive `W_0` / `W_01` repair packets
    // (plus mandatory `batch 7` tail-flush parities when `is_last_batch_of_frame == true`!) into `out_repairs`.
    void encode_batch(std::span<AlfPacket> batch_pkts,
                      uint32_t frame_id,
                      uint16_t stream_id,
                      uint8_t  batch_id,
                      bool     is_last_batch_of_frame,
                      std::vector<EwRlcRepairPacket>& out_repairs);

private:
    struct StoredSource {
        std::array<uint8_t, kEwRlcMaxCodeBytes> code_vec{};
        uint16_t code_len = 0u; // 2 + pkt.size
        bool     is_u0    = false;
    };

    void emit_window_parity(uint8_t gen_id,
                            EwWindowKind kind,
                            bool is_tail_flush,
                            uint8_t batch_id,
                            bool tally_on_air,
                            std::vector<EwRlcRepairPacket>& out_repairs);

    EwRlcConfig cfg_{};
    bool        has_frame_    = false;
    uint32_t    frame_id_     = 0u;
    uint16_t    stream_id_    = 0u;
    uint8_t     cur_gen_               = 0u;
    uint8_t     since_last_u0_         = 0u;
    uint8_t     since_last_u01_        = 0u;
    uint8_t     nonempty_batches_seen_ = 0u;
    uint8_t     next_parity_[kMaxFecGenerations]{};
    uint8_t     gen_cnt_[kMaxFecGenerations]{};
    std::vector<StoredSource> gens_[kMaxFecGenerations];
};

// Streaming Reduced Row-Echelon (RREF) Gauss-Jordan Erasure Decoder over GF(2^8) ( strictly intra-frame!):
class EwRlcDecoder {
public:
    EwRlcDecoder() = default;

    void reset_frame(uint32_t frame_id) noexcept;

    // Registers an intact `AlfPacket` (`U0` or `U1`) received off the wire and back-substitutes it into any active
    // pending parity equations, immediately cascading newly solved lost `AlfPacket`s into `out_recovered`!
    void observe_source_packet(const AlfPacket& pkt, std::vector<AlfPacket>& out_recovered);

    // Validates and ingests a wire `EwRlcRepairPacket` (`"FEC1"`), running incremental RREF Gauss-Jordan elimination
    // and appending any newly recovered bit-exact `AlfPacket`s (with exact `true_len` trimmed!) into `out_recovered`.
    bool ingest_repair_packet(std::span<const uint8_t> datagram, std::vector<AlfPacket>& out_recovered);

    size_t recovered_count() const noexcept { return recovered_cnt_; }

private:
    struct PivotRow {
        bool     active    = false;
        uint8_t  pivot_col = 0u;
        uint16_t code_len  = 0u;
        uint64_t nz_mask[3]{}; // 192-bit bitmap of non-zero unknown columns in `coeff` (`O(e)` RREF!)
        std::array<uint8_t, kCauchyMaxSrc>      coeff{};
        std::array<uint8_t, kEwRlcMaxCodeBytes> rhs{};
    };

    struct GenState {
        uint64_t known_mask[3]{};        // 192-bit bitmap of known source columns (`0-ns` repair skip when `(col_mask & ~known) == 0`!)
        uint64_t active_pivot_mask[3]{}; // 192-bit bitmap of active RREF pivot columns (`O(1)` skip when 0 pending erasures!)
        std::array<int8_t, kCauchyMaxSrc>                                   pivot_slot{}; // -1 or index in [0..kCauchyMaxParity-1]
        std::array<uint16_t, kCauchyMaxSrc>                                 known_code_len{};
        std::array<std::array<uint8_t, kEwRlcMaxCodeBytes>, kCauchyMaxSrc>  known_vec{};
        std::array<PivotRow, kCauchyMaxParity>                              pool{};
    };

    int  alloc_pivot_slot(GenState& gs) noexcept;
    void insert_reduced_row(GenState& gs, PivotRow& row);
    void try_extract_solved(uint8_t gen_id, std::vector<AlfPacket>& out_recovered);

    bool     has_frame_     = false;
    uint32_t frame_id_      = 0u;
    size_t   recovered_cnt_ = 0u;
    std::vector<GenState> gens_{kMaxFecGenerations};
};

} // namespace ullc
