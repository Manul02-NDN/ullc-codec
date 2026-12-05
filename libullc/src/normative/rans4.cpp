#include "ullc/rans4.hpp"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace ullc {

namespace {

constexpr uint32_t kRansScaleBits = 10u;
constexpr uint32_t kRansScale     = 1u << kRansScaleBits; // 1024 (fits 32 models x 1024B = 32 KB in L1D!)
constexpr uint32_t kRansL         = 1u << 14u;            // 16384 (state < 2^30 => pure 64-bit rcp42 exact for all freq 1..1024!)
constexpr uint32_t kScaleBins     = 8u;                   // 8 geometric scale bins
constexpr uint32_t kNumModels     = kScaleBins * 4u;      // 32 models (8 scale bins x 4 neighbor contexts)
constexpr uint32_t kAlphabetSize  = 33u;                  // 0..31 + escape symbol 32

inline uint32_t clz_u32_nonzero(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse(&idx, x);
    return 31u - static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_clz(x));
#endif
}

inline uint32_t ctz_u32_nonzero(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

inline uint32_t popcnt_u32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

inline uint32_t msb_u32(uint32_t x) noexcept {
    return (x == 0u) ? 0u : (31u - clz_u32_nonzero(x));
}

// Exact Granlund-Montgomery unsigned 32-bit reciprocal divider for d in [1..4096] (zero udiv instructions!)
struct FastDivU32 {
    uint32_t mul   = 0u;
    uint8_t  sh1   = 0u;
    uint8_t  sh2   = 0u;
    uint16_t d_val = 1u;

    constexpr void init(uint16_t d) noexcept {
        d_val = d;
        if (d <= 1u) {
            mul = 0u; sh1 = 0u; sh2 = 0u;
            return;
        }
        uint8_t l = 0u;
        while ((1u << l) < static_cast<uint32_t>(d)) {
            ++l;
        }
        const uint64_t m = ((1ull << (32u + l)) + static_cast<uint64_t>(d) - 1ull) / static_cast<uint64_t>(d);
        mul = static_cast<uint32_t>(m - (1ull << 32u));
        sh1 = (l > 1u) ? 1u : l;
        sh2 = (l > 1u) ? static_cast<uint8_t>(l - 1u) : 0u;
    }

    constexpr uint32_t div(uint32_t x) const noexcept {
        if (d_val == 1u) return x;
        const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(x) * static_cast<uint64_t>(mul)) >> 32u);
        return (t + ((x - t) >> sh1)) >> sh2;
    }
};

struct alignas(16) RansEncSym {
    uint64_t rcp42 = 0ull; // Exact 42-bit reciprocal: (uint64_t(state) * rcp42) >> 42 == state / freq for all freq in [1..1024]!
    uint16_t freq  = 1u;
    uint16_t cum   = 0u;
    uint32_t pad   = 0u;
};

// Cache-split deterministic 32-model rANS ROM (0 floating-point instructions!):
//  - enc_models: 32 x 33 x 16 B = 16.9 KB (100% L1D-resident, 16B power-of-2 indexing!)
//  - dec_info  : 32 x 33 x  4 B =  4.2 KB (100% L1D-resident)
//  - slot2sym  : 32 x 1024 B    = 32.0 KB (100% L1D-resident on Cortex-X1/A78 & Apple Silicon!)
struct NormativeRansRom {
    RansEncSym enc_models[kNumModels][kAlphabetSize]{};
    uint32_t   dec_info[kNumModels][kAlphabetSize]{}; // low 16 = freq, high 16 = cum_freq
    uint8_t    slot2sym[kNumModels][kRansScale]{};

    NormativeRansRom() noexcept {
        static constexpr uint32_t kBaseMeanQ10[kScaleBins] = {
            42u, 96u, 192u, 384u, 768u, 1536u, 3072u, 6144u
        };
        static constexpr uint32_t kCtxMulQ10[4] = {563u, 973u, 1485u, 2253u}; // {0.55, 0.95, 1.45, 2.20} * 1024
        for (uint32_t s = 0u; s < kScaleBins; ++s) {
            const uint32_t base_q10 = kBaseMeanQ10[s];
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t mu_q10 = static_cast<uint32_t>(
                    (static_cast<uint64_t>(base_q10) * static_cast<uint64_t>(kCtxMulQ10[c]) + 512ull) >> 10u);
                uint32_t theta_q16 = static_cast<uint32_t>(
                    (static_cast<uint64_t>(mu_q10) << 16u) / static_cast<uint64_t>(1024u + mu_q10));
                if (theta_q16 < 196u)   theta_q16 = 196u;   // 0.003
                if (theta_q16 > 62915u) theta_q16 = 62915u; // 0.960

                uint32_t raw_q24[kAlphabetSize]{};
                uint32_t p_cur_q24 = (65536u - theta_q16) << 8u;
                uint32_t sum_q24   = 0u;
                for (uint32_t a = 0u; a < 32u; ++a) {
                    raw_q24[a] = p_cur_q24;
                    sum_q24 += p_cur_q24;
                    p_cur_q24 = static_cast<uint32_t>(
                        (static_cast<uint64_t>(p_cur_q24) * static_cast<uint64_t>(theta_q16) + 32768ull) >> 16u);
                }
                raw_q24[32] = (sum_q24 < (1u << 24u)) ? ((1u << 24u) - sum_q24) : 1u;

                uint16_t freq[kAlphabetSize]{};
                int32_t  sum_f   = 0;
                uint32_t max_idx = 0u;
                for (uint32_t a = 0u; a < kAlphabetSize; ++a) {
                    const uint32_t f_est = (raw_q24[a] + 8192u) >> 14u; // Q24 -> Q10 (sum 1024)
                    freq[a] = static_cast<uint16_t>((f_est < 1u) ? 1u : f_est);
                    sum_f += static_cast<int32_t>(freq[a]);
                    if (freq[a] > freq[max_idx]) max_idx = a;
                }
                freq[max_idx] = static_cast<uint16_t>(static_cast<int32_t>(freq[max_idx]) + (static_cast<int32_t>(kRansScale) - sum_f));

                const uint32_t mid = (s << 2u) | c;
                uint16_t cum = 0u;
                for (uint32_t a = 0u; a < kAlphabetSize; ++a) {
                    const uint16_t f = freq[a];
                    dec_info[mid][a] = static_cast<uint32_t>(f) | (static_cast<uint32_t>(cum) << 16u);
                    const uint64_t rcp42 = ((1ull << 42u) + static_cast<uint64_t>(f) - 1ull) / static_cast<uint64_t>(f);
                    enc_models[mid][a] = RansEncSym{rcp42, f, cum, 0u};
                    for (uint16_t k = 0u; k < f; ++k) {
                        slot2sym[mid][cum + k] = static_cast<uint8_t>(a);
                    }
                    cum = static_cast<uint16_t>(cum + f);
                }
            }
        }
    }
};

const NormativeRansRom& rans_rom() noexcept {
    static const NormativeRansRom kRom{};
    return kRom;
}

// 32-bit word-accelerated FNV-1a-style deterministic integrity digest (4x faster than byte-serial FNV-1a)
inline uint32_t fnv1a_32(const uint8_t* data, size_t len, uint32_t hash = 0x811C9DC5u) noexcept {
    size_t i = 0u;
    for (; i + 4u <= len; i += 4u) {
        const uint32_t w = static_cast<uint32_t>(data[i + 0u])
                         | (static_cast<uint32_t>(data[i + 1u]) << 8u)
                         | (static_cast<uint32_t>(data[i + 2u]) << 16u)
                         | (static_cast<uint32_t>(data[i + 3u]) << 24u);
        hash ^= w;
        hash *= 0x01000193u;
        hash ^= (hash >> 15u);
    }
    for (; i < len; ++i) {
        hash ^= static_cast<uint32_t>(data[i]);
        hash *= 0x01000193u;
    }
    return hash;
}

inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8u)
         | (static_cast<uint32_t>(p[2]) << 16u)
         | (static_cast<uint32_t>(p[3]) << 24u);
}

// Fast 64-bit MSB-first forward bit writer
struct BitWriter {
    uint8_t* dst     = nullptr;
    size_t   cap     = 0u;
    size_t   pos     = 0u;
    uint64_t bit_buf = 0ull;
    uint32_t bit_cnt = 0u;
    bool     overflow = false;

    void init(uint8_t* buf, size_t capacity) noexcept {
        dst = buf; cap = capacity; pos = 0u; bit_buf = 0ull; bit_cnt = 0u; overflow = false;
    }

    inline void flush32() noexcept {
        if (bit_cnt >= 32u) {
            if (pos + 4u > cap) { overflow = true; bit_cnt -= 32u; return; }
            const uint32_t w = static_cast<uint32_t>(bit_buf >> (bit_cnt - 32u));
            dst[pos + 0u] = static_cast<uint8_t>(w >> 24u);
            dst[pos + 1u] = static_cast<uint8_t>(w >> 16u);
            dst[pos + 2u] = static_cast<uint8_t>(w >> 8u);
            dst[pos + 3u] = static_cast<uint8_t>(w);
            pos += 4u;
            bit_cnt -= 32u;
        }
    }

    inline void put_bits(uint32_t val, uint32_t nbits) noexcept {
        if (nbits == 0u) return;
        const uint64_t mask = (nbits == 32u) ? 0xFFFFFFFFull : ((1ull << nbits) - 1ull);
        bit_buf = (bit_buf << nbits) | (static_cast<uint64_t>(val) & mask);
        bit_cnt += nbits;
        flush32();
    }

    inline void put_ue(uint32_t v) noexcept {
        const uint32_t code = v + 1u;
        const uint32_t m = msb_u32(code);
        put_bits(0u, m);
        put_bits(code, m + 1u);
    }

    inline void put_se(int32_t v) noexcept {
        const uint32_t code_num = (v == 0) ? 0u
                                : ((v > 0) ? static_cast<uint32_t>(2 * v - 1) : static_cast<uint32_t>(-2 * v));
        put_ue(code_num);
    }

    size_t finish() noexcept {
        flush32();
        while (bit_cnt >= 8u) {
            if (pos >= cap) { overflow = true; return pos; }
            dst[pos++] = static_cast<uint8_t>((bit_buf >> (bit_cnt - 8u)) & 0xFFull);
            bit_cnt -= 8u;
        }
        if (bit_cnt > 0u) {
            if (pos >= cap) { overflow = true; return pos; }
            dst[pos++] = static_cast<uint8_t>((bit_buf << (8u - bit_cnt)) & 0xFFull);
            bit_cnt = 0u;
        }
        return pos;
    }
};

struct BitReader {
    const uint8_t* src = nullptr;
    size_t         len = 0u;
    size_t         pos = 0u;
    uint64_t       bit_buf = 0ull;
    uint32_t       bit_cnt = 0u;
    bool           bad = false;

    void init(const uint8_t* data, size_t size) noexcept {
        src = data; len = size; pos = 0u; bit_buf = 0ull; bit_cnt = 0u; bad = false;
        refill();
    }

    inline void refill() noexcept {
        while (bit_cnt <= 56u && pos < len) {
            bit_buf = (bit_buf << 8u) | static_cast<uint64_t>(src[pos++]);
            bit_cnt += 8u;
        }
    }

    inline uint32_t get_bits(uint32_t nbits) noexcept {
        if (nbits == 0u) return 0u;
        if (bit_cnt < nbits) refill();
        if (bit_cnt < nbits) { bad = true; return 0u; }
        bit_cnt -= nbits;
        const uint64_t mask = (nbits == 32u) ? 0xFFFFFFFFull : ((1ull << nbits) - 1ull);
        return static_cast<uint32_t>((bit_buf >> bit_cnt) & mask);
    }

    inline uint32_t get_bit() noexcept {
        if (bit_cnt == 0u) refill();
        if (bit_cnt == 0u) { bad = true; return 0u; }
        --bit_cnt;
        return static_cast<uint32_t>((bit_buf >> bit_cnt) & 1ull);
    }

    inline uint32_t get_ue() noexcept {
        uint32_t zeros = 0u;
        while (zeros < 24u && !bad) {
            if (get_bit() == 1u) break;
            ++zeros;
        }
        if (bad || zeros >= 24u) { bad = true; return 0u; }
        const uint32_t suffix = get_bits(zeros);
        return ((1u << zeros) | suffix) - 1u;
    }

    inline int32_t get_se() noexcept {
        const uint32_t cn = get_ue();
        if (cn == 0u) return 0;
        return ((cn & 1u) != 0u) ? static_cast<int32_t>((cn + 1u) >> 1u)
                                 : -static_cast<int32_t>(cn >> 1u);
    }
};

// NEON-accelerated scan of a 32-element int16_t group -> returns (sum_abs, max_abs)
inline void scan_group32_abs(const int16_t* q, uint32_t& out_sum, uint32_t& out_max) noexcept {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const int16x8_t v0 = vld1q_s16(q +  0);
    const int16x8_t v1 = vld1q_s16(q +  8);
    const int16x8_t v2 = vld1q_s16(q + 16);
    const int16x8_t v3 = vld1q_s16(q + 24);
    const int16x8_t any = vorrq_s16(vorrq_s16(v0, v1), vorrq_s16(v2, v3));
    if (vmaxvq_u16(vreinterpretq_u16_s16(any)) == 0u) {
        out_sum = 0u;
        out_max = 0u;
        return;
    }
    const uint16x8_t a0 = vreinterpretq_u16_s16(vqabsq_s16(v0));
    const uint16x8_t a1 = vreinterpretq_u16_s16(vqabsq_s16(v1));
    const uint16x8_t a2 = vreinterpretq_u16_s16(vqabsq_s16(v2));
    const uint16x8_t a3 = vreinterpretq_u16_s16(vqabsq_s16(v3));
    const uint16x8_t mx = vmaxq_u16(vmaxq_u16(a0, a1), vmaxq_u16(a2, a3));
    out_max = static_cast<uint32_t>(vmaxvq_u16(mx));
    const uint32x4_t s01 = vaddq_u32(vpaddlq_u16(a0), vpaddlq_u16(a1));
    const uint32x4_t s23 = vaddq_u32(vpaddlq_u16(a2), vpaddlq_u16(a3));
    out_sum = vaddvq_u32(vaddq_u32(s01, s23));
#else
    uint32_t sum_a = 0u, max_a = 0u;
    for (int i = 0; i < 32; ++i) {
        const int v = static_cast<int>(q[i]);
        const uint32_t a = static_cast<uint32_t>((v < 0) ? -v : v);
        sum_a += a;
        if (a > max_a) max_a = a;
    }
    out_sum = sum_a;
    out_max = max_a;
#endif
}

struct SbScanMeta {
    uint32_t nz_mask   = 0u;
    uint16_t est_bytes = 2u;
    uint32_t grp_sum[kGroupsPerSb]{};
    uint32_t grp_max[kGroupsPerSb]{};
};

struct PreparedRansGroup {
    const int16_t* src_q     = nullptr;
    uint32_t       sign_bits = 0u;
    uint8_t        n_signs   = 0u;
    uint8_t        has_esc   = 0u;
    uint8_t        model_id[32];
    uint8_t        sym[32];
};

// Branchless NEON / scalar preparation of a 32-coeff 8x4 rANS group:
// clamps magnitudes to [0..32], evaluates exact causal context min(msb(1 + left + top), 3),
// and packs non-zero sign bits into a single uint32_t word!
inline void prepare_rans_group_32(const int16_t* qg, uint32_t s_bin, uint32_t grp_max, PreparedRansGroup& pg) noexcept {
    pg.src_q   = qg;
    pg.has_esc = static_cast<uint8_t>(grp_max >= 32u);
    const uint8_t base_mid = static_cast<uint8_t>(s_bin << 2u);
    uint32_t nz_mask32  = 0u;
    uint32_t neg_mask32 = 0u;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    static const uint8_t kBitWeights[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t  bw8   = vld1_u8(kBitWeights);
    const uint16x8_t cap32 = vdupq_n_u16(32u);
    const uint8x8_t  zero8 = vdup_n_u8(0u);
    const uint8x8_t  one8  = vdup_n_u8(1u);
    const uint8x8_t  th2   = vdup_n_u8(2u);
    const uint8x8_t  th4   = vdup_n_u8(4u);
    const uint8x8_t  th8   = vdup_n_u8(8u);
    const uint8x8_t  bvec  = vdup_n_u8(base_mid);
    uint8x8_t prev_sc = zero8;
    for (int r = 0; r < 4; ++r) {
        const int16x8_t  v   = vld1q_s16(qg + r * 8);
        const uint16x8_t a16 = vreinterpretq_u16_s16(vqabsq_s16(v));
        const uint8x8_t  sc  = vmovn_u16(vminq_u16(a16, cap32));
        vst1_u8(pg.sym + r * 8, sc);

        const uint8_t r_nz  = vaddv_u8(vand_u8(vtst_u8(sc, sc), bw8));
        const uint8_t r_neg = vaddv_u8(vand_u8(vmovn_u16(vcltzq_s16(v)), bw8));
        nz_mask32  |= (static_cast<uint32_t>(r_nz)  << (r * 8));
        neg_mask32 |= (static_cast<uint32_t>(r_neg) << (r * 8));

        const uint8x8_t left = vext_u8(zero8, sc, 7);
        const uint8x8_t x    = vadd_u8(vadd_u8(one8, left), prev_sc);
        uint8x8_t mid = vsub_u8(bvec, vcge_u8(x, th2));
        mid = vsub_u8(mid, vcge_u8(x, th4));
        mid = vsub_u8(mid, vcge_u8(x, th8));
        vst1_u8(pg.model_id + r * 8, mid);
        prev_sc = sc;
    }
#else
    uint32_t sym_clamped[32];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 8; ++c) {
            const int idx = r * 8 + c;
            const int v   = static_cast<int>(qg[idx]);
            const uint32_t a  = static_cast<uint32_t>((v < 0) ? -v : v);
            const uint32_t sc = (a < 32u) ? a : 32u;
            sym_clamped[idx] = sc;
            if (sc != 0u) {
                nz_mask32 |= (1u << idx);
                if (v < 0) neg_mask32 |= (1u << idx);
            }
            const uint32_t left = (c > 0) ? sym_clamped[idx - 1] : 0u;
            const uint32_t top  = (r > 0) ? sym_clamped[idx - 8] : 0u;
            const uint32_t ctx  = std::min<uint32_t>(msb_u32(1u + left + top), 3u);
            pg.model_id[idx] = static_cast<uint8_t>(base_mid | static_cast<uint8_t>(ctx));
            pg.sym[idx]      = static_cast<uint8_t>(sc);
        }
    }
#endif
    // Pack non-zero sign bits MSB-first so a single `bw.put_bits(sign_bits, n_signs)` emits them in index order!
    uint32_t m = nz_mask32;
    uint32_t signs = 0u;
    uint32_t cnt   = 0u;
    while (m != 0u) {
        const uint32_t idx = ctz_u32_nonzero(m);
        m &= (m - 1u);
        signs = (signs << 1u) | ((neg_mask32 >> idx) & 1u);
        ++cnt;
    }
    pg.sign_bits = signs;
    pg.n_signs   = static_cast<uint8_t>(cnt);
}

// 100% branchless rANS symbol encoder (pure 64-bit rcp42 multiply-shift + CSEL renormalization!)
inline uint32_t rans_step_div(uint32_t s, const RansEncSym& es) noexcept {
    const uint32_t freq = static_cast<uint32_t>(es.freq);
    const uint32_t q    = static_cast<uint32_t>((static_cast<uint64_t>(s) * es.rcp42) >> 42u);
    return (q << kRansScaleBits) + (s - q * freq) + static_cast<uint32_t>(es.cum);
}

inline void rans_put_sym_fast(uint32_t& state, const RansEncSym& es,
                              uint16_t* rev_words, size_t& rev_pos) noexcept {
    const uint32_t x_max  = static_cast<uint32_t>(es.freq) << 20u; // ((16384 >> 10) << 16) * freq
    const uint32_t renorm = static_cast<uint32_t>(state >= x_max);
    rev_words[rev_pos]    = static_cast<uint16_t>(state & 0xFFFFu);
    rev_pos              += renorm;
    state                 = rans_step_div(renorm ? (state >> 16u) : state, es);
}

// Attempts to encode `slice` [0..slice.size()-1] into a single <= 1200-byte ALF packet.
// Returns true if it fits within `kAlfMaxPayloadBytes` (1168 B), false on overflow so caller shrinks slice!
bool try_encode_single_alf_packet(
    std::span<const QuantizedSuperblock> slice,
    std::span<const SbScanMeta> slice_meta,
    uint32_t frame_id,
    uint8_t  batch_id,
    uint16_t sb_start,
    uint16_t frame_delta_q4,
    int16_t  eff_y_clean,
    uint8_t  flags,
    uint8_t  bit_depth,
    PreparedRansGroup* grp_scratch,
    size_t grp_scratch_cap,
    AlfPacket& out_pkt) noexcept
{
    const NormativeRansRom& rom = rans_rom();
    uint8_t fwd_buf[kAlfMaxPayloadBytes];
    BitWriter bw{};
    bw.init(fwd_buf, kAlfMaxPayloadBytes);

    size_t n_grp = 0u;
    const uint32_t bypass_thresh = 1u << (static_cast<uint32_t>(bit_depth) + 2u);

    for (size_t sbi = 0; sbi < slice.size(); ++sbi) {
        const QuantizedSuperblock& sb = slice[sbi];
        const SbScanMeta& meta        = slice_meta[sbi];
        const uint32_t nz_mask        = meta.nz_mask;

        bw.put_bits(sb.is_intra ? 1u : 0u, 1u);
        if (!sb.is_intra) {
            bw.put_bits(sb.ref_slot & 7u, 3u);
            const bool zero_mvd = (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
                                   sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0);
            bw.put_bits(zero_mvd ? 1u : 0u, 1u);
            if (zero_mvd) {
                // Gate M3 Audit Fix: `sb_skip` is coded CONDITIONALLY inside `ZeroMVD == 1` ONLY!
                // Zero extra overhead bits on active textured motion (`ZeroMVD == 0`)!
                const bool sb_skip = (nz_mask == 0u);
                bw.put_bits(sb_skip ? 1u : 0u, 1u);
                if (sb_skip) {
                    if (bw.overflow) return false;
                    continue;
                }
            } else {
                for (int m = 0; m < 4; ++m) {
                    const int16_t d = sb.mv_diff_qpel[m];
                    bw.put_bits((d == 0) ? 1u : 0u, 1u);
                    if (d != 0) bw.put_se(static_cast<int32_t>(d));
                }
            }
        }

        // Emit 3-tier hierarchical nonzero flags: Y_any (1b), UV_any (1b), then group masks
        const uint32_t y_mask  = nz_mask & 0xFFFFu;
        const uint32_t uv_mask = (nz_mask >> 16u) & 0xFFu;
        bw.put_bits((y_mask  != 0u) ? 1u : 0u, 1u);
        bw.put_bits((uv_mask != 0u) ? 1u : 0u, 1u);
        if (y_mask  != 0u) bw.put_bits(y_mask,  16u);
        if (uv_mask != 0u) bw.put_bits(uv_mask,  8u);

        for (uint32_t g = 0u; g < static_cast<uint32_t>(kGroupsPerSb); ++g) {
            if (((nz_mask >> g) & 1u) == 0u) continue;
            const int16_t* qg = &sb.q[g * 32u];
            const bool bypass = (meta.grp_max[g] >= bypass_thresh) || (meta.grp_sum[g] > 2048u);
            if (bypass) {
                bw.put_bits(1u, 1u); // bypass = 1
                const uint32_t w = msb_u32(meta.grp_max[g]) + 1u; // 1..15
                bw.put_bits(w - 1u, 4u);
                for (int i = 0; i < 32; ++i) {
                    const int v = static_cast<int>(qg[i]);
                    const uint32_t a = static_cast<uint32_t>((v < 0) ? -v : v);
                    bw.put_bits(a, w);
                    if (a != 0u) bw.put_bits((v < 0) ? 1u : 0u, 1u);
                }
            } else {
                if (n_grp >= grp_scratch_cap) return false;
                bw.put_bits(0u, 1u); // bypass = 0 -> 4-way rANS group!
                const uint32_t s_bin = std::min<uint32_t>(msb_u32((meta.grp_sum[g] + 1u) >> 1u), kScaleBins - 1u);
                bw.put_bits(s_bin, 3u);
                prepare_rans_group_32(qg, s_bin, meta.grp_max[g], grp_scratch[n_grp++]);
            }
            if (bw.overflow) return false;
        }
    }

    // Phase 1b: emit group-packed non-zero sign bits (1 call per group!) + rare escape suffixes (a >= 32)
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const PreparedRansGroup& pg = grp_scratch[gi];
        bw.put_bits(pg.sign_bits, pg.n_signs);
        if (pg.has_esc) {
            const int16_t* qg = pg.src_q;
            for (int i = 0; i < 32; ++i) {
                if (pg.sym[i] == 32u) {
                    const int v = static_cast<int>(qg[i]);
                    bw.put_ue(static_cast<uint32_t>((v < 0) ? -v : v) - 32u);
                }
            }
        }
        if (bw.overflow) return false;
    }

    const size_t fwd_bytes = bw.finish();
    if (bw.overflow || fwd_bytes > kAlfMaxPayloadBytes) return false;

    // Encode all `grp_scratch` groups in 4-way group-interleaved branchless rANS (`grp_k` -> state `grp_k & 3`)
    static constexpr size_t kMaxRansWords = kAlfMaxPayloadBytes / 2u;
    uint16_t rev_words[kMaxRansWords + 136u];
    size_t   rev_pos   = 0u;
    uint32_t states[4] = {kRansL, kRansL, kRansL, kRansL};

    // Reverse order of groups AND reverse order of elements (i = 31 down to 0) so forward decoder pops 0..31!
    const size_t rem = n_grp & 3u;
    if (rem != 0u) {
        const size_t base = n_grp - rem;
        for (int i = 31; i >= 0; --i) {
            for (int lane = static_cast<int>(rem) - 1; lane >= 0; --lane) {
                const PreparedRansGroup& pg = grp_scratch[base + static_cast<size_t>(lane)];
                rans_put_sym_fast(states[lane], rom.enc_models[pg.model_id[i]][pg.sym[i]], rev_words, rev_pos);
            }
        }
        if (rev_pos > kMaxRansWords) return false;
    }
    for (size_t blk4 = n_grp - rem; blk4 >= 4u; blk4 -= 4u) {
        const size_t base = blk4 - 4u;
        const PreparedRansGroup& g0 = grp_scratch[base + 0u];
        const PreparedRansGroup& g1 = grp_scratch[base + 1u];
        const PreparedRansGroup& g2 = grp_scratch[base + 2u];
        const PreparedRansGroup& g3 = grp_scratch[base + 3u];
        for (int i = 31; i >= 0; --i) {
            // True 4-wide superscalar prefix-sum renormalization (zero cross-lane dependency on rev_pos!)
            const RansEncSym& e3 = rom.enc_models[g3.model_id[i]][g3.sym[i]];
            const RansEncSym& e2 = rom.enc_models[g2.model_id[i]][g2.sym[i]];
            const RansEncSym& e1 = rom.enc_models[g1.model_id[i]][g1.sym[i]];
            const RansEncSym& e0 = rom.enc_models[g0.model_id[i]][g0.sym[i]];

            const uint32_t r3 = static_cast<uint32_t>(states[3] >= (static_cast<uint32_t>(e3.freq) << 20u));
            const uint32_t r2 = static_cast<uint32_t>(states[2] >= (static_cast<uint32_t>(e2.freq) << 20u));
            const uint32_t r1 = static_cast<uint32_t>(states[1] >= (static_cast<uint32_t>(e1.freq) << 20u));
            const uint32_t r0 = static_cast<uint32_t>(states[0] >= (static_cast<uint32_t>(e0.freq) << 20u));

            rev_words[rev_pos]                = static_cast<uint16_t>(states[3]);
            rev_words[rev_pos + r3]           = static_cast<uint16_t>(states[2]);
            rev_words[rev_pos + r3 + r2]      = static_cast<uint16_t>(states[1]);
            rev_words[rev_pos + r3 + r2 + r1] = static_cast<uint16_t>(states[0]);
            rev_pos += (r3 + r2 + r1 + r0);

            states[3] = rans_step_div(r3 ? (states[3] >> 16u) : states[3], e3);
            states[2] = rans_step_div(r2 ? (states[2] >> 16u) : states[2], e2);
            states[1] = rans_step_div(r1 ? (states[1] >> 16u) : states[1], e1);
            states[0] = rans_step_div(r0 ? (states[0] >> 16u) : states[0], e0);
        }
        if (rev_pos > kMaxRansWords) return false;
    }

    const size_t rans_state_bytes = (n_grp > 0u) ? 16u : 0u;
    const size_t rans_word_bytes  = rev_pos * 2u;
    const size_t total_payload    = fwd_bytes + rans_state_bytes + rans_word_bytes;
    if (total_payload > kAlfMaxPayloadBytes) return false;

    uint8_t* pkt_ptr = out_pkt.bytes.data();
    uint8_t* pay_ptr = pkt_ptr + kAlfHeaderBytes;
    if (fwd_bytes > 0u) {
        std::memcpy(pay_ptr, fwd_buf, fwd_bytes);
    }
    if (n_grp > 0u) {
        uint8_t* st_ptr = pay_ptr + fwd_bytes;
        for (size_t l = 0; l < 4u; ++l) {
            write_u32_le(st_ptr + l * 4u, states[l]);
        }
        uint8_t* w_dst = st_ptr + 16u;
        for (size_t k = 0; k < rev_pos; ++k) {
            write_u16_le(w_dst + k * 2u, rev_words[rev_pos - 1u - k]);
        }
    }

    // Serialize 32-byte ALF header (explicit little-endian byte packing)
    write_u32_le(pkt_ptr +  0u, kAlfMagicVer);
    write_u32_le(pkt_ptr +  4u, frame_id);
    write_u16_le(pkt_ptr +  8u, sb_start);
    write_u16_le(pkt_ptr + 10u, static_cast<uint16_t>(slice.size()));
    write_u16_le(pkt_ptr + 12u, frame_delta_q4);
    write_u16_le(pkt_ptr + 14u, static_cast<uint16_t>(eff_y_clean));
    pkt_ptr[16] = batch_id;
    pkt_ptr[17] = 0u; // patched once total packets in batch are known
    pkt_ptr[18] = 0u;
    pkt_ptr[19] = flags;
    write_u16_le(pkt_ptr + 20u, static_cast<uint16_t>(fwd_bytes));
    write_u16_le(pkt_ptr + 22u, static_cast<uint16_t>(total_payload));
    write_u32_le(pkt_ptr + 24u, static_cast<uint32_t>(n_grp));
    write_u32_le(pkt_ptr + 28u, 0u);

    out_pkt.size = static_cast<uint16_t>(kAlfHeaderBytes + total_payload);
    return true;
}

} // namespace

void encode_batch_rans4_alf(
    std::span<const QuantizedSuperblock> batch_sbs,
    uint32_t frame_id,
    uint8_t  batch_id,
    uint16_t sb_begin,
    uint16_t frame_delta_q4,
    int16_t  eff_y_clean,
    uint8_t  flags,
    uint8_t  bit_depth,
    std::vector<AlfPacket>& out_packets)
{
    if (batch_sbs.empty()) return;
    const size_t first_pkt_idx = out_packets.size();

    static constexpr size_t kMaxChunkSbs    = 512u;
    static constexpr size_t kMaxScratchGrps = 512u;
    SbScanMeta        sb_meta[kMaxChunkSbs];
    PreparedRansGroup grp_scratch[kMaxScratchGrps];

    for (size_t chunk_off = 0u; chunk_off < batch_sbs.size(); chunk_off += kMaxChunkSbs) {
        const size_t chunk_len = std::min<size_t>(kMaxChunkSbs, batch_sbs.size() - chunk_off);
        const auto   chunk_sbs = batch_sbs.subspan(chunk_off, chunk_len);

        // Single-pass NEON group scan cached on stack (zero heap allocations, zero redundant scans!)
        for (size_t i = 0; i < chunk_len; ++i) {
            SbScanMeta& m = sb_meta[i];
            m.nz_mask = 0u;
            uint32_t sum_tot = 0u, nz_grps = 0u;
            for (uint32_t g = 0u; g < static_cast<uint32_t>(kGroupsPerSb); ++g) {
                scan_group32_abs(&chunk_sbs[i].q[g * 32u], m.grp_sum[g], m.grp_max[g]);
                if (m.grp_sum[g] != 0u) {
                    m.nz_mask |= (1u << g);
                    sum_tot += m.grp_sum[g];
                    ++nz_grps;
                }
            }
            const uint32_t est = (nz_grps == 0u) ? 1u : (3u + nz_grps * 2u + ((sum_tot * 9u) >> 5u));
            m.est_bytes = static_cast<uint16_t>(std::min<uint32_t>(est, 1200u));
        }

        const std::span<const SbScanMeta> meta_span(sb_meta, chunk_len);
        size_t cur = 0u;
        while (cur < chunk_len) {
            size_t cnt = 1u;
            uint32_t acc_est = static_cast<uint32_t>(sb_meta[cur].est_bytes) + 18u; // +16B rANS states
            while (cur + cnt < chunk_len && acc_est + sb_meta[cur + cnt].est_bytes <= 900u) {
                acc_est += sb_meta[cur + cnt].est_bytes;
                ++cnt;
            }

            AlfPacket pkt{};
            while (true) {
                if (try_encode_single_alf_packet(
                        chunk_sbs.subspan(cur, cnt),
                        meta_span.subspan(cur, cnt),
                        frame_id, batch_id,
                        static_cast<uint16_t>(sb_begin + chunk_off + cur),
                        frame_delta_q4, eff_y_clean, flags, bit_depth,
                        grp_scratch, kMaxScratchGrps, pkt)) {
                    break;
                }
                if (cnt == 1u) {
                    break;
                }
                cnt = std::max<size_t>(1u, (cnt * 3u) >> 2u);
            }
            out_packets.push_back(pkt);
            cur += cnt;
        }
    }

    const uint8_t pkt_cnt = static_cast<uint8_t>(std::min<size_t>(255u, out_packets.size() - first_pkt_idx));
    for (size_t idx = first_pkt_idx; idx < out_packets.size(); ++idx) {
        AlfPacket& p = out_packets[idx];
        uint8_t* b   = p.bytes.data();
        b[17] = static_cast<uint8_t>(std::min<size_t>(255u, idx - first_pkt_idx));
        b[18] = pkt_cnt;
        const uint16_t pay_len = read_u16_le(b + 22u);
        uint32_t h = fnv1a_32(b, 28u);
        h = fnv1a_32(b + kAlfHeaderBytes, pay_len, h);
        write_u32_le(b + 28u, h);
    }
}

bool decode_alf_packet_rans4(
    std::span<const uint8_t> datagram,
    uint8_t bit_depth,
    std::span<QuantizedSuperblock> out_frame_sbs,
    ReferenceSlotBank* decoder_slot_bank,
    int slot_idx) noexcept
{
    if (datagram.size() < kAlfHeaderBytes || datagram.size() > kAlfMaxDatagramBytes) return false;
    const uint8_t* b = datagram.data();
    if (read_u32_le(b + 0u) != kAlfMagicVer) return false;

    const uint16_t sb_start   = read_u16_le(b +  8u);
    const uint16_t sb_count   = read_u16_le(b + 10u);
    const uint16_t fwd_bytes  = read_u16_le(b + 20u);
    const uint16_t pay_bytes  = read_u16_le(b + 22u);
    const uint32_t rans_grps  = read_u32_le(b + 24u);
    const uint32_t wire_fnv   = read_u32_le(b + 28u);

    if (sb_count == 0u || static_cast<size_t>(sb_start) + sb_count > out_frame_sbs.size()) return false;
    if (kAlfHeaderBytes + pay_bytes != datagram.size() || fwd_bytes > pay_bytes) return false;

    uint32_t calc_fnv = fnv1a_32(b, 28u);
    calc_fnv = fnv1a_32(b + kAlfHeaderBytes, pay_bytes, calc_fnv);
    if (calc_fnv != wire_fnv) return false;

    const uint8_t* pay_ptr = b + kAlfHeaderBytes;
    BitReader br{};
    br.init(pay_ptr, fwd_bytes);

    // Prepare 4-way rANS decoder state with stack guard padding for 100% branchless renormalization!
    uint32_t states[4]{};
    alignas(8) uint8_t w_buf[kAlfMaxPayloadBytes + 272u]{};
    const uint8_t* w_ptr      = w_buf;
    const uint8_t* w_real_end = w_buf;
    if (rans_grps > 0u) {
        if (fwd_bytes + 16u > pay_bytes || ((pay_bytes - fwd_bytes - 16u) & 1u) != 0u) return false;
        const uint8_t* st_ptr = pay_ptr + fwd_bytes;
        for (size_t l = 0; l < 4u; ++l) states[l] = read_u32_le(st_ptr + l * 4u);
        const size_t w_bytes = pay_bytes - fwd_bytes - 16u;
        if (w_bytes > 0u) std::memcpy(w_buf, st_ptr + 16u, w_bytes);
        w_real_end = w_buf + w_bytes;
    }

    // First pass over forward bitstream: decode SB headers, bypass groups, and record pointers to rANS groups
    // together with their `s_bin` so we can decode rANS groups in 4-way SIMD/ILP batches of 4!
    struct RansTarget {
        int16_t* dst_q;
        uint8_t  s_bin;
    };
    RansTarget targets[512];
    if (rans_grps > 512u) return false;
    uint32_t t_cnt = 0u;

    for (uint16_t sbi = 0u; sbi < sb_count; ++sbi) {
        QuantizedSuperblock& sb = out_frame_sbs[sb_start + sbi];
        sb.mv_diff_qpel[0] = 0; sb.mv_diff_qpel[1] = 0;
        sb.mv_diff_qpel[2] = 0; sb.mv_diff_qpel[3] = 0;
        sb.ref_slot = 0u;

        sb.is_intra = static_cast<uint8_t>(br.get_bit());
        if (!sb.is_intra) {
            sb.ref_slot = static_cast<uint8_t>(br.get_bits(3u));
            const bool zero_mvd = (br.get_bit() != 0u);
            if (zero_mvd) {
                const bool sb_skip = (br.get_bit() != 0u);
                if (sb_skip) {
                    std::memset(sb.q, 0, sizeof(sb.q));
                    continue;
                }
            } else {
                for (int m = 0; m < 4; ++m) {
                    const bool z = (br.get_bit() != 0u);
                    sb.mv_diff_qpel[m] = z ? int16_t(0) : static_cast<int16_t>(br.get_se());
                }
            }
        }

        const bool y_any  = (br.get_bit() != 0u);
        const bool uv_any = (br.get_bit() != 0u);
        const uint32_t y_mask  = y_any  ? br.get_bits(16u) : 0u;
        const uint32_t uv_mask = uv_any ? br.get_bits(8u)  : 0u;
        const uint32_t nz_mask = y_mask | (uv_mask << 16u);

        for (uint32_t g = 0u; g < static_cast<uint32_t>(kGroupsPerSb); ++g) {
            int16_t* qg = &sb.q[g * 32u];
            if (((nz_mask >> g) & 1u) == 0u) {
                std::memset(qg, 0, 32u * sizeof(int16_t));
                continue;
            }
            const bool bypass = (br.get_bit() != 0u);
            if (bypass) {
                const uint32_t w = br.get_bits(4u) + 1u;
                if (w > static_cast<uint32_t>(bit_depth) + 7u) return false;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t a = br.get_bits(w);
                    int v = static_cast<int>(a);
                    if (a != 0u && br.get_bit() != 0u) v = -v;
                    qg[i] = static_cast<int16_t>(v);
                }
            } else {
                const uint8_t s_bin = static_cast<uint8_t>(br.get_bits(3u));
                if (t_cnt >= rans_grps) return false;
                targets[t_cnt++] = {qg, s_bin};
            }
            if (br.bad) return false;
        }
    }
    if (t_cnt != rans_grps) return false;

    // Phase 2a: Pure uninterrupted 4-way group-interleaved branchless rANS magnitude decode!
    const NormativeRansRom& rom = rans_rom();
    auto pop_rans_fast = [&](uint32_t& st, uint8_t model_idx) noexcept -> uint8_t {
        const uint32_t slot   = st & (kRansScale - 1u);
        const uint8_t  sym    = rom.slot2sym[model_idx][slot];
        const uint32_t info   = rom.dec_info[model_idx][sym];
        st = (info & 0xFFFFu) * (st >> kRansScaleBits) + slot - (info >> 16u);
        const bool     renorm = (st < kRansL);
        const uint32_t r_st   = (st << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr));
        st    = renorm ? r_st : st;
        w_ptr += static_cast<size_t>(renorm) * 2u;
        return sym;
    };

    const uint32_t n_full4 = t_cnt & ~3u;
    for (uint32_t base = 0u; base < n_full4; base += 4u) {
        int16_t* d0 = targets[base + 0u].dst_q;
        int16_t* d1 = targets[base + 1u].dst_q;
        int16_t* d2 = targets[base + 2u].dst_q;
        int16_t* d3 = targets[base + 3u].dst_q;
        const uint8_t sb0 = static_cast<uint8_t>(targets[base + 0u].s_bin << 2u);
        const uint8_t sb1 = static_cast<uint8_t>(targets[base + 1u].s_bin << 2u);
        const uint8_t sb2 = static_cast<uint8_t>(targets[base + 2u].s_bin << 2u);
        const uint8_t sb3 = static_cast<uint8_t>(targets[base + 3u].s_bin << 2u);

        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int idx = r * 8 + c;
                const uint32_t x0 = 1u + ((c > 0) ? static_cast<uint32_t>(d0[idx - 1]) : 0u) + ((r > 0) ? static_cast<uint32_t>(d0[idx - 8]) : 0u);
                const uint32_t x1 = 1u + ((c > 0) ? static_cast<uint32_t>(d1[idx - 1]) : 0u) + ((r > 0) ? static_cast<uint32_t>(d1[idx - 8]) : 0u);
                const uint32_t x2 = 1u + ((c > 0) ? static_cast<uint32_t>(d2[idx - 1]) : 0u) + ((r > 0) ? static_cast<uint32_t>(d2[idx - 8]) : 0u);
                const uint32_t x3 = 1u + ((c > 0) ? static_cast<uint32_t>(d3[idx - 1]) : 0u) + ((r > 0) ? static_cast<uint32_t>(d3[idx - 8]) : 0u);

                const uint8_t m0 = static_cast<uint8_t>(sb0 | static_cast<uint8_t>((x0 >= 2u) + (x0 >= 4u) + (x0 >= 8u)));
                const uint8_t m1 = static_cast<uint8_t>(sb1 | static_cast<uint8_t>((x1 >= 2u) + (x1 >= 4u) + (x1 >= 8u)));
                const uint8_t m2 = static_cast<uint8_t>(sb2 | static_cast<uint8_t>((x2 >= 2u) + (x2 >= 4u) + (x2 >= 8u)));
                const uint8_t m3 = static_cast<uint8_t>(sb3 | static_cast<uint8_t>((x3 >= 2u) + (x3 >= 4u) + (x3 >= 8u)));

                // True 4-wide superscalar prefix-sum decode (zero cross-lane dependency on w_ptr!)
                const uint32_t sl0 = states[0] & (kRansScale - 1u);
                const uint32_t sl1 = states[1] & (kRansScale - 1u);
                const uint32_t sl2 = states[2] & (kRansScale - 1u);
                const uint32_t sl3 = states[3] & (kRansScale - 1u);

                const uint8_t sy0 = rom.slot2sym[m0][sl0];
                const uint8_t sy1 = rom.slot2sym[m1][sl1];
                const uint8_t sy2 = rom.slot2sym[m2][sl2];
                const uint8_t sy3 = rom.slot2sym[m3][sl3];

                const uint32_t in0 = rom.dec_info[m0][sy0];
                const uint32_t in1 = rom.dec_info[m1][sy1];
                const uint32_t in2 = rom.dec_info[m2][sy2];
                const uint32_t in3 = rom.dec_info[m3][sy3];

                uint32_t ns0 = (in0 & 0xFFFFu) * (states[0] >> kRansScaleBits) + sl0 - (in0 >> 16u);
                uint32_t ns1 = (in1 & 0xFFFFu) * (states[1] >> kRansScaleBits) + sl1 - (in1 >> 16u);
                uint32_t ns2 = (in2 & 0xFFFFu) * (states[2] >> kRansScaleBits) + sl2 - (in2 >> 16u);
                uint32_t ns3 = (in3 & 0xFFFFu) * (states[3] >> kRansScaleBits) + sl3 - (in3 >> 16u);

                const size_t r0 = static_cast<size_t>(ns0 < kRansL);
                const size_t r1 = static_cast<size_t>(ns1 < kRansL);
                const size_t r2 = static_cast<size_t>(ns2 < kRansL);
                const size_t r3 = static_cast<size_t>(ns3 < kRansL);

                states[0] = r0 ? ((ns0 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr)))                      : ns0;
                states[1] = r1 ? ((ns1 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr + r0 * 2u)))            : ns1;
                states[2] = r2 ? ((ns2 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr + (r0 + r1) * 2u)))     : ns2;
                states[3] = r3 ? ((ns3 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr + (r0 + r1 + r2) * 2u))): ns3;
                w_ptr += (r0 + r1 + r2 + r3) * 2u;

                d0[idx] = static_cast<int16_t>(sy0);
                d1[idx] = static_cast<int16_t>(sy1);
                d2[idx] = static_cast<int16_t>(sy2);
                d3[idx] = static_cast<int16_t>(sy3);
            }
        }
        if (w_ptr > w_real_end) return false;
    }

    const uint32_t rem = t_cnt - n_full4;
    if (rem != 0u) {
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int idx = r * 8 + c;
                for (uint32_t lane = 0u; lane < rem; ++lane) {
                    int16_t* dq = targets[n_full4 + lane].dst_q;
                    const uint32_t x   = 1u + ((c > 0) ? static_cast<uint32_t>(dq[idx - 1]) : 0u) + ((r > 0) ? static_cast<uint32_t>(dq[idx - 8]) : 0u);
                    const uint8_t  ctx = static_cast<uint8_t>((x >= 2u) + (x >= 4u) + (x >= 8u));
                    const uint8_t  mid = static_cast<uint8_t>((targets[n_full4 + lane].s_bin << 2u) | ctx);
                    dq[idx] = static_cast<int16_t>(pop_rans_fast(states[lane], mid));
                }
            }
        }
        if (w_ptr > w_real_end) return false;
    }

    // Verify all 4 rANS states unwound cleanly to kRansL and consumed exact word stream!
    if (rans_grps > 0u) {
        if (w_ptr != w_real_end) return false;
        if (states[0] != kRansL || states[1] != kRansL || states[2] != kRansL || states[3] != kRansL) return false;
    }

    // Phase 2b: Group-packed sign bits (1 BitReader call per 32-coeff group!) + rare escape suffixes
    const int32_t max_coeff = (1 << (static_cast<int>(bit_depth) + 7)) - 1;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    static const uint8_t kBitWeights[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    const uint8x8_t bw8 = vld1_u8(kBitWeights);
#endif
    for (uint32_t gi = 0u; gi < t_cnt; ++gi) {
        int16_t* dq = targets[gi].dst_q;
        uint32_t nz_mask32 = 0u;
        bool     has_esc   = false;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const uint8x8_t s0 = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(dq +  0)));
        const uint8x8_t s1 = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(dq +  8)));
        const uint8x8_t s2 = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(dq + 16)));
        const uint8x8_t s3 = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(dq + 24)));
        const uint8x16_t s01 = vcombine_u8(s0, s1);
        const uint8x16_t s23 = vcombine_u8(s2, s3);
        has_esc = (vmaxvq_u8(vmaxq_u8(s01, s23)) >= 32u);
        nz_mask32 = static_cast<uint32_t>(vaddv_u8(vand_u8(vtst_u8(s0, s0), bw8)))
                  | (static_cast<uint32_t>(vaddv_u8(vand_u8(vtst_u8(s1, s1), bw8))) << 8u)
                  | (static_cast<uint32_t>(vaddv_u8(vand_u8(vtst_u8(s2, s2), bw8))) << 16u)
                  | (static_cast<uint32_t>(vaddv_u8(vand_u8(vtst_u8(s3, s3), bw8))) << 24u);
#else
        for (int i = 0; i < 32; ++i) {
            if (dq[i] != 0) {
                nz_mask32 |= (1u << i);
                if (dq[i] >= 32) has_esc = true;
            }
        }
#endif
        const uint32_t cnt   = popcnt_u32(nz_mask32);
        const uint32_t signs = br.get_bits(cnt);
        if (has_esc) {
            for (int i = 0; i < 32; ++i) {
                if (dq[i] == 32) {
                    const int32_t mag = 32 + static_cast<int32_t>(br.get_ue());
                    if (mag > max_coeff) return false;
                    dq[i] = static_cast<int16_t>(mag);
                }
            }
        }
        uint32_t m     = nz_mask32;
        uint32_t rem_k = cnt;
        while (m != 0u) {
            const uint32_t idx = ctz_u32_nonzero(m);
            m &= (m - 1u);
            --rem_k;
            const uint32_t is_neg = (signs >> rem_k) & 1u;
            const int32_t  mag    = static_cast<int32_t>(dq[idx]);
            dq[idx] = static_cast<int16_t>(is_neg ? -mag : mag);
        }
        if (br.bad) return false;
    }

    if (decoder_slot_bank) {
        for (uint16_t sbi = 0u; sbi < sb_count; ++sbi) {
            decoder_slot_bank->set_state_direct(slot_idx, static_cast<int>(sb_start + sbi), SuperblockCleanState::CleanConfirmed);
        }
    }
    return true;
}

} // namespace ullc
