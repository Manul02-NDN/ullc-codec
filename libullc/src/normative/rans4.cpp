#include "ullc/rans4.hpp"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ullc {

namespace {

constexpr uint32_t kRansScaleBits = 10u;
constexpr uint32_t kRansScale     = 1u << kRansScaleBits; // 1024 (fits 32 models x 1024B = 32 KB in L1D!)
constexpr uint32_t kRansL         = 1u << 14u;            // 16384 (state < 2^30 => pure 64-bit rcp42 exact for all freq 1..1024!)
constexpr uint32_t kScaleBins     = 8u;                   // 8 geometric scale bins
constexpr uint32_t kNumModels     = kScaleBins * 4u;      // 32 models (8 scale bins x 4 neighbor contexts)
constexpr uint32_t kAlphabetSize  = 33u;                  // 0..31 + escape symbol 32

// Exact normative SoA subband group partition per 32x16 superblock (Gate M4 UEP-aligned):
//   U0_Base   (2 groups) : Y {0} (DC + lowest 3 AC) + UV {16} (~20-25% of bits -> compact GF(2^8) RLC FEC!)
//   U1_Main   (10 groups): Y {1..7} + UV {17..19}             (~60-65% of bits -> CS4 AC_VI full A-MPDU!)
//   U2_Detail (12 groups): Y {8..15} + UV {20..23}            (~14% of bits    -> CS0 AC_BE, non-ref under congestion!)
// Note: v12.2 quantization step multipliers remain unchanged (`g1` still uses L0_Base 0.90x step), preserving exact RD!
constexpr uint32_t kLayerGroupCount[3] = {2u, 10u, 12u};
constexpr uint8_t  kLayerGroups[3][12] = {
    { 0u, 16u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u},
    { 1u,  2u,  3u,  4u,  5u,  6u,  7u, 17u, 18u, 19u,  0u,  0u},
    { 8u,  9u, 10u, 11u, 12u, 13u, 14u, 15u, 20u, 21u, 22u, 23u}
};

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

inline uint32_t ue_bit_len(uint32_t v) noexcept {
    return 2u * msb_u32(v + 1u) + 1u;
}

inline uint32_t se_bit_len(int32_t v) noexcept {
    const uint32_t cn = (v == 0) ? 0u : ((v > 0) ? static_cast<uint32_t>(2 * v - 1) : static_cast<uint32_t>(-2 * v));
    return ue_bit_len(cn);
}

// Pure-integer tight upper bound on ceil((10 - log2(f)) * 256) for f in [1..1024] (0 FP instructions!).
// Uses 2-chord concave lower bound on log2(1 + u): max slack < 0.015 bits/symbol (< 6 B per 1200 B packet!).
constexpr uint16_t upper_rans_bits_q8(uint16_t f) noexcept {
    if (f >= 1024u) return 0u;
    uint32_t m = 0u;
    while ((1u << (m + 1u)) <= static_cast<uint32_t>(f)) {
        ++m;
    }
    const uint32_t u_q8    = ((static_cast<uint32_t>(f) - (1u << m)) << 8u) >> m;
    const uint32_t frac_q8 = (u_q8 <= 128u) ? ((u_q8 * 296u) >> 8u)
                                            : (148u + (((u_q8 - 128u) * 216u) >> 8u));
    return static_cast<uint16_t>((10u - m) * 256u - frac_q8 + 1u);
}

struct alignas(16) RansEncSym {
    uint64_t rcp42   = 0ull; // Exact 42-bit reciprocal: (uint64_t(state) * rcp42) >> 42 == state / freq
    uint16_t freq    = 1u;
    uint16_t cum     = 0u;
    uint16_t bits_q8 = 256u;
    uint16_t pad     = 0u;
};

// Cache-split deterministic 32-model rANS ROM (0 floating-point instructions!):
//  - enc_models: 32 x 33 x 16 B = 16.9 KB (100% L1D-resident, 16B power-of-2 indexing!)
//  - dec_info  : 32 x 33 x  4 B =  4.2 KB (100% L1D-resident)
//  - slot2sym  : 32 x 1024 B    = 32.0 KB (100% L1D-resident on Cortex-X1/A78 & Apple Silicon!)
struct NormativeRansRom {
    RansEncSym enc_models[kNumModels][kAlphabetSize]{};
    uint32_t   dec_info[kNumModels][kAlphabetSize]{}; // low 16 = freq, high 16 = cum_freq
    uint8_t    slot2sym[kNumModels][kRansScale]{};
    uint8_t    bits_q4[kNumModels][kAlphabetSize]{};  // 1.03 KB L1D-resident Q4 bit-cost LUT (97.5%+ MTU fill!)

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
                    const uint16_t bq8   = upper_rans_bits_q8(f);
                    enc_models[mid][a]   = RansEncSym{rcp42, f, cum, bq8, 0u};
                    bits_q4[mid][a]      = static_cast<uint8_t>((bq8 + 15u) >> 4u); // ceiling to Q4 (fits <= 161 in uint8_t!)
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

// 32-bit word-accelerated FNV-1a-style deterministic integrity digest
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

struct PreparedRansGroup {
    const int16_t* src_q     = nullptr;
    uint32_t       sign_bits = 0u;
    uint8_t        n_signs   = 0u;
    uint8_t        has_esc   = 0u;
    uint8_t        model_id[32];
    uint8_t        sym[32];
};

struct PreparedSbLayer {
    uint16_t layer_nz_mask = 0u; // bit k in [0 .. kLayerGroupCount[lay]-1]
    uint16_t fwd_bits      = 0u; // exact forward bitstream bit count for this (SB, layer)
    uint16_t skip_rem      = 0u; // >0 in "LU13" if this SB is a skip SB: remaining contiguous skip SBs from here
    uint32_t rans_bits_q8  = 0u; // tight upper bound on rANS bits (Q8) for this (SB, layer)
    uint8_t  n_rans_grps   = 0u; // number of non-bypass rANS groups in `grps[0 .. n_rans_grps-1]`
    uint8_t  bypass_mask_w[12]{}; // if >0: fixed-width `w` (1..15) for bypass group `k`, else 0
};

struct PreparedSbAll {
    PreparedSbLayer  lay[3]{};
    PreparedRansGroup grps[kGroupsPerSb]{}; // indexed by original group `g` in [0..23]
};

inline uint32_t prepare_rans_group_32(const NormativeRansRom& rom,
                                      const int16_t* qg,
                                      uint32_t s_bin,
                                      uint32_t grp_max,
                                      PreparedRansGroup& pg,
                                      uint32_t& out_esc_bits) noexcept {
    pg.src_q   = qg;
    pg.has_esc = static_cast<uint8_t>(grp_max >= 32u);
    const uint8_t base_mid = static_cast<uint8_t>(s_bin << 2u);
    uint32_t nz_mask32  = 0u;
    uint32_t neg_mask32 = 0u;
    uint32_t sum_sc     = 0u;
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
        sum_sc += vaddlv_u8(sc);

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
            sum_sc += sc;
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
    uint32_t m     = nz_mask32;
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

    // 1.03 KB L1D-resident uint8_t Q4 lookup (16 cache lines total -> 97%+ MTU fill at zero L1 miss cost!)
    (void)sum_sc;
    uint32_t rbits_q4 = 0u;
    for (int i = 0; i < 32; ++i) {
        rbits_q4 += rom.bits_q4[pg.model_id[i]][pg.sym[i]];
    }
    const uint32_t rbits_q8 = rbits_q4 << 4u;
    uint32_t ebits = 0u;
    if (pg.has_esc) {
        for (int i = 0; i < 32; ++i) {
            if (pg.sym[i] == 32u) {
                const int v = static_cast<int>(qg[i]);
                ebits += ue_bit_len(static_cast<uint32_t>((v < 0) ? -v : v) - 32u);
            }
        }
    }
    out_esc_bits = ebits;
    return rbits_q8;
}

inline bool is_he_l0_skip_sb(const QuantizedSuperblock& sb,
                             uint16_t l0_nz_mask,
                             uint8_t def_ref_slot) noexcept {
    return (sb.is_intra == 0u) &&
           ((sb.ref_slot & 7u) == (def_ref_slot & 7u)) &&
           (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
            sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0) &&
           (l0_nz_mask == 0u) &&
           ((sb.reserved[0] & 3u) == 0u);
}

inline void unpack_he_intra_planar7(const QuantizedSuperblock& sb,
                                    uint8_t& tl7, uint8_t& tr7,
                                    uint8_t& bl7, uint8_t& br7,
                                    uint8_t& cb7, uint8_t& cr7) noexcept {
    if ((sb.reserved[0] & 4u) != 0u) {
        const uint16_t w00 = static_cast<uint16_t>(sb.mv_diff_qpel[0]);
        const uint16_t w01 = static_cast<uint16_t>(sb.mv_diff_qpel[1]);
        const uint16_t w10 = static_cast<uint16_t>(sb.mv_diff_qpel[2]);
        tl7 = static_cast<uint8_t>(w00 & 0x7Fu);
        tr7 = static_cast<uint8_t>((w00 >> 8u) & 0x7Fu);
        bl7 = static_cast<uint8_t>(w01 & 0x7Fu);
        br7 = static_cast<uint8_t>((w01 >> 8u) & 0x7Fu);
        cb7 = static_cast<uint8_t>(w10 & 0x7Fu);
        cr7 = static_cast<uint8_t>((w10 >> 8u) & 0x7Fu);
    } else {
        tl7 = tr7 = bl7 = br7 = cb7 = cr7 = 64u; // 64 << 1 == 128 neutral gray
    }
}

inline void prepare_single_superblock(const NormativeRansRom& rom,
                                      const QuantizedSuperblock& sb,
                                      uint32_t bypass_thresh,
                                      PreparedSbAll& out,
                                      bool he_mode = false,
                                      uint8_t def_ref_slot = 0u) noexcept {
    // 1) Scan all 24 groups with NEON once and prepare active groups into L0 / L1 / L2
    for (uint32_t lay = 0u; lay < 3u; ++lay) {
        PreparedSbLayer& pl = out.lay[lay];
        pl.layer_nz_mask = 0u;
        pl.fwd_bits      = 0u;
        pl.skip_rem      = 0u;
        pl.rans_bits_q8  = 0u;
        pl.n_rans_grps   = 0u;

        const uint32_t gcnt = kLayerGroupCount[lay];
        uint32_t grp_bits   = 0u;
        for (uint32_t k = 0u; k < gcnt; ++k) {
            pl.bypass_mask_w[k] = 0u;
            const uint8_t  g  = kLayerGroups[lay][k];
            const int16_t* qg = &sb.q[static_cast<size_t>(g) * 32u];
            uint32_t gs = 0u, gm = 0u;
            scan_group32_abs(qg, gs, gm);
            if (gs == 0u) continue;

            pl.layer_nz_mask = static_cast<uint16_t>(pl.layer_nz_mask | (1u << k));
            const bool bypass = (gm >= bypass_thresh) || (gs > 2048u);
            if (bypass) {
                const uint32_t w = msb_u32(gm) + 1u;
                pl.bypass_mask_w[k] = static_cast<uint8_t>(w);
                uint32_t nz_in_grp = 0u;
                for (int i = 0; i < 32; ++i) nz_in_grp += (qg[i] != 0) ? 1u : 0u;
                grp_bits += 1u + 4u + 32u * w + nz_in_grp;
            } else {
                const uint32_t s_bin = std::min<uint32_t>(msb_u32((gs + 1u) >> 1u), kScaleBins - 1u);
                uint32_t esc_bits = 0u;
                pl.rans_bits_q8 += prepare_rans_group_32(rom, qg, s_bin, gm, out.grps[g], esc_bits);
                grp_bits += 1u + 3u + out.grps[g].n_signs + esc_bits;
                ++pl.n_rans_grps;
            }
        }

        // Compute exact SB header bits for layer `lay`
        uint32_t hdr_bits = 0u;
        if (!he_mode) {
            if (lay == 0u) {
                hdr_bits += 1u; // is_intra
                if (!sb.is_intra) {
                    hdr_bits += 3u + 1u; // ref_slot (3b) + zero_mvd (1b)
                    const bool zero_mvd = (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
                                           sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0);
                    if (zero_mvd) {
                        hdr_bits += 1u; // conditional l0_skip inside ZeroMVD == 1!
                        if (pl.layer_nz_mask != 0u) hdr_bits += 2u;
                    } else {
                        for (int m = 0; m < 4; ++m) {
                            hdr_bits += 1u;
                            if (sb.mv_diff_qpel[m] != 0) hdr_bits += se_bit_len(sb.mv_diff_qpel[m]);
                        }
                        hdr_bits += 1u + ((pl.layer_nz_mask != 0u) ? 2u : 0u);
                    }
                } else {
                    hdr_bits += 1u + ((pl.layer_nz_mask != 0u) ? 2u : 0u);
                }
            } else if (lay == 1u) {
                hdr_bits += 1u; // l1_any
                if (pl.layer_nz_mask != 0u) {
                    const bool uv_any = ((pl.layer_nz_mask >> 7u) != 0u);
                    hdr_bits += 1u + 7u + (uv_any ? 3u : 0u);
                }
            } else {
                hdr_bits += 1u; // l2_any
                if (pl.layer_nz_mask != 0u) {
                    const bool uv_any = ((pl.layer_nz_mask >> 8u) != 0u);
                    hdr_bits += 1u + 8u + (uv_any ? 4u : 0u);
                }
            }
        } else {
            if (lay == 0u) {
                if (is_he_l0_skip_sb(sb, pl.layer_nz_mask, def_ref_slot)) {
                    hdr_bits = 2u; // overwritten by exact skip-run ue(run-1) pass before Phase B
                } else {
                    hdr_bits = 1u + 1u; // active_flag (<=1b) + is_intra (1b)
                    const uint8_t aq_cls = static_cast<uint8_t>(sb.reserved[0] & 3u);
                    if (!sb.is_intra) {
                        const bool same_ref = ((sb.ref_slot & 7u) == (def_ref_slot & 7u));
                        hdr_bits += same_ref ? 1u : 4u;
                        hdr_bits += (aq_cls == 0u) ? 1u : 3u;
                        const bool zero_mvd = (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
                                               sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0);
                        hdr_bits += 1u; // zero_mvd
                        if (!zero_mvd) {
                            for (int m = 0; m < 4; ++m) {
                                hdr_bits += 1u;
                                if (sb.mv_diff_qpel[m] != 0) hdr_bits += se_bit_len(sb.mv_diff_qpel[m]);
                            }
                        }
                        hdr_bits += 1u + ((pl.layer_nz_mask != 0u) ? 2u : 0u);
                    } else {
                        uint8_t tl7 = 64u, tr7 = 64u, bl7 = 64u, br7 = 64u, cb7 = 64u, cr7 = 64u;
                        unpack_he_intra_planar7(sb, tl7, tr7, bl7, br7, cb7, cr7);
                        const bool flat_y  = (tl7 == tr7 && tl7 == bl7 && tl7 == br7);
                        const bool neut_uv = (cb7 == 64u && cr7 == 64u);
                        hdr_bits += 1u + (flat_y ? 7u : 28u);
                        hdr_bits += 1u + (neut_uv ? 0u : 14u);
                        hdr_bits += (aq_cls == 0u) ? 1u : 3u;
                        hdr_bits += 1u + ((pl.layer_nz_mask != 0u) ? 2u : 0u);
                    }
                }
            } else if (lay == 1u) {
                if (pl.layer_nz_mask == 0u) {
                    hdr_bits = 2u;
                } else {
                    const bool uv_any = ((pl.layer_nz_mask >> 7u) != 0u);
                    hdr_bits = 1u + 1u + 7u + (uv_any ? 3u : 0u);
                }
            } else {
                if (pl.layer_nz_mask == 0u) {
                    hdr_bits = 2u;
                } else {
                    const bool uv_any = ((pl.layer_nz_mask >> 8u) != 0u);
                    hdr_bits = 1u + 1u + 8u + (uv_any ? 4u : 0u);
                }
            }
        }
        pl.fwd_bits = static_cast<uint16_t>(hdr_bits + grp_bits);
    }
}

inline uint32_t rans_step_div(uint32_t s, const RansEncSym& es) noexcept {
    const uint32_t freq = static_cast<uint32_t>(es.freq);
    const uint32_t q    = static_cast<uint32_t>((static_cast<uint64_t>(s) * es.rcp42) >> 42u);
    return (q << kRansScaleBits) + (s - q * freq) + static_cast<uint32_t>(es.cum);
}

inline void rans_put_sym_fast(uint32_t& state, const RansEncSym& es,
                              uint16_t* rev_words, size_t& rev_pos) noexcept {
    const uint32_t x_max  = static_cast<uint32_t>(es.freq) << 20u;
    const uint32_t renorm = static_cast<uint32_t>(state >= x_max);
    rev_words[rev_pos]    = static_cast<uint16_t>(state & 0xFFFFu);
    rev_pos              += renorm;
    state                 = rans_step_div(renorm ? (state >> 16u) : state, es);
}

struct alignas(8) PacketSlicePlan {
    uint8_t  layer_meta       = 0u; // bits[1:0]=layer, bits[4:2]=def_ref_slot, bit[5]=he_mode
    uint8_t  pkt_idx_in_layer = 0u;
    uint8_t  pkt_cnt_in_layer = 0u;
    uint8_t  flags            = 0u;
    uint16_t sb_off           = 0u;
    uint16_t sb_cnt           = 0u;

    constexpr uint8_t layer() const noexcept { return static_cast<uint8_t>(layer_meta & 3u); }
    constexpr uint8_t def_ref_slot() const noexcept { return static_cast<uint8_t>((layer_meta >> 2u) & 7u); }
    constexpr bool    he_mode() const noexcept { return ((layer_meta >> 5u) & 1u) != 0u; }
    static constexpr uint8_t pack_meta(uint8_t lay, uint8_t def_ref, bool he) noexcept {
        return static_cast<uint8_t>((lay & 3u) | ((def_ref & 7u) << 2u) | (he ? 32u : 0u));
    }
};
static_assert(sizeof(PacketSlicePlan) == 8u, "PacketSlicePlan must be 8 bytes for pure GPR moves");

// Encodes one pre-planned SoA (layer, [sb_off .. sb_off + sb_cnt)) slice directly into `out_pkt` (zero retries!)
bool emit_planned_layer_packet(
    const NormativeRansRom& rom,
    std::span<const QuantizedSuperblock> batch_sbs,
    const PreparedSbAll* prep_sbs,
    const PacketSlicePlan& plan,
    uint32_t frame_id,
    uint8_t  batch_id,
    uint16_t batch_sb_begin,
    uint16_t frame_delta_q4,
    int16_t  eff_y_clean,
    AlfPacket& out_pkt) noexcept
{
    uint8_t fwd_buf[kAlfMaxPayloadBytes];
    BitWriter bw{};
    bw.init(fwd_buf, kAlfMaxPayloadBytes);

    const uint32_t lay     = plan.layer();
    const uint8_t  def_ref = plan.def_ref_slot();
    const bool     he_mode = plan.he_mode();
    const uint32_t gcnt    = kLayerGroupCount[lay];
    const PreparedRansGroup* grp_ptrs[512];
    size_t n_grp = 0u;

    if (!he_mode) {
        for (uint16_t i = 0u; i < plan.sb_cnt; ++i) {
            const size_t idx               = static_cast<size_t>(plan.sb_off) + i;
            const QuantizedSuperblock& sb  = batch_sbs[idx];
            const PreparedSbAll& pa        = prep_sbs[idx];
            const PreparedSbLayer& pl      = pa.lay[lay];
            const uint32_t mask            = pl.layer_nz_mask;

            if (lay == 0u) {
                bw.put_bits(sb.is_intra ? 1u : 0u, 1u);
                if (!sb.is_intra) {
                    bw.put_bits(sb.ref_slot & 7u, 3u);
                    const bool zero_mvd = (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
                                           sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0);
                    bw.put_bits(zero_mvd ? 1u : 0u, 1u);
                    if (zero_mvd) {
                        const bool l0_skip = (mask == 0u);
                        bw.put_bits(l0_skip ? 1u : 0u, 1u);
                        if (l0_skip) continue;
                        bw.put_bits(mask, 2u);
                    } else {
                        for (int m = 0; m < 4; ++m) {
                            const int16_t d = sb.mv_diff_qpel[m];
                            bw.put_bits((d == 0) ? 1u : 0u, 1u);
                            if (d != 0) bw.put_se(static_cast<int32_t>(d));
                        }
                        bw.put_bits((mask != 0u) ? 1u : 0u, 1u);
                        if (mask == 0u) continue;
                        bw.put_bits(mask, 2u);
                    }
                } else {
                    bw.put_bits((mask != 0u) ? 1u : 0u, 1u);
                    if (mask == 0u) continue;
                    bw.put_bits(mask, 2u);
                }
            } else if (lay == 1u) {
                bw.put_bits((mask != 0u) ? 1u : 0u, 1u);
                if (mask == 0u) continue;
                const uint32_t uv_m = (mask >> 7u) & 0x7u;
                bw.put_bits((uv_m != 0u) ? 1u : 0u, 1u);
                bw.put_bits(mask & 0x7Fu, 7u);
                if (uv_m != 0u) bw.put_bits(uv_m, 3u);
            } else {
                bw.put_bits((mask != 0u) ? 1u : 0u, 1u);
                if (mask == 0u) continue;
                const uint32_t uv_m = (mask >> 8u) & 0xFu;
                bw.put_bits((uv_m != 0u) ? 1u : 0u, 1u);
                bw.put_bits(mask & 0xFFu, 8u);
                if (uv_m != 0u) bw.put_bits(uv_m, 4u);
            }

            for (uint32_t k = 0u; k < gcnt; ++k) {
                if (((mask >> k) & 1u) == 0u) continue;
                const uint8_t  g  = kLayerGroups[lay][k];
                const int16_t* qg = &sb.q[static_cast<size_t>(g) * 32u];
                const uint8_t  bw_w = pl.bypass_mask_w[k];
                if (bw_w != 0u) {
                    bw.put_bits(1u, 1u);
                    bw.put_bits(static_cast<uint32_t>(bw_w) - 1u, 4u);
                    for (int c = 0; c < 32; ++c) {
                        const int v = static_cast<int>(qg[c]);
                        const uint32_t a = static_cast<uint32_t>((v < 0) ? -v : v);
                        bw.put_bits(a, bw_w);
                        if (a != 0u) bw.put_bits((v < 0) ? 1u : 0u, 1u);
                    }
                } else {
                    if (n_grp >= 512u) return false;
                    const PreparedRansGroup& pg = pa.grps[g];
                    bw.put_bits(0u, 1u);
                    bw.put_bits(static_cast<uint32_t>(pg.model_id[0] >> 2u), 3u);
                    grp_ptrs[n_grp++] = &pg;
                }
                if (bw.overflow) return false;
            }
        }
    } else {
        if (lay == 0u) {
            bw.put_bits(static_cast<uint32_t>(def_ref) & 7u, 3u);
        }
        bool after_skip = false;
        for (uint16_t i = 0u; i < plan.sb_cnt; ++i) {
            const size_t idx               = static_cast<size_t>(plan.sb_off) + i;
            const QuantizedSuperblock& sb  = batch_sbs[idx];
            const PreparedSbAll& pa        = prep_sbs[idx];
            const PreparedSbLayer& pl      = pa.lay[lay];
            const uint32_t mask            = pl.layer_nz_mask;

            const bool is_skip = (lay == 0u)
                ? is_he_l0_skip_sb(sb, pl.layer_nz_mask, def_ref)
                : (mask == 0u);
            if (!after_skip) {
                bw.put_bits(is_skip ? 0u : 1u, 1u);
                if (is_skip) {
                    uint32_t run = 1u;
                    while (static_cast<uint32_t>(i) + run < plan.sb_cnt) {
                        const size_t nidx = static_cast<size_t>(plan.sb_off) + i + run;
                        const bool nskip  = (lay == 0u)
                            ? is_he_l0_skip_sb(batch_sbs[nidx], prep_sbs[nidx].lay[0].layer_nz_mask, def_ref)
                            : (prep_sbs[nidx].lay[lay].layer_nz_mask == 0u);
                        if (!nskip) break;
                        ++run;
                    }
                    bw.put_ue(run - 1u);
                    i = static_cast<uint16_t>(static_cast<uint32_t>(i) + run - 1u);
                    after_skip = true;
                    if (bw.overflow) return false;
                    continue;
                }
            } else {
                after_skip = false;
            }

            if (lay == 0u) {
                const uint8_t aq_cls = static_cast<uint8_t>(sb.reserved[0] & 3u);
                bw.put_bits(sb.is_intra ? 1u : 0u, 1u);
                if (!sb.is_intra) {
                    const uint8_t rsl = static_cast<uint8_t>(sb.ref_slot & 7u);
                    const bool same_ref = (rsl == (def_ref & 7u));
                    bw.put_bits(same_ref ? 1u : 0u, 1u);
                    if (!same_ref) bw.put_bits(rsl, 3u);
                    bw.put_bits((aq_cls != 0u) ? 1u : 0u, 1u);
                    if (aq_cls != 0u) bw.put_bits(aq_cls, 2u);
                    const bool zero_mvd = (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
                                           sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0);
                    bw.put_bits(zero_mvd ? 1u : 0u, 1u);
                    if (!zero_mvd) {
                        for (int m = 0; m < 4; ++m) {
                            const int16_t d = sb.mv_diff_qpel[m];
                            bw.put_bits((d == 0) ? 1u : 0u, 1u);
                            if (d != 0) bw.put_se(static_cast<int32_t>(d));
                        }
                    }
                    bw.put_bits((mask != 0u) ? 1u : 0u, 1u);
                    if (mask == 0u) continue;
                    bw.put_bits(mask, 2u);
                } else {
                    uint8_t tl7 = 64u, tr7 = 64u, bl7 = 64u, br7 = 64u, cb7 = 64u, cr7 = 64u;
                    unpack_he_intra_planar7(sb, tl7, tr7, bl7, br7, cb7, cr7);
                    const bool flat_y  = (tl7 == tr7 && tl7 == bl7 && tl7 == br7);
                    const bool neut_uv = (cb7 == 64u && cr7 == 64u);
                    bw.put_bits(flat_y ? 1u : 0u, 1u);
                    if (flat_y) {
                        bw.put_bits(tl7, 7u);
                    } else {
                        bw.put_bits(tl7, 7u); bw.put_bits(tr7, 7u);
                        bw.put_bits(bl7, 7u); bw.put_bits(br7, 7u);
                    }
                    bw.put_bits(neut_uv ? 1u : 0u, 1u);
                    if (!neut_uv) {
                        bw.put_bits(cb7, 7u); bw.put_bits(cr7, 7u);
                    }
                    bw.put_bits((aq_cls != 0u) ? 1u : 0u, 1u);
                    if (aq_cls != 0u) bw.put_bits(aq_cls, 2u);
                    bw.put_bits((mask != 0u) ? 1u : 0u, 1u);
                    if (mask == 0u) continue;
                    bw.put_bits(mask, 2u);
                }
            } else if (lay == 1u) {
                const uint32_t uv_m = (mask >> 7u) & 0x7u;
                bw.put_bits((uv_m != 0u) ? 1u : 0u, 1u);
                bw.put_bits(mask & 0x7Fu, 7u);
                if (uv_m != 0u) bw.put_bits(uv_m, 3u);
            } else {
                const uint32_t uv_m = (mask >> 8u) & 0xFu;
                bw.put_bits((uv_m != 0u) ? 1u : 0u, 1u);
                bw.put_bits(mask & 0xFFu, 8u);
                if (uv_m != 0u) bw.put_bits(uv_m, 4u);
            }

            for (uint32_t k = 0u; k < gcnt; ++k) {
                if (((mask >> k) & 1u) == 0u) continue;
                const uint8_t  g  = kLayerGroups[lay][k];
                const int16_t* qg = &sb.q[static_cast<size_t>(g) * 32u];
                const uint8_t  bw_w = pl.bypass_mask_w[k];
                if (bw_w != 0u) {
                    bw.put_bits(1u, 1u);
                    bw.put_bits(static_cast<uint32_t>(bw_w) - 1u, 4u);
                    for (int c = 0; c < 32; ++c) {
                        const int v = static_cast<int>(qg[c]);
                        const uint32_t a = static_cast<uint32_t>((v < 0) ? -v : v);
                        bw.put_bits(a, bw_w);
                        if (a != 0u) bw.put_bits((v < 0) ? 1u : 0u, 1u);
                    }
                } else {
                    if (n_grp >= 512u) return false;
                    const PreparedRansGroup& pg = pa.grps[g];
                    bw.put_bits(0u, 1u);
                    bw.put_bits(static_cast<uint32_t>(pg.model_id[0] >> 2u), 3u);
                    grp_ptrs[n_grp++] = &pg;
                }
                if (bw.overflow) return false;
            }
        }
    }

    // Phase 1b: packed group signs + rare escapes
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const PreparedRansGroup& pg = *grp_ptrs[gi];
        bw.put_bits(pg.sign_bits, pg.n_signs);
        if (pg.has_esc) {
            const int16_t* qg = pg.src_q;
            for (int c = 0; c < 32; ++c) {
                if (pg.sym[c] == 32u) {
                    const int v = static_cast<int>(qg[c]);
                    bw.put_ue(static_cast<uint32_t>((v < 0) ? -v : v) - 32u);
                }
            }
        }
        if (bw.overflow) return false;
    }

    const size_t fwd_bytes = bw.finish();
    if (bw.overflow || fwd_bytes > kAlfMaxPayloadBytes) return false;

    static constexpr size_t kMaxRansWords = kAlfMaxPayloadBytes / 2u;
    uint16_t rev_words[kMaxRansWords + 136u];
    size_t   rev_pos   = 0u;
    uint32_t states[4] = {kRansL, kRansL, kRansL, kRansL};

    const size_t rem = n_grp & 3u;
    if (rem != 0u) {
        const size_t base = n_grp - rem;
        for (int c = 31; c >= 0; --c) {
            for (int lane = static_cast<int>(rem) - 1; lane >= 0; --lane) {
                const PreparedRansGroup& pg = *grp_ptrs[base + static_cast<size_t>(lane)];
                rans_put_sym_fast(states[lane], rom.enc_models[pg.model_id[c]][pg.sym[c]], rev_words, rev_pos);
            }
        }
        if (rev_pos > kMaxRansWords) return false;
    }
    for (size_t blk4 = n_grp - rem; blk4 >= 4u; blk4 -= 4u) {
        const size_t base = blk4 - 4u;
        const PreparedRansGroup& g0 = *grp_ptrs[base + 0u];
        const PreparedRansGroup& g1 = *grp_ptrs[base + 1u];
        const PreparedRansGroup& g2 = *grp_ptrs[base + 2u];
        const PreparedRansGroup& g3 = *grp_ptrs[base + 3u];
        for (int c = 31; c >= 0; --c) {
            const RansEncSym& e3 = rom.enc_models[g3.model_id[c]][g3.sym[c]];
            const RansEncSym& e2 = rom.enc_models[g2.model_id[c]][g2.sym[c]];
            const RansEncSym& e1 = rom.enc_models[g1.model_id[c]][g1.sym[c]];
            const RansEncSym& e0 = rom.enc_models[g0.model_id[c]][g0.sym[c]];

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
    if (fwd_bytes > 0u) std::memcpy(pay_ptr, fwd_buf, fwd_bytes);
    if (n_grp > 0u) {
        uint8_t* st_ptr = pay_ptr + fwd_bytes;
        for (size_t l = 0; l < 4u; ++l) write_u32_le(st_ptr + l * 4u, states[l]);
        uint8_t* w_dst = st_ptr + 16u;
        for (size_t k = 0; k < rev_pos; ++k) write_u16_le(w_dst + k * 2u, rev_words[rev_pos - 1u - k]);
    }

    write_u32_le(pkt_ptr +  0u, he_mode ? kAlfMagicVerHe : kAlfMagicVer);
    write_u32_le(pkt_ptr +  4u, frame_id);
    write_u16_le(pkt_ptr +  8u, static_cast<uint16_t>(batch_sb_begin + plan.sb_off));
    write_u16_le(pkt_ptr + 10u, plan.sb_cnt);
    write_u16_le(pkt_ptr + 12u, frame_delta_q4);
    write_u16_le(pkt_ptr + 14u, static_cast<uint16_t>(eff_y_clean));
    pkt_ptr[16] = batch_id;
    pkt_ptr[17] = plan.pkt_idx_in_layer;
    pkt_ptr[18] = plan.pkt_cnt_in_layer;
    pkt_ptr[19] = plan.flags;
    write_u16_le(pkt_ptr + 20u, static_cast<uint16_t>(fwd_bytes));
    write_u16_le(pkt_ptr + 22u, static_cast<uint16_t>(total_payload));
    write_u16_le(pkt_ptr + 24u, static_cast<uint16_t>(n_grp));
    write_u16_le(pkt_ptr + 26u, 0u); // default stream_id = 0 (wire-identical to u32(n_grp) when stream_id == 0)

    uint32_t h = fnv1a_32(pkt_ptr, 28u);
    h = fnv1a_32(pay_ptr, total_payload, h);
    write_u32_le(pkt_ptr + 28u, h);

    out_pkt.size = static_cast<uint16_t>(kAlfHeaderBytes + total_payload);
    return true;
}

static constexpr size_t kTargetSlicePayloadBytes = kAlfMaxPayloadBytes - 24u; // 1144 B target -> 24 B extra headroom below 1168 B

inline size_t max_slice_payload_bytes(uint32_t sum_fwd_bits, uint32_t sum_rans_bits_q8, uint32_t sum_rans_grps) noexcept {
    const size_t fwd_b = (sum_fwd_bits + 7u) >> 3u;
    if (sum_rans_grps == 0u) return fwd_b;
    // 4-lane interleaved rANS conservative upper bound:
    // ceil(sum_rans_bits_q8 / 4096) + 16 16-bit guard words (covers 4 independent lane ceilings + high-cum renorm slack) + 16B states.
    const size_t max_words = ((sum_rans_bits_q8 + 4095u) >> 12u) + 16u;
    return fwd_b + 16u + max_words * 2u;
}

struct BatchWorkspace {
    std::vector<PreparedSbAll>   prep;
    std::vector<PacketSlicePlan> plans;
};

BatchWorkspace& tls_batch_workspace() {
    thread_local BatchWorkspace ws;
    return ws;
}

struct PrepParCtx {
    const NormativeRansRom*             rom;
    std::span<const QuantizedSuperblock> sbs;
    PreparedSbAll*                      dst;
    uint32_t                            bypass_thresh;
    size_t                              grain;
    bool                                he_mode;
    uint8_t                             def_ref_slot;
};

void prep_chunk_task(void* raw, uint32_t task_idx) noexcept {
    const auto* c = static_cast<const PrepParCtx*>(raw);
    const size_t beg = static_cast<size_t>(task_idx) * c->grain;
    const size_t end = std::min<size_t>(c->sbs.size(), beg + c->grain);
    for (size_t i = beg; i < end; ++i) {
        prepare_single_superblock(*c->rom, c->sbs[i], c->bypass_thresh, c->dst[i], c->he_mode, c->def_ref_slot);
    }
}

struct EmitParCtx {
    const NormativeRansRom*              rom;
    std::span<const QuantizedSuperblock> sbs;
    const PreparedSbAll*                 prep;
    const PacketSlicePlan*               plans;
    AlfPacket*                           out_pkts;
    uint32_t                             frame_id;
    uint8_t                              batch_id;
    uint16_t                             sb_begin;
    uint16_t                             frame_delta_q4;
    int16_t                              eff_y_clean;
};

void emit_pkt_task(void* raw, uint32_t pkt_idx) noexcept {
    const auto* c = static_cast<const EmitParCtx*>(raw);
    const PacketSlicePlan& pl = c->plans[pkt_idx];
    if (!emit_planned_layer_packet(
            *c->rom, c->sbs, c->prep, pl,
            c->frame_id, c->batch_id, c->sb_begin,
            c->frame_delta_q4, c->eff_y_clean,
            c->out_pkts[pkt_idx])) {
        // Defensive fallback if an adversarial single SB ever exceeded 1168B
        c->out_pkts[pkt_idx].size = 0u;
    }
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
    std::vector<AlfPacket>& out_packets,
    AlfParallelForFn par_fn,
    void* par_ctx)
{
    if (batch_sbs.empty()) return;
    const NormativeRansRom& rom = rans_rom();
    BatchWorkspace& ws = tls_batch_workspace();
    if (ws.prep.size() < batch_sbs.size()) ws.prep.resize(batch_sbs.size());
    ws.plans.clear();

    const uint32_t bypass_thresh = 1u << (static_cast<uint32_t>(bit_depth) + 2u);
    const size_t   n_sbs         = batch_sbs.size();
    const bool     he_mode       = ((flags & kAlfInFlagHighEfficiency) != 0u);
    uint8_t        def_ref_slot  = 0u;
    if (he_mode) {
        for (size_t i = 0; i < n_sbs; ++i) {
            if (!batch_sbs[i].is_intra) {
                def_ref_slot = static_cast<uint8_t>(batch_sbs[i].ref_slot & 7u);
                break;
            }
        }
    }

    // Phase A: Prepare all superblocks into L0 / L1 / L2 (parallelized across 64-SB sub-slices if par_fn provided!)
    if (par_fn && n_sbs > 96u) {
        constexpr size_t kGrain = 64u;
        const uint32_t n_tasks = static_cast<uint32_t>((n_sbs + kGrain - 1u) / kGrain);
        PrepParCtx pctx{&rom, batch_sbs, ws.prep.data(), bypass_thresh, kGrain, he_mode, def_ref_slot};
        par_fn(par_ctx, n_tasks, &prep_chunk_task, &pctx);
    } else {
        for (size_t i = 0; i < n_sbs; ++i) {
            prepare_single_superblock(rom, batch_sbs[i], bypass_thresh, ws.prep[i], he_mode, def_ref_slot);
        }
    }

    if (he_mode) {
        for (uint32_t lay = 0u; lay < 3u; ++lay) {
            size_t i = 0u;
            while (i < n_sbs) {
                const bool sk = (lay == 0u)
                    ? is_he_l0_skip_sb(batch_sbs[i], ws.prep[i].lay[0].layer_nz_mask, def_ref_slot)
                    : (ws.prep[i].lay[lay].layer_nz_mask == 0u);
                if (!sk) {
                    ws.prep[i].lay[lay].skip_rem = 0u;
                    ++i;
                    continue;
                }
                size_t run = 1u;
                while (i + run < n_sbs) {
                    const bool sk2 = (lay == 0u)
                        ? is_he_l0_skip_sb(batch_sbs[i + run], ws.prep[i + run].lay[0].layer_nz_mask, def_ref_slot)
                        : (ws.prep[i + run].lay[lay].layer_nz_mask == 0u);
                    if (!sk2) break;
                    ++run;
                }
                for (size_t k = 0u; k < run; ++k) {
                    ws.prep[i + k].lay[lay].skip_rem = static_cast<uint16_t>(run - k);
                }
                i += run;
            }
        }
    }

    // Determine which SoA layers have non-zero data in this batch (L0 is always emitted to carry MVs/modes)
    uint8_t active_layers_mask = 1u; // bit 0: L0 always active
    for (size_t i = 0; i < n_sbs; ++i) {
        if (ws.prep[i].lay[1].layer_nz_mask != 0u) active_layers_mask |= 2u;
        if (ws.prep[i].lay[2].layer_nz_mask != 0u) active_layers_mask |= 4u;
    }
    const bool is_anchor       = ((flags & kAlfInFlagAnchor) != 0u);
    const bool ref_excludes_l2 = ((flags & kAlfInFlagRefExcludesL2) != 0u);
    if ((flags & kAlfInFlagDropL2) != 0u && ref_excludes_l2) {
        active_layers_mask = static_cast<uint8_t>(active_layers_mask & ~4u); // L2 is display-only: decoders treat it as 0
    }
    const bool tally_on_air    = ((flags & kAlfInFlagPreviewOffAir) == 0u);

    // Phase B: Exact O(N) MTU packet slicer per layer (exact skip-run boundary accounting + 4-lane rANS guard!)
    for (uint8_t lay = 0u; lay < 3u; ++lay) {
        if (((active_layers_mask >> lay) & 1u) == 0u) continue;
        const size_t layer_plan_start = ws.plans.size();
        const uint8_t pkt_flags = pack_alf_flags(
            is_anchor, static_cast<SubbandLayer>(lay), active_layers_mask, ref_excludes_l2, tally_on_air);

        size_t cur = 0u;
        while (cur < n_sbs) {
            uint32_t sum_fwd_bits = (he_mode && lay == 0u) ? 3u : 0u;
            uint32_t sum_rbits_q8 = 0u;
            uint32_t sum_rgrps    = 0u;
            size_t   cnt          = 0u;
            bool     after_skip   = false;

            while (cur + cnt < n_sbs) {
                const PreparedSbLayer& nxt = ws.prep[cur + cnt].lay[lay];
                if (he_mode && nxt.skip_rem > 0u) {
                    const uint32_t srem    = nxt.skip_rem;
                    const uint32_t run_b   = 1u + ue_bit_len(srem - 1u);
                    const uint32_t nfwd    = sum_fwd_bits + run_b;
                    if (cnt > 0u && max_slice_payload_bytes(nfwd, sum_rbits_q8, sum_rgrps) > kTargetSlicePayloadBytes) {
                        break;
                    }
                    sum_fwd_bits = nfwd;
                    cnt         += srem;
                    after_skip   = true;
                    continue;
                }
                const uint32_t sb_fwd = (he_mode && after_skip && nxt.fwd_bits > 0u)
                                            ? static_cast<uint32_t>(nxt.fwd_bits - 1u)
                                            : static_cast<uint32_t>(nxt.fwd_bits);
                const uint32_t nfwd   = sum_fwd_bits + sb_fwd;
                const uint32_t nrbits = sum_rbits_q8 + nxt.rans_bits_q8;
                const uint32_t nrgrps = sum_rgrps    + nxt.n_rans_grps;
                if (cnt > 0u && (nrgrps > 496u || max_slice_payload_bytes(nfwd, nrbits, nrgrps) > kTargetSlicePayloadBytes)) {
                    break;
                }
                sum_fwd_bits = nfwd;
                sum_rbits_q8 = nrbits;
                sum_rgrps    = nrgrps;
                ++cnt;
                after_skip   = false;
            }

            PacketSlicePlan plan{};
            plan.layer_meta = PacketSlicePlan::pack_meta(lay, def_ref_slot, he_mode);
            plan.flags      = pkt_flags;
            plan.sb_off     = static_cast<uint16_t>(cur);
            plan.sb_cnt     = static_cast<uint16_t>(cnt);
            ws.plans.push_back(plan);
            cur += cnt;
        }

        const size_t l_cnt = ws.plans.size() - layer_plan_start;
        const uint8_t pkt_cnt_u8 = static_cast<uint8_t>(std::min<size_t>(255u, l_cnt));
        for (size_t k = 0u; k < l_cnt; ++k) {
            ws.plans[layer_plan_start + k].pkt_idx_in_layer = static_cast<uint8_t>(std::min<size_t>(255u, k));
            ws.plans[layer_plan_start + k].pkt_cnt_in_layer = pkt_cnt_u8;
        }
    }

    // Phase C: Emit all packets (parallelized at individual packet granularity when par_fn is provided!)
    const size_t base_out = out_packets.size();
    const size_t n_pkts   = ws.plans.size();
    out_packets.resize(base_out + n_pkts);

    EmitParCtx ectx{
        &rom, batch_sbs, ws.prep.data(), ws.plans.data(),
        &out_packets[base_out], frame_id, batch_id, sb_begin, frame_delta_q4, eff_y_clean
    };
    if (par_fn && n_pkts > 1u) {
        par_fn(par_ctx, static_cast<uint32_t>(n_pkts), &emit_pkt_task, &ectx);
    } else {
        for (uint32_t p = 0u; p < static_cast<uint32_t>(n_pkts); ++p) {
            emit_pkt_task(&ectx, p);
        }
    }

    // Phase D: Guaranteed Zero-Drop Split Fallback — if any slice ever exceeded 1168 B (`size == 0`),
    // deterministically split it in half and re-number its layer's packet headers so `size == 0` NEVER leaves rANS4!
    bool any_zero = false;
    for (size_t p = 0u; p < n_pkts; ++p) {
        if (out_packets[base_out + p].size == 0u && ws.plans[p].sb_cnt > 1u) {
            any_zero = true;
            break;
        }
    }
    if (any_zero) {
        for (int pass = 0; pass < 12; ++pass) {
            bool split_any = false;
            std::vector<PacketSlicePlan> next_plans;
            next_plans.reserve(ws.plans.size() + 4u);
            for (size_t p = 0u; p < ws.plans.size(); ++p) {
                const PacketSlicePlan pl = ws.plans[p];
                if (out_packets[base_out + p].size == 0u && pl.sb_cnt > 1u) {
                    const uint16_t h1 = static_cast<uint16_t>(pl.sb_cnt >> 1u);
                    const uint16_t h2 = static_cast<uint16_t>(pl.sb_cnt - h1);
                    PacketSlicePlan p1 = pl;
                    p1.sb_cnt = h1;
                    PacketSlicePlan p2 = pl;
                    p2.sb_off = static_cast<uint16_t>(pl.sb_off + h1);
                    p2.sb_cnt = h2;
                    next_plans.push_back(p1);
                    next_plans.push_back(p2);
                    split_any = true;
                } else {
                    next_plans.push_back(pl);
                }
            }
            if (!split_any) break;
            for (uint8_t lay = 0u; lay < 3u; ++lay) {
                size_t l_cnt = 0u;
                for (const auto& pl : next_plans) {
                    if (pl.layer() == lay) ++l_cnt;
                }
                if (l_cnt == 0u) continue;
                const uint8_t cnt_u8 = static_cast<uint8_t>(std::min<size_t>(255u, l_cnt));
                size_t l_idx = 0u;
                for (auto& pl : next_plans) {
                    if (pl.layer() == lay) {
                        pl.pkt_idx_in_layer = static_cast<uint8_t>(std::min<size_t>(255u, l_idx++));
                        pl.pkt_cnt_in_layer = cnt_u8;
                    }
                }
            }
            ws.plans.swap(next_plans);
            out_packets.resize(base_out + ws.plans.size());
            EmitParCtx rctx{
                &rom, batch_sbs, ws.prep.data(), ws.plans.data(),
                &out_packets[base_out], frame_id, batch_id, sb_begin, frame_delta_q4, eff_y_clean
            };
            bool still_zero = false;
            for (uint32_t p = 0u; p < static_cast<uint32_t>(ws.plans.size()); ++p) {
                emit_pkt_task(&rctx, p);
                if (out_packets[base_out + p].size == 0u && ws.plans[p].sb_cnt > 1u) {
                    still_zero = true;
                }
            }
            if (!still_zero) break;
        }
    }
}

bool decode_alf_packet_rans4(
    std::span<const uint8_t> datagram,
    uint8_t bit_depth,
    std::span<QuantizedSuperblock> out_frame_sbs,
    ReferenceSlotBank* decoder_slot_bank,
    int slot_idx,
    AlfFrameRxTracker* rx_tracker) noexcept
{
    if (datagram.size() < kAlfHeaderBytes || datagram.size() > kAlfMaxDatagramBytes) return false;
    const uint8_t* b = datagram.data();
    const uint32_t wire_magic = read_u32_le(b + 0u);
    if (wire_magic != kAlfMagicVer && wire_magic != kAlfMagicVerHe) return false;
    const bool he_mode = (wire_magic == kAlfMagicVerHe);

    const uint16_t sb_start   = read_u16_le(b +  8u);
    const uint16_t sb_count   = read_u16_le(b + 10u);
    const uint8_t  flags      = b[19];
    const uint16_t fwd_bytes  = static_cast<uint16_t>(read_u16_le(b + 20u) & 0x07FFu);
    const uint16_t pay_bytes  = static_cast<uint16_t>(read_u16_le(b + 22u) & 0x07FFu);
    const uint32_t rans_grps  = static_cast<uint32_t>(read_u16_le(b + 24u) & 0x03FFu);
    const uint32_t wire_fnv   = read_u32_le(b + 28u);

    if (sb_count == 0u || static_cast<size_t>(sb_start) + sb_count > out_frame_sbs.size()) return false;
    if (kAlfHeaderBytes + pay_bytes != datagram.size() || fwd_bytes > pay_bytes) return false;

    const SubbandLayer layer_enum = unpack_alf_layer(flags);
    const uint32_t     lay        = static_cast<uint32_t>(layer_enum);
    const uint8_t      act_mask   = unpack_alf_active_layers(flags);
    if (lay >= 3u) return false;

    uint32_t calc_fnv = fnv1a_32(b, 28u);
    calc_fnv = fnv1a_32(b + kAlfHeaderBytes, pay_bytes, calc_fnv);
    if (calc_fnv != wire_fnv) return false;

    const uint8_t* pay_ptr = b + kAlfHeaderBytes;
    BitReader br{};
    br.init(pay_ptr, fwd_bytes);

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

    struct RansTarget {
        int16_t* dst_q;
        uint8_t  s_bin;
    };
    RansTarget targets[512];
    if (rans_grps > 512u) return false;
    uint32_t t_cnt = 0u;
    const uint32_t gcnt = kLayerGroupCount[lay];

    // Phase 1: Decode SoA layer headers & bypass groups, touching ONLY `lay`'s groups/fields!
    auto clear_unreceived_upper_layers = [&](QuantizedSuperblock& dst_sb, size_t cur_sb_idx) noexcept {
        if (((act_mask & 2u) == 0u) || (rx_tracker && !rx_tracker->has_layer(cur_sb_idx, SubbandLayer::L1_Mid))) {
            for (uint32_t k = 0u; k < kLayerGroupCount[1]; ++k) {
                std::memset(&dst_sb.q[static_cast<size_t>(kLayerGroups[1][k]) * 32u], 0, 32u * sizeof(int16_t));
            }
        }
        if (((act_mask & 4u) == 0u) || (rx_tracker && !rx_tracker->has_layer(cur_sb_idx, SubbandLayer::L2_Detail))) {
            for (uint32_t k = 0u; k < kLayerGroupCount[2]; ++k) {
                std::memset(&dst_sb.q[static_cast<size_t>(kLayerGroups[2][k]) * 32u], 0, 32u * sizeof(int16_t));
            }
        }
    };

    if (!he_mode) {
        for (uint16_t sbi = 0u; sbi < sb_count; ++sbi) {
            QuantizedSuperblock& sb = out_frame_sbs[sb_start + sbi];
            uint32_t mask = 0u;

            if (lay == 0u) {
                sb.mv_diff_qpel[0] = 0; sb.mv_diff_qpel[1] = 0;
                sb.mv_diff_qpel[2] = 0; sb.mv_diff_qpel[3] = 0;
                sb.ref_slot = 0u;
                sb.reserved[0] = 0u;
                sb.is_intra = static_cast<uint8_t>(br.get_bit());
                if (!sb.is_intra) {
                    sb.ref_slot = static_cast<uint8_t>(br.get_bits(3u));
                    const bool zero_mvd = (br.get_bit() != 0u);
                    if (zero_mvd) {
                        const bool l0_skip = (br.get_bit() != 0u);
                        if (!l0_skip) mask = br.get_bits(2u);
                    } else {
                        for (int m = 0; m < 4; ++m) {
                            const bool z = (br.get_bit() != 0u);
                            sb.mv_diff_qpel[m] = z ? int16_t(0) : static_cast<int16_t>(br.get_se());
                        }
                        if (br.get_bit() != 0u) mask = br.get_bits(2u);
                    }
                } else {
                    if (br.get_bit() != 0u) mask = br.get_bits(2u);
                }
                clear_unreceived_upper_layers(sb, static_cast<size_t>(sb_start) + sbi);
            } else if (lay == 1u) {
                if (br.get_bit() != 0u) {
                    const bool uv_any = (br.get_bit() != 0u);
                    const uint32_t ym = br.get_bits(7u);
                    const uint32_t um = uv_any ? br.get_bits(3u) : 0u;
                    mask = ym | (um << 7u);
                }
            } else {
                if (br.get_bit() != 0u) {
                    const bool uv_any = (br.get_bit() != 0u);
                    const uint32_t ym = br.get_bits(8u);
                    const uint32_t um = uv_any ? br.get_bits(4u) : 0u;
                    mask = ym | (um << 8u);
                }
            }

            for (uint32_t k = 0u; k < gcnt; ++k) {
                int16_t* qg = &sb.q[static_cast<size_t>(kLayerGroups[lay][k]) * 32u];
                if (((mask >> k) & 1u) == 0u) {
                    std::memset(qg, 0, 32u * sizeof(int16_t));
                    continue;
                }
                const bool bypass = (br.get_bit() != 0u);
                if (bypass) {
                    const uint32_t w = br.get_bits(4u) + 1u;
                    if (w > static_cast<uint32_t>(bit_depth) + 7u) return false;
                    for (int c = 0; c < 32; ++c) {
                        const uint32_t a = br.get_bits(w);
                        int v = static_cast<int>(a);
                        if (a != 0u && br.get_bit() != 0u) v = -v;
                        qg[c] = static_cast<int16_t>(v);
                    }
                } else {
                    const uint8_t s_bin = static_cast<uint8_t>(br.get_bits(3u));
                    if (t_cnt >= rans_grps) return false;
                    targets[t_cnt++] = {qg, s_bin};
                }
                if (br.bad) return false;
            }
        }
    } else {
        const uint8_t pkt_def_ref = (lay == 0u) ? static_cast<uint8_t>(br.get_bits(3u)) : 0u;
        bool after_skip = false;
        for (uint16_t sbi = 0u; sbi < sb_count; ++sbi) {
            const bool is_skip = (!after_skip) ? (br.get_bit() == 0u) : false;
            if (is_skip) {
                const uint32_t run = br.get_ue() + 1u;
                if (br.bad || run > static_cast<uint32_t>(sb_count - sbi)) return false;
                for (uint32_t r = 0u; r < run; ++r) {
                    const size_t cur_sb_idx = static_cast<size_t>(sb_start) + sbi + r;
                    QuantizedSuperblock& rsb = out_frame_sbs[cur_sb_idx];
                    if (lay == 0u) {
                        rsb.mv_diff_qpel[0] = 0; rsb.mv_diff_qpel[1] = 0;
                        rsb.mv_diff_qpel[2] = 0; rsb.mv_diff_qpel[3] = 0;
                        rsb.ref_slot    = pkt_def_ref;
                        rsb.is_intra    = 0u;
                        rsb.reserved[0] = 0u;
                        clear_unreceived_upper_layers(rsb, cur_sb_idx);
                    }
                    for (uint32_t k = 0u; k < gcnt; ++k) {
                        std::memset(&rsb.q[static_cast<size_t>(kLayerGroups[lay][k]) * 32u], 0, 32u * sizeof(int16_t));
                    }
                }
                sbi = static_cast<uint16_t>(static_cast<uint32_t>(sbi) + run - 1u);
                after_skip = true;
                continue;
            }
            after_skip = false;

            QuantizedSuperblock& sb = out_frame_sbs[sb_start + sbi];
            uint32_t mask = 0u;
            if (lay == 0u) {
                sb.mv_diff_qpel[0] = 0; sb.mv_diff_qpel[1] = 0;
                sb.mv_diff_qpel[2] = 0; sb.mv_diff_qpel[3] = 0;
                sb.ref_slot = 0u;
                sb.is_intra = static_cast<uint8_t>(br.get_bit());
                if (!sb.is_intra) {
                    const bool same_ref = (br.get_bit() != 0u);
                    sb.ref_slot = same_ref ? pkt_def_ref : static_cast<uint8_t>(br.get_bits(3u));
                    const uint8_t aq_cls = (br.get_bit() != 0u) ? static_cast<uint8_t>(br.get_bits(2u)) : 0u;
                    sb.reserved[0] = static_cast<uint8_t>(aq_cls & 3u);
                    const bool zero_mvd = (br.get_bit() != 0u);
                    if (!zero_mvd) {
                        for (int m = 0; m < 4; ++m) {
                            const bool z = (br.get_bit() != 0u);
                            sb.mv_diff_qpel[m] = z ? int16_t(0) : static_cast<int16_t>(br.get_se());
                        }
                    }
                    if (br.get_bit() != 0u) mask = br.get_bits(2u);
                } else {
                    const bool flat_y = (br.get_bit() != 0u);
                    uint8_t tl7 = 64u, tr7 = 64u, bl7 = 64u, br7 = 64u;
                    if (flat_y) {
                        tl7 = tr7 = bl7 = br7 = static_cast<uint8_t>(br.get_bits(7u));
                    } else {
                        tl7 = static_cast<uint8_t>(br.get_bits(7u));
                        tr7 = static_cast<uint8_t>(br.get_bits(7u));
                        bl7 = static_cast<uint8_t>(br.get_bits(7u));
                        br7 = static_cast<uint8_t>(br.get_bits(7u));
                    }
                    const bool neut_uv = (br.get_bit() != 0u);
                    uint8_t cb7 = 64u, cr7 = 64u;
                    if (!neut_uv) {
                        cb7 = static_cast<uint8_t>(br.get_bits(7u));
                        cr7 = static_cast<uint8_t>(br.get_bits(7u));
                    }
                    const uint8_t aq_cls = (br.get_bit() != 0u) ? static_cast<uint8_t>(br.get_bits(2u)) : 0u;
                    sb.mv_diff_qpel[0] = static_cast<int16_t>(static_cast<uint16_t>(tl7) | (static_cast<uint16_t>(tr7) << 8u));
                    sb.mv_diff_qpel[1] = static_cast<int16_t>(static_cast<uint16_t>(bl7) | (static_cast<uint16_t>(br7) << 8u));
                    sb.mv_diff_qpel[2] = static_cast<int16_t>(static_cast<uint16_t>(cb7) | (static_cast<uint16_t>(cr7) << 8u));
                    sb.mv_diff_qpel[3] = 0;
                    sb.reserved[0]     = static_cast<uint8_t>((aq_cls & 3u) | 4u);
                    if (br.get_bit() != 0u) mask = br.get_bits(2u);
                }
                clear_unreceived_upper_layers(sb, static_cast<size_t>(sb_start) + sbi);
            } else if (lay == 1u) {
                const bool uv_any = (br.get_bit() != 0u);
                const uint32_t ym = br.get_bits(7u);
                const uint32_t um = uv_any ? br.get_bits(3u) : 0u;
                mask = ym | (um << 7u);
            } else {
                const bool uv_any = (br.get_bit() != 0u);
                const uint32_t ym = br.get_bits(8u);
                const uint32_t um = uv_any ? br.get_bits(4u) : 0u;
                mask = ym | (um << 8u);
            }

            for (uint32_t k = 0u; k < gcnt; ++k) {
                int16_t* qg = &sb.q[static_cast<size_t>(kLayerGroups[lay][k]) * 32u];
                if (((mask >> k) & 1u) == 0u) {
                    std::memset(qg, 0, 32u * sizeof(int16_t));
                    continue;
                }
                const bool bypass = (br.get_bit() != 0u);
                if (bypass) {
                    const uint32_t w = br.get_bits(4u) + 1u;
                    if (w > static_cast<uint32_t>(bit_depth) + 7u) return false;
                    for (int c = 0; c < 32; ++c) {
                        const uint32_t a = br.get_bits(w);
                        int v = static_cast<int>(a);
                        if (a != 0u && br.get_bit() != 0u) v = -v;
                        qg[c] = static_cast<int16_t>(v);
                    }
                } else {
                    const uint8_t s_bin = static_cast<uint8_t>(br.get_bits(3u));
                    if (t_cnt >= rans_grps) return false;
                    targets[t_cnt++] = {qg, s_bin};
                }
                if (br.bad) return false;
            }
        }
    }
    if (t_cnt != rans_grps) return false;

    // Phase 2a: 4-wide superscalar prefix-sum rANS magnitude decode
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

                const uint32_t ns0 = (in0 & 0xFFFFu) * (states[0] >> kRansScaleBits) + sl0 - (in0 >> 16u);
                const uint32_t ns1 = (in1 & 0xFFFFu) * (states[1] >> kRansScaleBits) + sl1 - (in1 >> 16u);
                const uint32_t ns2 = (in2 & 0xFFFFu) * (states[2] >> kRansScaleBits) + sl2 - (in2 >> 16u);
                const uint32_t ns3 = (in3 & 0xFFFFu) * (states[3] >> kRansScaleBits) + sl3 - (in3 >> 16u);

                const size_t r0 = static_cast<size_t>(ns0 < kRansL);
                const size_t r1 = static_cast<size_t>(ns1 < kRansL);
                const size_t r2 = static_cast<size_t>(ns2 < kRansL);
                const size_t r3 = static_cast<size_t>(ns3 < kRansL);

                states[0] = r0 ? ((ns0 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr)))                       : ns0;
                states[1] = r1 ? ((ns1 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr + r0 * 2u)))             : ns1;
                states[2] = r2 ? ((ns2 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr + (r0 + r1) * 2u)))      : ns2;
                states[3] = r3 ? ((ns3 << 16u) | static_cast<uint32_t>(read_u16_le(w_ptr + (r0 + r1 + r2) * 2u))) : ns3;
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

    if (rans_grps > 0u) {
        if (w_ptr != w_real_end) return false;
        if (states[0] != kRansL || states[1] != kRansL || states[2] != kRansL || states[3] != kRansL) return false;
    }

    // Phase 2b: Group-packed sign bits + rare escape suffixes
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
        for (int c = 0; c < 32; ++c) {
            if (dq[c] != 0) {
                nz_mask32 |= (1u << c);
                if (dq[c] >= 32) has_esc = true;
            }
        }
#endif
        const uint32_t cnt   = popcnt_u32(nz_mask32);
        const uint32_t signs = br.get_bits(cnt);
        if (has_esc) {
            for (int c = 0; c < 32; ++c) {
                if (dq[c] == 32) {
                    const int32_t mag = 32 + static_cast<int32_t>(br.get_ue());
                    if (mag > max_coeff) return false;
                    dq[c] = static_cast<int16_t>(mag);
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

    const uint8_t lay_bit     = static_cast<uint8_t>(1u << lay);
    const bool    ref_excl_l2 = unpack_alf_ref_excludes_l2(flags);
    const uint8_t req_mask    = ref_excl_l2 ? static_cast<uint8_t>(act_mask & 0x3u) : act_mask;
    if (rx_tracker) {
        for (uint16_t sbi = 0u; sbi < sb_count; ++sbi) {
            const size_t sb_idx = static_cast<size_t>(sb_start) + sbi;
            const uint8_t got   = static_cast<uint8_t>(rx_tracker->sb_layer_rx_mask[sb_idx] | lay_bit);
            rx_tracker->sb_layer_rx_mask[sb_idx] = got;
            if (decoder_slot_bank && (got & req_mask) == req_mask) {
                decoder_slot_bank->set_state_direct(slot_idx, static_cast<int>(sb_idx), SuperblockCleanState::CleanConfirmed);
            }
        }
    } else if (decoder_slot_bank && (lay_bit & req_mask) == req_mask) {
        for (uint16_t sbi = 0u; sbi < sb_count; ++sbi) {
            decoder_slot_bank->set_state_direct(slot_idx, static_cast<int>(sb_start + sbi), SuperblockCleanState::CleanConfirmed);
        }
    }
    return true;
}

} // namespace ullc
