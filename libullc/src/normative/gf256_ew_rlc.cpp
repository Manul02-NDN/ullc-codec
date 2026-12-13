#include "ullc/gf256_ew_rlc.hpp"

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#elif defined(__SSSE3__) || defined(_M_X64) || defined(_M_AMD64)
#define ULLC_HAS_X86_SSSE3 1
#include <tmmintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#pragma warning(push)
#pragma warning(disable : 4324) // structure padded due to alignas(16)
#endif

#include <algorithm>
#include <cstring>

namespace ullc {

namespace {

// Normative GF(2^8) ROM over primitive polynomial p(x) = x^8 + x^4 + x^3 + x^2 + 1 (0x11D), generator alpha = 2.
// Built with strictly integer operations (0 FP instructions!).
struct Gf256Rom {
    uint8_t exp_tbl[512]{};
    uint8_t log_tbl[256]{};
    uint8_t inv_tbl[256]{};
    alignas(16) uint8_t mul_lo[256][16]{}; // mul_lo[c][x] = gf_mul(c, x)        for x in [0..15]
    alignas(16) uint8_t mul_hi[256][16]{}; // mul_hi[c][x] = gf_mul(c, x << 4)   for x in [0..15]

    constexpr Gf256Rom() noexcept {
        uint32_t x = 1u;
        for (uint32_t i = 0u; i < 255u; ++i) {
            exp_tbl[i]        = static_cast<uint8_t>(x);
            exp_tbl[i + 255u] = static_cast<uint8_t>(x);
            log_tbl[x]        = static_cast<uint8_t>(i);
            x <<= 1u;
            if ((x & 0x100u) != 0u) {
                x ^= 0x11Du;
            }
        }
        exp_tbl[510] = exp_tbl[0];
        exp_tbl[511] = exp_tbl[1];
        inv_tbl[0]   = 0u;
        for (uint32_t a = 1u; a < 256u; ++a) {
            inv_tbl[a] = exp_tbl[255u - static_cast<uint32_t>(log_tbl[a])];
        }

        for (uint32_t c = 1u; c < 256u; ++c) {
            const uint32_t lc = log_tbl[c];
            for (uint32_t nib = 1u; nib < 16u; ++nib) {
                mul_lo[c][nib] = exp_tbl[lc + static_cast<uint32_t>(log_tbl[nib])];
                mul_hi[c][nib] = exp_tbl[lc + static_cast<uint32_t>(log_tbl[nib << 4u])];
            }
        }
    }
};

const Gf256Rom& gf_rom() noexcept {
    static constexpr Gf256Rom kRom{};
    return kRom;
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

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    write_u32_le(p + 0u, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    write_u32_le(p + 4u, static_cast<uint32_t>(v >> 32u));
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

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p + 0u))
         | (static_cast<uint64_t>(read_u32_le(p + 4u)) << 32u);
}

// Identical word-accelerated 32-bit FNV-1a digest used by `rans4.cpp`
inline uint32_t fnv1a_32_wire(const uint8_t* data, size_t len, uint32_t hash = 0x811C9DC5u) noexcept {
    size_t i = 0u;
    for (; i + 4u <= len; i += 4u) {
        const uint32_t w = read_u32_le(data + i);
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

inline uint32_t ctz_u64_nz(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64) || defined(_M_ARM64))
    unsigned long idx = 0ul;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    uint32_t n = 0u;
    while ((x & 1ull) == 0ull) { x >>= 1u; ++n; }
    return n;
#endif
}

} // namespace

uint8_t gf256_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    const Gf256Rom& rom = gf_rom();
    return rom.exp_tbl[static_cast<uint32_t>(rom.log_tbl[a]) + static_cast<uint32_t>(rom.log_tbl[b])];
}

uint8_t gf256_inv(uint8_t a) noexcept {
    return gf_rom().inv_tbl[a];
}

uint8_t gf256_cauchy_coeff(uint8_t parity_id, uint8_t src_seq_in_gen) noexcept {
    if (src_seq_in_gen >= kCauchyMaxSrc) return 0u;
    const uint8_t x_m = static_cast<uint8_t>(kCauchyMaxSrc + (parity_id & 63u)); // [192..255]
    return gf_rom().inv_tbl[static_cast<uint8_t>(x_m ^ src_seq_in_gen)];
}

void gf256_mul_add_region(uint8_t* dst, const uint8_t* src, uint8_t coeff, size_t len) noexcept {
    if (coeff == 0u || len == 0u) return;
    size_t i = 0u;

    if (coeff == 1u) {
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
        for (; i + 64u <= len; i += 64u) {
            vst1q_u8(dst + i +  0u, veorq_u8(vld1q_u8(dst + i +  0u), vld1q_u8(src + i +  0u)));
            vst1q_u8(dst + i + 16u, veorq_u8(vld1q_u8(dst + i + 16u), vld1q_u8(src + i + 16u)));
            vst1q_u8(dst + i + 32u, veorq_u8(vld1q_u8(dst + i + 32u), vld1q_u8(src + i + 32u)));
            vst1q_u8(dst + i + 48u, veorq_u8(vld1q_u8(dst + i + 48u), vld1q_u8(src + i + 48u)));
        }
        for (; i + 16u <= len; i += 16u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i)));
        }
#elif defined(ULLC_HAS_X86_SSSE3)
        for (; i + 64u <= len; i += 64u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i +  0u),
                             _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i +  0u)),
                                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i +  0u))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u),
                             _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u)),
                                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u),
                             _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 32u)),
                                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u),
                             _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 48u)),
                                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48u))));
        }
        for (; i + 16u <= len; i += 16u) {
            const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
            const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, s));
        }
#endif
        for (; i < len; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
        }
        return;
    }

    const Gf256Rom& rom = gf_rom();
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    const uint8x16_t tbl_lo = vld1q_u8(rom.mul_lo[coeff]);
    const uint8x16_t tbl_hi = vld1q_u8(rom.mul_hi[coeff]);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; i + 64u <= len; i += 64u) {
        const uint8x16_t s0 = vld1q_u8(src + i +  0u);
        const uint8x16_t s1 = vld1q_u8(src + i + 16u);
        const uint8x16_t s2 = vld1q_u8(src + i + 32u);
        const uint8x16_t s3 = vld1q_u8(src + i + 48u);

        const uint8x16_t p0 = veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s0, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s0, 4)));
        const uint8x16_t p1 = veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s1, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s1, 4)));
        const uint8x16_t p2 = veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s2, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s2, 4)));
        const uint8x16_t p3 = veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s3, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s3, 4)));

        vst1q_u8(dst + i +  0u, veorq_u8(vld1q_u8(dst + i +  0u), p0));
        vst1q_u8(dst + i + 16u, veorq_u8(vld1q_u8(dst + i + 16u), p1));
        vst1q_u8(dst + i + 32u, veorq_u8(vld1q_u8(dst + i + 32u), p2));
        vst1q_u8(dst + i + 48u, veorq_u8(vld1q_u8(dst + i + 48u), p3));
    }
    for (; i + 16u <= len; i += 16u) {
        const uint8x16_t s = vld1q_u8(src + i);
        const uint8x16_t p = veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s, 4)));
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), p));
    }
#elif defined(ULLC_HAS_X86_SSSE3)
    const __m128i tbl_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(rom.mul_lo[coeff]));
    const __m128i tbl_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(rom.mul_hi[coeff]));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (; i + 64u <= len; i += 64u) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i +  0u));
        const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        const __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u));
        const __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48u));

        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, _mm_and_si128(s0, mask0f)),
                                         _mm_shuffle_epi8(tbl_hi, _mm_and_si128(_mm_srli_epi16(s0, 4), mask0f)));
        const __m128i p1 = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, _mm_and_si128(s1, mask0f)),
                                         _mm_shuffle_epi8(tbl_hi, _mm_and_si128(_mm_srli_epi16(s1, 4), mask0f)));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, _mm_and_si128(s2, mask0f)),
                                         _mm_shuffle_epi8(tbl_hi, _mm_and_si128(_mm_srli_epi16(s2, 4), mask0f)));
        const __m128i p3 = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, _mm_and_si128(s3, mask0f)),
                                         _mm_shuffle_epi8(tbl_hi, _mm_and_si128(_mm_srli_epi16(s3, 4), mask0f)));

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i +  0u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i +  0u)), p0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u)), p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 32u)), p2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 48u)), p3));
    }
    for (; i + 16u <= len; i += 16u) {
        const __m128i s  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i lo = _mm_and_si128(s, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(s, 4), mask0f);
        const __m128i p  = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, lo), _mm_shuffle_epi8(tbl_hi, hi));
        const __m128i d  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, p));
    }
#endif
    const uint8_t* lo_t = rom.mul_lo[coeff];
    const uint8_t* hi_t = rom.mul_hi[coeff];
    for (; i < len; ++i) {
        const uint8_t s = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ lo_t[s & 0x0Fu] ^ hi_t[s >> 4u]);
    }
}

void gf256_mul_scale_region(uint8_t* buf, uint8_t coeff, size_t len) noexcept {
    if (len == 0u || coeff == 1u) return;
    if (coeff == 0u) {
        std::memset(buf, 0, len);
        return;
    }
    const Gf256Rom& rom = gf_rom();
    size_t i = 0u;
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    const uint8x16_t tbl_lo = vld1q_u8(rom.mul_lo[coeff]);
    const uint8x16_t tbl_hi = vld1q_u8(rom.mul_hi[coeff]);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; i + 16u <= len; i += 16u) {
        const uint8x16_t s = vld1q_u8(buf + i);
        vst1q_u8(buf + i, veorq_u8(vqtbl1q_u8(tbl_lo, vandq_u8(s, mask0f)), vqtbl1q_u8(tbl_hi, vshrq_n_u8(s, 4))));
    }
#elif defined(ULLC_HAS_X86_SSSE3)
    const __m128i tbl_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(rom.mul_lo[coeff]));
    const __m128i tbl_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(rom.mul_hi[coeff]));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (; i + 16u <= len; i += 16u) {
        const __m128i s  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
        const __m128i lo = _mm_and_si128(s, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(s, 4), mask0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buf + i),
                         _mm_xor_si128(_mm_shuffle_epi8(tbl_lo, lo), _mm_shuffle_epi8(tbl_hi, hi)));
    }
#endif
    const uint8_t* lo_t = rom.mul_lo[coeff];
    const uint8_t* hi_t = rom.mul_hi[coeff];
    for (; i < len; ++i) {
        const uint8_t s = buf[i];
        buf[i] = static_cast<uint8_t>(lo_t[s & 0x0Fu] ^ hi_t[s >> 4u]);
    }
}

void stamp_alf_stream_and_fec_tag(AlfPacket& pkt, uint16_t stream_id, uint8_t gen_id, uint8_t seq_in_gen) noexcept {
    if (pkt.size < kAlfHeaderBytes) return;
    uint8_t* b = pkt.bytes.data();
    const uint8_t  b_low  = static_cast<uint8_t>(b[16] & 0x0Fu);
    const uint16_t rg_low = static_cast<uint16_t>(read_u16_le(b + 24u) & 0x03FFu);

    b[16] = static_cast<uint8_t>(static_cast<uint32_t>(b_low)
                               | ((static_cast<uint32_t>(gen_id) & 0x03u) << 4u)
                               | ((static_cast<uint32_t>(seq_in_gen) >> 6u) << 6u));
    write_u16_le(b + 24u, static_cast<uint16_t>(static_cast<uint32_t>(rg_low)
                                              | ((static_cast<uint32_t>(seq_in_gen) & 0x3Fu) << 10u)));
    write_u16_le(b + 26u, stream_id);

    const uint16_t pay_bytes = static_cast<uint16_t>(read_u16_le(b + 22u) & 0x07FFu);
    uint32_t h = fnv1a_32_wire(b, 28u);
    h = fnv1a_32_wire(b + kAlfHeaderBytes, pay_bytes, h);
    write_u32_le(b + 28u, h);
}

void stamp_alf_epoch_and_res(AlfPacket& pkt, uint8_t epoch_id, bool is_720p) noexcept {
    if (pkt.size < kAlfHeaderBytes) return;
    uint8_t* b = pkt.bytes.data();
    const uint16_t fwd_low = static_cast<uint16_t>(read_u16_le(b + 20u) & 0x07FFu);
    const uint16_t pay_low = static_cast<uint16_t>(read_u16_le(b + 22u) & 0x07FFu);
    const uint16_t fwd_packed = static_cast<uint16_t>(
        static_cast<uint32_t>(fwd_low)
        | (is_720p ? 0x0800u : 0u)
        | ((static_cast<uint32_t>(epoch_id) & 0x0Fu) << 12u));
    const uint16_t pay_packed = static_cast<uint16_t>(
        static_cast<uint32_t>(pay_low)
        | (((static_cast<uint32_t>(epoch_id) >> 4u) & 0x0Fu) << 12u));
    write_u16_le(b + 20u, fwd_packed);
    write_u16_le(b + 22u, pay_packed);

    uint32_t h = fnv1a_32_wire(b, 28u);
    h = fnv1a_32_wire(b + kAlfHeaderBytes, pay_low, h);
    write_u32_le(b + 28u, h);
}

void EwRlcEncoder::reset_frame(uint32_t frame_id, uint16_t stream_id) noexcept {
    has_frame_      = true;
    frame_id_       = frame_id;
    stream_id_      = stream_id;
    cur_gen_               = 0u;
    since_last_u0_         = 0u;
    since_last_u01_        = 0u;
    nonempty_batches_seen_ = 0u;
    for (size_t g = 0u; g < kMaxFecGenerations; ++g) {
        next_parity_[g] = 0u;
        gen_cnt_[g]     = 0u;
        if (gens_[g].size() < kCauchyMaxSrc) {
            gens_[g].resize(kCauchyMaxSrc);
        }
    }
}

void EwRlcEncoder::emit_window_parity(uint8_t gen_id,
                                      EwWindowKind kind,
                                      bool is_tail_flush,
                                      uint8_t batch_id,
                                      bool tally_on_air,
                                      std::vector<EwRlcRepairPacket>& out_repairs)
{
    const uint8_t n_src = gen_cnt_[gen_id];
    if (n_src == 0u || next_parity_[gen_id] >= kCauchyMaxParity) return;

    const uint8_t max_take = (kind == EwWindowKind::U0_Window) ? cfg_.w0_u0_window_pkts : cfg_.w01_u0u1_window_pkts;
    if (max_take == 0u) return;

    uint64_t col_mask[3]{0ull, 0ull, 0ull};
    uint8_t  taken     = 0u;
    uint8_t  win_first = n_src;
    uint8_t  win_last  = 0u;
    uint16_t max_code  = 0u;

    // Scan newest -> oldest across ALL [0 .. n_src - 1] columns in this 192-pkt Cauchy generation (zero 64-pkt horizon cutoff!)
    for (int idx = static_cast<int>(n_src) - 1; idx >= 0 && taken < max_take; --idx) {
        const uint8_t y = static_cast<uint8_t>(idx);
        const StoredSource& ss = gens_[gen_id][y];
        if (kind == EwWindowKind::U0_Window && !ss.is_u0) continue;
        if (taken == 0u) win_last = y;
        win_first = y;
        col_mask[y >> 6u] |= (1ull << (y & 63u));
        ++taken;
        max_code = std::max<uint16_t>(max_code, ss.code_len);
    }
    if (taken == 0u || max_code == 0u) return;

    const uint8_t parity_id = next_parity_[gen_id]++;
    EwRlcRepairPacket rep{};
    uint8_t* dst_code = rep.bytes.data() + kEwRlcHeaderBytes;
    std::memset(dst_code, 0, max_code);

    for (uint8_t y = win_first; y <= win_last; ++y) {
        if (((col_mask[y >> 6u] >> (y & 63u)) & 1ull) == 0ull) continue;
        const StoredSource& ss = gens_[gen_id][y];
        const uint8_t coeff = gf256_cauchy_coeff(parity_id, y);
        gf256_mul_add_region(dst_code, ss.code_vec.data(), coeff, ss.code_len);
    }

    uint8_t* hdr = rep.bytes.data();
    const uint8_t fl = static_cast<uint8_t>(((kind == EwWindowKind::U01_Expanding) ? 1u : 0u)
                                          | (is_tail_flush ? 2u : 0u)
                                          | (tally_on_air ? 0x80u : 0u));
    write_u32_le(hdr +  0u, kEwRlcMagicVer);
    write_u32_le(hdr +  4u, frame_id_);
    write_u16_le(hdr +  8u, stream_id_);
    hdr[10] = gen_id;
    hdr[11] = parity_id;
    hdr[12] = win_first;
    hdr[13] = win_last;
    hdr[14] = fl;
    hdr[15] = static_cast<uint8_t>(batch_id & 0x0Fu);
    write_u64_le(hdr + 16u, col_mask[0]);
    write_u64_le(hdr + 24u, col_mask[1]);
    write_u64_le(hdr + 32u, col_mask[2]);
    write_u16_le(hdr + 40u, max_code);
    write_u16_le(hdr + 42u, 0u);

    uint32_t h = fnv1a_32_wire(hdr, 44u);
    h = fnv1a_32_wire(dst_code, max_code, h);
    write_u32_le(hdr + 44u, h);

    rep.size = static_cast<uint16_t>(kEwRlcHeaderBytes + max_code);
    out_repairs.push_back(rep);
}

void EwRlcEncoder::encode_batch(std::span<AlfPacket> batch_pkts,
                                uint32_t frame_id,
                                uint16_t stream_id,
                                uint8_t  batch_id,
                                bool     is_last_batch_of_frame,
                                std::vector<EwRlcRepairPacket>& out_repairs)
{
    if (!has_frame_ || frame_id != frame_id_ || stream_id != stream_id_) {
        reset_frame(frame_id, stream_id);
    }
    bool tally_on_air = true;

    for (AlfPacket& pkt : batch_pkts) {
        if (pkt.size < kAlfHeaderBytes || pkt.size > kAlfMaxDatagramBytes) continue;
        tally_on_air = (pkt.tally() == TallyState::ProgramOnAir);
        const SubbandLayer lay = pkt.layer();
        const bool protect_l2  = !pkt.ref_excludes_l2();
        if (lay == SubbandLayer::L2_Detail && !protect_l2) {
            if (stream_id != 0u) {
                stamp_alf_stream_and_fec_tag(pkt, stream_id, 0u, 0u);
            }
            continue;
        }

        if (gen_cnt_[cur_gen_] >= kCauchyMaxSrc) {
            if (static_cast<uint32_t>(cur_gen_) + 1u < kMaxFecGenerations) {
                const uint8_t n_tf_u0 = std::max<uint8_t>(1u, cfg_.tail_flush_u0_parities);
                for (uint8_t r = 0u; r < n_tf_u0; ++r) {
                    emit_window_parity(cur_gen_, EwWindowKind::U0_Window, true, batch_id, tally_on_air, out_repairs);
                }
                since_last_u0_ = 0u;
                if (cfg_.u01_period_batches > 0u || cfg_.tail_flush_u01_parities > 0u) {
                    emit_window_parity(cur_gen_, EwWindowKind::U01_Expanding, true, batch_id, tally_on_air, out_repairs);
                    since_last_u01_ = 0u;
                }
                ++cur_gen_;
            } else {
                continue;
            }
        }

        const uint8_t seq = gen_cnt_[cur_gen_]++;
        stamp_alf_stream_and_fec_tag(pkt, stream_id, cur_gen_, seq);

        StoredSource& ss = gens_[cur_gen_][seq];
        ss.code_len = static_cast<uint16_t>(2u + pkt.size);
        ss.is_u0    = (lay == SubbandLayer::L0_Base);
        write_u16_le(ss.code_vec.data(), pkt.size);
        std::memcpy(ss.code_vec.data() + 2u, pkt.bytes.data(), pkt.size);

        if (ss.is_u0 && cfg_.u0_parities_per_batch > 0u && cfg_.w0_u0_window_pkts >= 4u) {
            ++since_last_u0_;
            const uint8_t half_w0 = static_cast<uint8_t>(cfg_.w0_u0_window_pkts >> 1u);
            if (since_last_u0_ >= half_w0) {
                emit_window_parity(cur_gen_, EwWindowKind::U0_Window, false, batch_id, tally_on_air, out_repairs);
                since_last_u0_ = 0u;
            }
        }

        if (cfg_.u01_period_batches > 0u && cfg_.w01_u0u1_window_pkts >= 4u) {
            ++since_last_u01_;
            const uint8_t half_w01 = static_cast<uint8_t>(cfg_.w01_u0u1_window_pkts >> 1u);
            if (since_last_u01_ >= half_w01) {
                emit_window_parity(cur_gen_, EwWindowKind::U01_Expanding, false, batch_id, tally_on_air, out_repairs);
                since_last_u01_ = 0u;
            }
        }
    }

    if (!batch_pkts.empty()) {
        ++nonempty_batches_seen_;
    }
    for (uint8_t r = 0u; r < cfg_.u0_parities_per_batch; ++r) {
        emit_window_parity(cur_gen_, EwWindowKind::U0_Window, false, batch_id, tally_on_air, out_repairs);
    }
    since_last_u0_ = 0u;
    if (cfg_.u01_period_batches > 0u && since_last_u01_ > 0u && nonempty_batches_seen_ > 0u &&
        (static_cast<uint32_t>(nonempty_batches_seen_) % cfg_.u01_period_batches) == 0u) {
        emit_window_parity(cur_gen_, EwWindowKind::U01_Expanding, false, batch_id, tally_on_air, out_repairs);
        since_last_u01_ = 0u;
    }
    if (is_last_batch_of_frame) {
        for (uint8_t r = 0u; r < cfg_.tail_flush_u0_parities; ++r) {
            emit_window_parity(cur_gen_, EwWindowKind::U0_Window, true, batch_id, tally_on_air, out_repairs);
        }
        for (uint8_t r = 0u; r < cfg_.tail_flush_u01_parities; ++r) {
            emit_window_parity(cur_gen_, EwWindowKind::U01_Expanding, true, batch_id, tally_on_air, out_repairs);
        }
        has_frame_ = false; // Seal frame so subsequent frame (or repeated benchmark iteration) starts clean!
    }
}

void EwRlcDecoder::reset_frame(uint32_t frame_id) noexcept {
    has_frame_ = true;
    frame_id_  = frame_id;
    for (GenState& gs : gens_) {
        gs.known_mask[0]        = 0ull;
        gs.known_mask[1]        = 0ull;
        gs.known_mask[2]        = 0ull;
        gs.active_pivot_mask[0] = 0ull;
        gs.active_pivot_mask[1] = 0ull;
        gs.active_pivot_mask[2] = 0ull;
        gs.pivot_slot.fill(-1);
        for (PivotRow& pr : gs.pool) {
            pr.active = false;
        }
    }
}

int EwRlcDecoder::alloc_pivot_slot(GenState& gs) noexcept {
    for (size_t s = 0u; s < kCauchyMaxParity; ++s) {
        if (!gs.pool[s].active) return static_cast<int>(s);
    }
    return -1;
}

void EwRlcDecoder::insert_reduced_row(GenState& gs, PivotRow& row) {
    for (uint32_t w = 0u; w < 3u; ++w) {
        while (row.nz_mask[w] != 0ull) {
            const uint32_t bit = ctz_u64_nz(row.nz_mask[w]);
            const uint32_t j   = w * 64u + bit;
            const uint8_t  cj  = row.coeff[j];
            if (cj == 0u) {
                row.nz_mask[w] &= ~(1ull << bit);
                continue;
            }
            const int pslot = gs.pivot_slot[j];
            if (pslot >= 0) {
                const PivotRow& pj = gs.pool[static_cast<size_t>(pslot)];
                const uint16_t mlen = std::max<uint16_t>(row.code_len, pj.code_len);
                if (mlen > row.code_len) {
                    std::memset(row.rhs.data() + row.code_len, 0, mlen - row.code_len);
                    row.code_len = mlen;
                }
                for (uint32_t pw = w; pw < 3u; ++pw) {
                    uint64_t pm = pj.nz_mask[pw];
                    while (pm != 0ull) {
                        const uint32_t pb = ctz_u64_nz(pm);
                        pm &= (pm - 1ull);
                        const uint32_t k  = pw * 64u + pb;
                        const uint8_t  nv = static_cast<uint8_t>(row.coeff[k] ^ gf256_mul(cj, pj.coeff[k]));
                        row.coeff[k] = nv;
                        if (nv != 0u) row.nz_mask[pw] |=  (1ull << pb);
                        else          row.nz_mask[pw] &= ~(1ull << pb);
                    }
                }
                gf256_mul_add_region(row.rhs.data(), pj.rhs.data(), cj, pj.code_len);
            } else {
                const int slot = alloc_pivot_slot(gs);
                if (slot < 0) return;

                const uint8_t inv = gf256_inv(cj);
                if (inv != 1u) {
                    for (uint32_t rw = w; rw < 3u; ++rw) {
                        uint64_t rm = row.nz_mask[rw];
                        while (rm != 0ull) {
                            const uint32_t rb = ctz_u64_nz(rm);
                            rm &= (rm - 1ull);
                            const uint32_t k = rw * 64u + rb;
                            row.coeff[k] = gf256_mul(row.coeff[k], inv);
                        }
                    }
                    gf256_mul_scale_region(row.rhs.data(), inv, row.code_len);
                }

                // RREF upward back-substitution into existing active pivots `p < j` (`O(e^2)`!)
                for (uint32_t uw = 0u; uw <= w; ++uw) {
                    uint64_t am = gs.active_pivot_mask[uw];
                    while (am != 0ull) {
                        const uint32_t ub = ctz_u64_nz(am);
                        am &= (am - 1ull);
                        const uint32_t p = uw * 64u + ub;
                        if (p >= j) break;
                        PivotRow& up = gs.pool[static_cast<size_t>(gs.pivot_slot[p])];
                        const uint8_t f = up.coeff[j];
                        if (f == 0u) continue;
                        const uint16_t mlen = std::max<uint16_t>(up.code_len, row.code_len);
                        if (mlen > up.code_len) {
                            std::memset(up.rhs.data() + up.code_len, 0, mlen - up.code_len);
                            up.code_len = mlen;
                        }
                        for (uint32_t rw = w; rw < 3u; ++rw) {
                            uint64_t rm = row.nz_mask[rw];
                            while (rm != 0ull) {
                                const uint32_t rb = ctz_u64_nz(rm);
                                rm &= (rm - 1ull);
                                const uint32_t k  = rw * 64u + rb;
                                const uint8_t  nv = static_cast<uint8_t>(up.coeff[k] ^ gf256_mul(f, row.coeff[k]));
                                up.coeff[k] = nv;
                                if (nv != 0u) up.nz_mask[rw] |=  (1ull << rb);
                                else          up.nz_mask[rw] &= ~(1ull << rb);
                            }
                        }
                        gf256_mul_add_region(up.rhs.data(), row.rhs.data(), f, row.code_len);
                    }
                }

                row.active    = true;
                row.pivot_col = static_cast<uint8_t>(j);
                gs.pool[static_cast<size_t>(slot)] = row;
                gs.pivot_slot[j]                   = static_cast<int8_t>(slot);
                gs.active_pivot_mask[w]           |= (1ull << bit);
                return;
            }
        }
    }
}

void EwRlcDecoder::try_extract_solved(uint8_t gen_id, std::vector<AlfPacket>& out_recovered) {
    GenState& gs = gens_[gen_id];
    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t w = 0u; w < 3u; ++w) {
            uint64_t am = gs.active_pivot_mask[w];
            while (am != 0ull) {
                const uint32_t bit = ctz_u64_nz(am);
                am &= (am - 1ull);
                const uint32_t col   = w * 64u + bit;
                const int      pslot = gs.pivot_slot[col];
                if (pslot < 0) continue;
                PivotRow& pr = gs.pool[static_cast<size_t>(pslot)];

                const uint64_t only_col = (1ull << bit);
                const bool weight_one   = (pr.nz_mask[w] == only_col)
                                       && (pr.nz_mask[(w + 1u) % 3u] == 0ull)
                                       && (pr.nz_mask[(w + 2u) % 3u] == 0ull);
                if (!weight_one) continue;

                // Weight-1 RREF pivot (`pr.coeff[col] == 1`): `pr.rhs` IS `[u16_le(true_len) || D_col]`!
                const uint16_t true_len = read_u16_le(pr.rhs.data());
                pr.active               = false;
                gs.pivot_slot[col]      = -1;
                gs.active_pivot_mask[w] &= ~only_col;

                if (true_len < kAlfHeaderBytes || true_len > kAlfMaxDatagramBytes || static_cast<size_t>(2u) + true_len > pr.code_len) {
                    continue;
                }
                const uint8_t* raw_pkt   = pr.rhs.data() + 2u;
                const uint16_t pay_bytes = static_cast<uint16_t>(read_u16_le(raw_pkt + 22u) & 0x07FFu);
                const uint32_t pkt_magic = read_u32_le(raw_pkt + 0u);
                if ((pkt_magic != kAlfMagicVer && pkt_magic != kAlfMagicVerHe) || kAlfHeaderBytes + pay_bytes != true_len) {
                    continue;
                }
                uint32_t h = fnv1a_32_wire(raw_pkt, 28u);
                h = fnv1a_32_wire(raw_pkt + kAlfHeaderBytes, pay_bytes, h);
                if (h != read_u32_le(raw_pkt + 28u)) {
                    continue;
                }

                AlfPacket rec{};
                rec.size = true_len;
                std::memcpy(rec.bytes.data(), raw_pkt, true_len);
                out_recovered.push_back(rec);
                ++recovered_cnt_;

                const uint16_t clen    = static_cast<uint16_t>(2u + true_len);
                gs.known_mask[w]      |= only_col;
                gs.known_code_len[col] = clen;
                std::memcpy(gs.known_vec[col].data(), pr.rhs.data(), clen);

                // Back-substitute newly recovered `col` into any remaining active upper pivots `p < col`!
                for (uint32_t uw = 0u; uw <= w; ++uw) {
                    uint64_t um = gs.active_pivot_mask[uw];
                    while (um != 0ull) {
                        const uint32_t ub = ctz_u64_nz(um);
                        um &= (um - 1ull);
                        const uint32_t p = uw * 64u + ub;
                        if (p >= col) break;
                        PivotRow& up = gs.pool[static_cast<size_t>(gs.pivot_slot[p])];
                        const uint8_t f = up.coeff[col];
                        if (f == 0u) continue;
                        up.coeff[col]   = 0u;
                        up.nz_mask[w]  &= ~only_col;
                        const uint16_t need = std::max<uint16_t>(up.code_len, clen);
                        if (need > up.code_len) {
                            std::memset(up.rhs.data() + up.code_len, 0, need - up.code_len);
                            up.code_len = need;
                        }
                        gf256_mul_add_region(up.rhs.data(), gs.known_vec[col].data(), f, clen);
                    }
                }
                progress = true;
            }
        }
    }
}

void EwRlcDecoder::observe_source_packet(const AlfPacket& pkt, std::vector<AlfPacket>& out_recovered) {
    if (pkt.size < kAlfHeaderBytes || pkt.size > kAlfMaxDatagramBytes) return;
    if (pkt.layer() == SubbandLayer::L2_Detail && pkt.ref_excludes_l2()) return;

    const uint32_t fid = pkt.frame_id();
    if (!has_frame_ || fid != frame_id_) {
        reset_frame(fid);
    }
    const uint8_t gen_id = pkt.fec_gen_id();
    const uint8_t seq    = pkt.fec_seq_in_gen();
    if (gen_id >= kMaxFecGenerations || seq >= kCauchyMaxSrc) return;

    GenState&      gs   = gens_[gen_id];
    const uint32_t sw   = seq >> 6u;
    const uint64_t sbit = 1ull << (seq & 63u);
    if ((gs.known_mask[sw] & sbit) != 0ull) return;

    const uint16_t clen    = static_cast<uint16_t>(2u + pkt.size);
    gs.known_mask[sw]     |= sbit;
    gs.known_code_len[seq] = clen;
    write_u16_le(gs.known_vec[seq].data(), pkt.size);
    std::memcpy(gs.known_vec[seq].data() + 2u, pkt.bytes.data(), pkt.size);

    // O(1) fast-exit when no unresolved erasures are active (`99.9%` of in-order packets!)
    if ((gs.active_pivot_mask[0] | gs.active_pivot_mask[1] | gs.active_pivot_mask[2]) == 0ull) {
        return;
    }

    bool touched = false;
    const int pslot_seq = gs.pivot_slot[seq];
    if (pslot_seq >= 0) {
        PivotRow orphan = gs.pool[static_cast<size_t>(pslot_seq)];
        gs.pool[static_cast<size_t>(pslot_seq)].active = false;
        gs.pivot_slot[seq]        = -1;
        gs.active_pivot_mask[sw] &= ~sbit;

        orphan.coeff[seq]   = 0u;
        orphan.nz_mask[sw] &= ~sbit;
        const uint16_t need = std::max<uint16_t>(orphan.code_len, clen);
        if (need > orphan.code_len) {
            std::memset(orphan.rhs.data() + orphan.code_len, 0, need - orphan.code_len);
            orphan.code_len = need;
        }
        gf256_mul_add_region(orphan.rhs.data(), gs.known_vec[seq].data(), 1u, clen);
        insert_reduced_row(gs, orphan);
        touched = true;
    }

    for (uint32_t uw = 0u; uw <= sw; ++uw) {
        uint64_t um = gs.active_pivot_mask[uw];
        while (um != 0ull) {
            const uint32_t ub = ctz_u64_nz(um);
            um &= (um - 1ull);
            const uint32_t p = uw * 64u + ub;
            if (p >= seq) break;
            PivotRow& up = gs.pool[static_cast<size_t>(gs.pivot_slot[p])];
            const uint8_t f = up.coeff[seq];
            if (f == 0u) continue;
            up.coeff[seq]   = 0u;
            up.nz_mask[sw] &= ~sbit;
            const uint16_t need = std::max<uint16_t>(up.code_len, clen);
            if (need > up.code_len) {
                std::memset(up.rhs.data() + up.code_len, 0, need - up.code_len);
                up.code_len = need;
            }
            gf256_mul_add_region(up.rhs.data(), gs.known_vec[seq].data(), f, clen);
            touched = true;
        }
    }

    if (touched) {
        try_extract_solved(gen_id, out_recovered);
    }
}

bool EwRlcDecoder::ingest_repair_packet(std::span<const uint8_t> datagram, std::vector<AlfPacket>& out_recovered) {
    if (datagram.size() < kEwRlcHeaderBytes + 2u || datagram.size() > kEwRlcMaxWireBytes) return false;
    const uint8_t* b = datagram.data();
    if (read_u32_le(b + 0u) != kEwRlcMagicVer) return false;

    const uint32_t fid       = read_u32_le(b + 4u);
    const uint8_t  gen_id    = b[10];
    const uint8_t  parity_id = b[11];
    const uint8_t  win_first = b[12];
    const uint8_t  win_last  = b[13];
    const uint64_t col_mask[3] = {
        read_u64_le(b + 16u),
        read_u64_le(b + 24u),
        read_u64_le(b + 32u)
    };
    const uint16_t code_len  = read_u16_le(b + 40u);
    const uint32_t wire_fnv  = read_u32_le(b + 44u);

    if (gen_id >= kMaxFecGenerations || parity_id >= kCauchyMaxParity) return false;
    if (win_first > win_last || win_last >= kCauchyMaxSrc) return false;
    if (code_len < 2u || code_len > kEwRlcMaxCodeBytes || kEwRlcHeaderBytes + code_len != datagram.size()) return false;

    uint32_t h = fnv1a_32_wire(b, 44u);
    h = fnv1a_32_wire(b + kEwRlcHeaderBytes, code_len, h);
    if (h != wire_fnv) return false;

    if (!has_frame_ || fid != frame_id_) {
        reset_frame(fid);
    }

    GenState& gs = gens_[gen_id];
    const uint64_t missing[3] = {
        col_mask[0] & ~gs.known_mask[0],
        col_mask[1] & ~gs.known_mask[1],
        col_mask[2] & ~gs.known_mask[2]
    };
    // 0-Galois-op fast skip: if every source packet in `col_mask` is already known, this repair equation is redundant!
    if ((missing[0] | missing[1] | missing[2]) == 0ull) {
        return true;
    }

    PivotRow row{};
    row.code_len = code_len;
    std::memcpy(row.rhs.data(), b + kEwRlcHeaderBytes, code_len);

    for (uint32_t w = static_cast<uint32_t>(win_first >> 6u); w <= static_cast<uint32_t>(win_last >> 6u); ++w) {
        // 1) Substitute already-known source packets (`col_mask & gs.known_mask`) via SIMD `gf256_mul_add_region`
        uint64_t km = col_mask[w] & gs.known_mask[w];
        while (km != 0ull) {
            const uint32_t bit   = ctz_u64_nz(km);
            km &= (km - 1ull);
            const uint32_t y     = w * 64u + bit;
            const uint8_t  coeff = gf256_cauchy_coeff(parity_id, static_cast<uint8_t>(y));
            const uint16_t mlen  = std::max<uint16_t>(row.code_len, gs.known_code_len[y]);
            if (mlen > row.code_len) {
                std::memset(row.rhs.data() + row.code_len, 0, mlen - row.code_len);
                row.code_len = mlen;
            }
            gf256_mul_add_region(row.rhs.data(), gs.known_vec[y].data(), coeff, gs.known_code_len[y]);
        }
        // 2) Populate sparse `O(e)` unknown Cauchy coefficients (`missing[w]`)
        uint64_t mm = missing[w];
        row.nz_mask[w] = mm;
        while (mm != 0ull) {
            const uint32_t bit = ctz_u64_nz(mm);
            mm &= (mm - 1ull);
            const uint32_t y = w * 64u + bit;
            row.coeff[y] = gf256_cauchy_coeff(parity_id, static_cast<uint8_t>(y));
        }
    }

    insert_reduced_row(gs, row);
    try_extract_solved(gen_id, out_recovered);
    return true;
}

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace ullc
