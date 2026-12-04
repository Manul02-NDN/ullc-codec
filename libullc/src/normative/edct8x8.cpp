#include "ullc/types.hpp"

#include <algorithm>
#include <cstdint>

namespace ullc {

namespace {

inline int16_t clamp_sym_i16(int32_t v) noexcept {
    if (v > 32767) return 32767;
    if (v < -32767) return -32767;
    return static_cast<int16_t>(v);
}

// Normative fixed-point 1D 8-point Loeffler-style integer DCT butterfly (Q13 trig constants).
// Unnormalized 1D energy gain = 8 (2D energy gain G_fdct = 64). Zero floating-point ops!
inline void fdct8_1d(const int32_t in[8], int32_t out[8]) noexcept {
    // Q13 fixed-point constants: round(sqrt(2) * cos(k * pi / 16) * 8192)
    constexpr int32_t kW1 = 11363; // sqrt(2) * cos(1 * pi / 16)
    constexpr int32_t kW3 = 9633;  // sqrt(2) * cos(3 * pi / 16)
    constexpr int32_t kW5 = 6436;  // sqrt(2) * cos(5 * pi / 16)
    constexpr int32_t kW6 = 4433;  // sqrt(2) * cos(6 * pi / 16)
    constexpr int32_t kS6 = 10703; // sqrt(2) * sin(6 * pi / 16)
    constexpr int32_t kW7 = 2260;  // sqrt(2) * cos(7 * pi / 16)

    const int32_t s07 = in[0] + in[7];
    const int32_t d07 = in[0] - in[7];
    const int32_t s16 = in[1] + in[6];
    const int32_t d16 = in[1] - in[6];
    const int32_t s25 = in[2] + in[5];
    const int32_t d25 = in[2] - in[5];
    const int32_t s34 = in[3] + in[4];
    const int32_t d34 = in[3] - in[4];

    // Even part (unnormalized Loeffler DC/Nyquist: exact integer butterfly, 0 multiplications)
    const int32_t e0 = s07 + s34;
    const int32_t e3 = s07 - s34;
    const int32_t e1 = s16 + s25;
    const int32_t e2 = s16 - s25;

    out[0] = e0 + e1;
    out[4] = e0 - e1;
    out[2] = (e2 * kW6 + e3 * kS6 + 4096) >> 13;
    out[6] = (e3 * kW6 - e2 * kS6 + 4096) >> 13;

    // Odd part (bit-exact transpose of idct8_1d odd part in Q13)
    out[1] = (d07 * kW1 + d16 * kW3 + d25 * kW5 + d34 * kW7 + 4096) >> 13;
    out[3] = (d07 * kW3 - d16 * kW7 - d25 * kW1 - d34 * kW5 + 4096) >> 13;
    out[5] = (d07 * kW5 - d16 * kW1 + d25 * kW7 + d34 * kW3 + 4096) >> 13;
    out[7] = (d07 * kW7 - d16 * kW5 + d25 * kW3 - d34 * kW1 + 4096) >> 13;
}

inline void idct8_1d(const int32_t in[8], int32_t out[8]) noexcept {
    constexpr int32_t kW1 = 11363;
    constexpr int32_t kW3 = 9633;
    constexpr int32_t kW5 = 6436;
    constexpr int32_t kW6 = 4433;
    constexpr int32_t kS6 = 10703;
    constexpr int32_t kW7 = 2260;

    // Even transpose
    const int32_t p0 = in[0] + in[4];
    const int32_t p1 = in[0] - in[4];
    const int32_t p2 = (in[2] * kW6 - in[6] * kS6 + 4096) >> 13;
    const int32_t p3 = (in[2] * kS6 + in[6] * kW6 + 4096) >> 13;

    const int32_t s07 = p0 + p3;
    const int32_t s34 = p0 - p3;
    const int32_t s16 = p1 + p2;
    const int32_t s25 = p1 - p2;

    // Odd transpose (max magnitude <= 32767 * 29692 = 9.73e8 < INT32_MAX)
    const int32_t d07 = (in[1] * kW1 + in[3] * kW3 + in[5] * kW5 + in[7] * kW7 + 4096) >> 13;
    const int32_t d16 = (in[1] * kW3 - in[3] * kW7 - in[5] * kW1 - in[7] * kW5 + 4096) >> 13;
    const int32_t d25 = (in[1] * kW5 - in[3] * kW1 + in[5] * kW7 + in[7] * kW3 + 4096) >> 13;
    const int32_t d34 = (in[1] * kW7 - in[3] * kW5 + in[5] * kW3 - in[7] * kW1 + 4096) >> 13;

    // Divide 1D energy gain of 8 -> >> 3
    out[0] = (s07 + d07 + 4) >> 3;
    out[7] = (s07 - d07 + 4) >> 3;
    out[1] = (s16 + d16 + 4) >> 3;
    out[6] = (s16 - d16 + 4) >> 3;
    out[2] = (s25 + d25 + 4) >> 3;
    out[5] = (s25 - d25 + 4) >> 3;
    out[3] = (s34 + d34 + 4) >> 3;
    out[4] = (s34 - d34 + 4) >> 3;
}

} // namespace

void forward_edct8x8(const int16_t* residual64, int16_t* coeff64, int bit_depth) noexcept {
    const int prec = std::clamp(10 - bit_depth, 0, 2);
    int32_t tmp[64];

    for (int r = 0; r < 8; ++r) {
        int32_t row_in[8];
        for (int c = 0; c < 8; ++c) {
            row_in[c] = static_cast<int32_t>(residual64[r * 8 + c]) << prec;
        }
        fdct8_1d(row_in, &tmp[r * 8]);
    }

    for (int c = 0; c < 8; ++c) {
        int32_t col_in[8];
        int32_t col_out[8];
        for (int r = 0; r < 8; ++r) {
            col_in[r] = tmp[r * 8 + c];
        }
        fdct8_1d(col_in, col_out);
        for (int r = 0; r < 8; ++r) {
            coeff64[r * 8 + c] = clamp_sym_i16(col_out[r]);
        }
    }
}

void inverse_edct8x8(const int16_t* coeff64, int16_t* recon_residual64, int bit_depth) noexcept {
    const int prec = std::clamp(10 - bit_depth, 0, 2);
    int32_t tmp[64];

    for (int c = 0; c < 8; ++c) {
        int32_t col_in[8];
        int32_t col_out[8];
        for (int r = 0; r < 8; ++r) {
            col_in[r] = static_cast<int32_t>(coeff64[r * 8 + c]);
        }
        idct8_1d(col_in, col_out);
        for (int r = 0; r < 8; ++r) {
            tmp[r * 8 + c] = col_out[r];
        }
    }

    const int32_t round_bias = (prec > 0) ? (1 << (prec - 1)) : 0;
    for (int r = 0; r < 8; ++r) {
        int32_t row_out[8];
        idct8_1d(&tmp[r * 8], row_out);
        for (int c = 0; c < 8; ++c) {
            const int32_t val = (row_out[c] + round_bias) >> prec;
            recon_residual64[r * 8 + c] = clamp_sym_i16(val);
        }
    }
}

} // namespace ullc
