#include "ullc/types.hpp"

#include <cstdint>

namespace ullc {

uint16_t scale_step_q4(uint16_t base_delta_q4, uint16_t scale_q8) noexcept {
    const uint32_t scaled = (static_cast<uint32_t>(base_delta_q4) * static_cast<uint32_t>(scale_q8) + 128u) >> 8u;
    if (scaled < 1u) return 1u;
    if (scaled > 65535u) return 65535u;
    return static_cast<uint16_t>(scaled);
}

int16_t quantize_deadzone_q4(int16_t coeff, uint16_t delta_q4, uint16_t deadzone_xi_q16) noexcept {
    if (coeff == 0 || delta_q4 == 0u) return 0;
    const int32_t sign = (coeff < 0) ? -1 : 1;
    const uint32_t mag = static_cast<uint32_t>((coeff < 0) ? -static_cast<int32_t>(coeff) : static_cast<int32_t>(coeff));

    // Scale magnitude to Q4 to match delta_q4: q = floor((mag * 16 + xi * delta_q4 / 65536) / delta_q4)
    const uint64_t num_q20 = (static_cast<uint64_t>(mag) << 20u) +
                             static_cast<uint64_t>(deadzone_xi_q16) * static_cast<uint64_t>(delta_q4);
    const uint64_t den_q20 = static_cast<uint64_t>(delta_q4) << 16u;
    const uint64_t q_abs = num_q20 / den_q20;
    const int32_t q_clamped = (q_abs > 32767ull) ? 32767 : static_cast<int32_t>(q_abs);
    return static_cast<int16_t>(sign * q_clamped);
}

int16_t dequantize_centroid_q4(int16_t q, uint16_t delta_q4, uint16_t centroid_theta_q16) noexcept {
    if (q == 0 || delta_q4 == 0u) return 0;
    const int32_t sign = (q < 0) ? -1 : 1;
    const uint32_t mag = static_cast<uint32_t>((q < 0) ? -static_cast<int32_t>(q) : static_cast<int32_t>(q));

    // Reconstruct: round(((mag + theta_q16 / 65536) * delta_q4) / 16)
    const uint64_t scaled_q20 = ((static_cast<uint64_t>(mag) << 16u) + static_cast<uint64_t>(centroid_theta_q16)) *
                                static_cast<uint64_t>(delta_q4);
    const uint64_t recon_abs = (scaled_q20 + (1ull << 19u)) >> 20u;
    const int32_t recon_clamped = (recon_abs > 32767ull) ? 32767 : static_cast<int32_t>(recon_abs);
    return static_cast<int16_t>(sign * recon_clamped);
}

} // namespace ullc
