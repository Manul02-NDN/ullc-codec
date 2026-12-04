#pragma once

#include <array>
#include <cstdint>

#include "ullc/types.hpp"

namespace ullc {

// Builds the 6-point adaptive probe grid Δ_probe[0..5] in Q4 fixed-point units (1.0 = 16):
//  - Preserves exact prev_delta_q4 near delta_min_q4 so static scenes interpolate with zero bias
//  - Enforces strict monotonicity probe[i] > probe[i-1] (prevents log(Δ_{i+1}/Δ_i) == 0)
//  - Stretches upper anchors geometrically to Δ_hi = max(round(6.0 * prev_delta), Δ_emergency)
//    eliminating blind gaps between steady-state grids and scene-cut emergency anchors.
std::array<uint16_t, kProbeCount> build_delta_probe_grid_q4(
    uint16_t prev_delta_q4,
    uint16_t delta_min_q4       = 16u,   // 1.0 in Q4
    uint16_t delta_emergency_q4 = 768u   // 48.0 in Q4
) noexcept;

// Solves optimal frame-wide quantizer step Δ* (in Q4 units) for target frame bit budget F
// from the 6 GPU-measured monotone rate points probe_bits[0..5] using piecewise log-log
// interpolation log R(log Δ) (< 5 us on mobile ARM64 / desktop x86_64).
uint16_t solve_frame_delta_q4(
    const std::array<uint16_t, kProbeCount>& probe_q4,
    const std::array<uint32_t, kProbeCount>& probe_bits,
    uint32_t target_frame_bits
) noexcept;

} // namespace ullc
