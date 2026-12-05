#include "ullc/delta_solver.hpp"

#include <algorithm>
#include <cmath>

namespace ullc {

namespace {

inline uint16_t clamp_u16(double v) noexcept {
    if (v < 1.0) return 1u;
    if (v > 65535.0) return 65535u;
    return static_cast<uint16_t>(std::llround(v));
}

} // namespace

std::array<uint16_t, kProbeCount> build_delta_probe_grid_q4(
    uint16_t prev_delta_q4,
    uint16_t delta_min_q4,
    uint16_t delta_emergency_q4) noexcept
{
    delta_min_q4 = std::max<uint16_t>(delta_min_q4, 1u);
    prev_delta_q4 = std::max<uint16_t>(prev_delta_q4, delta_min_q4);
    const double d_prev = static_cast<double>(prev_delta_q4);
    const double d_hi = std::max(std::round(6.0 * d_prev),
                                 static_cast<double>(std::max<uint16_t>(delta_emergency_q4, uint16_t(delta_min_q4 + 5u))));

    std::array<uint16_t, kProbeCount> grid{};

    if (std::round(0.65 * d_prev) <= static_cast<double>(delta_min_q4)) {
        // Static floor regime: keep probe[0] = Δ_min, preserve exact prev_delta at probe[1] (if > Δ_min),
        // and stretch remaining upper points geometrically up to Δ_hi without duplicate nodes.
        grid[0] = delta_min_q4;
        grid[1] = std::max<uint16_t>(static_cast<uint16_t>(delta_min_q4 + 1u), prev_delta_q4);
        const double r = std::pow(d_hi / static_cast<double>(grid[1]), 0.25);
        double cur = static_cast<double>(grid[1]);
        for (int i = 2; i < kProbeCount - 1; ++i) {
            cur *= r;
            grid[static_cast<size_t>(i)] = std::max<uint16_t>(
                static_cast<uint16_t>(grid[static_cast<size_t>(i - 1)] + 1u),
                clamp_u16(cur));
        }
        grid[5] = std::max<uint16_t>(static_cast<uint16_t>(grid[4] + 1u), clamp_u16(d_hi));
        return grid;
    }

    // Active motion regime: lower local nodes {0.35, 0.65, 1.00} * prev_delta,
    // upper nodes stretched geometrically by r = (Δ_hi / Δ_2)^(1/3) up to Δ_hi.
    grid[0] = std::max<uint16_t>(delta_min_q4, clamp_u16(0.35 * d_prev));
    grid[1] = std::max<uint16_t>(static_cast<uint16_t>(grid[0] + 1u), clamp_u16(0.65 * d_prev));
    grid[2] = std::max<uint16_t>(static_cast<uint16_t>(grid[1] + 1u), prev_delta_q4);

    const double d2 = static_cast<double>(grid[2]);
    const double eff_hi = std::max(d_hi, d2 + 3.0);
    const double r = std::cbrt(eff_hi / d2);

    grid[3] = std::max<uint16_t>(static_cast<uint16_t>(grid[2] + 1u), clamp_u16(d2 * r));
    grid[4] = std::max<uint16_t>(static_cast<uint16_t>(grid[3] + 1u), clamp_u16(d2 * r * r));
    grid[5] = std::max<uint16_t>(static_cast<uint16_t>(grid[4] + 1u), clamp_u16(eff_hi));
    return grid;
}

uint16_t solve_frame_delta_q4(
    const std::array<uint16_t, kProbeCount>& probe_q4,
    const std::array<uint32_t, kProbeCount>& probe_bits,
    uint32_t target_frame_bits) noexcept
{
    if (target_frame_bits == 0u) return probe_q4.back();

    // Enforce monotone non-increasing envelope on measured probe bits (defensive guard)
    std::array<double, kProbeCount> r_bits{};
    r_bits[0] = std::max(1.0, static_cast<double>(probe_bits[0]));
    for (size_t i = 1; i < kProbeCount; ++i) {
        r_bits[i] = std::min(r_bits[i - 1], std::max(1.0, static_cast<double>(probe_bits[i])));
    }

    const double target = static_cast<double>(target_frame_bits);
    if (target >= r_bits[0]) return probe_q4[0];
    if (target <= r_bits[kProbeCount - 1]) return probe_q4[kProbeCount - 1];

    const double log_target = std::log(target);
    for (size_t i = 0; i + 1 < kProbeCount; ++i) {
        if (target <= r_bits[i] && target >= r_bits[i + 1]) {
            const double lr0 = std::log(r_bits[i]);
            const double lr1 = std::log(r_bits[i + 1]);
            const double ld0 = std::log(static_cast<double>(probe_q4[i]));
            const double ld1 = std::log(static_cast<double>(probe_q4[i + 1]));
            const double denom = lr1 - lr0;
            if (std::abs(denom) < 1e-9) {
                return probe_q4[i];
            }
            const double t = std::clamp((log_target - lr0) / denom, 0.0, 1.0);
            const double solved = std::exp(ld0 + t * (ld1 - ld0));
            return std::clamp<uint16_t>(clamp_u16(solved), probe_q4[0], probe_q4[kProbeCount - 1]);
        }
    }
    return probe_q4[2];
}

namespace {

uint32_t eval_monotone_curve_bits(
    const std::array<uint16_t, kProbeCount>& probe_q4,
    const std::array<uint32_t, kProbeCount>& probe_bits,
    uint16_t delta_q4) noexcept
{
    std::array<double, kProbeCount> r{};
    r[0] = std::max(1.0, static_cast<double>(probe_bits[0]));
    for (size_t i = 1; i < kProbeCount; ++i) {
        r[i] = std::min(r[i - 1], std::max(1.0, static_cast<double>(probe_bits[i])));
    }
    if (delta_q4 <= probe_q4[0]) return static_cast<uint32_t>(std::llround(r[0]));
    if (delta_q4 >= probe_q4[kProbeCount - 1]) return static_cast<uint32_t>(std::llround(r[kProbeCount - 1]));

    const double ld = std::log(static_cast<double>(delta_q4));
    for (size_t i = 0; i + 1 < kProbeCount; ++i) {
        if (delta_q4 >= probe_q4[i] && delta_q4 <= probe_q4[i + 1]) {
            const double ld0 = std::log(static_cast<double>(probe_q4[i]));
            const double ld1 = std::log(static_cast<double>(probe_q4[i + 1]));
            const double denom = ld1 - ld0;
            if (denom <= 1e-9) return static_cast<uint32_t>(std::llround(r[i]));
            const double t = std::clamp((ld - ld0) / denom, 0.0, 1.0);
            const double lr = std::log(r[i]) + t * (std::log(r[i + 1]) - std::log(r[i]));
            return static_cast<uint32_t>(std::max(1LL, std::llround(std::exp(lr))));
        }
    }
    return static_cast<uint32_t>(std::llround(r[2]));
}

} // namespace

DualProbeSolveResult solve_frame_delta_nonref_aware_q4(
    const std::array<uint16_t, kProbeCount>& probe_q4,
    const std::array<uint32_t, kProbeCount>& probe_all_bits,
    const std::array<uint32_t, kProbeCount>& probe_u0u1_bits,
    uint32_t target_reliable_bits,
    uint32_t target_total_bits,
    bool ref_excludes_l2) noexcept
{
    DualProbeSolveResult out{};
    if (!ref_excludes_l2) {
        out.delta_q4             = solve_frame_delta_q4(probe_q4, probe_all_bits, target_total_bits);
        out.l2_step_scale_q8     = kLumaLayerScaleQ8[2];
        out.est_u0u1_bits        = eval_monotone_curve_bits(probe_q4, probe_u0u1_bits, out.delta_q4);
        out.spare_u2_budget_bits = (target_total_bits > out.est_u0u1_bits) ? (target_total_bits - out.est_u0u1_bits) : 0u;
        return out;
    }

    // Active congestion (`ref_excludes_l2 == 1`):
    // Solve Δ* EXCLUSIVELY against `probe_u0u1_bits` so unsubtracted temporal L2 detail NEVER steals U0+U1 budget!
    const uint32_t rel_budget = (target_reliable_bits > 0u) ? target_reliable_bits : target_total_bits;
    out.delta_q4             = solve_frame_delta_q4(probe_q4, probe_u0u1_bits, rel_budget);
    out.l2_step_scale_q8     = kNonRefL2CombinedScaleQ8; // 2.10x Δ* on opportunistic L2
    out.est_u0u1_bits        = eval_monotone_curve_bits(probe_q4, probe_u0u1_bits, out.delta_q4);
    out.spare_u2_budget_bits = (target_total_bits > out.est_u0u1_bits) ? (target_total_bits - out.est_u0u1_bits) : 0u;
    return out;
}

} // namespace ullc
