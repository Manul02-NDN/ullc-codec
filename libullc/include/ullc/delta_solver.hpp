#pragma once

#include <array>
#include <cstdint>

#include "ullc/types.hpp"

namespace ullc {

// Extra quantization step multiplier applied to L2 (`g8..15, g20..23`) when `ref_excludes_l2 == 1`:
// `1.75x` in Q8 (`448 / 256`), raising effective L2 step from `1.20 * Δ*` to `2.10 * Δ*` (`538 / 256`)
// so unsubtracted temporal L2 energy never floods `CS0` during congestion!
inline constexpr uint16_t kNonRefL2ExtraScaleQ8    = 448u; // 1.75x in Q8
inline constexpr uint16_t kNonRefL2CombinedScaleQ8 = 538u; // round(1.20 * 1.75 * 256) = 2.10x in Q8

// Builds the 6-point adaptive probe grid Δ_probe[0..5] in Q4 fixed-point units (1.0 = 16):
std::array<uint16_t, kProbeCount> build_delta_probe_grid_q4(
    uint16_t prev_delta_q4,
    uint16_t delta_min_q4       = 16u,   // 1.0 in Q4
    uint16_t delta_emergency_q4 = 768u   // 48.0 in Q4
) noexcept;

// Solves optimal frame-wide quantizer step Δ* (in Q4 units) for target frame bit budget F
// from the 6 GPU-measured monotone rate points probe_bits[0..5] using piecewise log-log interpolation.
uint16_t solve_frame_delta_q4(
    const std::array<uint16_t, kProbeCount>& probe_q4,
    const std::array<uint32_t, kProbeCount>& probe_bits,
    uint32_t target_frame_bits
) noexcept;

struct DualProbeSolveResult {
    uint16_t delta_q4             = 16u;
    uint16_t l2_step_scale_q8     = kLumaLayerScaleQ8[2]; // 307 (1.20x) clean, 538 (2.10x) when ref_excludes_l2 == 1
    uint32_t est_u0u1_bits        = 0u;
    uint32_t spare_u2_budget_bits = 0u;
};

// Congestion-aware dual-probe Δ* solver (Gate M4 §6.4 — prevents `ref_excludes_l2 = 1` Δ* inflation!):
//   - When `ref_excludes_l2 == false`: solves `R_all(Δ*) <= target_total_bits` with standard `1.20x` L2 step.
//   - When `ref_excludes_l2 == true` : solves `R_{U0+U1}(Δ*) <= target_reliable_bits` STRICTLY from `probe_u0u1_bits`
//     (completely immune to unsubtracted L2 residual build-up!), boosts L2 step to `2.10x Δ*`, and allocates only
//     residual spare capacity `max(0, target_total_bits - R_{U0+U1}(Δ*))` to opportunistic `CS0` U2 packets.
DualProbeSolveResult solve_frame_delta_nonref_aware_q4(
    const std::array<uint16_t, kProbeCount>& probe_q4,
    const std::array<uint32_t, kProbeCount>& probe_all_bits,
    const std::array<uint32_t, kProbeCount>& probe_u0u1_bits,
    uint32_t target_reliable_bits,
    uint32_t target_total_bits,
    bool ref_excludes_l2
) noexcept;

// Asymmetric fast-attack / hysteresis-release controller for `ref_excludes_l2` (`0 -> 1` in 1 frame, `1 -> 0` after
// `clean_hold_frames` consecutive congestion-free frames with low TX backlog, preventing `0 <-> 1` QP pumping).
class RefExcludesL2Hysteresis {
public:
    static constexpr uint32_t kDefaultCleanHoldFrames = 30u;        // 0.50 s at 60 fps
    static constexpr int64_t  kMaxCleanBacklogNs      = 1'500'000LL;// <= 1.5 ms pacer backlog

    explicit constexpr RefExcludesL2Hysteresis(uint32_t clean_hold_frames = kDefaultCleanHoldFrames) noexcept
        : hold_frames_(clean_hold_frames ? clean_hold_frames : 1u) {}

    constexpr bool update(bool congestion_or_cs0_loss, int64_t pacer_backlog_ns = 0) noexcept {
        if (congestion_or_cs0_loss) {
            active_       = true;
            clean_streak_ = 0u;
            return true;
        }
        if (!active_) return false;
        if (pacer_backlog_ns <= kMaxCleanBacklogNs) {
            ++clean_streak_;
            if (clean_streak_ >= hold_frames_) {
                active_       = false;
                clean_streak_ = 0u;
            }
        } else {
            clean_streak_ = 0u;
        }
        return active_;
    }

    constexpr bool     active()       const noexcept { return active_; }
    constexpr uint32_t clean_streak() const noexcept { return clean_streak_; }

private:
    uint32_t hold_frames_  = kDefaultCleanHoldFrames;
    uint32_t clean_streak_ = 0u;
    bool     active_       = false;
};

} // namespace ullc
