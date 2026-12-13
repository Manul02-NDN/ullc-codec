#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "ullc/d3d11_receiver.hpp"

namespace ullc {

// Closed-loop Wi-Fi adaptive bitrate controller driven by 60 Hz `C(t)` receiver feedback:
//   1) Pre-loss congestion avoidance (`-6%` gentle trim, 110 ms RTT cooldown) when EW-RLC FEC heals >= 2 pkts
//      in a single frame, L2 drops occur, or receiver `qdel_p99` climbs >= 26 ms (well below 100 ms studio ceiling).
//   2) Unrecovered loss backoff (`-15%` step down, 110 ms RTT cooldown) when `clean_sb_count < expected_sbs`.
//   3) Smooth additive recovery (`+1.5%/frame` after 12 clean frames) back to 100% nominal bitrate with zero spikes.
//   4) Ignores pure Tally/idle `C(t)` pings (`is_tally_or_idle_ping == true`) so scene cuts never cut bitrate.
class WifiClosedLoopRateController {
public:
    static constexpr double   kMinScale      = 0.35;
    static constexpr uint64_t kCutCooldownNs = 110'000'000ULL;

    void reset() noexcept {
        scale_              = 1.0;
        last_eval_fid_      = 0u;
        prev_fec_recovered_ = 0u;
        fec_initialized_    = false;
        last_cut_ns_        = 0ull;
        clean_streak_       = 0u;
        recent_fec_hold_    = 0u;
    }

    void on_feedback(const UllcCtrlFeedbackWire& fb, uint16_t expected_sbs, uint64_t now_ns) noexcept {
        if (fb.is_tally_or_idle_ping) return;
        if (fb.acked_frame_id == 0u) return;

        // Handle transmitter stream restart
        if (last_eval_fid_ > 180u && (fb.acked_frame_id + 120u) < last_eval_fid_) {
            last_eval_fid_   = 0u;
            fec_initialized_ = false;
        }
        if (fb.acked_frame_id <= last_eval_fid_) return;
        last_eval_fid_ = fb.acked_frame_id;

        uint32_t fec_delta = 0u;
        if (fec_initialized_ && fb.fec_recovered >= prev_fec_recovered_) {
            fec_delta = fb.fec_recovered - prev_fec_recovered_;
        }
        prev_fec_recovered_ = fb.fec_recovered;
        fec_initialized_    = true;

        const uint8_t qdel_p99_ms      = static_cast<uint8_t>((fb.reserved >> 24u) & 0xFFu);
        const bool    unrecovered_loss = (expected_sbs > 0u) && (fb.clean_sb_count < expected_sbs);
        const bool    pre_loss_warn    = (!unrecovered_loss) &&
                                         (fec_delta >= 2u || fb.lost_l2_pkts > 0u || qdel_p99_ms >= 26u);
        const bool    cooldown_ready   = (now_ns == 0ull || last_cut_ns_ == 0ull ||
                                          (now_ns >= last_cut_ns_ && (now_ns - last_cut_ns_) >= kCutCooldownNs));

        if (unrecovered_loss) {
            clean_streak_ = 0u;
            if (cooldown_ready) {
                scale_       = std::max(kMinScale, scale_ * 0.85);
                last_cut_ns_ = now_ns;
            }
        } else if (pre_loss_warn) {
            clean_streak_    = 0u;
            recent_fec_hold_ = 20u;
            if (cooldown_ready) {
                scale_       = std::max(kMinScale, scale_ * 0.94);
                last_cut_ns_ = now_ns;
            }
        } else {
            if (fec_delta == 1u) {
                recent_fec_hold_ = 12u;
            } else if (recent_fec_hold_ > 0u) {
                --recent_fec_hold_;
            }
            ++clean_streak_;
            if (clean_streak_ >= 12u && (qdel_p99_ms == 0u || qdel_p99_ms <= 18u)) {
                scale_ = std::min(1.0, scale_ + 0.015);
            }
        }
    }

    uint32_t effective_kbps(uint32_t base_kbps, double thermal_scale = 1.0) const noexcept {
        if (base_kbps == 0u) return 6000u;
        const uint32_t min_floor = (base_kbps <= 6000u)
                                       ? std::max<uint32_t>(3500u, static_cast<uint32_t>(double(base_kbps) * 0.60))
                                       : std::max<uint32_t>(6000u, static_cast<uint32_t>(double(base_kbps) * kMinScale));
        const double scaled = double(base_kbps) * std::clamp(thermal_scale, 0.35, 1.0) * scale_;
        return std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(scaled)),
                                    std::min(base_kbps, min_floor),
                                    base_kbps);
    }

    double scale() const noexcept { return scale_; }

    uint8_t scale_pct() const noexcept {
        return static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(scale_ * 100.0)), 35, 100));
    }

    // 0 = Clean Wi-Fi, 1 = Proactive FEC healing bursts, 2 = Closed-loop adaptive bitrate trim active
    uint8_t link_grade() const noexcept {
        if (scale_ < 0.96) return 2u;
        if (recent_fec_hold_ > 0u) return 1u;
        return 0u;
    }

private:
    double   scale_              = 1.0;
    uint32_t last_eval_fid_      = 0u;
    uint32_t prev_fec_recovered_ = 0u;
    bool     fec_initialized_    = false;
    uint64_t last_cut_ns_        = 0ull;
    uint32_t clean_streak_       = 0u;
    uint32_t recent_fec_hold_    = 0u;
};

} // namespace ullc
