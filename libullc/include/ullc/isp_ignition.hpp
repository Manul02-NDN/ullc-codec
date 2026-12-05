#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ullc {

// Adaptive 16-frame P10 ISP Readout + Post-Processing Pre-Ignition Tracker (Gate M2/M3).
// Models `t_ready = t_start + t_exp + tau_rs + tau_ISP`:
//   - Subtracts explicit per-frame sensor exposure `t_exp` (`SENSOR_EXPOSURE_TIME`) so 8-9 ms outdoor/indoor
//     AE exposure jumps (`1/500s` <-> `1/100s`) cause ZERO timing offset.
//   - Tracks the 10th percentile `P10(tau_rs + tau_ISP)` over the last 16 frames and schedules primary GPU
//     1-WG pre-ignition `lead_ns` (`780 us`) before the earliest expected `P10` frame arrival.
//   - Provides `should_fire_keepwarm_pulse()` if a slow `P95` ISP frame lags by > `820 us` after primary ignition,
//     preventing `mali_kbase`'s ~1.0 ms runtime-PM autosuspend timer from re-gating the GPU back to 0 MHz!
class IspPreIgnitionTracker {
public:
    static constexpr size_t  kWindowFrames         = 16u;
    static constexpr int64_t kDefaultLeadNs        = 780'000LL; // 780 us before P10(t_ready)
    static constexpr int64_t kAutosuspendGuardNs   = 820'000LL; // refresh before ~1.0 ms mali_kbase autosuspend
    static constexpr int64_t kFallbackReadoutIspNs = 11'500'000LL;

    explicit IspPreIgnitionTracker(int64_t lead_ns = kDefaultLeadNs,
                                   int64_t autosuspend_guard_ns = kAutosuspendGuardNs) noexcept
        : lead_ns_(lead_ns), guard_ns_(autosuspend_guard_ns) {}

    // Records actual timestamps of a completed camera frame (all in monotonic nanoseconds)
    void observe_completed_frame(int64_t t_start_ns, int64_t t_exp_ns, int64_t t_ready_ns) noexcept {
        const int64_t delta_ro_isp = t_ready_ns - (t_start_ns + t_exp_ns);
        if (delta_ro_isp <= 0) return;
        ring_[head_] = delta_ro_isp;
        head_ = (head_ + 1u) % kWindowFrames;
        if (count_ < kWindowFrames) ++count_;
    }

    int64_t estimate_p10_readout_isp_ns() const noexcept {
        if (count_ == 0u) return kFallbackReadoutIspNs;
        std::array<int64_t, kWindowFrames> tmp{};
        for (size_t i = 0; i < count_; ++i) tmp[i] = ring_[i];
        std::sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(count_));
        // 10th percentile index: index 1 when count == 16 (robust against single outlier while catching fast ISP frames)
        const size_t idx10 = (count_ >= 10u) ? ((count_ * 10u) / 100u) : 0u;
        return tmp[idx10];
    }

    // Called inside Camera2 `onCaptureStarted(t_start_ns)` using current request's `t_exp_ns`
    int64_t next_ignition_timestamp_ns(int64_t t_start_ns, int64_t t_exp_ns) const noexcept {
        return t_start_ns + t_exp_ns + estimate_p10_readout_isp_ns() - lead_ns_;
    }

    // Checked while host prep thread awaits `onImageAvailable`: prevents re-entering 0 MHz on slow P95 ISP frames
    bool should_fire_keepwarm_pulse(int64_t now_ns, int64_t last_pulse_ns) const noexcept {
        return (now_ns - last_pulse_ns) >= guard_ns_;
    }

private:
    int64_t lead_ns_  = kDefaultLeadNs;
    int64_t guard_ns_ = kAutosuspendGuardNs;
    std::array<int64_t, kWindowFrames> ring_{};
    size_t head_  = 0u;
    size_t count_ = 0u;
};

} // namespace ullc
