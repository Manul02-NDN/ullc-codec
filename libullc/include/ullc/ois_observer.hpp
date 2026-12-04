#pragma once

#include <cstdint>

namespace ullc {

// Linear 4-DOF focal-plane OIS model across normalized vertical coordinate y_norm = (y - H/2) / H in [-0.5, +0.5]:
//   dx_ois(y) = dx0 + dx1 * ((y - 0.5 * H) / H)
//   dy_ois(y) = dy0 + dy1 * ((y - 0.5 * H) / H)
// Captures both mean closed-telemetry OIS shift (dx0, dy0) and intra-frame rolling-shutter OIS velocity skew
// (dx1, dy1, e.g. ~3.1 px top-to-bottom skew during 400 px/s Sensor-Shift spring rebound on iPhone).
struct VirtualOis4DofResult {
    double dx0 = 0.0;
    double dy0 = 0.0;
    double dx1 = 0.0;
    double dy1 = 0.0;
    int    valid_patches = 0;
    bool   accepted = false;

    constexpr double shift_x_at_row(double y, int height) const noexcept {
        return (height > 0) ? (dx0 + dx1 * ((y - 0.5 * static_cast<double>(height)) / static_cast<double>(height))) : dx0;
    }

    constexpr double shift_y_at_row(double y, int height) const noexcept {
        return (height > 0) ? (dy0 + dy1 * ((y - 0.5 * static_cast<double>(height)) / static_cast<double>(height))) : dy0;
    }
};

// Estimates the non-normative 4-DOF Virtual OIS trend on top-12 highest-gradient 32x32 interior patches
// relative to an already IMU-warped (or baseline-shifted) reference luma buffer `imu_warped_ref_y`.
// Flat walls/sky below `min_patch_grad` are automatically rejected; accepted == true iff total SAD strictly improves.
VirtualOis4DofResult estimate_virtual_ois_4dof(
    const uint8_t* cur_y,
    int cur_stride,
    const uint8_t* imu_warped_ref_y,
    int ref_stride,
    int width,
    int height,
    int max_search_px = 12,
    int min_patch_grad = 96
) noexcept;

// Empirical H5 Closed-OIS Post-Whip Anchor Delay Gate (verified on iPhone 13 mini Sensor-Shift OIS):
// After angular velocity exceeds `whip_threshold_deg_s` (100 deg/s), holds off clean Anchor-Slot locking
// for `holdoff_frames` (15 frames == 250 ms @ 60 fps) after |omega| drops below `settle_threshold_deg_s`
// so the +/-35.5 px (127 um) mechanical OIS spring rebound finishes before freezing S_anchor.
class WhipAnchorDelayGate {
public:
    explicit WhipAnchorDelayGate(
        int holdoff_frames = 15,
        double whip_threshold_deg_s = 100.0,
        double settle_threshold_deg_s = 25.0
    ) noexcept;

    // Updates state with current frame's IMU angular speed |omega| in deg/s; returns true if S_anchor lock is allowed.
    bool step_and_can_lock_anchor(double omega_mag_deg_s) noexcept;

    int remaining_holdoff() const noexcept { return holdoff_remaining_; }

private:
    int    holdoff_cfg_       = 15;
    double whip_thresh_       = 100.0;
    double settle_thresh_     = 25.0;
    bool   whip_latched_      = false;
    int    holdoff_remaining_ = 0;
};

} // namespace ullc
