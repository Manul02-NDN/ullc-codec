#include "ullc/ois_observer.hpp"
#include "ullc/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace ullc {

namespace {

inline int clamp_coord(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline uint8_t sample_4tap_u8_helper(const uint8_t* img, int w, int h, int stride, double x, double y) noexcept {
    const int x_q4 = static_cast<int>(std::llround(x * 16.0));
    const int y_q4 = static_cast<int>(std::llround(y * 16.0));
    const int32_t s6 = sample_4tap_catmull_q4_s6(img, w, h, stride, x_q4, y_q4);
    const int v = (s6 + 32) >> 6;
    return static_cast<uint8_t>((v < 0) ? 0 : ((v > 255) ? 255 : v));
}

// Robust 2-parameter IRLS (Huber) linear fit y_obs_i ~ c0 + c1 * yn_i
void fit_huber_line_1d(const std::vector<double>& yn, const std::vector<double>& obs, double& out_c0, double& out_c1) noexcept {
    const size_t n = obs.size();
    if (n == 0u) { out_c0 = 0.0; out_c1 = 0.0; return; }

    std::vector<double> sorted = obs;
    std::sort(sorted.begin(), sorted.end());
    double c0 = (n & 1u) ? sorted[n / 2u] : 0.5 * (sorted[n / 2u - 1u] + sorted[n / 2u]);
    double c1 = 0.0;

    if (n < 4u) {
        out_c0 = c0;
        out_c1 = 0.0;
        return;
    }

    constexpr double kHuberDelta = 1.25; // pixels
    for (int iter = 0; iter < 4; ++iter) {
        double s_w = 0.0, s_wy = 0.0, s_wy2 = 0.0, s_wz = 0.0, s_wyz = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double res = obs[i] - (c0 + c1 * yn[i]);
            const double a = std::abs(res);
            const double w = (a <= kHuberDelta) ? 1.0 : (kHuberDelta / a);
            s_w   += w;
            s_wy  += w * yn[i];
            s_wy2 += w * yn[i] * yn[i];
            s_wz  += w * obs[i];
            s_wyz += w * yn[i] * obs[i];
        }
        // Small Tikhonov prior on slope c1 (+0.05) to prevent collinear horizontal patches from ill-conditioning
        s_wy2 += 0.05;
        const double det = s_w * s_wy2 - s_wy * s_wy;
        if (std::abs(det) < 1e-9) break;
        c0 = ( s_wy2 * s_wz - s_wy * s_wyz) / det;
        c1 = (-s_wy  * s_wz + s_w  * s_wyz) / det;
    }
    out_c0 = c0;
    out_c1 = c1;
}

} // namespace

VirtualOis4DofResult estimate_virtual_ois_4dof(
    const uint8_t* cur_y,
    int cur_stride,
    const uint8_t* imu_warped_ref_y,
    int ref_stride,
    int width,
    int height,
    int max_search_px,
    int min_patch_grad) noexcept
{
    VirtualOis4DofResult out{};
    if (!cur_y || !imu_warped_ref_y || width < 128 || height < 128) return out;
    max_search_px = std::clamp(max_search_px, 2, 32);

    struct PatchCand {
        int px;
        int py;
        int grad;
    };
    std::vector<PatchCand> cands;
    cands.reserve(256);

    const int margin_x = std::max(32, max_search_px + 16);
    const int margin_y = std::max(32, max_search_px + 16);
    const int step_x = std::max(32, (width - 2 * margin_x) / 8);
    const int step_y = std::max(32, (height - 2 * margin_y) / 6);

    for (int py = margin_y; py + 32 <= height - margin_y; py += step_y) {
        for (int px = margin_x; px + 32 <= width - margin_x; px += step_x) {
            int g = 0;
            for (int r = 2; r < 30; r += 4) {
                const uint8_t* row = cur_y + (py + r) * cur_stride + px;
                const uint8_t* rn  = cur_y + (py + r + 2) * cur_stride + px;
                for (int c = 2; c < 30; c += 4) {
                    g += std::abs(static_cast<int>(row[c + 2]) - static_cast<int>(row[c])) +
                         std::abs(static_cast<int>(rn[c])      - static_cast<int>(row[c]));
                }
            }
            if (g >= min_patch_grad) {
                cands.push_back({px, py, g});
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const PatchCand& a, const PatchCand& b) {
        return a.grad > b.grad;
    });
    if (cands.size() > 12u) cands.resize(12u);
    if (cands.size() < 3u) return out;

    std::vector<double> yn_vec, dx_vec, dy_vec;
    yn_vec.reserve(cands.size());
    dx_vec.reserve(cands.size());
    dy_vec.reserve(cands.size());

    for (const auto& pc : cands) {
        auto sad_int = [&](int ox, int oy) -> int {
            int sad = 0;
            for (int r = 0; r < 32; r += 2) {
                const int ry = clamp_coord(pc.py + r + oy, 0, height - 1);
                const uint8_t* cr = cur_y + (pc.py + r) * cur_stride + pc.px;
                const uint8_t* rr = imu_warped_ref_y + ry * ref_stride;
                for (int c = 0; c < 32; c += 2) {
                    const int rx = clamp_coord(pc.px + c + ox, 0, width - 1);
                    sad += std::abs(static_cast<int>(cr[c]) - static_cast<int>(rr[rx]));
                }
            }
            return sad;
        };

        int best_ox = 0, best_oy = 0;
        int best_s = sad_int(0, 0);
        for (int oy = -max_search_px; oy <= max_search_px; oy += 2) {
            for (int ox = -max_search_px; ox <= max_search_px; ox += 2) {
                const int s = sad_int(ox, oy) + (std::abs(ox) + std::abs(oy));
                if (s < best_s) { best_s = s; best_ox = ox; best_oy = oy; }
            }
        }
        const int cx0 = best_ox, cy0 = best_oy;
        for (int oy = std::max(-max_search_px, cy0 - 2); oy <= std::min(max_search_px, cy0 + 2); ++oy) {
            for (int ox = std::max(-max_search_px, cx0 - 2); ox <= std::min(max_search_px, cx0 + 2); ++ox) {
                const int s = sad_int(ox, oy) + (std::abs(ox) + std::abs(oy));
                if (s < best_s) { best_s = s; best_ox = ox; best_oy = oy; }
            }
        }

        auto sad_sub = [&](double ddx, double ddy) -> double {
            int sad = 0;
            for (int r = 0; r < 32; r += 2) {
                const uint8_t* cr = cur_y + (pc.py + r) * cur_stride + pc.px;
                for (int c = 0; c < 32; c += 2) {
                    const uint8_t pred = sample_4tap_u8_helper(
                        imu_warped_ref_y, width, height, ref_stride,
                        static_cast<double>(pc.px + c) + ddx,
                        static_cast<double>(pc.py + r) + ddy);
                    sad += std::abs(static_cast<int>(cr[c]) - static_cast<int>(pred));
                }
            }
            return static_cast<double>(sad) + 0.5 * (std::abs(ddx) + std::abs(ddy));
        };

        double qx = static_cast<double>(best_ox);
        double qy = static_cast<double>(best_oy);
        double best_qs = sad_sub(qx, qy);
        const double z_qs = sad_sub(0.0, 0.0);
        if (z_qs <= best_qs) { qx = 0.0; qy = 0.0; best_qs = z_qs; }

        for (double step : {0.5, 0.25}) {
            const double bx = qx, by = qy;
            for (double oy : {-step, 0.0, step}) {
                for (double ox : {-step, 0.0, step}) {
                    if (ox == 0.0 && oy == 0.0) continue;
                    const double s = sad_sub(bx + ox, by + oy);
                    if (s < best_qs) { best_qs = s; qx = bx + ox; qy = by + oy; }
                }
            }
        }

        const double yn = (static_cast<double>(pc.py + 16) - 0.5 * static_cast<double>(height)) / static_cast<double>(height);
        yn_vec.push_back(yn);
        dx_vec.push_back(qx);
        dy_vec.push_back(qy);
    }

    double dx0 = 0.0, dx1 = 0.0, dy0 = 0.0, dy1 = 0.0;
    fit_huber_line_1d(yn_vec, dx_vec, dx0, dx1);
    fit_huber_line_1d(yn_vec, dy_vec, dy0, dy1);

    // Monotonicity gate: verify across all selected textured patches that 4-DOF strictly beats (0,0,0,0)!
    double tot_zero = 0.0, tot_4dof = 0.0;
    for (const auto& pc : cands) {
        const double y_mid = static_cast<double>(pc.py + 16);
        const double s_dx = dx0 + dx1 * ((y_mid - 0.5 * static_cast<double>(height)) / static_cast<double>(height));
        const double s_dy = dy0 + dy1 * ((y_mid - 0.5 * static_cast<double>(height)) / static_cast<double>(height));
        for (int r = 0; r < 32; r += 4) {
            const uint8_t* cr = cur_y + (pc.py + r) * cur_stride + pc.px;
            for (int c = 0; c < 32; c += 4) {
                const uint8_t p0 = imu_warped_ref_y[(pc.py + r) * ref_stride + (pc.px + c)];
                const uint8_t p4 = sample_4tap_u8_helper(
                    imu_warped_ref_y, width, height, ref_stride,
                    static_cast<double>(pc.px + c) + s_dx,
                    static_cast<double>(pc.py + r) + s_dy);
                tot_zero += std::abs(static_cast<int>(cr[c]) - static_cast<int>(p0));
                tot_4dof += std::abs(static_cast<int>(cr[c]) - static_cast<int>(p4));
            }
        }
    }

    out.valid_patches = static_cast<int>(cands.size());
    if (tot_4dof < tot_zero) {
        out.dx0 = dx0;
        out.dy0 = dy0;
        out.dx1 = dx1;
        out.dy1 = dy1;
        out.accepted = true;
    }
    return out;
}

WhipAnchorDelayGate::WhipAnchorDelayGate(
    int holdoff_frames,
    double whip_threshold_deg_s,
    double settle_threshold_deg_s) noexcept
    : holdoff_cfg_(std::max(1, holdoff_frames)),
      whip_thresh_(whip_threshold_deg_s),
      settle_thresh_(settle_threshold_deg_s) {}

bool WhipAnchorDelayGate::step_and_can_lock_anchor(double omega_mag_deg_s) noexcept {
    if (omega_mag_deg_s >= whip_thresh_) {
        whip_latched_ = true;
        holdoff_remaining_ = holdoff_cfg_;
        return false;
    }
    if (whip_latched_) {
        if (omega_mag_deg_s >= settle_thresh_) {
            // Still decelerating from fast whip: keep holdoff armed at full 15 frames (250 ms)
            holdoff_remaining_ = holdoff_cfg_;
            return false;
        }
        if (holdoff_remaining_ > 0) {
            --holdoff_remaining_;
            if (holdoff_remaining_ == 0) {
                whip_latched_ = false;
                return true; // Sensor-Shift OIS spring rebound settled -> freeze crisp anchor!
            }
            return false;
        }
        whip_latched_ = false;
    }
    return true;
}

} // namespace ullc
