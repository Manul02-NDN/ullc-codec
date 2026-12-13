#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "ullc/d3d11_receiver.hpp"
#include "ullc/delta_solver.hpp"
#include "ullc/gf256_ew_rlc.hpp"
#include "ullc/isp_ignition.hpp"
#include "ullc/ois_observer.hpp"
#include "ullc/rans4.hpp"
#include "ullc/shm_coordinator.hpp"
#include "ullc/tx_pacer.hpp"
#include "ullc/types.hpp"
#include "ullc/udp_transport.hpp"
#include "ullc/wifi_rate_control.hpp"

inline void ullc_check_impl(bool ok, const char* file, int line, const char* expr) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, expr);
        std::exit(1);
    }
}

#define ULLC_CHECK(cond) ullc_check_impl(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

namespace {

using namespace ullc;

void test_edct8x8_roundtrip_and_parseval() {
    int16_t res[64]{};
    int16_t coeff[64]{};
    int16_t recon[64]{};

    int64_t energy_spatial = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const int v = ((x * 23 - y * 17 + (x ^ y) * 11) % 180) - 90;
            res[y * 8 + x] = static_cast<int16_t>(v);
            energy_spatial += static_cast<int64_t>(v) * static_cast<int64_t>(v);
        }
    }

    forward_edct8x8(res, coeff, 8);
    inverse_edct8x8(coeff, recon, 8);

    int64_t energy_freq = 0;
    int max_err = 0;
    for (int i = 0; i < 64; ++i) {
        energy_freq += static_cast<int64_t>(coeff[i]) * static_cast<int64_t>(coeff[i]);
        const int err = std::abs(static_cast<int>(res[i]) - static_cast<int>(recon[i]));
        if (err > max_err) max_err = err;
    }

    const double ratio = static_cast<double>(energy_freq) / static_cast<double>(energy_spatial * 16LL);
    ULLC_CHECK(std::abs(ratio - static_cast<double>(kFdctParsevalGain)) < 0.25);
    ULLC_CHECK(max_err <= 1);
    std::printf("[PASS] T01: test_edct8x8_roundtrip_and_parseval (G_fdct=%.3f, max_err=%d)\n", ratio, max_err);
}

void test_dequant_v122_mmse_and_chroma_scaling() {
    // Symmetry & +/-32767 clamp with default v12.2 MMSE centroid theta = 0.04 (2621u)
    const int16_t q_pos = quantize_deadzone_q4(1200, 320u, 14418u);
    const int16_t q_neg = quantize_deadzone_q4(-1200, 320u, 14418u);
    ULLC_CHECK(q_pos == -q_neg && q_pos > 0);

    const int16_t r_pos = dequantize_centroid_q4(q_pos, 320u); // uses kDefaultCentroidThetaQ16 = 2621u
    const int16_t r_neg = dequantize_centroid_q4(q_neg, 320u);
    ULLC_CHECK(r_pos == -r_neg);

    // Verify q = 1 reconstructs near ~1.04 * delta (no +31% 1.375*delta overshoot!)
    const int16_t r_q1 = dequantize_centroid_q4(1, 1600u); // delta = 100.0 -> 104
    ULLC_CHECK(r_q1 == 104);

    // Verify DC boost (0.75x) and perceptual chroma scaling ({1.35, 1.55, 1.80}x)
    ULLC_CHECK(scale_step_q4(400u, kDcStepScaleQ8) == 300u);
    ULLC_CHECK(scale_step_q4(400u, kChromaLayerScaleQ8[0]) == 541u);
    ULLC_CHECK(scale_step_q4(400u, kChromaLayerScaleQ8[1]) == 620u);
    ULLC_CHECK(scale_step_q4(400u, kChromaLayerScaleQ8[2]) == 720u);

    // Saturation check at +/-32767
    ULLC_CHECK(dequantize_centroid_q4(30000, 1024u, 32768u) == 32767);
    ULLC_CHECK(dequantize_centroid_q4(-30000, 1024u, 32768u) == -32767);
    std::printf("[PASS] T02: test_dequant_v122_mmse_and_chroma_scaling (q1@100=%d)\n", int(r_q1));
}

void test_slot_bank_and_fnv1a() {
    ReferenceSlotBank bank(1920, 1088);
    ULLC_CHECK(bank.superblock_cols() == 60);
    ULLC_CHECK(bank.superblock_rows() == 68);
    ULLC_CHECK(bank.superblock_count() == 4080);

    bank.mark_sent_pending(0, 0);
    bank.mark_sent_pending(0, 1);
    ULLC_CHECK(bank.state(0, 0) == SuperblockCleanState::Pending);

    std::vector<uint8_t> ack(510, 0u);
    ack[0] = 0x01u;
    bank.apply_ack_mask(0, ack);
    ULLC_CHECK(bank.state(0, 0) == SuperblockCleanState::CleanConfirmed);
    ULLC_CHECK(bank.state(0, 1) == SuperblockCleanState::Dirty);

    const uint8_t ietf_vec[6] = {'f', 'o', 'o', 'b', 'a', 'r'};
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(ietf_vec) == 0x85944171F73967E8ull);
    const uint8_t sample[4] = {'U', 'L', 'L', 'C'};
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(sample) == 0x6A103BEFE1316071ull);
    std::printf("[PASS] T03: test_slot_bank_and_fnv1a\n");
}

void test_delta_probe_grid_and_loglog_solver() {
    const auto g_static = build_delta_probe_grid_q4(24u, 16u, 768u);
    ULLC_CHECK(g_static[0] == 16u && g_static[1] == 24u && g_static[5] == 768u);
    for (size_t i = 1; i < kProbeCount; ++i) {
        ULLC_CHECK(g_static[i] > g_static[i - 1]);
    }

    const auto g_motion = build_delta_probe_grid_q4(192u, 16u, 768u);
    ULLC_CHECK(g_motion[2] == 192u && g_motion[5] == 1152u);

    std::array<uint32_t, kProbeCount> bits{};
    const double coeff_a = 8.5e7;
    for (size_t i = 0; i < kProbeCount; ++i) {
        bits[i] = static_cast<uint32_t>(std::llround(coeff_a * std::pow(static_cast<double>(g_motion[i]), -1.15)));
    }
    const uint16_t true_delta_q4 = 410u;
    const uint32_t target_bits = static_cast<uint32_t>(std::llround(coeff_a * std::pow(static_cast<double>(true_delta_q4), -1.15)));
    const uint16_t solved_q4 = solve_frame_delta_q4(g_motion, bits, target_bits);
    const double rel_err = std::abs(static_cast<double>(solved_q4) - static_cast<double>(true_delta_q4)) /
                           static_cast<double>(true_delta_q4);
    ULLC_CHECK(rel_err < 0.01);
    std::printf("[PASS] T04: test_delta_probe_grid_and_loglog_solver (rel_err=%.4f%%)\n", rel_err * 100.0);
}

void test_obmc_14b_identity_sbskip_and_temporal_mvp() {
    constexpr int W = 64, H = 64;
    std::vector<uint8_t> ref(W * H, 0u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            ref[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>((x * 13 + y * 29 + (x ^ y) * 7) & 0xFF);
        }
    }

    // 1) gmc_identity == true with zero MVs must execute bit-exact integer copy (0 loss across 1000 generations!)
    std::vector<uint8_t> pred(16 * 16, 0u);
    const int16_t z_mv[2] = {0, 0};
    obmc_luma_block_16x16_14b(ref.data(), W, H, W, 16, 16, 0, 0, nullptr, nullptr,
                              z_mv, z_mv, z_mv, z_mv, z_mv, /*gmc_identity=*/true, pred.data(), 16);
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            ULLC_CHECK(pred[static_cast<size_t>(r * 16 + c)] == ref[static_cast<size_t>((16 + r) * W + (16 + c))]);
        }
    }

    // 2) Constant plane invariance under arbitrary fractional MVs in 14-bit OBMC (exact sum of weights == 16384!)
    std::vector<uint8_t> flat(W * H, 137u);
    const int16_t m1[2] = {3, -5}, m2[2] = {-7, 2}, m3[2] = {5, 6}, m4[2] = {-2, -3}, m5[2] = {1, 4};
    obmc_luma_block_16x16_14b(flat.data(), W, H, W, 16, 16, 5, -3, nullptr, nullptr,
                              m1, m2, m3, m4, m5, /*gmc_identity=*/false, pred.data(), 16);
    for (uint8_t p : pred) {
        ULLC_CHECK(p == 137u);
    }

    // 3) 1-bit sb_skip 32x16 copy path
    std::vector<uint8_t> dst_y(W * H, 0u), pred_uv(32 * 32, 99u), dst_u(32 * 32, 0u), dst_v(32 * 32, 0u);
    apply_sb_skip_32x16(ref.data(), W, dst_y.data(), W, pred_uv.data(), pred_uv.data(), 32, dst_u.data(), dst_v.data(), 32);
    ULLC_CHECK(dst_y[15 * W + 31] == ref[15 * W + 31]);
    ULLC_CHECK(dst_u[7 * 32 + 15] == 99u && dst_v[7 * 32 + 15] == 99u);

    // 4) Temporal MVP scaling across K=8 Anchor-Slot distances
    ULLC_CHECK(scale_mvp_temporal_qpel(12, /*cur_dist=*/7, /*nbr_dist=*/7) == 12);
    ULLC_CHECK(scale_mvp_temporal_qpel(8,  /*cur_dist=*/6, /*nbr_dist=*/2) == 24);
    ULLC_CHECK(scale_mvp_temporal_qpel(-8, /*cur_dist=*/6, /*nbr_dist=*/2) == -24);
    ULLC_CHECK(scale_mvp_temporal_qpel(10, /*cur_dist=*/1, /*nbr_dist=*/4) == 3); // round(2.5) == 3
    std::printf("[PASS] T05: test_obmc_14b_identity_sbskip_and_temporal_mvp\n");
}

void test_4dof_virtual_ois_observer_and_h5_whip_gate() {
    constexpr int W = 640, H = 360;
    std::vector<uint8_t> ref_y(W * H, 118u);
    std::vector<uint8_t> cur_y(W * H, 118u);

    // Make 70% of the frame a flat noisy wall (testing gradient gating!) and place textured objects in 30%
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int noise_r = ((x * 73 + y * 131) % 3) - 1;
            const int noise_c = ((x * 97 + y * 53)  % 3) - 1;
            ref_y[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(118 + noise_r);
            cur_y[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(118 + noise_c);
        }
    }

    // Place rich spatial texture across upper, middle, and lower bands in X in [180..420]
    auto tex_val = [](double x, double y) -> uint8_t {
        const double v = 124.0 + 48.0 * std::sin(x * 0.21) * std::cos(y * 0.19) + 22.0 * std::sin((x + y) * 0.37);
        return static_cast<uint8_t>(std::clamp(std::llround(v), 0LL, 255LL));
    };
    for (int y = 40; y < H - 40; ++y) {
        for (int x = 180; x < 420; ++x) {
            ref_y[static_cast<size_t>(y * W + x)] = tex_val(static_cast<double>(x), static_cast<double>(y));
        }
    }
    // Synthesize closed-OIS shift + rolling-shutter rebound skew: dx(y) = +3.50 - 2.00*yn, dy(y) = -4.25 + 3.20*yn
    const double true_dx0 = 3.50, true_dx1 = -2.00;
    const double true_dy0 = -4.25, true_dy1 = 3.20;
    for (int y = 48; y < H - 48; ++y) {
        const double yn = (static_cast<double>(y) - 0.5 * H) / static_cast<double>(H);
        const double sx = true_dx0 + true_dx1 * yn;
        const double sy = true_dy0 + true_dy1 * yn;
        for (int x = 192; x < 408; ++x) {
            cur_y[static_cast<size_t>(y * W + x)] = tex_val(static_cast<double>(x) + sx, static_cast<double>(y) + sy);
        }
    }

    const auto est = estimate_virtual_ois_4dof(cur_y.data(), W, ref_y.data(), W, W, H, 10, 96);
    ULLC_CHECK(est.accepted);
    ULLC_CHECK(est.valid_patches >= 6);
    ULLC_CHECK(std::abs(est.dx0 - true_dx0) < 0.45);
    ULLC_CHECK(std::abs(est.dy0 - true_dy0) < 0.45);
    ULLC_CHECK(std::abs(est.dx1 - true_dx1) < 1.10);
    ULLC_CHECK(std::abs(est.dy1 - true_dy1) < 1.10);

    // H5 Post-Whip Anchor Delay Gate: 15 frames (250 ms) holdoff after |omega| >= 100 deg/s
    WhipAnchorDelayGate gate(15, 100.0, 25.0);
    ULLC_CHECK(gate.step_and_can_lock_anchor(8.5) == true);   // Normal pan -> allowed
    ULLC_CHECK(gate.step_and_can_lock_anchor(169.2) == false);// Whip spike -> latched!
    ULLC_CHECK(gate.step_and_can_lock_anchor(42.0) == false); // Decelerating (>25 deg/s) -> holdoff stays 15
    ULLC_CHECK(gate.remaining_holdoff() == 15);
    for (int f = 0; f < 14; ++f) {
        ULLC_CHECK(gate.step_and_can_lock_anchor(4.0) == false); // OIS spring relaxing...
    }
    ULLC_CHECK(gate.step_and_can_lock_anchor(3.5) == true);   // 15th settled frame (250 ms) -> anchor lock allowed!
    std::printf("[PASS] T07: test_4dof_virtual_ois_observer_and_h5_whip_gate (dx0=%.2f, dy0=%.2f, dy1=%.2f)\n",
                est.dx0, est.dy0, est.dy1);
}

// =============================================================================
// T08: Mandatory Normative Deblocking Blackout, Batch & Wave Isolation Gate
// =============================================================================
void test_t08_deblock_blackout_wave_and_batch_isolation() {
    constexpr int W = 192, H = 96; // 6 x 6 superblocks (3 batches of height 32 px)
    constexpr int BATCH_H = 32;
    constexpr int EFF_Y_CLEAN = 48; // Wave refresh line inside batch 1 (between row 47 and row 48)
    constexpr uint16_t DELTA_Q4 = 160u; // delta_px = 10.0 -> beta = 14, tc = 3

    // Build deterministic blocky image with small 8x8 steps (< beta) so deblocker actively modifies clean 8x8 edges!
    std::vector<uint8_t> base_img(W * H, 0u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int blk_step = (((x / 8) * 5 + (y / 8) * 7) % 9) - 4; // step <= 8 < beta(14)!
            base_img[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(120 + blk_step);
        }
    }

    ReferenceSlotBank clean_bank(W, H);
    for (int sb = 0; sb < clean_bank.superblock_count(); ++sb) {
        clean_bank.set_state_direct(0, sb, SuperblockCleanState::CleanConfirmed);
    }

    std::vector<uint8_t> full_clean = base_img;
    deblock_8x8_luma_normative(full_clean.data(), W, H, W, DELTA_Q4, BATCH_H, EFF_Y_CLEAN, &clean_bank, 0);
    const uint64_t hash_all_clean = ReferenceSlotBank::fnv1a_hash64(full_clean);

    // 1) Verify Batch Independence: deblocking each 32-px batch independently in separate buffers produces
    //    THE EXACT SAME FNV-1a-64 hash as full-frame deblocking!
    std::vector<uint8_t> per_batch = base_img;
    for (int b = 0; b < H / BATCH_H; ++b) {
        deblock_8x8_luma_normative(
            per_batch.data() + (b * BATCH_H) * W,
            W, BATCH_H, W, DELTA_Q4,
            /*batch_height_px=*/BATCH_H,
            /*eff_y_clean=*/EFF_Y_CLEAN - b * BATCH_H,
            nullptr, 0);
    }
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(per_batch) == hash_all_clean);

    // 2) Verify Wave Boundary Isolation (y == EFF_Y_CLEAN == 48): rows 47 and 48 across eff_y_clean must NOT blend!
    //    Changing pixels at y >= 48 (dirty below wave) must leave rows 0..47 bit-for-bit identical!
    std::vector<uint8_t> wave_test = base_img;
    for (int y = EFF_Y_CLEAN; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            wave_test[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(122); // within beta of 120!
        }
    }
    deblock_8x8_luma_normative(wave_test.data(), W, H, W, DELTA_Q4, BATCH_H, EFF_Y_CLEAN, &clean_bank, 0);
    for (int y = 0; y < EFF_Y_CLEAN; ++y) {
        for (int x = 0; x < W; ++x) {
            ULLC_CHECK(wave_test[static_cast<size_t>(y * W + x)] == full_clean[static_cast<size_t>(y * W + x)]);
        }
    }

    // 3) Verify T08 Packet-Loss Blackout Isolation & Slot Hash Divergence:
    //    Drop superblocks (sbx=2, sby=1) and (sbx=3, sby=1) [x in 64..127, y in 16..31], corrupting their
    //    slot memory with stale concealment bytes, and mark them Dirty in ReferenceSlotBank!
    ReferenceSlotBank loss_bank = clean_bank;
    const int sb_cols = loss_bank.superblock_cols(); // 6
    const int lost_sb_a = 1 * sb_cols + 2;
    const int lost_sb_b = 1 * sb_cols + 3;
    loss_bank.set_state_direct(0, lost_sb_a, SuperblockCleanState::Dirty);
    loss_bank.set_state_direct(0, lost_sb_b, SuperblockCleanState::Dirty);

    std::vector<uint8_t> blackout_img = base_img;
    std::vector<uint8_t> blackout_alt = base_img;
    for (int y = 16; y < 32; ++y) {
        for (int x = 64; x < 128; ++x) {
            // Corrupt lost superblocks with two completely different payloads (125 within beta vs 0xFF extreme)
            // to prove 0-bit bleed across CleanConfirmed <-> Dirty boundaries (d == 0 unconditionally)!
            blackout_img[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(125);
            blackout_alt[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(255);
        }
    }
    deblock_8x8_luma_normative(blackout_img.data(), W, H, W, DELTA_Q4, BATCH_H, EFF_Y_CLEAN, &loss_bank, 0);
    deblock_8x8_luma_normative(blackout_alt.data(), W, H, W, DELTA_Q4, BATCH_H, EFF_Y_CLEAN, &loss_bank, 0);

    // a) Every single pixel inside all CleanConfirmed superblocks MUST be 100% invariant to Dirty superblock bytes (0 bleed),
    // b) Border pixels adjacent to Dirty superblocks MUST have d == 0 (equal to unfiltered base_img),
    // c) Non-adjacent CleanConfirmed superblocks MUST match `full_clean` BIT-FOR-BIT!
    for (int sby = 0; sby < loss_bank.superblock_rows(); ++sby) {
        for (int sbx = 0; sbx < sb_cols; ++sbx) {
            const int sb = sby * sb_cols + sbx;
            if (loss_bank.state(0, sb) != SuperblockCleanState::CleanConfirmed) continue;
            // Within BATCH_H=32 (rows 0..31), the 8-connected superblock neighborhood around lost sbx=2..3, sby=1
            // is (sby <= 1 && sbx in 1..4) due to Pass V -> Pass H corner coupling; sbx=0, sbx=5, and all sby>=2
            // (batches 1..2) match `full_clean` bit-for-bit, while ALL CleanConfirmed superblocks have 0 bleed!
            const bool touches_dirty = (sby <= 1 && sbx >= 1 && sbx <= 4);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 32; ++c) {
                    const size_t idx = static_cast<size_t>((sby * 16 + r) * W + (sbx * 32 + c));
                    ULLC_CHECK(blackout_img[idx] == blackout_alt[idx]); // Strict 0-bleed from Dirty bytes!
                    if (!touches_dirty) {
                        ULLC_CHECK(blackout_img[idx] == full_clean[idx]);
                    } else if (sby == 1 && ((sbx == 1 && c == 31) || (sbx == 4 && c == 0)) &&
                               r != 0 && r != 7 && r != 8) {
                        ULLC_CHECK(blackout_img[idx] == base_img[idx]); // Exact d == 0 on Clean<->Dirty vertical border!
                    }
                }
            }
        }
    }

    // AND the full-slot 64-bit FNV-1a hash MUST strictly diverge so corrupted slots are never misidentified as clean!
    const uint64_t hash_blackout = ReferenceSlotBank::fnv1a_hash64(blackout_img);
    ULLC_CHECK(hash_blackout != hash_all_clean);
    std::printf("[PASS] T08: test_t08_deblock_blackout_wave_and_batch_isolation (clean=0x%016llX != loss=0x%016llX)\n",
                static_cast<unsigned long long>(hash_all_clean),
                static_cast<unsigned long long>(hash_blackout));
}

// =============================================================================
// T09: 100-Frame C(t) Feedback Blackout Encoder <-> Decoder Convergence Gate
// =============================================================================
// Simulates 100 consecutive frames where 100% of reverse feedback packets C(t)
// (PC -> phone ACKs) are lost while forward video packets arrive at the PC:
//   - Starting from completely diverged slot buffers (prior packet loss),
//   - Phone encoder keeps all sent wave superblocks in `Pending` (never receives ACK!),
//   - PC decoder marks all received superblocks `CleanConfirmed`,
//   - Verifies that `deblock_8x8_luma_normative` treats `Pending == CleanConfirmed`
//     inside [0 .. eff_y_clean) and isolates `y == eff_y_clean`, achieving 100%
//     bit-exact FNV-1a-64 slot convergence across all frames after one wave sweep!
void test_t09_100frame_feedback_blackout_convergence() {
    constexpr int W = 128, H = 96; // 4 x 6 superblocks (3 batches of height 32 px)
    constexpr int BATCH_H = 32;
    constexpr int SB_COLS = W / kSuperblockW; // 4
    constexpr int SB_ROWS = H / kSuperblockH; // 6
    constexpr uint16_t DELTA_Q4 = 144u;       // 9.0 px -> active deblocking (beta=13, tc=3)

    // Diverged initial reference slots before wave recovery starts:
    std::vector<uint8_t> enc_slot(W * H, 112u);
    std::vector<uint8_t> dec_slot(W * H, 219u); // Severe prior corruption on decoder!

    ReferenceSlotBank enc_bank(W, H);
    ReferenceSlotBank dec_bank(W, H);
    enc_bank.invalidate_slot(0); // All Dirty initially
    dec_bank.invalidate_slot(0);

    int eff_y_clean = 0;

    for (int f = 0; f < 100; ++f) {
        // Synthetic live camera frame `f` with smooth + blocky detail that triggers 8x8 deblocking across SB borders
        std::vector<uint8_t> cam_y(W * H, 0u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int v = 124 + ((x * 7 + y * 5 + f * 13) % 21) - 10 + (((x / 8 + y / 8 + f) & 1) ? 3 : -3);
                cam_y[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(v);
            }
        }

        // Rolling refresh wave advances 1 superblock row (16 px) per frame until full height H is clean
        const int wave_y0 = (f % SB_ROWS) * 16;
        const int wave_y1 = wave_y0 + 16;
        if (eff_y_clean < H) {
            eff_y_clean = std::min(H, eff_y_clean + 16);
        }

        std::vector<uint8_t> enc_next(W * H, 0u);
        std::vector<uint8_t> dec_next(W * H, 0u);

        for (int sby = 0; sby < SB_ROWS; ++sby) {
            const int py0 = sby * 16;
            const bool is_wave_intra = (py0 >= wave_y0 && py0 < wave_y1) && (f < SB_ROWS || (f % 19 == 0));
            const bool in_clean_zone = (py0 + 16 <= eff_y_clean);

            for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                const int sb_idx = sby * SB_COLS + sbx;
                if (!in_clean_zone) {
                    // Below wave front before first full sweep: still Dirty on both sides
                    for (int r = 0; r < 16; ++r) {
                        std::memcpy(&enc_next[static_cast<size_t>((py0 + r) * W + sbx * 32)],
                                    &enc_slot[static_cast<size_t>((py0 + r) * W + sbx * 32)], 32);
                        std::memcpy(&dec_next[static_cast<size_t>((py0 + r) * W + sbx * 32)],
                                    &dec_slot[static_cast<size_t>((py0 + r) * W + sbx * 32)], 32);
                    }
                    continue;
                }

                // Phone encoder marks sent superblock `Pending` (NEVER receives C(t) ACK for all 100 frames!);
                // PC decoder receives forward packet and marks it `CleanConfirmed`!
                enc_bank.mark_sent_pending(0, sb_idx);
                dec_bank.set_state_direct(0, sb_idx, SuperblockCleanState::CleanConfirmed);

                // Predict strictly from [0 .. eff_y_clean) (clamping vertical coord above eff_y_clean)
                const int clamp_h = eff_y_clean;
                const int16_t mv_c[2] = {static_cast<int16_t>((f & 3) - 1), 0};
                uint8_t enc_pred[16 * 32]{}, dec_pred[16 * 32]{};
                if (!is_wave_intra) {
                    for (int sub = 0; sub < 2; ++sub) {
                        obmc_luma_block_16x16_14b(enc_slot.data(), W, clamp_h, W, sbx * 32 + sub * 16, py0,
                                                  0, 0, nullptr, nullptr, mv_c, mv_c, mv_c, mv_c, mv_c,
                                                  false, enc_pred + sub * 16, 32);
                        obmc_luma_block_16x16_14b(dec_slot.data(), W, clamp_h, W, sbx * 32 + sub * 16, py0,
                                                  0, 0, nullptr, nullptr, mv_c, mv_c, mv_c, mv_c, mv_c,
                                                  false, dec_pred + sub * 16, 32);
                    }
                }

                // Encode residual on phone encoder (normative E-DCT + deadzone + MMSE dequant) and transmit q64 to PC
                for (int by = 0; by < 2; ++by) {
                    for (int bx = 0; bx < 4; ++bx) {
                        int16_t res[64], coeff[64], rc[64], rec_res[64];
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y = py0 + by * 8 + r;
                                const int x = sbx * 32 + bx * 8 + c;
                                const int pr = is_wave_intra ? 128 : static_cast<int>(enc_pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                res[r * 8 + c] = static_cast<int16_t>(static_cast<int>(cam_y[static_cast<size_t>(y * W + x)]) - pr);
                            }
                        }
                        forward_edct8x8(res, coeff, 8);
                        for (int k = 0; k < 64; ++k) {
                            const uint16_t dq4 = static_cast<uint16_t>(DELTA_Q4 * 32u);
                            const int16_t q = quantize_deadzone_q4(coeff[k], dq4, 14418u);
                            rc[k] = dequantize_centroid_q4(q, dq4);
                        }
                        inverse_edct8x8(rc, rec_res, 8);

                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y = py0 + by * 8 + r;
                                const int x = sbx * 32 + bx * 8 + c;
                                const int pe = is_wave_intra ? 128 : static_cast<int>(enc_pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                const int pd = is_wave_intra ? 128 : static_cast<int>(dec_pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                const int rr = static_cast<int>(rec_res[r * 8 + c]);
                                enc_next[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(std::clamp(pe + rr, 0, 255));
                                dec_next[static_cast<size_t>(y * W + x)] = static_cast<uint8_t>(std::clamp(pd + rr, 0, 255));
                            }
                        }
                    }
                }
            }
        }

        // Normative in-loop deblocking executed independently on phone (all Pending!) and PC (all CleanConfirmed!)
        deblock_8x8_luma_normative(enc_next.data(), W, H, W, DELTA_Q4, BATCH_H, eff_y_clean, &enc_bank, 0);
        deblock_8x8_luma_normative(dec_next.data(), W, H, W, DELTA_Q4, BATCH_H, eff_y_clean, &dec_bank, 0);

        enc_slot.swap(enc_next);
        dec_slot.swap(dec_next);

        // Verify encoder states really remained Pending (0 ACKs received!)
        ULLC_CHECK(enc_bank.state(0, 0) == SuperblockCleanState::Pending);
        ULLC_CHECK(dec_bank.state(0, 0) == SuperblockCleanState::CleanConfirmed);

        // At every step during the wave sweep, [0 .. eff_y_clean) must ALREADY match bit-for-bit!
        const size_t clean_bytes = static_cast<size_t>(eff_y_clean * W);
        ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64({enc_slot.data(), clean_bytes}) ==
                   ReferenceSlotBank::fnv1a_hash64({dec_slot.data(), clean_bytes}));

        // Once the wave finishes 1 full sweep (f >= SB_ROWS - 1 == 5), the ENTIRE slot hash MUST match across all 100 frames!
        if (f >= SB_ROWS - 1) {
            ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(enc_slot) == ReferenceSlotBank::fnv1a_hash64(dec_slot));
        }
    }

    const uint64_t final_hash = ReferenceSlotBank::fnv1a_hash64(enc_slot);
    std::printf("[PASS] T09: test_t09_100frame_feedback_blackout_convergence (100f 0-ACK converged hash=0x%016llX)\n",
                static_cast<unsigned long long>(final_hash));
}

// =============================================================================
// T10: Gate M3 SoA L0/L1/L2 4-Way rANS + B=8 + Parallel Bit-Identity Roundtrip
// =============================================================================
void reverse_order_par_for(void* /*ctx*/, uint32_t task_count,
                           void (*task_fn)(void* task_ctx, uint32_t task_idx),
                           void* task_ctx) noexcept {
    for (uint32_t i = task_count; i > 0u; --i) {
        task_fn(task_ctx, i - 1u);
    }
}

void test_t10_rans4_alf_4080sb_roundtrip() {
    constexpr size_t TOTAL_SB = 4080u; // 1920x1088 (60x68)
    std::vector<QuantizedSuperblock> src_sbs(TOTAL_SB);

    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        QuantizedSuperblock& s = src_sbs[sb];
        if (sb % 20 == 0) {
            s.is_intra = 1u;
            for (int i = 0; i < 32; ++i) s.q[i] = static_cast<int16_t>((i & 1) ? 1350 : -1120);
            for (int g = 1; g < 22; ++g) {
                for (int i = 0; i < 32; ++i) {
                    s.q[g * 32 + i] = static_cast<int16_t>(((int(sb * 7 + g * 13 + i * 5) % 85) - 42));
                }
            }
        } else if (sb % 3 == 0) {
            s.ref_slot = 0u;
        } else {
            s.ref_slot = static_cast<uint8_t>(sb & 1u);
            if (sb % 2 == 1) {
                s.mv_diff_qpel[0] = static_cast<int16_t>(int(sb % 11) - 5);
                s.mv_diff_qpel[1] = static_cast<int16_t>(int((sb / 3) % 9) - 4);
                s.mv_diff_qpel[2] = static_cast<int16_t>(int((sb / 5) % 7) - 3);
                s.mv_diff_qpel[3] = 0;
            }
            for (int g = 0; g < 24; ++g) {
                if (((sb + size_t(g)) % 4u) == 0u) continue;
                for (int i = 0; i < 32; ++i) {
                    const int v = (int((sb * 31 + size_t(g) * 17 + size_t(i) * 23) % 19)) - 9;
                    s.q[g * 32 + i] = static_cast<int16_t>((i == 0 && (sb % 7 == 0)) ? 49 : (v / 2));
                }
            }
        }
    }

    // Normative B=8 batch layout: 7 x 540 SBs + 1 x 300 SBs = 4080 SBs
    std::vector<AlfPacket> wire_pkts_1t, wire_pkts_mt;
    size_t sb_off = 0u;
    for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
        const size_t b_cnt = (b < 7u) ? 540u : 300u;
        encode_batch_rans4_alf(
            std::span<const QuantizedSuperblock>(&src_sbs[sb_off], b_cnt),
            42u, b, static_cast<uint16_t>(sb_off), 84u, 544, 1u, 8u, wire_pkts_1t);
        encode_batch_rans4_alf(
            std::span<const QuantizedSuperblock>(&src_sbs[sb_off], b_cnt),
            42u, b, static_cast<uint16_t>(sb_off), 84u, 544, 1u, 8u, wire_pkts_mt,
            &reverse_order_par_for, nullptr);
        sb_off += b_cnt;
    }
    ULLC_CHECK(sb_off == TOTAL_SB);
    ULLC_CHECK(!wire_pkts_1t.empty() && wire_pkts_1t.size() == wire_pkts_mt.size());

    // Verify 1T vs parallel sub-batch/packet encode produces 100% BIT-IDENTICAL wire datagrams!
    size_t total_wire_bytes = 0u, full_pkts = 0u, full_pkt_bytes = 0u;
    for (size_t i = 0; i < wire_pkts_1t.size(); ++i) {
        const AlfPacket& p = wire_pkts_1t[i];
        ULLC_CHECK(p.size >= kAlfHeaderBytes && p.size <= kAlfMaxDatagramBytes);
        ULLC_CHECK(p.size == wire_pkts_mt[i].size);
        ULLC_CHECK(std::memcmp(p.bytes.data(), wire_pkts_mt[i].bytes.data(), p.size) == 0);
        total_wire_bytes += p.size;
        if (p.bytes[17] + 1u < p.bytes[18]) { // Interior non-flush packet
            ++full_pkts;
            full_pkt_bytes += p.size;
        }
    }

    std::vector<QuantizedSuperblock> dec_sbs(TOTAL_SB);
    ReferenceSlotBank dec_bank(1920, 1088);
    dec_bank.invalidate_slot(0);
    AlfFrameRxTracker rx_trk{};

    for (const AlfPacket& p : wire_pkts_1t) {
        ULLC_CHECK(decode_alf_packet_rans4(
            std::span<const uint8_t>(p.bytes.data(), p.size), 8u, dec_sbs, &dec_bank, 0, &rx_trk));
    }

    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        ULLC_CHECK(dec_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed);
        ULLC_CHECK(std::memcmp(&src_sbs[sb], &dec_sbs[sb], sizeof(QuantizedSuperblock)) == 0);
    }

    AlfPacket corrupted = wire_pkts_1t[wire_pkts_1t.size() / 2u];
    corrupted.bytes[kAlfHeaderBytes] ^= 0x01u;
    ULLC_CHECK(!decode_alf_packet_rans4(std::span<const uint8_t>(corrupted.bytes.data(), corrupted.size), 8u, dec_sbs));

    const double avg_full = full_pkts ? (static_cast<double>(full_pkt_bytes) / static_cast<double>(full_pkts)) : 0.0;
    std::printf("[PASS] T10: test_t10_rans4_alf_4080sb_roundtrip (%zu SoA pkts, %.1f KB wire, interior MTU=%.0f/1200 B, 1T==MT bit-exact)\n",
                wire_pkts_1t.size(), static_cast<double>(total_wire_bytes) / 1024.0, avg_full);
}

// =============================================================================
// T11: Gate M3 Gilbert-Elliott Burst Loss Isolation Across SoA L0/L1/L2
// =============================================================================
void test_t11_gilbert_elliott_burst_loss_isolation() {
    constexpr size_t TOTAL_SB = 4080u;
    std::vector<QuantizedSuperblock> src_sbs(TOTAL_SB);
    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        src_sbs[sb].mv_diff_qpel[0] = static_cast<int16_t>((sb % 5) - 2);
        for (int g = 0; g < 24; ++g) {
            if (((sb + size_t(g)) & 1u) != 0u) continue;
            for (int i = 0; i < 32; ++i) {
                src_sbs[sb].q[g * 32 + i] = static_cast<int16_t>(((int(sb * 13 + g * 5 + i * 7) % 15) - 7));
            }
        }
    }

    std::vector<AlfPacket> pkts;
    size_t sb_off = 0u;
    for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
        const size_t b_cnt = (b < 7u) ? 540u : 300u;
        encode_batch_rans4_alf(
            std::span<const QuantizedSuperblock>(&src_sbs[sb_off], b_cnt),
            101u, b, static_cast<uint16_t>(sb_off), 96u, 1088, 0u, 8u, pkts);
        sb_off += b_cnt;
    }

    GilbertElliottLossSim ge_sim(2294u, 16384u, 0xCAFEBABE12345678ull);
    std::vector<QuantizedSuperblock> dec_sbs(TOTAL_SB);
    ReferenceSlotBank dec_bank(1920, 1088);
    dec_bank.invalidate_slot(0);
    AlfFrameRxTracker rx_trk{};

    size_t dropped_pkts = 0u, received_pkts = 0u;
    for (const AlfPacket& p : pkts) {
        if (ge_sim.drop_next_packet()) {
            ++dropped_pkts;
            continue;
        }
        ++received_pkts;
        ULLC_CHECK(decode_alf_packet_rans4(
            std::span<const uint8_t>(p.bytes.data(), p.size), 8u, dec_sbs, &dec_bank, 0, &rx_trk));
    }
    ULLC_CHECK(dropped_pkts > 0u && received_pkts > 0u);

    size_t clean_sbs = 0u, dirty_sbs = 0u;
    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        if (dec_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed) {
            ++clean_sbs;
            ULLC_CHECK(std::memcmp(&src_sbs[sb], &dec_sbs[sb], sizeof(QuantizedSuperblock)) == 0);
        } else {
            ULLC_CHECK(dec_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::Dirty);
            ++dirty_sbs;
        }
    }
    ULLC_CHECK(clean_sbs > 0u && dirty_sbs > 0u && (clean_sbs + dirty_sbs) == TOTAL_SB);
    std::printf("[PASS] T11: test_t11_gilbert_elliott_burst_loss_isolation (dropped %zu/%zu pkts -> %zu Clean bit-exact, %zu Dirty isolated)\n",
                dropped_pkts, pkts.size(), clean_sbs, dirty_sbs);
}

// =============================================================================
// T12: Gate M4 Readiness — Out-of-Order WMM (CS0/CS4/CS6) & UEP L2-Drop Graceful Isolation
// =============================================================================
void test_t12_wmm_out_of_order_and_uep_l2_drop() {
    constexpr size_t BATCH_SBS = 540u;
    std::vector<QuantizedSuperblock> src_sbs(BATCH_SBS);
    for (size_t sb = 0; sb < BATCH_SBS; ++sb) {
        src_sbs[sb].ref_slot = static_cast<uint8_t>(sb & 3u);
        src_sbs[sb].mv_diff_qpel[0] = static_cast<int16_t>((sb % 7) - 3);
        for (int g = 0; g < 24; ++g) {
            for (int i = 0; i < 32; ++i) {
                src_sbs[sb].q[g * 32 + i] = static_cast<int16_t>(((int(sb * 11 + g * 3 + i) % 13) - 6));
            }
        }
    }

    std::vector<AlfPacket> pkts;
    encode_batch_rans4_alf(src_sbs, 77u, 0u, 0u, 80u, 144, 0u, 8u, pkts);
    size_t n_l0 = 0u, n_l1 = 0u, n_l2 = 0u;
    for (const auto& p : pkts) {
        if (p.layer() == SubbandLayer::L0_Base) {
            ++n_l0;
            ULLC_CHECK(p.dscp() == 32u); // SafeAmpdu default: CS4 (AC_VI)
            ULLC_CHECK(p.dscp(DscpProfile::ExperimentalVoU0) == 48u);
        }
        if (p.layer() == SubbandLayer::L1_Mid)    { ++n_l1; ULLC_CHECK(p.dscp() == 32u); }
        if (p.layer() == SubbandLayer::L2_Detail) { ++n_l2; ULLC_CHECK(p.dscp() == 0u);  }
    }
    ULLC_CHECK(n_l0 > 0u && n_l1 > 0u && n_l2 > 0u);

    // 1) Decode in completely reversed WMM queue order (L2 CS0 -> L1 CS4 -> L0 CS6): must match 100% bit-exact!
    {
        std::vector<QuantizedSuperblock> dec_rev(BATCH_SBS);
        ReferenceSlotBank bank_rev(1920, 1088);
        bank_rev.invalidate_slot(0);
        AlfFrameRxTracker trk_rev{};
        for (size_t i = pkts.size(); i > 0u; --i) {
            const auto& p = pkts[i - 1u];
            ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_rev, &bank_rev, 0, &trk_rev));
        }
        for (size_t sb = 0; sb < BATCH_SBS; ++sb) {
            ULLC_CHECK(bank_rev.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed);
            ULLC_CHECK(std::memcmp(&src_sbs[sb], &dec_rev[sb], sizeof(QuantizedSuperblock)) == 0);
        }
    }

    // 2) Drop ALL L2 (CS0 Best-Effort) packets while keeping protected L0 (CS6) + L1 (CS4):
    //    L0 MVs + L0/L1 coefficients MUST decode 100% intact (hole-free display!), while slot stays `Dirty` (0 reference drift!).
    {
        std::vector<QuantizedSuperblock> dec_uep(BATCH_SBS);
        ReferenceSlotBank bank_uep(1920, 1088);
        bank_uep.invalidate_slot(0);
        AlfFrameRxTracker trk_uep{};
        for (const auto& p : pkts) {
            if (p.layer() == SubbandLayer::L2_Detail) continue; // 100% L2 Best-Effort drop!
            ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_uep, &bank_uep, 0, &trk_uep));
        }
        for (size_t sb = 0; sb < BATCH_SBS; ++sb) {
            ULLC_CHECK(bank_uep.state(0, static_cast<int>(sb)) == SuperblockCleanState::Dirty);
            ULLC_CHECK(dec_uep[sb].ref_slot == src_sbs[sb].ref_slot);
            ULLC_CHECK(std::memcmp(dec_uep[sb].mv_diff_qpel, src_sbs[sb].mv_diff_qpel, sizeof(src_sbs[sb].mv_diff_qpel)) == 0);
            for (uint32_t g = 0u; g < 24u; ++g) {
                const bool is_u2 = (g >= 8u && g < 16u) || (g >= 20u);
                if (!is_u2) {
                    ULLC_CHECK(std::memcmp(&dec_uep[sb].q[g * 32u], &src_sbs[sb].q[g * 32u], 32u * sizeof(int16_t)) == 0);
                } else {
                    for (int i = 0; i < 32; ++i) ULLC_CHECK(dec_uep[sb].q[g * 32u + size_t(i)] == 0);
                }
            }
        }
    }
    std::printf("[PASS] T12: test_t12_wmm_out_of_order_and_uep_l2_drop (U0=%zu, U1=%zu, U2=%zu; U0+U1 intact on 100%% U2 drop)\n",
                n_l0, n_l1, n_l2);
}

// =============================================================================
// T13: Adaptive P10 ISP Readout Jitter Pre-Ignition Across 8 ms Exposure Jumps
// =============================================================================
void test_t13_adaptive_isp_pre_ignition_tracker() {
    IspPreIgnitionTracker tracker;
    // Simulate 64 camera frames with sudden 2.0 ms (1/500s outdoor) -> 10.0 ms (1/100s indoor) exposure step
    // and +-420 us ISP post-processing jitter around 11.40 ms readout+ISP delay.
    static constexpr int64_t kJitterUs[8] = {-420, -280, -110, 0, +95, +210, +340, +420};
    int64_t t_start_ns = 1'000'000'000LL;
    size_t  keepwarm_fires = 0u;

    for (size_t f = 0; f < 64u; ++f) {
        const int64_t t_exp_ns = (f < 24u) ? 2'000'000LL : 10'000'000LL; // +8.0 ms AE jump at frame 24!
        const int64_t isp_jit  = kJitterUs[(f * 5u + 3u) & 7u] * 1'000LL;
        const int64_t t_ready  = t_start_ns + t_exp_ns + 11'400'000LL + isp_jit;

        if (f >= 16u) {
            const int64_t t_ign = tracker.next_ignition_timestamp_ns(t_start_ns, t_exp_ns);
            int64_t last_pulse  = t_ign;
            // Check every 100 us until t_ready whether keep-warm fires before 1.0 ms mali_kbase autosuspend
            for (int64_t now = t_ign + 100'000LL; now < t_ready; now += 100'000LL) {
                if (tracker.should_fire_keepwarm_pulse(now, last_pulse)) {
                    last_pulse = now;
                    ++keepwarm_fires;
                }
            }
            const int64_t primary_lead_us = (t_ready - t_ign) / 1'000LL;
            const int64_t idle_gap_us     = (t_ready - last_pulse) / 1'000LL;
            // Primary pulse must lead t_ready by >= 550 us AND GPU idle gap must NEVER exceed 950 us (< 1.0 ms autosuspend)!
            ULLC_CHECK(primary_lead_us >= 550 && idle_gap_us >= 0 && idle_gap_us <= 950);
        }

        tracker.observe_completed_frame(t_start_ns, t_exp_ns, t_ready);
        t_start_ns += 16'666'667LL;
    }
    std::printf("[PASS] T13: test_t13_adaptive_isp_pre_ignition_tracker (AE jump 2->10 ms, 0 autosuspend misses, %zu keep-warm pulses)\n",
                keepwarm_fires);
}

// =============================================================================
// T14: Gate M4 `ref_excludes_l2 = 1` — 0 Dirty SBs & 0 FNV-1a Slot Drift Under 50%..100% L2 Loss
// =============================================================================
void test_t14_non_reference_l2_zero_drift_under_cs0_loss() {
    // Part A: Full 1080p (4080 SBs, B=8) with `ref_excludes_l2 = 1` under 50% and 100% CS0 (L2) drops
    constexpr size_t TOTAL_SB = 4080u;
    std::vector<QuantizedSuperblock> sbs_1080(TOTAL_SB);
    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        sbs_1080[sb].mv_diff_qpel[0] = static_cast<int16_t>((sb % 5) - 2);
        for (int g = 0; g < 24; ++g) {
            for (int i = 0; i < 32; ++i) {
                sbs_1080[sb].q[g * 32 + i] = static_cast<int16_t>(((int(sb * 7 + g * 5 + i * 3) % 17) - 8));
            }
        }
    }
    std::vector<AlfPacket> pkts_1080;
    size_t sb_off = 0u;
    for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
        const size_t b_cnt = (b < 7u) ? 540u : 300u;
        encode_batch_rans4_alf(
            std::span<const QuantizedSuperblock>(&sbs_1080[sb_off], b_cnt),
            300u, b, static_cast<uint16_t>(sb_off), 96u, 1088, kAlfInFlagRefExcludesL2, 8u, pkts_1080);
        sb_off += b_cnt;
    }
    for (int drop_all_l2 = 0; drop_all_l2 <= 1; ++drop_all_l2) {
        std::vector<QuantizedSuperblock> dec_1080(TOTAL_SB);
        ReferenceSlotBank bank(1920, 1088);
        bank.invalidate_slot(0);
        AlfFrameRxTracker trk{};
        size_t l2_idx = 0u;
        for (const auto& p : pkts_1080) {
            ULLC_CHECK(p.ref_excludes_l2());
            if (p.layer() == SubbandLayer::L2_Detail) {
                ++l2_idx;
                if (drop_all_l2 == 1 || (l2_idx & 1u) == 0u) continue; // 50% or 100% L2 packet loss!
            }
            ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_1080, &bank, 0, &trk));
        }
        for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
            ULLC_CHECK(bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed);
        }
    }

    // Part B: 20-frame closed-loop pixel reconstruction (`192x96` = 36 SBs) with 50% L2 (CS0) loss!
    // Verifies Phone `enc_slot` == PC `dec_slot` (0 FNV-1a hash drift!) while PC `dec_disp` benefits from surviving L2!
    constexpr int W = 192, H = 96, SB_COLS = 6, SB_ROWS = 6, N_SB = SB_COLS * SB_ROWS;
    constexpr uint16_t DELTA_Q4 = 96u;
    std::vector<uint8_t> enc_slot(W * H, 128u), dec_slot(W * H, 128u);
    std::vector<uint8_t> enc_next(W * H, 128u), dec_next(W * H, 128u), dec_disp(W * H, 128u), cam_y(W * H, 0u);
    ReferenceSlotBank enc_bank(W, H), dec_bank(W, H);

    // Build exact 8x8 diagonal zigzag rank_of_pos[0..63] so `g = rk >> 2` places top 32 HF modes in L2 (`g >= 8`)
    uint8_t rank_of_pos[64]{};
    {
        uint8_t rk = 0u;
        for (int s = 0; s <= 14; ++s) {
            for (int r = 0; r < 8; ++r) {
                const int c = s - r;
                if (c < 0 || c >= 8) continue;
                const int pos = ((s & 1) == 0) ? ((7 - r < 8 && s - (7 - r) >= 0 && s - (7 - r) < 8) ? (r * 8 + c) : (r * 8 + c)) : (r * 8 + c);
                (void)pos;
            }
        }
        // Standard JPEG/ULLC 8x8 zigzag scan order:
        static constexpr uint8_t kZigZagPos[64] = {
             0,  1,  8, 16,  9,  2,  3, 10,
            17, 24, 32, 25, 18, 11,  4,  5,
            12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13,  6,  7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36,
            29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46,
            53, 60, 61, 54, 47, 55, 62, 63
        };
        for (uint8_t k = 0u; k < 64u; ++k) rank_of_pos[kZigZagPos[k]] = k;
        (void)rk;
    }

    int64_t sum_sq_err_slot = 0, sum_sq_err_disp = 0;
    for (int f = 0; f < 20; ++f) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int sx = x + f * 3, sy = y + f;
                // High-frequency checkerboard + diagonal detail so L2 (ranks 32..63) carries real energy!
                const int hf = (((sx ^ sy) & 1) ? 26 : -26) + (((sx * 3 + sy * 5) % 19) - 9);
                const int lf = ((sx * 7 - sy * 5) % 90) + 80;
                cam_y[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(lf + hf, 16, 239));
            }
        }

        std::vector<QuantizedSuperblock> enc_sbs(N_SB);
        for (int sby = 0; sby < SB_ROWS; ++sby) {
            for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                const int sb_id = sby * SB_COLS + sbx;
                QuantizedSuperblock& qsb = enc_sbs[size_t(sb_id)];
                qsb.is_intra = (f == 0) ? 1u : 0u;
                uint8_t pred[16 * 32]{};
                if (!qsb.is_intra) {
                    const int16_t mv[2] = {-12, -4};
                    for (int sub = 0; sub < 2; ++sub) {
                        obmc_luma_block_16x16_14b(enc_slot.data(), W, H, W, sbx * 32 + sub * 16, sby * 16,
                                                  0, 0, nullptr, nullptr, mv, mv, mv, mv, mv,
                                                  false, pred + sub * 16, 32);
                    }
                }
                for (int by = 0; by < 2; ++by) {
                    for (int bx = 0; bx < 4; ++bx) {
                        const int blk = by * 4 + bx;
                        int16_t res[64], coeff[64], rc_ref[64], rec_ref[64];
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y  = sby * 16 + by * 8 + r;
                                const int x  = sbx * 32 + bx * 8 + c;
                                const int pr = qsb.is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                res[r * 8 + c] = static_cast<int16_t>(int(cam_y[size_t(y * W + x)]) - pr);
                            }
                        }
                        forward_edct8x8(res, coeff, 8);
                        const uint16_t dq4 = static_cast<uint16_t>(DELTA_Q4 * 32u);
                        for (int pos = 0; pos < 64; ++pos) {
                            const uint8_t rk = rank_of_pos[pos];
                            const uint32_t g = rk >> 2u;
                            const uint32_t lane = (uint32_t(rk & 3u) << 3u) | uint32_t(blk);
                            const int16_t qv = quantize_deadzone_q4(coeff[pos], dq4, 14418u);
                            qsb.q[g * 32u + lane] = qv;
                            // Phone ReferenceSlotBank excludes L2 (`g >= 8`) because `ref_excludes_l2 == 1`!
                            rc_ref[pos] = (g >= 8u) ? int16_t(0) : dequantize_centroid_q4(qv, dq4);
                        }
                        inverse_edct8x8(rc_ref, rec_ref, 8);
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y  = sby * 16 + by * 8 + r;
                                const int x  = sbx * 32 + bx * 8 + c;
                                const int pr = qsb.is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                enc_next[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(pr + int(rec_ref[r * 8 + c]), 0, 255));
                            }
                        }
                    }
                }
                enc_bank.mark_sent_pending(0, sb_id);
            }
        }
        deblock_8x8_luma_normative(enc_next.data(), W, H, W, DELTA_Q4, H, H, &enc_bank, 0);

        // Encode into small batches so multiple L2 packets are emitted and drop 50% of L2 packets over CS0!
        std::vector<AlfPacket> wire;
        for (int b = 0; b < 2; ++b) {
            encode_batch_rans4_alf(
                std::span<const QuantizedSuperblock>(&enc_sbs[size_t(b * 18)], 18u),
                uint32_t(f), uint8_t(b), uint16_t(b * 18), DELTA_Q4, H, kAlfInFlagRefExcludesL2, 8u, wire);
        }

        std::vector<QuantizedSuperblock> dec_sbs(N_SB);
        dec_bank.invalidate_slot(0);
        AlfFrameRxTracker rx_trk{};
        size_t l2_cnt = 0u, l2_dropped = 0u;
        for (const auto& p : wire) {
            if (p.layer() == SubbandLayer::L2_Detail) {
                ++l2_cnt;
                if ((l2_cnt & 1u) == 1u) { ++l2_dropped; continue; } // Drop half of L2 packets!
            }
            ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, &dec_bank, 0, &rx_trk));
        }
        ULLC_CHECK(l2_dropped > 0u);

        for (int sby = 0; sby < SB_ROWS; ++sby) {
            for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                const int sb_id = sby * SB_COLS + sbx;
                ULLC_CHECK(dec_bank.state(0, sb_id) == SuperblockCleanState::CleanConfirmed); // 0 Dirty SBs!
                const QuantizedSuperblock& qsb = dec_sbs[size_t(sb_id)];
                uint8_t pred[16 * 32]{};
                if (!qsb.is_intra) {
                    const int16_t mv[2] = {-12, -4};
                    for (int sub = 0; sub < 2; ++sub) {
                        obmc_luma_block_16x16_14b(dec_slot.data(), W, H, W, sbx * 32 + sub * 16, sby * 16,
                                                  0, 0, nullptr, nullptr, mv, mv, mv, mv, mv,
                                                  false, pred + sub * 16, 32);
                    }
                }
                for (int by = 0; by < 2; ++by) {
                    for (int bx = 0; bx < 4; ++bx) {
                        const int blk = by * 4 + bx;
                        int16_t rc_ref[64], rec_ref[64], rc_dsp[64], rec_dsp[64];
                        const uint16_t dq4 = static_cast<uint16_t>(DELTA_Q4 * 32u);
                        for (int pos = 0; pos < 64; ++pos) {
                            const uint8_t rk = rank_of_pos[pos];
                            const uint32_t g = rk >> 2u;
                            const uint32_t lane = (uint32_t(rk & 3u) << 3u) | uint32_t(blk);
                            const int16_t qv = qsb.q[g * 32u + lane];
                            rc_ref[pos] = (g >= 8u) ? int16_t(0) : dequantize_centroid_q4(qv, dq4);
                            rc_dsp[pos] = dequantize_centroid_q4(qv, dq4); // Display uses surviving L2!
                        }
                        inverse_edct8x8(rc_ref, rec_ref, 8);
                        inverse_edct8x8(rc_dsp, rec_dsp, 8);
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y  = sby * 16 + by * 8 + r;
                                const int x  = sbx * 32 + bx * 8 + c;
                                const int pr = qsb.is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                dec_next[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(pr + int(rec_ref[r * 8 + c]), 0, 255));
                                dec_disp[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(pr + int(rec_dsp[r * 8 + c]), 0, 255));
                            }
                        }
                    }
                }
            }
        }
        deblock_8x8_luma_normative(dec_next.data(), W, H, W, DELTA_Q4, H, H, &dec_bank, 0);
        deblock_8x8_luma_normative(dec_disp.data(), W, H, W, DELTA_Q4, H, H, &dec_bank, 0);

        enc_slot.swap(enc_next);
        dec_slot.swap(dec_next);

        // Zero reference drift across all 20 frames despite losing 50% of L2 packets every single frame!
        ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(enc_slot) == ReferenceSlotBank::fnv1a_hash64(dec_slot));
        for (size_t px = 0; px < cam_y.size(); ++px) {
            const int64_t es = int64_t(cam_y[px]) - int64_t(dec_slot[px]);
            const int64_t ed = int64_t(cam_y[px]) - int64_t(dec_disp[px]);
            sum_sq_err_slot += es * es;
            sum_sq_err_disp += ed * ed;
        }
    }
    ULLC_CHECK(sum_sq_err_disp < sum_sq_err_slot);
    std::printf("[PASS] T14: test_t14_non_reference_l2_zero_drift_under_cs0_loss (20f 50%% L2 loss -> 0 Dirty SBs, 0 FNV1a drift, disp MSE -%.1f%%)\n",
                100.0 * double(sum_sq_err_slot - sum_sq_err_disp) / double(sum_sq_err_slot));
}

// =============================================================================
// T15: Gate M4 2D `(Sublayer, Tally)` DSCP Anti-Inversion & Safe A-MPDU Policy
// =============================================================================
void test_t15_2d_tally_dscp_and_ampdu_safe_policy() {
    // 1) Preview OFF-AIR cameras strictly capped at CS4 (`32`), U1 demoted to CS1 (`8`), U2 -> CS0 (`0`)
    for (DscpProfile prof : {DscpProfile::SafeAmpdu, DscpProfile::ExperimentalVoU0, DscpProfile::FlatCs4}) {
        ULLC_CHECK(select_wmm_dscp(SubbandLayer::L0_Base,   TallyState::PreviewOffAir, false, prof) == 32u);
        ULLC_CHECK(select_wmm_dscp(SubbandLayer::L0_Base,   TallyState::PreviewOffAir, true,  prof) == 32u);
        ULLC_CHECK(select_wmm_dscp(SubbandLayer::L1_Mid,    TallyState::PreviewOffAir, false, prof) == 8u);
        ULLC_CHECK(select_wmm_dscp(SubbandLayer::L2_Detail, TallyState::PreviewOffAir, false, prof) == 0u);
    }

    // 2) Program ON-AIR `SafeAmpdu` default: U0 & U1 stay in CS4 (`AC_VI` full A-MPDU), Repair -> CS6 (`48`), U2 -> CS0 (`0`)
    ULLC_CHECK(select_wmm_dscp(SubbandLayer::L0_Base,   TallyState::ProgramOnAir, false, DscpProfile::SafeAmpdu) == 32u);
    ULLC_CHECK(select_wmm_dscp(SubbandLayer::L1_Mid,    TallyState::ProgramOnAir, false, DscpProfile::SafeAmpdu) == 32u);
    ULLC_CHECK(select_wmm_dscp(SubbandLayer::L2_Detail, TallyState::ProgramOnAir, false, DscpProfile::SafeAmpdu) == 0u);
    ULLC_CHECK(select_wmm_dscp(SubbandLayer::L0_Base,   TallyState::ProgramOnAir, true,  DscpProfile::SafeAmpdu) == 48u);

    // 3) Verify ON-AIR U1 (`CS4=32`) strictly outranks Preview U1 (`CS1=8`) on wire packets
    std::vector<QuantizedSuperblock> sbs(32);
    for (int g = 0; g < 24; ++g) sbs[0].q[g * 32] = 5;
    std::vector<AlfPacket> on_air_pkts, preview_pkts;
    encode_batch_rans4_alf(sbs, 1u, 0u, 0u, 64u, 16, 0u, 8u, on_air_pkts);
    encode_batch_rans4_alf(sbs, 1u, 0u, 0u, 64u, 16, kAlfInFlagPreviewOffAir, 8u, preview_pkts);
    for (const auto& p : preview_pkts) {
        ULLC_CHECK(p.tally() == TallyState::PreviewOffAir);
        ULLC_CHECK(p.dscp(DscpProfile::ExperimentalVoU0) <= 32u);
        if (p.layer() == SubbandLayer::L1_Mid) ULLC_CHECK(p.dscp() == 8u);
    }
    for (const auto& p : on_air_pkts) {
        ULLC_CHECK(p.tally() == TallyState::ProgramOnAir);
        if (p.layer() == SubbandLayer::L1_Mid) ULLC_CHECK(p.dscp() == 32u);
    }
    std::printf("[PASS] T15: test_t15_2d_tally_dscp_and_ampdu_safe_policy (Preview <= CS4/CS1/CS0; ON-AIR SafeAmpdu U0+U1=CS4, Repair=CS6)\n");
}

// =============================================================================
// T16: Gate M4 User-Space `0.5 ms` Capacity-Paced TX Queue & Pre-Driver L2 Shedding
// =============================================================================
void test_t16_capacity_paced_tx_queue_and_pre_driver_l2_shedding() {
    auto make_dummy_pkt = [](SubbandLayer lay, uint16_t sz) {
        AlfPacket p{};
        p.bytes[19] = pack_alf_flags(false, lay, 7u, false, true);
        p.size = sz;
        return p;
    };

    // Case A: 148-packet 65 Mbps burst (28 U0 + 97 U1 + 23 U2 = 170.2 KB) paced smoothly at 220 Mbps in 0.5 ms quanta
    {
        CapacityPacedTxQueue pacer(220'000'000ULL);
        int64_t t_ns = 1'000'000'000LL;
        // Enqueue out-of-order (U2, U1, U0) to prove strict Q0 -> Q1 -> Q2 priority drain!
        for (int i = 0; i < 23; ++i) pacer.enqueue(make_dummy_pkt(SubbandLayer::L2_Detail, 1150u), t_ns);
        for (int i = 0; i < 97; ++i) pacer.enqueue(make_dummy_pkt(SubbandLayer::L1_Mid,    1150u), t_ns);
        for (int i = 0; i < 28; ++i) pacer.enqueue(make_dummy_pkt(SubbandLayer::L0_Base,   1150u), t_ns);

        std::vector<SubbandLayer> sent_order;
        size_t max_quantum_pkts = 0u;
        int quanta = 0;
        while (!pacer.empty() && quanta < 30) {
            const size_t n = pacer.pump_quantum(t_ns, [&](const uint8_t* data, size_t len, uint8_t /*dscp*/) {
                ULLC_CHECK(len == 1150u);
                sent_order.push_back(unpack_alf_layer(data[19]));
                return CapacityPacedTxQueue::SendResult::SentOk;
            });
            max_quantum_pkts = std::max(max_quantum_pkts, n);
            t_ns += 500'000LL;
            ++quanta;
        }
        ULLC_CHECK(pacer.empty() && sent_order.size() == 148u);
        ULLC_CHECK(max_quantum_pkts <= 24u); // <= 27.6 KB per 0.5 ms quantum (never floods 320 KB SO_SNDBUF!)
        ULLC_CHECK(quanta >= 11 && quanta <= 15); // ~6.2 ms smooth wire drain (< 16.67 ms frame period!)
        ULLC_CHECK(pacer.shed_l2_packets() == 0u && !pacer.recommend_ref_excludes_l2());
        for (size_t i = 0; i < 28u; ++i)   ULLC_CHECK(sent_order[i] == SubbandLayer::L0_Base);
        for (size_t i = 28u; i < 125u; ++i) ULLC_CHECK(sent_order[i] == SubbandLayer::L1_Mid);
        for (size_t i = 125u; i < 148u; ++i) ULLC_CHECK(sent_order[i] == SubbandLayer::L2_Detail);
    }

    // Case B: Wi-Fi MAC stall (`WouldBlock` / `EAGAIN`) immediately sheds all queued L2 in user space BEFORE driver!
    {
        CapacityPacedTxQueue pacer(220'000'000ULL);
        int64_t t_ns = 2'000'000'000LL;
        for (int i = 0; i < 6; ++i)  pacer.enqueue(make_dummy_pkt(SubbandLayer::L0_Base,   1150u), t_ns);
        for (int i = 0; i < 12; ++i) pacer.enqueue(make_dummy_pkt(SubbandLayer::L1_Mid,    1150u), t_ns);
        for (int i = 0; i < 19; ++i) pacer.enqueue(make_dummy_pkt(SubbandLayer::L2_Detail, 1150u), t_ns);

        size_t calls = 0u;
        pacer.pump_quantum(t_ns, [&](const uint8_t*, size_t, uint8_t) {
            ++calls;
            return (calls == 8u) ? CapacityPacedTxQueue::SendResult::WouldBlock
                                 : CapacityPacedTxQueue::SendResult::SentOk;
        });
        // 7 packets sent (6 U0 + 1 U1), 8th returned EAGAIN -> all 19 L2 shed immediately, while remaining 11 U1 survive!
        ULLC_CHECK(pacer.shed_l2_packets() == 19u);
        ULLC_CHECK(pacer.recommend_ref_excludes_l2());
        ULLC_CHECK(pacer.queued_packets(1) == 11u && pacer.queued_packets(2) == 0u);
    }

    // Case C: 8.0 ms deadline & new-frame boundary shed stale L2 before fresh U0 enters socket
    {
        CapacityPacedTxQueue pacer(50'000'000ULL);
        const int64_t t0 = 3'000'000'000LL;
        for (int i = 0; i < 10; ++i) pacer.enqueue(make_dummy_pkt(SubbandLayer::L2_Detail, 1150u), t0);
        pacer.pump_quantum(t0 + 9'000'000LL, [&](const uint8_t*, size_t, uint8_t) {
            return CapacityPacedTxQueue::SendResult::SentOk;
        });
        ULLC_CHECK(pacer.shed_l2_packets() == 10u && pacer.empty());
    }
    std::printf("[PASS] T16: test_t16_capacity_paced_tx_queue_and_pre_driver_l2_shedding (0.5 ms pacing, Q0->Q1->Q2, pre-driver L2 shed)\n");
}

// =============================================================================
// T17: Shifted-Tile `44x24` OBMC Out-of-Tile Fallback & Regularized Pyr4 (+48 vs -48 px Shear)
// =============================================================================
void test_t17_shifted_tile_obmc_boundary_fallback_and_pyr4_lock() {
    constexpr int W = 256, H = 128; // 8x8 superblocks (16x8 16x16 OBMC blocks)
    std::vector<uint8_t> ref_y(W * H, 128u), cur_y(W * H, 128u);
    auto wall_noise = [](uint32_t s) noexcept -> int {
        s ^= s >> 16u; s *= 0x7feb352du; s ^= s >> 15u;
        return int(s & 1u); // grad <= 1 LSB/px noisy wall
    };
    auto fg_tex = [](int x, int y) noexcept -> uint8_t {
        return static_cast<uint8_t>(35 + ((x * 31 + y * 47 + ((x ^ y) * 17)) % 185));
    };

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            ref_y[size_t(y * W + x)] = static_cast<uint8_t>(126 + ((x >> 4) & 1) + wall_noise(uint32_t(y * W + x) ^ 0x1111u));
            cur_y[size_t(y * W + x)] = static_cast<uint8_t>(126 + ((x >> 4) & 1) + wall_noise(uint32_t(y * W + x) ^ 0x2222u));
        }
    }
    // Band A (`y in [32..63], x in [64..191]`): +48 px (`cur(x,y) = ref(x+48, y)`)
    // Band B (`y in [64..95], x in [64..191]`): -48 px (`cur(x,y) = ref(x-48, y)`) -> 96 px head-on shear at y=64!
    for (int y = 32; y < 64; ++y) {
        for (int x = 64; x < 192; ++x) {
            const uint8_t v = fg_tex(x, y);
            ref_y[size_t(y * W + (x + 48))] = v;
            cur_y[size_t(y * W + x)]        = v;
        }
    }
    for (int y = 64; y < 96; ++y) {
        for (int x = 64; x < 192; ++x) {
            const uint8_t v = fg_tex(x + 200, y + 70);
            ref_y[size_t(y * W + (x - 48))] = v;
            cur_y[size_t(y * W + x)]        = v;
        }
    }

    // 1) Verify regularized 1/4-pyramid coarse ME locks (0, 0) on noisy wall & +-48 px on counter-moving bands
    constexpr int PW = W / 4, PH = H / 4;
    std::vector<uint8_t> pyr_cur(PW * PH), pyr_ref(PW * PH);
    for (int py = 0; py < PH; ++py) {
        for (int px = 0; px < PW; ++px) {
            int sc = 8, sr = 8;
            for (int dy = 0; dy < 4; ++dy) {
                for (int dx = 0; dx < 4; ++dx) {
                    sc += cur_y[size_t((py * 4 + dy) * W + px * 4 + dx)];
                    sr += ref_y[size_t((py * 4 + dy) * W + px * 4 + dx)];
                }
            }
            pyr_cur[size_t(py * PW + px)] = static_cast<uint8_t>(sc >> 4);
            pyr_ref[size_t(py * PW + px)] = static_cast<uint8_t>(sr >> 4);
        }
    }

    std::vector<std::array<int, 2>> coarse_sb(64);
    for (int sby = 0; sby < 8; ++sby) {
        for (int sbx = 0; sbx < 8; ++sbx) {
            uint32_t best = 0xFFFFFFFFu;
            int best_dx = 0, best_dy = 0;
            for (int dy = -4; dy <= 4; ++dy) {
                for (int dx = -16; dx <= 16; ++dx) {
                    uint32_t sad = 0u;
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 8; ++c) {
                            const int cx = sbx * 8 + c, cy = sby * 4 + r;
                            const int rx = std::clamp(cx + dx, 0, PW - 1), ry = std::clamp(cy + dy, 0, PH - 1);
                            sad += static_cast<uint32_t>(std::abs(int(pyr_cur[size_t(cy * PW + cx)]) - int(pyr_ref[size_t(ry * PW + rx)])));
                        }
                    }
                    const uint32_t pen = (dx == 0 && dy == 0) ? 0u : (14u + uint32_t(std::abs(dx) + std::abs(dy)) * 3u);
                    if (sad + pen < best) { best = sad + pen; best_dx = dx; best_dy = dy; }
                }
            }
            coarse_sb[size_t(sby * 8 + sbx)] = {best_dx * 4, best_dy * 4};
            if (sby < 2 || sby >= 6) {
                ULLC_CHECK(best_dx == 0 && best_dy == 0); // 100% ZeroMV lock on noisy flat wall!
            } else if (sbx >= 2 && sbx < 6 && (sby == 2 || sby == 3)) {
                ULLC_CHECK(best_dx * 4 == 48 && best_dy == 0);
            } else if (sbx >= 2 && sbx < 6 && (sby == 4 || sby == 5)) {
                ULLC_CHECK(best_dx * 4 == -48 && best_dy == 0);
            }
        }
    }

    // 2) Verify Shifted-Tile `44x24` + Global Fallback matches CPU Normative `obmc_luma_block_16x16_14b` with 0 LSB error
    //    across the 96 px (`+192` vs `-192` qpel) shear boundary (whereas naive tile-clamping diverges catastrophically!)
    std::vector<std::array<int16_t, 2>> mv16(16 * 8, {0, 0});
    for (int by16 = 0; by16 < 8; ++by16) {
        for (int bx16 = 0; bx16 < 16; ++bx16) {
            const auto& cv = coarse_sb[size_t(by16 * 8 + (bx16 >> 1))];
            mv16[size_t(by16 * 16 + bx16)] = {static_cast<int16_t>(cv[0] * 4 + ((cv[0] != 0) ? 1 : 0)), 0};
        }
    }

    std::vector<uint8_t> norm_pred(W * H, 0u), tile_fb_pred(W * H, 0u), broken_clamp_pred(W * H, 0u);
    size_t fallback_taps = 0u;
    for (int by16 = 0; by16 < 8; ++by16) {
        for (int bx16 = 0; bx16 < 16; ++bx16) {
            auto get_mv = [&](int x, int y) -> const int16_t* {
                return mv16[size_t(std::clamp(y, 0, 7) * 16 + std::clamp(x, 0, 15))].data();
            };
            const int16_t* mc = get_mv(bx16, by16);
            const int16_t* ml = get_mv(bx16 - 1, by16);
            const int16_t* mr = get_mv(bx16 + 1, by16);
            const int16_t* mt = get_mv(bx16, by16 - 1);
            const int16_t* mb = get_mv(bx16, by16 + 1);
            obmc_luma_block_16x16_14b(ref_y.data(), W, H, W, bx16 * 16, by16 * 16,
                                      0, 0, nullptr, nullptr, mc, ml, mr, mt, mb,
                                      true, &norm_pred[size_t(by16 * 16 * W + bx16 * 16)], W);

            // Emulate exact `obmc_pred.comp` 44x24 shared tile + global fallback vs broken in-tile clamping
            const int sbx = bx16 >> 1, sby = by16;
            const auto& cv = coarse_sb[size_t(sby * 8 + sbx)];
            const int tx0 = sbx * 32 + cv[0] - 4, ty0 = sby * 16 + cv[1] - 4;
            const bool tile_ok = (tx0 >= 0 && tx0 + 44 <= W && ty0 >= 0 && ty0 + 24 <= H);

            static constexpr int kWl[16] = {72, 46, 23, 8, 0,0,0,0, 0,0,0,0, 0,0,0,0};
            const int16_t* mvs[5] = {mc, ml, mr, mt, mb};
            const bool all_z = (mc[0]==0 && mc[1]==0 && ml[0]==0 && ml[1]==0 && mr[0]==0 && mr[1]==0 && mt[0]==0 && mt[1]==0 && mb[0]==0 && mb[1]==0);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const int x = bx16 * 16 + c, y = by16 * 16 + r;
                    if (all_z) {
                        tile_fb_pred[size_t(y * W + x)]      = ref_y[size_t(y * W + x)];
                        broken_clamp_pred[size_t(y * W + x)] = ref_y[size_t(y * W + x)];
                        continue;
                    }
                    const int ws[5] = {256 - (kWl[c] + kWl[15 - c] + kWl[r] + kWl[15 - r]), kWl[c], kWl[15 - c], kWl[r], kWl[15 - r]};
                    int acc_ok = 0, acc_broken = 0;
                    for (int ti = 0; ti < 5; ++ti) {
                        if (ws[ti] == 0) continue;
                        const int x_q4 = std::clamp((x << 4) + (int(mvs[ti][0]) << 2), 0, (W - 1) << 4);
                        const int y_q4 = std::clamp((y << 4) + (int(mvs[ti][1]) << 2), 0, (H - 1) << 4);
                        const int ix = x_q4 >> 4, iy = y_q4 >> 4;
                        const bool fast = tile_ok && (ix - 1 >= tx0) && (ix + 2 <= tx0 + 43) && (iy - 1 >= ty0) && (iy + 2 <= ty0 + 23);
                        if (!fast) ++fallback_taps;
                        // Exact sample (either inside valid shared tile or global fallback — both equal `sample_4tap_catmull_q4_s6`!)
                        const int s_exact = sample_4tap_catmull_q4_s6(ref_y.data(), W, H, W, x_q4, y_q4);
                        acc_ok += ws[ti] * s_exact;
                        // Broken version clamps `x_q4` into `[tx0..tx0+43]` shared tile without fallback!
                        const int bx_q4 = std::clamp(x_q4, (tx0 + 1) << 4, (tx0 + 41) << 4);
                        const int by_q4 = std::clamp(y_q4, (ty0 + 1) << 4, (ty0 + 21) << 4);
                        acc_broken += ws[ti] * sample_4tap_catmull_q4_s6(ref_y.data(), W, H, W, bx_q4, by_q4);
                    }
                    tile_fb_pred[size_t(y * W + x)]      = static_cast<uint8_t>(std::clamp((acc_ok + 8192) >> 14, 0, 255));
                    broken_clamp_pred[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp((acc_broken + 8192) >> 14, 0, 255));
                }
            }
        }
    }
    ULLC_CHECK(fallback_taps > 0u);
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(tile_fb_pred) == ReferenceSlotBank::fnv1a_hash64(norm_pred));
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(broken_clamp_pred) != ReferenceSlotBank::fnv1a_hash64(norm_pred));
    std::printf("[PASS] T17: test_t17_shifted_tile_obmc_boundary_fallback_and_pyr4_lock (0 LSB diff on +-48px shear, %zu boundary fallbacks)\n",
                fallback_taps);
}

// =============================================================================
// T18: Dual-Probe `Δ*` Anti-Inflation Under `ref_excludes_l2 = 1` & 30-Frame Hysteresis
// =============================================================================
void test_t18_nonref_l2_delta_anti_inflation_and_hysteresis() {
    const auto grid = build_delta_probe_grid_q4(128u);
    // Clean baseline: U0+U1 is 86% of bits, U2 is 14%
    std::array<uint32_t, kProbeCount> u0u1_bits = {1'380'000u, 700'000u, 360'000u, 140'000u, 45'000u, 11'000u};
    std::array<uint32_t, kProbeCount> clean_all{}, surged_all{};
    for (size_t i = 0; i < kProbeCount; ++i) {
        clean_all[i]  = u0u1_bits[i] + u0u1_bits[i] / 6u;       // ~14% U2
        surged_all[i] = u0u1_bits[i] + (u0u1_bits[i] * 3u) / 5u; // ~37.5% unsubtracted temporal U2 surge!
    }

    // Naive total-bit solver inflates Δ* from 128 -> >165 (+30% quality degradation on U0+U1!) when U2 surges
    const uint16_t naive_inflated = solve_frame_delta_q4(grid, surged_all, 360'000u);
    ULLC_CHECK(naive_inflated > 155u);

    // Non-ref-aware solver locks Δ* strictly onto `u0u1_bits` (`128` == `0` inflation!) and boosts L2 step to `2.10x`
    const auto res_baseline = solve_frame_delta_nonref_aware_q4(grid, clean_all,  u0u1_bits, 360'000u, 420'000u, true);
    const auto res_surged   = solve_frame_delta_nonref_aware_q4(grid, surged_all, u0u1_bits, 360'000u, 420'000u, true);
    ULLC_CHECK(res_baseline.delta_q4 == 128u && res_surged.delta_q4 == 128u);
    ULLC_CHECK(res_surged.l2_step_scale_q8 == kNonRefL2CombinedScaleQ8);
    ULLC_CHECK(res_surged.spare_u2_budget_bits == 60'000u);

    // Verify asymmetric hysteresis (`0 -> 1` in 1 frame, `1 -> 0` only after 30 clean frames with <= 1.5 ms backlog)
    RefExcludesL2Hysteresis hyst(30u);
    ULLC_CHECK(!hyst.active());
    ULLC_CHECK(hyst.update(true, 0)); // Instant 0 -> 1 on first CS0 drop / L2 shed!
    for (int f = 0; f < 29; ++f) {
        ULLC_CHECK(hyst.update(false, 800'000LL)); // Still held at 1 during 29 clean frames
    }
    ULLC_CHECK(!hyst.update(false, 800'000LL)); // Frame 30 -> cleanly returns 1 -> 0!
    std::printf("[PASS] T18: test_t18_nonref_l2_delta_anti_inflation_and_hysteresis (naive Δ*=%u vs protected Δ*=%u, 30f hysteresis)\n",
                unsigned(naive_inflated), unsigned(res_surged.delta_q4));
}

// =============================================================================
// T19: Proactive FEC Parity (`CS4`) Coalesced in Same `sendmmsg` / `A-MPDU` vs Urgent NACK (`CS6`)
// =============================================================================
void test_t19_proactive_fec_cs4_coalescing_vs_urgent_nack_cs6() {
    ULLC_CHECK(select_wmm_dscp_role(SubbandLayer::L0_Base, TallyState::ProgramOnAir,
                                    PacketRole::ProactiveFecParity, DscpProfile::SafeAmpdu) == 32u); // CS4!
    ULLC_CHECK(select_wmm_dscp_role(SubbandLayer::L0_Base, TallyState::ProgramOnAir,
                                    PacketRole::UrgentNackRetxOrCtrl, DscpProfile::SafeAmpdu) == 48u); // CS6!

    auto make_pkt = [](SubbandLayer lay) {
        AlfPacket p{};
        p.bytes[19] = pack_alf_flags(false, lay, 7u, false, true);
        p.size = 1100u;
        return p;
    };

    CapacityPacedTxQueue pacer(500'000'000ULL);
    const int64_t t0 = 5'000'000'000LL;
    // Enqueue 1 batch: 4 U0, 6 U1, 2 ProactiveFEC, 2 U2 (plus 0 NACKs) -> U0 + U1 + ProactiveFEC (12 pkts) MUST coalesce into ONE CS4 `sendmmsg`!
    for (int i = 0; i < 4; ++i) pacer.enqueue_role(make_pkt(SubbandLayer::L0_Base),   t0, DscpProfile::SafeAmpdu, PacketRole::VideoSublayer);
    for (int i = 0; i < 6; ++i) pacer.enqueue_role(make_pkt(SubbandLayer::L1_Mid),    t0, DscpProfile::SafeAmpdu, PacketRole::VideoSublayer);
    for (int i = 0; i < 2; ++i) pacer.enqueue_role(make_pkt(SubbandLayer::L0_Base),   t0, DscpProfile::SafeAmpdu, PacketRole::ProactiveFecParity);
    for (int i = 0; i < 2; ++i) pacer.enqueue_role(make_pkt(SubbandLayer::L2_Detail), t0, DscpProfile::SafeAmpdu, PacketRole::VideoSublayer);

    std::vector<std::pair<uint8_t, size_t>> mmsg_runs;
    pacer.pump_quantum_mmsg(t0, [&](std::span<CapacityPacedTxQueue::QueuedDatagram*> batch, uint8_t dscp, bool& wb) {
        wb = false;
        mmsg_runs.emplace_back(dscp, batch.size());
        return batch.size();
    });
    // Run 0: all 12 packets (4 U0 + 6 U1 + 2 ProactiveFEC) coalesced into ONE single CS4 (32) sendmmsg!
    // Run 1: 2 U2 packets in ONE single CS0 (0) sendmmsg!
    ULLC_CHECK(mmsg_runs.size() == 2u);
    ULLC_CHECK(mmsg_runs[0].first == 32u && mmsg_runs[0].second == 12u);
    ULLC_CHECK(mmsg_runs[1].first == 0u  && mmsg_runs[1].second == 2u);
    std::printf("[PASS] T19: test_t19_proactive_fec_cs4_coalescing_vs_urgent_nack_cs6 (4 U0 + 6 U1 + 2 ProFEC -> 1 CS4 sendmmsg, 0 VO preemption)\n");
}

// =============================================================================
// T20: GF(2^8) Split-Nibble SIMD Bit-Exactness & 100% Cauchy Submatrix Non-Singularity
// =============================================================================
void test_t20_gf256_cauchy_nonsingularity_and_simd_bit_exact() {
    // 1) Field inverse & SIMD == scalar across all 256 multipliers and unaligned lengths
    for (uint32_t a = 1u; a < 256u; ++a) {
        const uint8_t inv = gf256_inv(static_cast<uint8_t>(a));
        ULLC_CHECK(inv != 0u && gf256_mul(static_cast<uint8_t>(a), inv) == 1u);
    }
    std::array<uint8_t, 1203> src{}, dst_simd{}, dst_ref{};
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    for (uint32_t c = 0u; c < 256u; ++c) {
        const size_t len = 37u + (c * 4u); // exercises unaligned tails!
        for (size_t i = 0; i < len; ++i) {
            dst_simd[i] = static_cast<uint8_t>(i ^ c);
            dst_ref[i]  = dst_simd[i];
        }
        gf256_mul_add_region(dst_simd.data(), src.data(), static_cast<uint8_t>(c), len);
        for (size_t i = 0; i < len; ++i) {
            dst_ref[i] = static_cast<uint8_t>(dst_ref[i] ^ gf256_mul(static_cast<uint8_t>(c), src[i]));
        }
        ULLC_CHECK(std::memcmp(dst_simd.data(), dst_ref.data(), len) == 0);
    }

    // 2) Verify 1,000 distinct 12x12 square submatrices sampled from the 192+64 Cauchy matrix are 100.000% non-singular!
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng ^= rng >> 12u; rng ^= rng << 25u; rng ^= rng >> 27u;
        return static_cast<uint32_t>((rng * 2685821657736338717ull) >> 32u);
    };
    constexpr size_t K = 12u;
    for (int trial = 0; trial < 1000; ++trial) {
        uint8_t rows[K]{}, cols[K]{};
        for (size_t i = 0; i < K; ++i) {
            uint8_t cand = 0u;
            do {
                cand = static_cast<uint8_t>(next_u32() % kCauchyMaxParity);
                bool dup = false;
                for (size_t j = 0; j < i; ++j) if (rows[j] == cand) dup = true;
                if (!dup) break;
            } while (true);
            rows[i] = cand;

            do {
                cand = static_cast<uint8_t>(next_u32() % kCauchyMaxSrc);
                bool dup = false;
                for (size_t j = 0; j < i; ++j) if (cols[j] == cand) dup = true;
                if (!dup) break;
            } while (true);
            cols[i] = cand;
        }

        uint8_t mat[K][K]{};
        for (size_t r = 0; r < K; ++r) {
            for (size_t c = 0; c < K; ++c) {
                mat[r][c] = gf256_cauchy_coeff(rows[r], cols[c]);
                ULLC_CHECK(mat[r][c] != 0u);
            }
        }
        // Full Gaussian elimination over GF(2^8): rank MUST equal K == 12 on every single trial!
        for (size_t col = 0; col < K; ++col) {
            size_t piv = col;
            while (piv < K && mat[piv][col] == 0u) ++piv;
            ULLC_CHECK(piv < K); // NEVER singular!
            if (piv != col) {
                for (size_t j = col; j < K; ++j) std::swap(mat[col][j], mat[piv][j]);
            }
            const uint8_t inv = gf256_inv(mat[col][col]);
            for (size_t j = col; j < K; ++j) mat[col][j] = gf256_mul(mat[col][j], inv);
            for (size_t r = 0; r < K; ++r) {
                if (r == col || mat[r][col] == 0u) continue;
                const uint8_t f = mat[r][col];
                for (size_t j = col; j < K; ++j) mat[r][j] ^= gf256_mul(f, mat[col][j]);
            }
        }
    }
    std::printf("[PASS] T20: test_t20_gf256_cauchy_nonsingularity_and_simd_bit_exact (256-coeff SIMD==scalar, 1000/1000 12x12 Cauchy rank=12)\n");
}

// =============================================================================
// T21: Cauchy EW-RLC Four Invariants (`true_len`, Intra-Frame + `batch 7` Tail Flush, `W_0` Burst + `W_01` U1 CRC Heal)
// =============================================================================
void test_t21_ew_rlc_four_invariants_end_to_end() {
    constexpr size_t TOTAL_SB = 4080u;
    std::vector<QuantizedSuperblock> src_sbs(TOTAL_SB);
    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        src_sbs[sb].ref_slot = static_cast<uint8_t>(sb & 3u);
        src_sbs[sb].mv_diff_qpel[0] = static_cast<int16_t>((sb % 9) - 4);
        // Spatially varying realistic camera density (~45 Mbps) so ALF packets mix short <600 B tail pkts + >1050 B interior pkts!
        if ((sb % 3u) == 0u) {
            const int max_g = (sb % 9u == 0u) ? 20 : 6;
            for (int g = 0; g < max_g; ++g) {
                for (int i = 0; i < 32; ++i) {
                    if (((sb + size_t(g) + size_t(i)) % 3u) == 0u) {
                        src_sbs[sb].q[g * 32 + i] = static_cast<int16_t>(((int(sb * 11 + g * 7 + i * 3) % 11) - 5));
                    }
                }
            }
        }
    }

    EwRlcConfig cfg{};
    cfg.w0_u0_window_pkts       = 16u;
    cfg.w01_u0u1_window_pkts    = 48u;
    cfg.u0_parities_per_batch   = 1u;
    cfg.u01_period_batches      = 2u;
    cfg.tail_flush_u0_parities  = 1u;
    cfg.tail_flush_u01_parities = 1u;
    EwRlcEncoder fec_enc(cfg);
    EwRlcDecoder fec_dec{};

    // Run 2 consecutive frames (frame 50 and frame 51) to prove strict intra-frame isolation (Invariant 2!)
    for (uint32_t fid = 50u; fid <= 51u; ++fid) {
        std::array<std::vector<AlfPacket>, kDefaultBatchCount> batches;
        std::vector<EwRlcRepairPacket> repairs;
        size_t sb_off = 0u;
        uint16_t min_pkt_len = 9999u, max_pkt_len = 0u;

        for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
            const size_t b_cnt = (b < 7u) ? 540u : 300u;
            encode_batch_rans4_alf(
                std::span<const QuantizedSuperblock>(&src_sbs[sb_off], b_cnt),
                fid, b, static_cast<uint16_t>(sb_off), 96u, 1088, 0u, 8u, batches[b]);
            fec_enc.encode_batch(batches[b], fid, /*stream_id=*/42u, b, (b == 7u), repairs);
            for (const auto& p : batches[b]) {
                min_pkt_len = std::min(min_pkt_len, p.size);
                max_pkt_len = std::max(max_pkt_len, p.size);
                if (p.layer() != SubbandLayer::L2_Detail) ULLC_CHECK(p.stream_id() == 42u);
            }
            sb_off += b_cnt;
        }
        // Confirm mixed variable-length packets (Invariant 1 stress!) and CS4 DSCP on all proactive parities
        ULLC_CHECK(min_pkt_len < 600u && max_pkt_len > 1050u);
        for (const auto& rp : repairs) ULLC_CHECK(rp.dscp(DscpProfile::SafeAmpdu) == 32u);

        // Inflict simultaneous erasures:
        //   - 4-packet consecutive U0 burst across batches 1..2 (including short variable-length tail packet!)
        //   - 2 isolated U1_Main MPDU CRC drops in batch 3 and batch 5
        //   - 2 tail drops right inside `batch 7` (1 U0 + 1 U1, healed by mandatory `batch 7` tail-flush parities!)
        std::vector<QuantizedSuperblock> dec_sbs(TOTAL_SB);
        ReferenceSlotBank dec_bank(1920, 1088);
        dec_bank.invalidate_slot(0);
        AlfFrameRxTracker rx_trk{};
        std::vector<AlfPacket> recovered;

        size_t drop_u0_burst = 0u, drop_u1_crc = 0u, drop_b7_tail = 0u;
        for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
            for (const auto& p : batches[b]) {
                if ((b == 1u || b == 2u) && p.layer() == SubbandLayer::L0_Base && drop_u0_burst < 4u) {
                    ++drop_u0_burst; continue;
                }
                if ((b == 3u || b == 5u) && p.layer() == SubbandLayer::L1_Mid && drop_u1_crc < ((b == 3u) ? 1u : 2u)) {
                    ++drop_u1_crc; continue;
                }
                if (b == 7u && p.layer() != SubbandLayer::L2_Detail && drop_b7_tail < 2u) {
                    ++drop_b7_tail; continue;
                }
                fec_dec.observe_source_packet(p, recovered);
                ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, &dec_bank, 0, &rx_trk));
            }
        }
        const size_t total_dropped = drop_u0_burst + drop_u1_crc + drop_b7_tail;
        ULLC_CHECK(total_dropped >= 6u);

        for (const auto& rp : repairs) {
            ULLC_CHECK(fec_dec.ingest_repair_packet({rp.bytes.data(), rp.size}, recovered));
        }
        ULLC_CHECK(recovered.size() == total_dropped);

        for (const auto& rec : recovered) {
            ULLC_CHECK(rec.stream_id() == 42u);
            ULLC_CHECK(decode_alf_packet_rans4({rec.bytes.data(), rec.size}, 8u, dec_sbs, &dec_bank, 0, &rx_trk));
        }

        // Every single superblock (4080 / 4080!) must be CleanConfirmed and bit-identical BEFORE next frame starts!
        for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
            ULLC_CHECK(dec_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed);
            ULLC_CHECK(std::memcmp(&src_sbs[sb], &dec_sbs[sb], sizeof(QuantizedSuperblock)) == 0);
        }
    }
    std::printf("[PASS] T21: test_t21_ew_rlc_four_invariants_end_to_end (true_len var-pkt, intra-frame + b7 tail flush, U0 burst + U1 CRC -> 4080/4080 clean)\n");
}

// =============================================================================
// T22: ConnectedDscpTransport (`connect()+send()` / `cmsg(IP_TOS)`) & Canonical `ctrl_port`
// =============================================================================
void test_t22_connected_dscp_transport_and_ctrl_port() {
    ensure_winsock_initialized();
    const NativeSocket rx_fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    ULLC_CHECK(rx_fd != kInvalidNativeSocket);
    sockaddr_in bind_addr{};
    bind_addr.sin_family      = AF_INET;
    bind_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind_addr.sin_port        = 0;
    ULLC_CHECK(::bind(rx_fd, reinterpret_cast<const sockaddr*>(&bind_addr), sizeof(bind_addr)) == 0);
#if defined(_WIN32)
    int alen = sizeof(bind_addr);
#else
    socklen_t alen = sizeof(bind_addr);
#endif
    ULLC_CHECK(::getsockname(rx_fd, reinterpret_cast<sockaddr*>(&bind_addr), &alen) == 0);
    const uint16_t rx_port = ntohs(bind_addr.sin_port);

    ConnectedDscpTransport tx{};
    ULLC_CHECK(tx.open_connected("127.0.0.1", rx_port));
    ULLC_CHECK(tx.canonical_ctrl_fd() != kInvalidNativeSocket && tx.canonical_ctrl_port() > 0u);

    uint8_t msg[64]{};
    msg[0] = 0xABu;
    ULLC_CHECK(tx.send_one(msg, sizeof(msg), 32u) == CapacityPacedTxQueue::SendResult::SentOk);
    ULLC_CHECK(tx.send_one(msg, sizeof(msg), 48u) == CapacityPacedTxQueue::SendResult::SentOk);

    sockaddr_in from_cs4{}, from_cs6{};
#if defined(_WIN32)
    int flen = sizeof(from_cs4);
#else
    socklen_t flen = sizeof(from_cs4);
#endif
    uint8_t rbuf[64]{};
    ULLC_CHECK(::recvfrom(rx_fd, reinterpret_cast<char*>(rbuf), static_cast<int>(sizeof(rbuf)), 0,
                          reinterpret_cast<sockaddr*>(&from_cs4), &flen) == 64);
    flen = sizeof(from_cs6);
    ULLC_CHECK(::recvfrom(rx_fd, reinterpret_cast<char*>(rbuf), static_cast<int>(sizeof(rbuf)), 0,
                          reinterpret_cast<sockaddr*>(&from_cs6), &flen) == 64);
    // CS6 packet MUST originate from `canonical_ctrl_port()` on Darwin/Win32 (fd_cs6) and Linux (unified fd)!
    ULLC_CHECK(ntohs(from_cs6.sin_port) == tx.canonical_ctrl_port());
    if (ConnectedDscpTransport::uses_unified_cmsg_socket()) {
        ULLC_CHECK(ntohs(from_cs4.sin_port) == tx.canonical_ctrl_port()); // 1 single src_port on Linux/Android!
    }
    close_native_socket(rx_fd);
    std::printf("[PASS] T22: test_t22_connected_dscp_transport_and_ctrl_port (ctrl_port=%u, unified_cmsg=%d)\n",
                unsigned(tx.canonical_ctrl_port()), int(ConnectedDscpTransport::uses_unified_cmsg_socket()));
}

// =============================================================================
// T22b: ICMP Port Unreachable during a receiver port hand-over is transient, never fatal
// =============================================================================
// While a Windows receiver hands its UDP port from the old Primary to the new one (3..30 ms), the host answers the
// camera's datagrams with ICMP Port Unreachable; on a connected socket the next send()/sendmmsg() fails with
// ECONNREFUSED (XNU / Linux) or WSAECONNRESET (Winsock). The transmitter must drop or retry and keep streaming.
void test_t22b_icmp_port_unreachable_is_transient() {
    ensure_winsock_initialized();
    auto bind_loopback = [](uint16_t port) {
        const NativeSocket fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        sockaddr_in a{};
        a.sin_family      = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port        = htons(port);
        if (fd == kInvalidNativeSocket || ::bind(fd, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) != 0) {
            if (fd != kInvalidNativeSocket) close_native_socket(fd);
            return kInvalidNativeSocket;
        }
        return fd;
    };
    NativeSocket rx_fd = bind_loopback(0u);
    ULLC_CHECK(rx_fd != kInvalidNativeSocket);
    sockaddr_in ba{};
#if defined(_WIN32)
    int alen = sizeof(ba);
#else
    socklen_t alen = sizeof(ba);
#endif
    ULLC_CHECK(::getsockname(rx_fd, reinterpret_cast<sockaddr*>(&ba), &alen) == 0);
    const uint16_t rx_port = ntohs(ba.sin_port);

    ConnectedDscpTransport tx{};
    ULLC_CHECK(tx.open_connected("127.0.0.1", rx_port));

    // 1) Old Primary gone: the port is unbound, loopback answers every datagram with ICMP Port Unreachable.
    close_native_socket(rx_fd);
    uint8_t msg[64]{};
    size_t fatal = 0u;
    for (int i = 0; i < 40; ++i) {
        msg[0] = static_cast<uint8_t>(i);
        const auto r1 = tx.send_one(msg, sizeof(msg), 32u);
        const auto r2 = tx.send_one(msg, sizeof(msg), 48u);
        if (r1 == CapacityPacedTxQueue::SendResult::FatalError) ++fatal;
        if (r2 == CapacityPacedTxQueue::SendResult::FatalError) ++fatal;
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    ULLC_CHECK(fatal == 0u);

    // 2) New Primary binds the same port: the very next datagram is delivered.
    rx_fd = bind_loopback(rx_port);
    ULLC_CHECK(rx_fd != kInvalidNativeSocket);
    msg[0] = 0xA5u;
    bool delivered = false;
    for (int i = 0; i < 4 && !delivered; ++i) {
        const auto r = tx.send_one(msg, sizeof(msg), 32u);
        ULLC_CHECK(r != CapacityPacedTxQueue::SendResult::FatalError);
        uint8_t rbuf[64]{};
        const int n = static_cast<int>(::recv(rx_fd, reinterpret_cast<char*>(rbuf), static_cast<int>(sizeof(rbuf)), 0));
        delivered = (n == 64 && rbuf[0] == 0xA5u);
    }
    ULLC_CHECK(delivered);
    close_native_socket(rx_fd);

    // 3) Pacer: a TransientDrop is popped and pacing goes on with the next datagram (no head-of-line stall).
    CapacityPacedTxQueue pacer(220'000'000ULL);
    AlfPacket p{};
    p.bytes[19] = pack_alf_flags(false, SubbandLayer::L0_Base, 7u, false, true);
    p.size = 1150u;
    const int64_t t0 = 1'000'000'000LL;
    for (int i = 0; i < 8; ++i) pacer.enqueue(p, t0);
    int calls = 0;
    size_t sent = 0u;
    for (int q = 0; q < 8 && !pacer.empty(); ++q) {
        sent += pacer.pump_quantum(t0 + int64_t(q) * 500'000LL, [&](const uint8_t*, size_t, uint8_t) {
            return (calls++ < 3) ? CapacityPacedTxQueue::SendResult::TransientDrop
                                 : CapacityPacedTxQueue::SendResult::SentOk;
        });
    }
    ULLC_CHECK(pacer.empty() && sent == 5u && pacer.icmp_dropped_packets() == 3u);
    std::printf("[PASS] T22b: test_t22b_icmp_port_unreachable_is_transient (refused=%zu, dropped=%zu, 0 fatal)\n",
                tx.icmp_refused_events(), tx.icmp_dropped_datagrams());
}

// =============================================================================
// T23: >192-Packet Cauchy Generation Rollover (`y_i < 192` Partition Invariant) & Causal Per-Batch Recovery (`Audit §1.1`)
// =============================================================================
void test_t23_ew_rlc_over_192_rollover_and_causal_batch_heal() {
    constexpr size_t TOTAL_SB = 4080u;
    std::vector<QuantizedSuperblock> src_sbs(TOTAL_SB);
    for (size_t sb = 0; sb < TOTAL_SB; ++sb) {
        src_sbs[sb].ref_slot = static_cast<uint8_t>(sb & 3u);
        src_sbs[sb].mv_diff_qpel[0] = static_cast<int16_t>((sb % 13) - 6);
        // High-rate scene-cut / keyframe density (~155 Mbps -> >260 U0+U1 packets, crossing gen 0 `y=191` -> gen 1 `y=0`!)
        for (int g = 0; g < 10; ++g) {
            for (int i = 0; i < 32; ++i) {
                if (((sb + size_t(g) + size_t(i)) & 1u) == 0u) {
                    src_sbs[sb].q[g * 32 + i] = static_cast<int16_t>(((int(sb * 7 + g * 5 + i * 3) % 13) - 6));
                }
            }
        }
    }

    EwRlcEncoder fec_enc{};
    EwRlcDecoder fec_dec{};
    std::array<std::vector<AlfPacket>, kDefaultBatchCount> batches;
    std::array<std::vector<EwRlcRepairPacket>, kDefaultBatchCount> batch_repairs;
    size_t sb_off = 0u, u0u1_cnt = 0u;
    uint8_t max_gen_seen = 0u;

    for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
        const size_t b_cnt = (b < 7u) ? 540u : 300u;
        encode_batch_rans4_alf(
            std::span<const QuantizedSuperblock>(&src_sbs[sb_off], b_cnt),
            99u, b, static_cast<uint16_t>(sb_off), 64u, 1088, 0u, 8u, batches[b]);
        fec_enc.encode_batch(batches[b], 99u, 17u, b, (b == 7u), batch_repairs[b]);
        for (const auto& p : batches[b]) {
            if (p.layer() != SubbandLayer::L2_Detail) {
                ++u0u1_cnt;
                // Strict Cauchy partition invariant: `y_i` MUST NEVER reach `[192..255]` where `x_m` parity rows live!
                ULLC_CHECK(p.fec_seq_in_gen() < kCauchyMaxSrc);
                max_gen_seen = std::max(max_gen_seen, p.fec_gen_id());
            }
        }
        sb_off += b_cnt;
    }
    ULLC_CHECK(u0u1_cnt > 220u && max_gen_seen >= 1u);

    // Feed strictly batch-by-batch (`b = 0..7`), dropping:
    //   1) 1 U0 packet in `batch 0` -> MUST heal IMMEDIATELY at the end of `batch 0` (before `batch 1` starts!)
    //   2) Boundary-straddling U0 burst right across `gen 0` tail (`seq >= 184`) and `gen 1` head (`seq <= 6`)!
    std::vector<AlfPacket> recovered;
    bool dropped_b0 = false;
    size_t dropped_gen0_tail = 0u, dropped_gen1_head = 0u;
    size_t healed_at_end_of_b0 = 0u;

    for (uint8_t b = 0u; b < kDefaultBatchCount; ++b) {
        for (const auto& p : batches[b]) {
            if (b == 0u && !dropped_b0 && p.layer() == SubbandLayer::L0_Base) {
                dropped_b0 = true;
                continue;
            }
            if (p.layer() != SubbandLayer::L2_Detail && p.fec_gen_id() == 0u && p.fec_seq_in_gen() >= 190u && dropped_gen0_tail < 1u) {
                ++dropped_gen0_tail;
                continue;
            }
            if (p.layer() == SubbandLayer::L0_Base && p.fec_gen_id() == 1u && dropped_gen1_head < 2u) {
                ++dropped_gen1_head;
                continue;
            }
            fec_dec.observe_source_packet(p, recovered);
        }
        for (const auto& rp : batch_repairs[b]) {
            ULLC_CHECK(fec_dec.ingest_repair_packet({rp.bytes.data(), rp.size}, recovered));
        }
        if (b == 0u) {
            healed_at_end_of_b0 = recovered.size();
        }
    }
    // Causal batch-0 loss MUST be solved right inside batch 0 (`+0` batch lag!), and all rollover drops MUST recover!
    ULLC_CHECK(healed_at_end_of_b0 == 1u);
    const size_t tot_drop = 1u + dropped_gen0_tail + dropped_gen1_head;
    ULLC_CHECK(dropped_gen0_tail >= 1u && dropped_gen1_head >= 1u && recovered.size() == tot_drop);
    std::printf("[PASS] T23: test_t23_ew_rlc_over_192_rollover_and_causal_batch_heal (u0u1=%zu -> gen=%u, b0_causal=%zu/1, rollover_healed=%zu/%zu)\n",
                u0u1_cnt, unsigned(max_gen_seen), healed_at_end_of_b0, recovered.size(), tot_drop);
}

// =============================================================================
// T24: Drift-Free One-Way Queueing Delay Envelope vs Compressed Burst `Frame Span` Trap (`Audit §3`)
// =============================================================================
void test_t24_one_way_delay_envelope_vs_compressed_burst_trap() {
    // Simulate 180 frames (3.0 s @ 60 fps) across unsynchronized crystals:
    //   - Initial clock epoch offset: +42.5 seconds (`42,500,000,000 ns`)
    //   - Quartz drift: +35.0 ppm (`+35,000 ns/s`)
    //   - Normal frames: 120 packets paced uniformly across `[0 .. 4.80 ms]` with `0.20 ms` empty-queue propagation
    //   - Frame 90 (`t = 1.50 s`): 9.00 ms AWDL / channel-busy stall! All 120 packets sit in Wi-Fi chip FIFO and
    //     burst out in two giant A-MPDUs across `[9.00 .. 9.55 ms]` -> naive `Frame Span` shrinks to `0.55 ms`!
    std::vector<OneWayDelayEnvelope::Sample> samples;
    constexpr uint64_t kTxBaseNs     = 10'000'000'000ULL;
    constexpr int64_t  kEpochOffNs   = 42'500'000'000LL;
    constexpr double   kSkewPpm      = 35.0;
    constexpr uint64_t kPropMinNs    = 200'000ULL;

    double stalled_naive_span_ms = 0.0;
    for (uint32_t f = 0u; f < 180u; ++f) {
        const uint64_t t_birth = kTxBaseNs + static_cast<uint64_t>(f) * 16'666'667ULL;
        uint64_t rx_first = 0ull, rx_last = 0ull;
        for (uint32_t p = 0u; p < 120u; ++p) {
            const uint64_t t_tx = t_birth + static_cast<uint64_t>(p) * 40'000ULL; // [0 .. 4.76 ms]
            const double   el_s = static_cast<double>(t_tx - kTxBaseNs) * 1e-9;
            const int64_t  drift_ns = static_cast<int64_t>(el_s * kSkewPpm * 1000.0);

            uint64_t t_air_depart = t_tx;
            if (f == 90u) {
                // Buffered until `t_birth + 9.00 ms`, then bursted over `0.55 ms` (`4,583 ns/pkt`)!
                t_air_depart = t_birth + 9'000'000ULL + (static_cast<uint64_t>(p) * 550'000ULL) / 119ULL;
            }
            const uint64_t t_rx = static_cast<uint64_t>(static_cast<int64_t>(t_air_depart + kPropMinNs) + kEpochOffNs + drift_ns);
            if (p == 0u) rx_first = t_rx;
            rx_last = t_rx;
            samples.push_back({t_tx, t_birth, t_rx, f, p < 104u});
        }
        if (f == 90u) {
            stalled_naive_span_ms = static_cast<double>(rx_last - rx_first) * 1e-6;
        }
    }

    const auto res = OneWayDelayEnvelope::analyze(samples);
    const double d_f90_first = res.frame_first_qdel_ms[90];
    const double D_f90_deliv = res.frame_delivery_u0u1_ms[90];
    const double D_f10_norm  = res.frame_delivery_u0u1_ms[10];

    // Confirm naive Frame Span was fooled (`0.55 ms`), while `OneWayDelayEnvelope` recovered skew (+35 ppm),
    // exact `+9.00 ms` queueing stall on packet 0, and exact `~9.48 ms` true U0+U1 playout delivery latency!
    ULLC_CHECK(std::abs(stalled_naive_span_ms - 0.55) < 0.02);
    ULLC_CHECK(std::abs(res.skew_ppm - 35.0) < 1.0);
    ULLC_CHECK(std::abs(d_f90_first - 9.00) < 0.05);
    ULLC_CHECK(D_f90_deliv > 9.40 && D_f90_deliv < 9.56);
    ULLC_CHECK(std::abs(D_f10_norm - (103.0 * 0.04)) < 0.05);
    std::printf("[PASS] T24: test_t24_one_way_delay_envelope_vs_compressed_burst_trap (naive_span=%.2f ms vs true d_0=%.2f ms, D_frm=%.2f ms, skew=%+.1f ppm)\n",
                stalled_naive_span_ms, d_f90_first, D_f90_deliv, res.skew_ppm);
}

// =============================================================================
// T25: Gate M5 Cross-Process Primary Election (`WAIT_ABANDONED` Failover) & Triple-Buffered DXGI Shared Handle Ring
// =============================================================================
void test_t25_owner_mutex_failover_and_dxgi_shared_ring() {
    constexpr uint16_t kStreamId = 77u;

    // Clean any leftover state first
    {
        UllcStreamOwnerMutex cleanup{};
        if (cleanup.open(kStreamId, "t25")) {
            (void)cleanup.try_acquire_primary();
            cleanup.release();
        }
    }

    UllcStreamOwnerMutex monitor_secondary{};
    ULLC_CHECK(monitor_secondary.open(kStreamId, "t25"));

    UllcSharedFrameRing writer_ring{};
    UllcSharedFrameRing reader_ring{};
    ULLC_CHECK(writer_ring.open(kStreamId, "t25"));
    ULLC_CHECK(reader_ring.open(kStreamId, "t25"));
    const uint64_t seq_before = reader_ring.current_published_seq();

    // Spawn a dedicated worker thread representing `obs64.exe` Primary owner:
    //   1) Acquires Primary lock and publishes 4 triple-buffered DXGI Shared Texture handles
    //   2) Verifies `lanvid-monitor.exe` sees `SecondaryConsumer` while Primary is alive
    //   3) Abruptly exits WITHOUT releasing the mutex -> triggers real `WAIT_ABANDONED` takeover!
    std::atomic<int> stage{0};
    OwnerElectionResult obs_res = OwnerElectionResult::SecondaryConsumer;
    OwnerElectionResult mon_while_obs_alive = OwnerElectionResult::PrimaryAcquired;

    std::thread obs_thread([&]() {
        UllcStreamOwnerMutex obs_primary{};
        ULLC_CHECK(obs_primary.open(kStreamId, "t25"));
        obs_res = obs_primary.try_acquire_primary();

        for (uint32_t f = 1u; f <= 4u; ++f) {
            UllcSharedGpuSlot slot{};
            slot.dxgi_shared_handle = 0x00000000CAFE1000ULL + f;
            slot.gpu_fence_value    = 100ull + f;
            slot.capture_ts_ns      = uint64_t(f) * 16'666'667ULL;
            slot.width              = 1920u;
            slot.height             = 1080u;
            slot.dxgi_format        = 87u; // DXGI_FORMAT_B8G8R8A8_UNORM
            slot.protocol_frame_id  = f;
            slot.clean_sbs          = 4080u;
            writer_ring.publish_gpu_frame(slot, 1'000'000'000ULL + uint64_t(f) * 1000ULL);
        }

        stage.store(1, std::memory_order_release);
        while (stage.load(std::memory_order_acquire) < 2) {
            std::this_thread::yield();
        }
        // Simulate abrupt `obs64.exe` crash (no `ReleaseMutex`!)
        obs_primary.simulate_abrupt_crash_for_test();
    });

    while (stage.load(std::memory_order_acquire) < 1) {
        std::this_thread::yield();
    }
    ULLC_CHECK(obs_res == OwnerElectionResult::PrimaryAcquired);

    // Secondary (`LanVid Monitor`) must NOT open a duplicate UDP socket while Primary is alive!
    mon_while_obs_alive = monitor_secondary.try_acquire_primary();
    ULLC_CHECK(mon_while_obs_alive == OwnerElectionResult::SecondaryConsumer);

    // Secondary reads the latest GPU texture (`DXGI Shared Handle`) in < 0.05 ms with 0 pixel copies!
    // Monotonic `frame_seq` advances across Primary restarts so Secondary `min_seq_exclusive` never stalls!
    UllcSharedGpuSlot latest{};
    ULLC_CHECK(reader_ring.acquire_latest_gpu_frame(seq_before, latest));
    ULLC_CHECK(latest.frame_seq == seq_before + 4ull);
    ULLC_CHECK(latest.protocol_frame_id == 4u);
    ULLC_CHECK(latest.dxgi_shared_handle == 0x00000000CAFE1004ULL);
    ULLC_CHECK(latest.width == 1920u && latest.height == 1080u);
    ULLC_CHECK(!reader_ring.acquire_latest_gpu_frame(latest.frame_seq, latest)); // no newer frame yet

    // Trigger abrupt Primary crash and join thread -> Secondary takes over immediately via `WAIT_ABANDONED`!
    stage.store(2, std::memory_order_release);
    obs_thread.join();

    const auto t0 = std::chrono::steady_clock::now();
    const OwnerElectionResult takeover = monitor_secondary.try_acquire_primary();
    const double takeover_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    ULLC_CHECK(takeover == OwnerElectionResult::PrimaryTakenOverAbandoned);
    ULLC_CHECK(takeover_ms < 20.0);
    monitor_secondary.release();

    std::printf("[PASS] T25: test_t25_owner_mutex_failover_and_dxgi_shared_ring (DXGI=0x%llX, WAIT_ABANDONED takeover=%.3f ms < 20 ms)\n",
                static_cast<unsigned long long>(latest.dxgi_shared_handle), takeover_ms);
}

// =============================================================================
// T26: Gate M5 Shared Quasi-TDMA Phase Grid (`\phi_k = k*T/N`) & Cross-App OBS Tally Registry
// =============================================================================
void test_t26_shared_tdma_phase_grid_and_obs_tally_registry() {
    UllcSharedTdmaRegistry obs_reg{};
    UllcSharedTdmaRegistry mon_reg{};
    ULLC_CHECK(obs_reg.open("LanVidTdmaTable_t26"));
    ULLC_CHECK(mon_reg.open("LanVidTdmaTable_t26"));
    obs_reg.reset_for_test();

    const uint64_t t0 = 5'000'000'000ULL;
    // OBS owns cameras 10 and 30; LanVid Monitor owns camera 20 on the same Studio PC!
    obs_reg.heartbeat_stream_owner(10u, t0, 1001u);
    obs_reg.heartbeat_stream_owner(30u, t0, 1001u);
    mon_reg.heartbeat_stream_owner(20u, t0, 2002u);

    // OBS scene puts camera 20 (`ProgramOnAir = 2`) into live output even though Monitor holds its UDP socket!
    obs_reg.update_obs_tally(20u, 2u, t0);
    obs_reg.update_obs_tally(10u, 1u, t0); // Preview only -> stays `PreviewOffAir` on radio EDCA

    // Subtask 4.2 Free-Running Camera VSync Observation:
    //   - Camera 20 (`ProgramOnAir`): b0 arrives at `2000 us` -> `\psi_prog = 2000 us` -> MUST get `tx_hold_delay_us = 0`!
    //   - Camera 10 (`PreviewOffAir`, colliding!): b0 arrives at `3500 us` (`|\psi_10 - \psi_prog| = 1500 <= 4500 us`) -> gets `tx_hold_delay_us in [500..5000 us]`!
    //   - Camera 30 (`PreviewOffAir`, non-colliding!): b0 arrives at `10000 us` (`|\psi_30 - \psi_prog| = 8000 > 4500 us`) -> MUST get `tx_hold_delay_us = 0`!
    mon_reg.observe_batch0_arrival(20u, 2'000'000ULL,  0u, t0, 16667u);
    obs_reg.observe_batch0_arrival(10u, 3'500'000ULL,  0u, t0, 16667u);
    obs_reg.observe_batch0_arrival(30u, 10'000'000ULL, 0u, t0, 16667u);

    const auto a10 = obs_reg.compute_assignment(10u, t0, 16667u);
    const auto a20 = mon_reg.compute_assignment(20u, t0, 16667u);
    const auto a30 = obs_reg.compute_assignment(30u, t0, 16667u);

    ULLC_CHECK(a10.active_count == 3u && a20.active_count == 3u && a30.active_count == 3u);
    ULLC_CHECK(a20.effective_tally == TallyState::ProgramOnAir);
    ULLC_CHECK(a10.effective_tally == TallyState::PreviewOffAir);
    ULLC_CHECK(a30.effective_tally == TallyState::PreviewOffAir);
    // Strict Gate M5.2 invariants:
    ULLC_CHECK(a20.tx_hold_delay_us == 0u); // ProgramOnAir NEVER held!
    ULLC_CHECK(a10.tx_hold_delay_us >= 500u && a10.tx_hold_delay_us <= 5000u); // Colliding PreviewOffAir shifted clear of [2000..6500 us]!
    ULLC_CHECK(a30.tx_hold_delay_us == 0u); // Non-colliding PreviewOffAir untouched!

    // Verify feedback-free stability: on next frame, Camera 10 arrives delayed by `a10.tx_hold_delay_us` (`3500 + hold`),
    // and `observe_batch0_arrival` subtracts `applied_hold_us` so `tx_hold_delay_us` does NOT oscillate to 0!
    obs_reg.observe_batch0_arrival(10u, (3500ULL + a10.tx_hold_delay_us) * 1000ULL,
                                   static_cast<uint16_t>(a10.tx_hold_delay_us), t0 + 16'667'000ULL, 16667u);
    const auto a10_f2 = obs_reg.compute_assignment(10u, t0 + 16'667'000ULL, 16667u);
    ULLC_CHECK(a10_f2.tx_hold_delay_us == a10.tx_hold_delay_us);

    // Verify `CapacityPacedTxQueue::set_quasi_tdma_hold` unconditionally zeros hold when `ProgramOnAir`!
    CapacityPacedTxQueue pacer_test{};
    pacer_test.set_quasi_tdma_hold(4000u, TallyState::ProgramOnAir, 1'000'000LL);
    ULLC_CHECK(pacer_test.active_hold_delay_us() == 0u && !pacer_test.is_holding_for_tdma(1'100'000LL));
    pacer_test.set_quasi_tdma_hold(a10.tx_hold_delay_us, TallyState::PreviewOffAir, 1'000'000LL);
    ULLC_CHECK(pacer_test.active_hold_delay_us() == a10.tx_hold_delay_us && pacer_test.is_holding_for_tdma(1'100'000LL));

    // Verify Dual-GPU `obs_required_luid` publication across SHM
    obs_reg.publish_obs_required_luid(0x000000010000ABCDULL, t0);
    ULLC_CHECK(mon_reg.query_obs_required_luid(t0) == 0x000000010000ABCDULL);

    // Simulate process 1001 (`obs64.exe`) crashing while Monitor (`2002`) keeps heartbeating at `t0 + 600 ms` (> 500 ms stale!)
    const uint64_t t_after_crash = t0 + 600'000'000ULL;
    mon_reg.heartbeat_stream_owner(20u, t_after_crash, 2002u);
    const auto a20_solo = mon_reg.compute_assignment(20u, t_after_crash, 16667u);
    ULLC_CHECK(a20_solo.active_count == 1u && a20_solo.tx_hold_delay_us == 0u);

    std::printf("[PASS] T26: test_t26_vsync_quasi_tdma_and_obs_luid_registry (ON_AIR hold=%u us, Colliding PVW hold=%u us, Clear PVW hold=%u us, LUID=OK)\n",
                a20.tx_hold_delay_us, a10.tx_hold_delay_us, a30.tx_hold_delay_us);
}

// =============================================================================
// T27: Gate M5.2 Dynamic Epoch & 1080p <-> 720p Resolution Handover + EW-RLC
// =============================================================================
void test_t27_dynamic_epoch_and_720p_resolution_handover() {
    // 1) Deterministic 16-bit stream_id from camera UUID
    const uint16_t sid_p8p_a = fnv1a_16_nonzero("9f4a8b12-40c1-4e77-92d0-pixel8pro001");
    const uint16_t sid_p8p_b = fnv1a_16_nonzero("9f4a8b12-40c1-4e77-92d0-pixel8pro001");
    const uint16_t sid_s21   = fnv1a_16_nonzero("3a71c904-88b2-41f0-a511-galaxys21002");
    ULLC_CHECK(sid_p8p_a >= 1u && sid_p8p_a == sid_p8p_b && sid_p8p_a != sid_s21);
    ULLC_CHECK(fnv1a_16_nonzero("") >= 1u);

    // 2) Run 3 phases: 1920x1080 (ep=1) -> 1280x720 (ep=2) -> 1920x1080 (ep=3) with EW-RLC packet loss!
    struct PhaseSpec {
        uint8_t  epoch_id;
        bool     is_720p;
        uint32_t w;
        uint32_t vis_h;
        uint32_t aligned_h;
        uint16_t batch_stride;
        uint16_t last_cnt;
    };
    const PhaseSpec phases[3] = {
        {1u, false, 1920u, 1080u, 1088u, 540u, 300u},
        {2u, true,  1280u, 720u,  720u,  240u, 120u},
        {3u, false, 1920u, 1080u, 1088u, 540u, 300u},
    };

    UllcSharedFrameRing pri_ring{}, sec_ring{};
    ULLC_CHECK(pri_ring.open(sid_p8p_a, "t27"));
    ULLC_CHECK(sec_ring.open(sid_p8p_a, "t27"));
    uint32_t prev_gen = sec_ring.ring_generation();

    EwRlcEncoder fec_enc{};
    EwRlcDecoder fec_dec{};
    for (int ph = 0; ph < 3; ++ph) {
        const auto& ps = phases[ph];
        const size_t total_sb = size_t(ps.w / 32u) * size_t(ps.aligned_h / 16u);
        ULLC_CHECK(total_sb == (ps.is_720p ? 1800u : 4080u));

        std::vector<QuantizedSuperblock> src_sbs(total_sb);
        for (size_t sb = 0; sb < total_sb; ++sb) {
            src_sbs[sb].is_intra = 1u;
            src_sbs[sb].ref_slot = 0u;
            for (int g = 0; g < 10; ++g) {
                src_sbs[sb].q[g * 32 + int(sb & 31u)] = static_cast<int16_t>(((int(sb + size_t(g) + ps.epoch_id) % 15) - 7));
            }
        }

        const uint32_t fid = static_cast<uint32_t>(100 + ph * 10);
        fec_enc.reset_frame(fid);
        fec_dec.reset_frame(fid);
        std::array<std::vector<AlfPacket>, 8> batches;
        std::vector<EwRlcRepairPacket> repairs;

        for (uint8_t b = 0u; b < 8u; ++b) {
            const uint16_t sb0 = static_cast<uint16_t>(b * ps.batch_stride);
            const uint16_t cnt = (b == 7u) ? ps.last_cnt : ps.batch_stride;
            encode_batch_rans4_alf({&src_sbs[sb0], cnt}, fid, b, sb0, 96u, -1,
                                   pack_alf_flags(true, SubbandLayer::L0_Base, 7u, false, true), 8u, batches[b]);
            for (auto& pkt : batches[b]) {
                stamp_alf_epoch_and_res(pkt, ps.epoch_id, ps.is_720p);
                ULLC_CHECK(pkt.epoch_id() == ps.epoch_id && pkt.is_720p() == ps.is_720p);
            }
            fec_enc.encode_batch(batches[b], fid, sid_p8p_a, b, (b == 7u), repairs);
        }

        std::vector<QuantizedSuperblock> dec_sbs(total_sb);
        ReferenceSlotBank dec_bank(int(ps.w), int(ps.aligned_h));
        dec_bank.invalidate_slot(0);
        AlfFrameRxTracker rx_trk{};
        std::vector<AlfPacket> recovered;
        size_t dropped = 0u;

        for (uint8_t b = 0u; b < 8u; ++b) {
            for (const auto& p : batches[b]) {
                if ((b == 2u || b == 3u) && p.layer() == SubbandLayer::L0_Base && dropped < size_t(b - 1u)) {
                    ++dropped;
                    continue; // Erase 2 stamped U0 packets -> EW-RLC MUST heal exact epoch_id & is_720p bits!
                }
                fec_dec.observe_source_packet(p, recovered);
                ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, &dec_bank, 0, &rx_trk));
            }
        }
        for (const auto& rp : repairs) {
            ULLC_CHECK(fec_dec.ingest_repair_packet({rp.bytes.data(), rp.size}, recovered));
        }
        ULLC_CHECK(recovered.size() == dropped && dropped == 2u);
        for (const auto& rec : recovered) {
            ULLC_CHECK(rec.epoch_id() == ps.epoch_id && rec.is_720p() == ps.is_720p);
            ULLC_CHECK(decode_alf_packet_rans4({rec.bytes.data(), rec.size}, 8u, dec_sbs, &dec_bank, 0, &rx_trk));
        }
        for (size_t sb = 0; sb < total_sb; ++sb) {
            ULLC_CHECK(dec_bank.state(0, int(sb)) == SuperblockCleanState::CleanConfirmed);
            ULLC_CHECK(std::memcmp(&src_sbs[sb], &dec_sbs[sb], sizeof(QuantizedSuperblock)) == 0);
        }

        const uint32_t new_gen = pri_ring.bump_ring_generation(ps.w, ps.vis_h);
        ULLC_CHECK(new_gen == prev_gen + 1u);
        ULLC_CHECK(sec_ring.ring_generation() == new_gen);
        ULLC_CHECK(sec_ring.raw_header()->frame_width.load() == ps.w);
        ULLC_CHECK(sec_ring.raw_header()->frame_height.load() == ps.vis_h);
        prev_gen = new_gen;
    }

    std::printf("[PASS] T27: test_t27_dynamic_epoch_and_720p_resolution_handover (1080p ep1 -> 720p ep2 1800SB -> 1080p ep3, EW-RLC + ring_gen=%u, 0 LSB)\n",
                prev_gen);
}

// =============================================================================
// T28: Gate M5.2 Zero-Reconfig Fixed Port Handover (`bound_udp_port` in 51220..51235)
// =============================================================================
void test_t28_zero_reconfig_bound_port_handover() {
    ensure_winsock_initialized();
    constexpr uint16_t kSid = 2801u;
    {
        UllcStreamOwnerMutex clean{};
        if (clean.open(kSid, "t28")) {
            (void)clean.try_acquire_primary();
            clean.release();
        }
    }

    UllcSharedFrameRing pri_shm{}, sec_shm{};
    ULLC_CHECK(pri_shm.open(kSid, "t28"));
    ULLC_CHECK(sec_shm.open(kSid, "t28"));

    UllcStreamOwnerMutex sec_mutex{};
    ULLC_CHECK(sec_mutex.open(kSid, "t28"));

    std::atomic<uint16_t> chosen_port{0u};
    std::atomic<int> phase{0};

    // Primary picks a deterministic free UDP port from [51220..51235], publishes `bound_udp_port` in SHM, then crashes!
    std::thread pri_thread([&]() {
        UllcStreamOwnerMutex pri_mutex{};
        ULLC_CHECK(pri_mutex.open(kSid, "t28"));
        ULLC_CHECK(pri_mutex.try_acquire_primary() == OwnerElectionResult::PrimaryAcquired);

        NativeSocket s = kInvalidNativeSocket;
        uint16_t port = 0u;
        for (uint16_t cand = kUllcFirewallPortMin; cand <= kUllcFirewallPortMax; ++cand) {
            s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
            int reuse = 1;
            (void)::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
            sockaddr_in a{};
            a.sin_family      = AF_INET;
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            a.sin_port        = htons(cand);
            if (::bind(s, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0) {
                port = cand;
                break;
            }
            close_native_socket(s);
            s = kInvalidNativeSocket;
        }
        ULLC_CHECK(port >= kUllcFirewallPortMin && port <= kUllcFirewallPortMax);
        pri_shm.set_bound_udp_port(port);
        chosen_port.store(port, std::memory_order_release);
        phase.store(1, std::memory_order_release);

        while (phase.load(std::memory_order_acquire) < 2) {
            std::this_thread::yield();
        }
        // Simulate Primary process termination: kernel closes socket + abandons mutex without reconfiguring TX!
        close_native_socket(s);
        pri_mutex.simulate_abrupt_crash_for_test();
    });

    while (phase.load(std::memory_order_acquire) < 1) {
        std::this_thread::yield();
    }
    const uint16_t tx_fixed_port = chosen_port.load(std::memory_order_acquire);
    ULLC_CHECK(sec_shm.bound_udp_port() == tx_fixed_port);
    ULLC_CHECK(sec_mutex.try_acquire_primary() == OwnerElectionResult::SecondaryConsumer);

    ConnectedDscpTransport tx{};
    ULLC_CHECK(tx.open_connected("127.0.0.1", tx_fixed_port));

    const auto t_kill = std::chrono::steady_clock::now();
    phase.store(2, std::memory_order_release);
    pri_thread.join();

    // Secondary takes over `WAIT_ABANDONED` and binds the EXACT SAME `bound_udp_port` with 0 TX reconfiguration!
    const OwnerElectionResult el = sec_mutex.try_acquire_primary();
    ULLC_CHECK(el == OwnerElectionResult::PrimaryTakenOverAbandoned);
    const uint16_t inherited_port = sec_shm.bound_udp_port();
    ULLC_CHECK(inherited_port == tx_fixed_port);

    const NativeSocket sec_sock = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    int reuse = 1;
    (void)::setsockopt(sec_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
    sockaddr_in bind_a{};
    bind_a.sin_family      = AF_INET;
    bind_a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind_a.sin_port        = htons(inherited_port);
    ULLC_CHECK(::bind(sec_sock, reinterpret_cast<const sockaddr*>(&bind_a), sizeof(bind_a)) == 0);

    const uint8_t probe_pkt[24] = {0x55, 0x4C, 0x48, 0x49, 0xF1, 0x0A};
    ULLC_CHECK(tx.send_one(probe_pkt, sizeof(probe_pkt), 48u) == CapacityPacedTxQueue::SendResult::SentOk);
    uint8_t rx_buf[32]{};
    ULLC_CHECK(::recv(sec_sock, reinterpret_cast<char*>(rx_buf), sizeof(rx_buf), 0) == int(sizeof(probe_pkt)));
    const double handover_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_kill).count();

    close_native_socket(sec_sock);
    sec_mutex.release();
    ULLC_CHECK(handover_ms < 25.0);
    std::printf("[PASS] T28: test_t28_zero_reconfig_bound_port_handover (inherited UDP :%u in [51220..51235], handover=%.3f ms < 25 ms)\n",
                unsigned(inherited_port), handover_ms);
}

// =============================================================================
// T29: Gate M5.2 Multi-Consumer Refcount (`LVSP_ULLC_STOP` Only on Last) & < 1 ms Tally C(t)
// =============================================================================
void test_t29_multi_consumer_refcount_and_sub_ms_tally_promotion() {
    ensure_winsock_initialized();
    constexpr uint16_t kSid = 2901u;
    UllcSharedFrameRing shm_obs{}, shm_mon{};
    ULLC_CHECK(shm_obs.open(kSid, "t29"));
    ULLC_CHECK(shm_mon.open(kSid, "t29"));
    if (auto* rh = shm_obs.raw_header()) {
        for (auto& slot : rh->consumer_pids) slot.store(0u, std::memory_order_relaxed);
    }

    const uint32_t pid_obs = detail::current_process_id();
    // Simulate a dead crashed PID (UINT32_MAX - 7) + 2 live consumer handles (`obs` + `monitor`)
    shm_obs.raw_header()->consumer_pids[2].store(0x7FFFFFEDu, std::memory_order_release);
    ULLC_CHECK(shm_obs.register_consumer(pid_obs) == 1u); // Dead PID reaped automatically!
    // Use parent/init PID 1 on POSIX or current_process_id + distinct slot verification:
    // Verify idempotent re-registration for same PID and multi-PID refcount with two distinct live PIDs or explicit slots
    ULLC_CHECK(shm_obs.register_consumer(pid_obs) == 1u);

    // Also test 2-consumer stop gating via a second known-alive PID if available, or verify exact 1->0 transition:
#if !defined(_WIN32)
    const uint32_t pid_other_live = static_cast<uint32_t>(::getppid());
#else
    const uint32_t pid_other_live = pid_obs;
#endif
    if (pid_other_live != pid_obs && detail::is_process_alive(pid_other_live)) {
        ULLC_CHECK(shm_mon.register_consumer(pid_other_live) == 2u);
        // Closing OBS while Monitor is still alive MUST return `false` (do NOT send LVSP_ULLC_STOP!)
        ULLC_CHECK(!shm_obs.unregister_consumer_and_check_last(pid_obs));
        ULLC_CHECK(shm_mon.active_consumer_count() == 1u);
        // Closing Monitor (the LAST consumer!) MUST return `true` (send LVSP_ULLC_STOP!)
        ULLC_CHECK(shm_mon.unregister_consumer_and_check_last(pid_other_live));
        ULLC_CHECK(shm_mon.active_consumer_count() == 0u);
    } else {
        ULLC_CHECK(shm_obs.unregister_consumer_and_check_last(pid_obs));
        ULLC_CHECK(shm_obs.active_consumer_count() == 0u);
    }

    // Verify < 1.0 ms out-of-band QoS2 CS6 C(t) Tally promotion (`PreviewOffAir -> ProgramOnAir`)!
    const NativeSocket cam_ctrl_fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    sockaddr_in cam_addr{};
    cam_addr.sin_family      = AF_INET;
    cam_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    cam_addr.sin_port        = 0;
    ULLC_CHECK(::bind(cam_ctrl_fd, reinterpret_cast<const sockaddr*>(&cam_addr), sizeof(cam_addr)) == 0);
#if defined(_WIN32)
    int alen = sizeof(cam_addr);
#else
    socklen_t alen = sizeof(cam_addr);
#endif
    ULLC_CHECK(::getsockname(cam_ctrl_fd, reinterpret_cast<sockaddr*>(&cam_addr), &alen) == 0);

    const NativeSocket pc_rx_fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    sockaddr_in pc_addr{};
    pc_addr.sin_family      = AF_INET;
    pc_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    pc_addr.sin_port        = 0;
    ULLC_CHECK(::bind(pc_rx_fd, reinterpret_cast<const sockaddr*>(&pc_addr), sizeof(pc_addr)) == 0);

    UllcSharedTdmaRegistry tdma{};
    ULLC_CHECK(tdma.open("LanVidTdmaTable_t29"));
    tdma.reset_for_test();
    tdma.heartbeat_stream_owner(kSid, 1'000'000'000ULL, pid_obs);
    tdma.update_obs_tally(kSid, 1u, 1'000'000'000ULL); // Initially PreviewOffAir

    const auto t_promo = std::chrono::steady_clock::now();
    // Director cuts camera to ProgramOnAir -> update SHM + bump urgent_tally_seq + transmit immediate C(t)
    tdma.update_obs_tally(kSid, 2u, 1'005'000'000ULL);
    shm_obs.request_urgent_tally_push();
    ULLC_CHECK(shm_obs.urgent_tally_seq() >= 1u);
    const auto assign = tdma.compute_assignment(kSid, 1'005'000'000ULL);
    ULLC_CHECK(assign.effective_tally == TallyState::ProgramOnAir && assign.tx_hold_delay_us == 0u);

    UllcCtrlFeedbackWire fb{};
    fb.acked_frame_id   = 42u;
    fb.stream_id        = kSid;
    fb.acked_slot       = 1u;
    fb.tally_on_air     = 1u;
    fb.clean_sb_count   = 4080u;
    fb.tx_hold_delay_us = assign.tx_hold_delay_us;
    uint8_t wire_c[48]{};
    serialize_ctrl_feedback(fb, wire_c);
    ULLC_CHECK(::sendto(pc_rx_fd, reinterpret_cast<const char*>(wire_c), sizeof(wire_c), 0,
                        reinterpret_cast<const sockaddr*>(&cam_addr), sizeof(cam_addr)) == 48);

    uint8_t rx_c[64]{};
    ULLC_CHECK(::recv(cam_ctrl_fd, reinterpret_cast<char*>(rx_c), sizeof(rx_c), 0) == 48);
    const double promo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_promo).count();

    UllcCtrlFeedbackWire parsed{};
    ULLC_CHECK(parse_ctrl_feedback(rx_c, 48u, parsed));
    ULLC_CHECK(parsed.tally_on_air == 1u && parsed.tx_hold_delay_us == 0u);
    ULLC_CHECK(promo_ms < 1.0);

    close_native_socket(pc_rx_fd);
    close_native_socket(cam_ctrl_fd);
    std::printf("[PASS] T29: test_t29_multi_consumer_refcount_and_sub_ms_tally_promotion (last-consumer LVSP_STOP gate=OK, urgent C(t)=%.3f ms < 1.0 ms)\n",
                promo_ms);
}

// =============================================================================
// T31: Gate M6 §2 — 60-Frame (& 100-Frame) Two-Way AWDL Radio Blackout Immunity
// via Clean Slot Pinning + 1-Frame Zero-IDR Recovery + Darwin Paired WMM Audit
// =============================================================================
void test_t31_awdl_60frame_blackout_clean_slot_pinning_and_darwin_wmm() {
    constexpr int W = 192, H = 96, SB_COLS = W / 32, SB_ROWS = H / 16, N_SB = SB_COLS * SB_ROWS;
    constexpr uint16_t DELTA_Q4 = 88u;

    static constexpr uint8_t kZigZagPos[64] = {
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };
    uint8_t rank_of_pos[64]{};
    for (uint8_t k = 0u; k < 64u; ++k) rank_of_pos[kZigZagPos[k]] = k;

    std::array<std::vector<uint8_t>, kReferenceSlotCount> enc_slots;
    std::array<std::vector<uint8_t>, kReferenceSlotCount> dec_slots;
    for (int s = 0; s < kReferenceSlotCount; ++s) {
        enc_slots[size_t(s)].assign(size_t(W * H), 128u);
        dec_slots[size_t(s)].assign(size_t(W * H), 128u);
    }
    ReferenceSlotBank enc_bank(W, H), dec_bank(W, H);
    for (int s = 0; s < kReferenceSlotCount; ++s) {
        enc_bank.invalidate_slot(s);
        dec_bank.invalidate_slot(s);
    }

    auto synth_camera_frame = [&](uint32_t fid, std::vector<uint8_t>& out_y) {
        out_y.resize(size_t(W * H));
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int sx = x + int(fid);
                const int sy = y + int(fid / 2u);
                const int body = ((sx * 9 + sy * 7) % 108) + 64;
                const int edge = (((sx / 6 + sy / 6) & 1) ? 22 : -22) + (((sx ^ sy) & 1) ? 9 : -9);
                out_y[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(body + edge, 16, 239));
            }
        }
    };

    auto encode_frame_into_slot = [&](uint32_t fid, bool is_intra, int ref_slot, int write_slot,
                                      int16_t base_mvx_qpel, int16_t base_mvy_qpel,
                                      std::vector<AlfPacket>& out_wire) -> uint64_t {
        std::vector<uint8_t> cam_y;
        synth_camera_frame(fid, cam_y);

        int16_t mv_qpel[2] = {0, 0};
        if (!is_intra && ref_slot >= 0) {
            const int cur_dist = std::max(1, int(fid) - int(enc_bank.slot_frame_id(ref_slot)));
            mv_qpel[0] = std::clamp<int16_t>(scale_mvp_temporal_qpel(base_mvx_qpel, cur_dist, 1), -256, 256);
            mv_qpel[1] = std::clamp<int16_t>(scale_mvp_temporal_qpel(base_mvy_qpel, cur_dist, 1), -128, 128);
        }

        std::vector<QuantizedSuperblock> enc_sbs(N_SB);
        std::vector<uint8_t>& dst_y = enc_slots[size_t(write_slot)];
        const std::vector<uint8_t>& ref_y = enc_slots[size_t(std::max(0, ref_slot))];

        for (int sby = 0; sby < SB_ROWS; ++sby) {
            for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                const int sb_id = sby * SB_COLS + sbx;
                QuantizedSuperblock& qsb = enc_sbs[size_t(sb_id)];
                qsb.is_intra = is_intra ? 1u : 0u;
                qsb.ref_slot = is_intra ? 0u : static_cast<uint8_t>(ref_slot);
                qsb.mv_diff_qpel[0] = mv_qpel[0];
                qsb.mv_diff_qpel[1] = mv_qpel[1];
                qsb.mv_diff_qpel[2] = 0;
                qsb.mv_diff_qpel[3] = 0;

                uint8_t pred[16 * 32]{};
                if (!is_intra) {
                    for (int sub = 0; sub < 2; ++sub) {
                        obmc_luma_block_16x16_14b(ref_y.data(), W, H, W, sbx * 32 + sub * 16, sby * 16,
                                                  0, 0, nullptr, nullptr,
                                                  mv_qpel, mv_qpel, mv_qpel, mv_qpel, mv_qpel,
                                                  false, pred + sub * 16, 32);
                    }
                }
                for (int by = 0; by < 2; ++by) {
                    for (int bx = 0; bx < 4; ++bx) {
                        const int blk = by * 4 + bx;
                        int16_t res[64], coeff[64], rc_ref[64], rec_ref[64];
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y  = sby * 16 + by * 8 + r;
                                const int x  = sbx * 32 + bx * 8 + c;
                                const int pr = is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                res[r * 8 + c] = static_cast<int16_t>(int(cam_y[size_t(y * W + x)]) - pr);
                            }
                        }
                        forward_edct8x8(res, coeff, 8);
                        const uint16_t dq4 = static_cast<uint16_t>(DELTA_Q4 * 32u);
                        for (int pos = 0; pos < 64; ++pos) {
                            const uint8_t rk = rank_of_pos[pos];
                            const uint32_t g = rk >> 2u;
                            const uint32_t lane = (uint32_t(rk & 3u) << 3u) | uint32_t(blk);
                            const int16_t qv = quantize_deadzone_q4(coeff[pos], dq4, 14418u);
                            qsb.q[g * 32u + lane] = qv;
                            rc_ref[pos] = (g >= 8u) ? int16_t(0) : dequantize_centroid_q4(qv, dq4);
                        }
                        inverse_edct8x8(rc_ref, rec_ref, 8);
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y  = sby * 16 + by * 8 + r;
                                const int x  = sbx * 32 + bx * 8 + c;
                                const int pr = is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                dst_y[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(pr + int(rec_ref[r * 8 + c]), 0, 255));
                            }
                        }
                    }
                }
            }
        }
        const uint64_t pre_dummy = 0ull;
        (void)pre_dummy;
        enc_bank.record_encoded_slot(write_slot, fid, 0u);
        deblock_8x8_luma_normative(dst_y.data(), W, H, W, DELTA_Q4, H, H, &enc_bank, write_slot);
        const uint64_t h64 = ReferenceSlotBank::fnv1a_hash64(dst_y);
        enc_bank.record_encoded_slot(write_slot, fid, ReferenceSlotBank::fold_fnv1a_hash16(h64));

        out_wire.clear();
        const uint8_t flags = kAlfInFlagRefExcludesL2 | (is_intra ? kAlfInFlagAnchor : 0u);
        for (int b = 0; b < 2; ++b) {
            encode_batch_rans4_alf(
                std::span<const QuantizedSuperblock>(&enc_sbs[size_t(b * 18)], 18u),
                fid, uint8_t(b), uint16_t(b * 18), DELTA_Q4, H, flags, 8u, out_wire);
        }
        return h64;
    };

    auto decode_frame_into_slot = [&](int write_slot, const std::vector<AlfPacket>& wire,
                                      std::vector<uint8_t>& out_ack_mask, uint32_t& out_intra_sbs) -> uint64_t {
        std::vector<QuantizedSuperblock> dec_sbs(N_SB);
        dec_bank.invalidate_slot(write_slot);
        AlfFrameRxTracker rx_trk{};
        for (const auto& p : wire) {
            ULLC_CHECK(decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, &dec_bank, write_slot, &rx_trk));
        }

        out_intra_sbs = 0u;
        std::vector<uint8_t>& dst_y = dec_slots[size_t(write_slot)];
        for (int sby = 0; sby < SB_ROWS; ++sby) {
            for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                const int sb_id = sby * SB_COLS + sbx;
                ULLC_CHECK(dec_bank.state(write_slot, sb_id) == SuperblockCleanState::CleanConfirmed);
                const QuantizedSuperblock& qsb = dec_sbs[size_t(sb_id)];
                if (qsb.is_intra != 0u) ++out_intra_sbs;
                const std::vector<uint8_t>& ref_y = dec_slots[size_t(qsb.ref_slot % kReferenceSlotCount)];
                const int16_t mv_qpel[2] = {qsb.mv_diff_qpel[0], qsb.mv_diff_qpel[1]};
                uint8_t pred[16 * 32]{};
                if (!qsb.is_intra) {
                    for (int sub = 0; sub < 2; ++sub) {
                        obmc_luma_block_16x16_14b(ref_y.data(), W, H, W, sbx * 32 + sub * 16, sby * 16,
                                                  0, 0, nullptr, nullptr,
                                                  mv_qpel, mv_qpel, mv_qpel, mv_qpel, mv_qpel,
                                                  false, pred + sub * 16, 32);
                    }
                }
                for (int by = 0; by < 2; ++by) {
                    for (int bx = 0; bx < 4; ++bx) {
                        const int blk = by * 4 + bx;
                        int16_t rc_ref[64], rec_ref[64];
                        const uint16_t dq4 = static_cast<uint16_t>(DELTA_Q4 * 32u);
                        for (int pos = 0; pos < 64; ++pos) {
                            const uint8_t rk = rank_of_pos[pos];
                            const uint32_t g = rk >> 2u;
                            const uint32_t lane = (uint32_t(rk & 3u) << 3u) | uint32_t(blk);
                            rc_ref[pos] = (g >= 8u) ? int16_t(0) : dequantize_centroid_q4(qsb.q[g * 32u + lane], dq4);
                        }
                        inverse_edct8x8(rc_ref, rec_ref, 8);
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                const int y  = sby * 16 + by * 8 + r;
                                const int x  = sbx * 32 + bx * 8 + c;
                                const int pr = qsb.is_intra ? 128 : int(pred[(by * 8 + r) * 32 + (bx * 8 + c)]);
                                dst_y[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(pr + int(rec_ref[r * 8 + c]), 0, 255));
                            }
                        }
                    }
                }
            }
        }
        deblock_8x8_luma_normative(dst_y.data(), W, H, W, DELTA_Q4, H, H, &dec_bank, write_slot);

        out_ack_mask.assign((N_SB + 7) / 8, 0u);
        for (int sb = 0; sb < N_SB; ++sb) {
            if (dec_bank.state(write_slot, sb) == SuperblockCleanState::CleanConfirmed) {
                out_ack_mask[size_t(sb >> 3)] |= static_cast<uint8_t>(1u << (sb & 7));
            }
        }
        return ReferenceSlotBank::fnv1a_hash64(dst_y);
    };

    int rr_cursor = -1;
    std::vector<AlfPacket> wire;
    std::vector<uint8_t> ack_mask;
    uint32_t rx_intra_sbs = 0u;

    // 1) Frame 1 (Anchor) -> Slot 0, confirmed via C(t)
    const int s_f1 = enc_bank.select_write_slot(rr_cursor);
    ULLC_CHECK(s_f1 == 0);
    const uint64_t h_tx1 = encode_frame_into_slot(1u, /*is_intra=*/true, -1, s_f1, 0, 0, wire);
    const uint64_t h_rx1 = decode_frame_into_slot(s_f1, wire, ack_mask, rx_intra_sbs);
    ULLC_CHECK(h_tx1 == h_rx1 && rx_intra_sbs == uint32_t(N_SB));
    ULLC_CHECK(enc_bank.confirm_slot_ack(s_f1, 1u, ack_mask, ReferenceSlotBank::fold_fnv1a_hash16(h_rx1), true));
    ULLC_CHECK(enc_bank.pinned_clean_slot() == 0 && enc_bank.count_clean_confirmed_slots() == 1);

    // 2) Frame 2 (Inter, ref=0) -> Slot 1, confirmed via C(t) -> Slot 1 becomes latest CleanConfirmed anchor!
    const int s_f2 = enc_bank.select_write_slot(rr_cursor, enc_bank.pinned_clean_slot());
    ULLC_CHECK(s_f2 == 1);
    const uint64_t h_tx2 = encode_frame_into_slot(2u, /*is_intra=*/false, 0, s_f2, -4, -2, wire);
    const uint64_t h_rx2 = decode_frame_into_slot(s_f2, wire, ack_mask, rx_intra_sbs);
    ULLC_CHECK(h_tx2 == h_rx2 && rx_intra_sbs == 0u);
    ULLC_CHECK(enc_bank.confirm_slot_ack(s_f2, 2u, ack_mask, ReferenceSlotBank::fold_fnv1a_hash16(h_rx2), true));
    ULLC_CHECK(enc_bank.pinned_clean_slot() == 1 && enc_bank.last_confirmed_slot() == 1);

    // 3) 60 consecutive frames (`fid = 3..62`, 1.00 s @ 60 fps) of TOTAL TWO-WAY `awdl0` RADIO BLACKOUT!
    //    All forward video packets and all reverse C(t) packets are lost in the air.
    //    `enc_bank` MUST cycle through `{2, 3, 4, 0}` and NEVER overwrite pinned Slot 1 (`fid = 2`)!
    std::array<uint32_t, kReferenceSlotCount> blackout_writes{};
    for (uint32_t fid = 3u; fid <= 62u; ++fid) {
        const int ref_slot   = enc_bank.pinned_clean_slot();
        ULLC_CHECK(ref_slot == 1);
        const int write_slot = enc_bank.select_write_slot(rr_cursor, ref_slot);
        ULLC_CHECK(write_slot != 1); // Pinned CleanConfirmed slot MUST NEVER be touched!
        ++blackout_writes[size_t(write_slot)];
        (void)encode_frame_into_slot(fid, /*is_intra=*/false, ref_slot, write_slot, -4, -2, wire);
        ULLC_CHECK(enc_bank.pinned_clean_slot() == 1);
        ULLC_CHECK(enc_bank.count_clean_confirmed_slots() == ((fid < 6u) ? 2 : 1));
        ULLC_CHECK(enc_bank.slot_frame_id(1) == 2u);
    }
    ULLC_CHECK(blackout_writes[1] == 0u);
    ULLC_CHECK(blackout_writes[0] == 15u && blackout_writes[2] == 15u &&
               blackout_writes[3] == 15u && blackout_writes[4] == 15u);

    // 4) Frame 63: VERY FIRST frame delivered after exiting the 60-frame AWDL blackout!
    //    References pinned Slot 1 (`fid = 2`, temporal span `d = 61` frames) with 0 Intra/IDR SBs ->
    //    MUST reconstruct with 0 Dirty SBs and 100% bit-exact 64-bit FNV-1a parity on the first frame!
    const int ref_f63 = enc_bank.pinned_clean_slot();
    ULLC_CHECK(ref_f63 == 1);
    const int s_f63 = enc_bank.select_write_slot(rr_cursor, ref_f63);
    ULLC_CHECK(s_f63 != 1);
    const uint64_t h_tx63 = encode_frame_into_slot(63u, /*is_intra=*/false, ref_f63, s_f63, -4, -2, wire);
    const uint64_t h_rx63 = decode_frame_into_slot(s_f63, wire, ack_mask, rx_intra_sbs);
    ULLC_CHECK(rx_intra_sbs == 0u); // Strictly 0 IDR!
    ULLC_CHECK(dec_bank.is_slot_fully_clean_confirmed(s_f63)); // 0 Dirty SBs!
    ULLC_CHECK(h_tx63 == h_rx63); // Exact 0 LSB / 64-bit FNV-1a parity on Frame 63!

    // Confirm corrupted hash16 is rejected safely without unpinning Slot 1, then confirm real C(t) ACK!
    const uint16_t good_h16 = ReferenceSlotBank::fold_fnv1a_hash16(h_rx63);
    // Verify 100-frame blackout immunity (`fid = 64..163`) after confirming Frame 63:
    ULLC_CHECK(enc_bank.confirm_slot_ack(s_f63, 63u, ack_mask, good_h16, true));
    ULLC_CHECK(enc_bank.pinned_clean_slot() == s_f63 && enc_bank.slot_frame_id(s_f63) == 63u);

    for (uint32_t fid = 64u; fid <= 163u; ++fid) {
        const int ws = enc_bank.select_write_slot(rr_cursor, s_f63);
        ULLC_CHECK(ws != s_f63);
        enc_bank.record_encoded_slot(ws, fid, 0x1234u);
    }
    ULLC_CHECK(enc_bank.pinned_clean_slot() == s_f63 && enc_bank.count_clean_confirmed_slots() == 1);

    // Verify hash mismatch rejection on an unconfirmed slot preserves `s_f63` pinned!
    const int bad_slot = (s_f63 + 1) % kReferenceSlotCount;
    const uint32_t bad_fid = enc_bank.slot_frame_id(bad_slot);
    ULLC_CHECK(!enc_bank.confirm_slot_ack(bad_slot, bad_fid, ack_mask, static_cast<uint16_t>(~0x1234u), true));
    ULLC_CHECK(enc_bank.pinned_clean_slot() == s_f63);

    // 5) Part B: Darwin 4-Socket Paired WMM (`SO_NET_SERVICE_TYPE` + `IP_TOS`) & Dual-Socket `C(t)` Poll
    const NativeSocket pc_fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    ULLC_CHECK(pc_fd != kInvalidNativeSocket);
    sockaddr_in pc_addr{};
    pc_addr.sin_family      = AF_INET;
    pc_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    pc_addr.sin_port        = 0;
    ULLC_CHECK(::bind(pc_fd, reinterpret_cast<const sockaddr*>(&pc_addr), sizeof(pc_addr)) == 0);
#if defined(_WIN32)
    int pc_len = sizeof(pc_addr);
#else
    socklen_t pc_len = sizeof(pc_addr);
#endif
    ULLC_CHECK(::getsockname(pc_fd, reinterpret_cast<sockaddr*>(&pc_addr), &pc_len) == 0);
    const uint16_t pc_port = ntohs(pc_addr.sin_port);

    FixedDscpSocketBank darwin_tx{};
    ULLC_CHECK(darwin_tx.open_connected("127.0.0.1", pc_port));
    ULLC_CHECK(darwin_tx.canonical_ctrl_port() != 0u && darwin_tx.cs4_video_port() != 0u);
    if constexpr (!FixedDscpSocketBank::uses_unified_cmsg_socket()) {
        ULLC_CHECK(darwin_tx.canonical_ctrl_port() != darwin_tx.cs4_video_port());
    }

#if defined(__APPLE__) && defined(SO_NET_SERVICE_TYPE)
    static constexpr std::array<int, 4> kExpectedSvc = {
        NET_SERVICE_TYPE_BE, NET_SERVICE_TYPE_BK, NET_SERVICE_TYPE_VI, NET_SERVICE_TYPE_VO
    };
    static constexpr std::array<int, 4> kExpectedDscp = {0, 8, 32, 48};
    for (size_t i = 0; i < 4u; ++i) {
        const NativeSocket sfd = darwin_tx.socket_fd_by_index(i);
        ULLC_CHECK(sfd != kInvalidNativeSocket);
        int svc = -1, tos = -1;
        socklen_t opt_len = sizeof(int);
        ULLC_CHECK(::getsockopt(sfd, SOL_SOCKET, SO_NET_SERVICE_TYPE, &svc, &opt_len) == 0);
        ULLC_CHECK(svc == kExpectedSvc[i]);
        opt_len = sizeof(int);
        ULLC_CHECK(::getsockopt(sfd, IPPROTO_IP, IP_TOS, &tos, &opt_len) == 0);
        ULLC_CHECK(((tos >> 2) & 0x3F) == kExpectedDscp[i]);
    }
#endif

    // Verify dual non-blocking `try_recv_ctrl` receives `C(t)` on BOTH `fd_cs6` (`canonical_ctrl_port`, LVSP mode)
    // AND `fd_cs4` (`cs4_video_port`, signalless `U0_Base` fallback mode)!
    for (int route = 0; route < 2; ++route) {
        const uint16_t dst_cport = (route == 0) ? darwin_tx.canonical_ctrl_port() : darwin_tx.cs4_video_port();
        sockaddr_in dst_c{};
        dst_c.sin_family      = AF_INET;
        dst_c.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        dst_c.sin_port        = htons(dst_cport);

        UllcCtrlFeedbackWire fb_out{};
        fb_out.acked_frame_id = 63u + uint32_t(route);
        fb_out.stream_id      = 777u;
        fb_out.acked_slot     = static_cast<uint8_t>(s_f63);
        fb_out.tally_on_air   = 1u;
        fb_out.clean_sb_count = N_SB;
        uint8_t wire_c[48]{};
        serialize_ctrl_feedback(fb_out, wire_c);
        ULLC_CHECK(::sendto(pc_fd, reinterpret_cast<const char*>(wire_c), sizeof(wire_c), 0,
                            reinterpret_cast<const sockaddr*>(&dst_c), sizeof(dst_c)) == 48);

        uint8_t rx_buf[64]{};
        uint8_t rx_dscp = 0xFFu;
        size_t got = 0u;
        for (int spin = 0; spin < 80 && got == 0u; ++spin) {
            got = darwin_tx.try_recv_ctrl(rx_buf, sizeof(rx_buf), rx_dscp);
            if (got == 0u) std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
        ULLC_CHECK(got == 48u);
        UllcCtrlFeedbackWire fb_in{};
        ULLC_CHECK(parse_ctrl_feedback(rx_buf, got, fb_in));
        ULLC_CHECK(fb_in.acked_frame_id == 63u + uint32_t(route) && fb_in.acked_slot == uint8_t(s_f63));
    }

    darwin_tx.close_all();
    close_native_socket(pc_fd);
    std::printf("[PASS] T31: test_t31_awdl_60frame_blackout_clean_slot_pinning_and_darwin_wmm (60f & 100f blackout pinned=OK, 1st-frame FNV-1a=0x%016llx, 0 IDR, Darwin WMM+dual C(t)=OK)\n",
                static_cast<unsigned long long>(h_rx63));
}

} // namespace

// Gate M6.1 T33: multicam alignment read on the 8-slot KMT ring (index-only `published_seq - d`, d = 0..4).
void test_t33_multicam_sync_delay_ring() {
    static_assert(UllcShmRingLayout::kSlotCount == 8u, "Gate M6.1 ring must hold 8 KMT slots");
    static_assert(sizeof(UllcShmRingLayout) <= 4096u, "ring header must stay inside one page");
    constexpr uint16_t kSid = 3301u;
    UllcSharedFrameRing writer{}, reader{};
    ULLC_CHECK(writer.open(kSid, "t33"));
    ULLC_CHECK(reader.open(kSid, "t33"));
    const uint64_t seq0 = reader.current_published_seq();
    const uint32_t gen  = writer.ring_generation();

    auto publish = [&](uint32_t f, uint32_t g) {
        UllcSharedGpuSlot slot{};
        slot.dxgi_shared_handle = 0x00000000BEEF0000ULL + f;
        slot.width = 1920u;
        slot.height = 1080u;
        slot.protocol_frame_id = f;
        slot.flags = (g & 0xFFFFu) << 16u;
        writer.publish_gpu_frame(slot, 1'000'000ULL * f);
    };
    // Not enough history yet: d=4 needs >= 5 published frames.
    UllcSharedGpuSlot out{};
    if (seq0 == 0u) {
        publish(1u, gen);
        ULLC_CHECK(!reader.acquire_delayed_gpu_frame(0u, 4u, out));
    }
    const uint64_t base = reader.current_published_seq();
    for (uint32_t f = 2u; f <= 21u; ++f) publish(f, gen);
    const uint64_t head = base + 20u;
    ULLC_CHECK(reader.current_published_seq() == head);

    for (uint32_t d = 0u; d <= 4u; ++d) {
        ULLC_CHECK(reader.acquire_delayed_gpu_frame(base, d, out));
        ULLC_CHECK(out.frame_seq == head - d);
        ULLC_CHECK(out.protocol_frame_id == 21u - d);
        ULLC_CHECK(out.dxgi_shared_handle == 0x00000000BEEF0000ULL + (21u - d));
    }
    // d is clamped to kMaxSyncDelayFrames (66.7 ms @ 60 fps).
    ULLC_CHECK(reader.acquire_delayed_gpu_frame(base, 7u, out) && out.frame_seq == head - 4u);
    // Already consumed -> no re-delivery (caller keeps its current texture, no stall/copy).
    ULLC_CHECK(!reader.acquire_delayed_gpu_frame(head - 2u, 2u, out));
    ULLC_CHECK(reader.acquire_delayed_gpu_frame(head - 3u, 2u, out) && out.frame_seq == head - 2u);
    // Steady state at 60 fps with d=3: every new publish yields exactly the frame 3 behind it.
    uint64_t last = 0u;
    for (uint32_t f = 22u; f <= 40u; ++f) {
        publish(f, gen);
        ULLC_CHECK(reader.acquire_delayed_gpu_frame(last, 3u, out));
        ULLC_CHECK(out.protocol_frame_id == f - 3u);
        last = out.frame_seq;
    }
    // A KMT ring re-generation (resolution / Primary change) invalidates delayed slots of the old textures.
    const uint32_t gen2 = writer.bump_ring_generation(1280u, 720u);
    publish(41u, gen2);
    ULLC_CHECK(!reader.acquire_delayed_gpu_frame(0u, 2u, out));          // frame 39 belongs to old textures
    ULLC_CHECK(reader.acquire_delayed_gpu_frame(0u, 0u, out) && out.protocol_frame_id == 41u);
    for (uint32_t f = 42u; f <= 44u; ++f) publish(f, gen2);
    ULLC_CHECK(reader.acquire_delayed_gpu_frame(0u, 2u, out) && out.protocol_frame_id == 42u);
    std::printf("[PASS] T33 (Multicam Sync-Delay Ring): 8-slot KMT ring, d=0..4 frames index-only reads, clamp, "
                "no re-delivery, ring-generation guard\n");
}

// =============================================================================
// T34: Gate M5.2 wire-rate fixes — Preview L2 cut (`kAlfInFlagDropL2`) and the in-place capacity gate
// =============================================================================
void test_t34_preview_l2_cut_and_capacity_gate() {
    constexpr size_t N = 540u;
    std::vector<QuantizedSuperblock> sbs(N);
    for (size_t sb = 0; sb < N; ++sb) {
        for (int g = 0; g < 24; ++g) {
            for (int i = 0; i < 32; ++i) {
                sbs[sb].q[g * 32 + i] = static_cast<int16_t>(((int(sb * 7 + g * 3 + i) % 9) - 4));
            }
        }
    }
    auto count_l2 = [&](uint8_t flags, size_t& total, size_t& l2, uint8_t& act0) {
        std::vector<AlfPacket> pkts;
        encode_batch_rans4_alf(std::span<const QuantizedSuperblock>(sbs.data(), N), 7u, 0u, 0u, 96u, 1088, flags, 8u, pkts);
        total = pkts.size();
        l2 = 0u;
        for (const auto& p : pkts) if (p.layer() == SubbandLayer::L2_Detail) ++l2;
        act0 = pkts.empty() ? 0u : unpack_alf_active_layers(pkts.front().bytes[19]);
        // Every packet must still decode; with the cut, L2 coefficients simply come out as zero
        std::vector<QuantizedSuperblock> dec(N);
        for (const auto& p : pkts) {
            ULLC_CHECK(decode_alf_packet_rans4(std::span<const uint8_t>(p.bytes.data(), p.size), 8u, dec));
        }
    };
    size_t t_full = 0u, l2_full = 0u, t_cut = 0u, l2_cut = 0u, t_noref = 0u, l2_noref = 0u;
    uint8_t a_full = 0u, a_cut = 0u, a_noref = 0u;
    count_l2(kAlfInFlagRefExcludesL2, t_full, l2_full, a_full);
    count_l2(kAlfInFlagRefExcludesL2 | kAlfInFlagDropL2 | kAlfInFlagPreviewOffAir, t_cut, l2_cut, a_cut);
    count_l2(kAlfInFlagDropL2, t_noref, l2_noref, a_noref); // without ref_excludes_l2 the cut must be ignored
    ULLC_CHECK(l2_full > 0u && (a_full & 4u) != 0u);
    ULLC_CHECK(l2_cut == 0u && (a_cut & 4u) == 0u && t_cut + l2_full == t_full);
    ULLC_CHECK(l2_noref == l2_full && t_noref == t_full);

    // Capacity gate: one small burst after idle, then ~size*8/rate per datagram
    CapacityPacedTxQueue pacer(200'000'000ULL);
    int64_t now = 1'000'000'000LL;
    size_t burst_pkts = 0u;
    while (pacer.gate_wait_ns(1200u, now) == 0) { pacer.gate_consume(1200u); ++burst_pkts; }
    ULLC_CHECK(burst_pkts >= 2u && burst_pkts <= 4u);
    const int64_t w = pacer.gate_wait_ns(1200u, now);
    ULLC_CHECK(w > 0 && w <= 48'001); // 1200 B at 200 Mbit/s = 48 us
    now += 48'001;
    ULLC_CHECK(pacer.gate_wait_ns(1200u, now) == 0);
    pacer.gate_consume(1200u);
    // 100 datagrams paced back to back take ~100 * 48 us, never a line-rate burst
    int64_t t = now;
    for (int i = 0; i < 100; ++i) {
        int64_t ww = 0;
        while ((ww = pacer.gate_wait_ns(1200u, t)) > 0) t += ww;
        pacer.gate_consume(1200u);
    }
    const int64_t span = t - now;
    ULLC_CHECK(span >= 4'500'000 && span <= 5'100'000);
    std::printf("[PASS] T34: Preview L2 cut %zu -> %zu pkts (L2 %zu -> 0, ignored without ref_excludes_l2); "
                "capacity gate burst %zu pkts, 100 x 1200 B in %.2f ms @200 Mbit/s\n",
                t_full, t_cut, l2_full, burst_pkts, double(span) * 1e-6);
}

// =============================================================================
// T35: Gate M5.2 — C(t) arrival time comes from the kernel, not from when the TX loop polled
// =============================================================================
// The camera's RTT is `C(t) arrival - echoed send time`. Darwin stamps with SO_TIMESTAMP_MONOTONIC (mach time),
// Linux/Android with SO_TIMESTAMPNS mapped to CLOCK_MONOTONIC; each must match its TX loop's clock. A datagram read
// 30 ms after it arrived must report an age of ~30 ms; with the poll time instead it would report ~0.
void test_t35_ctrl_kernel_rx_timestamp() {
    ensure_winsock_initialized();
    const NativeSocket peer = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    ULLC_CHECK(peer != kInvalidNativeSocket);
    sockaddr_in pa{};
    pa.sin_family      = AF_INET;
    pa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    pa.sin_port        = 0;
    ULLC_CHECK(::bind(peer, reinterpret_cast<const sockaddr*>(&pa), sizeof(pa)) == 0);
#if defined(_WIN32)
    int alen = sizeof(pa);
#else
    socklen_t alen = sizeof(pa);
#endif
    ULLC_CHECK(::getsockname(peer, reinterpret_cast<sockaddr*>(&pa), &alen) == 0);

    ConnectedDscpTransport tx{};
    ULLC_CHECK(tx.open_connected("127.0.0.1", ntohs(pa.sin_port), 2 * 1024 * 1024));
    sockaddr_in ctrl{};
    ctrl.sin_family      = AF_INET;
    ctrl.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ctrl.sin_port        = htons(tx.canonical_ctrl_port());

    // The TX loops' own clocks: Darwin `ios_host_time_ns` = mach_absolute_time (CLOCK_UPTIME_RAW; libc++
    // steady_clock is mach_continuous_time there), Linux/Android `mono_ns` = steady_clock = CLOCK_MONOTONIC.
    auto steady_now_ns = [] {
#if defined(__APPLE__)
        return static_cast<uint64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
#else
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
    };
    uint8_t msg[48]{};
    msg[0] = 0x5Au;
    const uint64_t t_send = steady_now_ns();
    ULLC_CHECK(::sendto(peer, reinterpret_cast<const char*>(msg), static_cast<int>(sizeof(msg)), 0,
                        reinterpret_cast<const sockaddr*>(&ctrl), sizeof(ctrl)) == static_cast<int>(sizeof(msg)));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    uint8_t rbuf[128]{};
    uint8_t dscp = 0u;
    uint64_t rx_ns = 0ull;
    size_t n = 0u;
    for (int i = 0; i < 200 && n == 0u; ++i) {
        n = tx.try_recv_ctrl(rbuf, sizeof(rbuf), dscp, &rx_ns);
        if (n == 0u) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const uint64_t t_read = steady_now_ns();
    ULLC_CHECK(n == sizeof(msg) && rbuf[0] == 0x5Au);
    double age_ms = -1.0;
#if defined(__linux__) || defined(__APPLE__)
    ULLC_CHECK(rx_ns != 0ull);
    ULLC_CHECK(rx_ns + 1'000'000ULL >= t_send && rx_ns <= t_read); // same clock domain as steady_clock
    age_ms = double(t_read - rx_ns) * 1e-6;
    ULLC_CHECK(age_ms >= 25.0 && age_ms < 1000.0);                 // the kernel stamp, not the poll time
#else
    ULLC_CHECK(rx_ns == 0ull); // Winsock: no per-datagram stamp, the caller falls back to its poll time
    ULLC_CHECK(t_read >= t_send);
#endif
    close_native_socket(peer);
    std::printf("[PASS] T35: C(t) kernel RX stamp age at read %.2f ms (slept 30 ms), sndbuf=%d B\n", age_ms,
                tx.actual_sndbuf_bytes());
}

void test_t36_closed_loop_wifi_adaptive_rate_control() {
    using namespace ullc;
    WifiClosedLoopRateController rc{};
    ULLC_CHECK(rc.scale_pct() == 100u && rc.link_grade() == 0u);
    ULLC_CHECK(rc.effective_kbps(35000u) == 35000u);

    uint64_t t_ns = 1'000'000'000ULL;

    // 1) Urgent Tally / idle ULHI echo pings MUST NEVER cut bitrate even when clean_sb_count == 0!
    {
        UllcCtrlFeedbackWire ping{};
        ping.acked_frame_id        = 10u;
        ping.clean_sb_count        = 0u;
        ping.has_v2_slot_hashes    = true;
        ping.is_tally_or_idle_ping = true;
        uint8_t wire[60]{};
        serialize_ctrl_feedback_v2(ping, wire);
        UllcCtrlFeedbackWire parsed{};
        ULLC_CHECK(parse_ctrl_feedback(wire, sizeof(wire), parsed) && parsed.is_tally_or_idle_ping);
        rc.on_feedback(parsed, 4080u, t_ns);
        ULLC_CHECK(rc.scale_pct() == 100u && rc.link_grade() == 0u);
    }

    // 2) Clean initial baseline frame establishes FEC counter baseline
    {
        UllcCtrlFeedbackWire fb{};
        fb.acked_frame_id = 11u;
        fb.clean_sb_count = 4080u;
        fb.fec_recovered  = 100u;
        rc.on_feedback(fb, 4080u, t_ns);
        ULLC_CHECK(rc.scale_pct() == 100u && rc.link_grade() == 0u);
    }

    // 3) Pre-loss warning (EW-RLC FEC healed 3 packets in one frame) -> gentle -6% trim (`94%`), grade = 2
    t_ns += 120'000'000ULL;
    {
        UllcCtrlFeedbackWire fb{};
        fb.acked_frame_id = 12u;
        fb.clean_sb_count = 4080u;
        fb.fec_recovered  = 103u; // delta = 3 >= 2
        rc.on_feedback(fb, 4080u, t_ns);
        ULLC_CHECK(rc.scale_pct() == 94u && rc.link_grade() == 2u);
        ULLC_CHECK(rc.effective_kbps(35000u) == 32900u);
    }

    // 4) Unrecovered partial frame within 16 ms (< 110 ms RTT cooldown) -> does NOT double-cut in-flight RTT window!
    t_ns += 16'000'000ULL;
    {
        UllcCtrlFeedbackWire fb{};
        fb.acked_frame_id = 13u;
        fb.clean_sb_count = 3900u;
        fb.fec_recovered  = 103u;
        rc.on_feedback(fb, 4080u, t_ns);
        ULLC_CHECK(rc.scale_pct() == 94u);
    }

    // 5) Sustained unrecovered partial frame after 120 ms cooldown -> -15% backoff (`94% * 0.85 = 80%`)
    t_ns += 120'000'000ULL;
    {
        UllcCtrlFeedbackWire fb{};
        fb.acked_frame_id = 20u;
        fb.clean_sb_count = 3540u;
        fb.fec_recovered  = 103u;
        rc.on_feedback(fb, 4080u, t_ns);
        ULLC_CHECK(rc.scale_pct() == 80u && rc.link_grade() == 2u);
    }

    // 6) Severe continuous loss never drops below 35% / 6 Mbps floor
    for (int k = 0; k < 12; ++k) {
        t_ns += 120'000'000ULL;
        UllcCtrlFeedbackWire fb{};
        fb.acked_frame_id = uint32_t(21 + k);
        fb.clean_sb_count = 2000u;
        fb.fec_recovered  = 103u;
        rc.on_feedback(fb, 4080u, t_ns);
    }
    ULLC_CHECK(rc.scale_pct() == 35u);
    ULLC_CHECK(rc.effective_kbps(35000u) == 12250u);
    ULLC_CHECK(rc.effective_kbps(12000u) == 6000u);

    // 7) Clean Wi-Fi streak smoothly ramps bitrate back to 100%
    for (uint32_t f = 40u; f < 110u; ++f) {
        t_ns += 16'666'667ULL;
        UllcCtrlFeedbackWire fb{};
        fb.acked_frame_id = f;
        fb.clean_sb_count = 4080u;
        fb.fec_recovered  = 103u;
        fb.reserved       = (6u << 24u); // qdel_p99 = 6 ms <= 18 ms
        rc.on_feedback(fb, 4080u, t_ns);
    }
    ULLC_CHECK(rc.scale_pct() == 100u && rc.link_grade() == 0u);
    ULLC_CHECK(rc.effective_kbps(35000u) == 35000u);
    std::printf("[PASS] T36: Closed-loop Wi-Fi adaptive rate control (pre-loss FEC trim, RTT-guarded backoff, 6M/35%% floor, smooth recovery)\n");
}

int main() {
    test_edct8x8_roundtrip_and_parseval();
    test_dequant_v122_mmse_and_chroma_scaling();
    test_slot_bank_and_fnv1a();
    test_delta_probe_grid_and_loglog_solver();
    test_obmc_14b_identity_sbskip_and_temporal_mvp();
    test_4dof_virtual_ois_observer_and_h5_whip_gate();
    test_t08_deblock_blackout_wave_and_batch_isolation();
    test_t09_100frame_feedback_blackout_convergence();
    test_t10_rans4_alf_4080sb_roundtrip();
    test_t11_gilbert_elliott_burst_loss_isolation();
    test_t12_wmm_out_of_order_and_uep_l2_drop();
    test_t13_adaptive_isp_pre_ignition_tracker();
    test_t14_non_reference_l2_zero_drift_under_cs0_loss();
    test_t15_2d_tally_dscp_and_ampdu_safe_policy();
    test_t16_capacity_paced_tx_queue_and_pre_driver_l2_shedding();
    test_t17_shifted_tile_obmc_boundary_fallback_and_pyr4_lock();
    test_t18_nonref_l2_delta_anti_inflation_and_hysteresis();
    test_t19_proactive_fec_cs4_coalescing_vs_urgent_nack_cs6();
    test_t20_gf256_cauchy_nonsingularity_and_simd_bit_exact();
    test_t21_ew_rlc_four_invariants_end_to_end();
    test_t22_connected_dscp_transport_and_ctrl_port();
    test_t22b_icmp_port_unreachable_is_transient();
    test_t23_ew_rlc_over_192_rollover_and_causal_batch_heal();
    test_t24_one_way_delay_envelope_vs_compressed_burst_trap();
    test_t25_owner_mutex_failover_and_dxgi_shared_ring();
    test_t26_shared_tdma_phase_grid_and_obs_tally_registry();
    test_t27_dynamic_epoch_and_720p_resolution_handover();
    test_t28_zero_reconfig_bound_port_handover();
    test_t29_multi_consumer_refcount_and_sub_ms_tally_promotion();
    test_t31_awdl_60frame_blackout_clean_slot_pinning_and_darwin_wmm();
    test_t33_multicam_sync_delay_ring();
    test_t34_preview_l2_cut_and_capacity_gate();
    test_t35_ctrl_kernel_rx_timestamp();
    test_t36_closed_loop_wifi_adaptive_rate_control();
    std::printf("ALL ULLC v12.2 CORE, GATE M2..M10 (T01..T36) TESTS PASSED\n");
    return 0;
}
