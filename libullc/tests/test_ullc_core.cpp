#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ullc/delta_solver.hpp"
#include "ullc/types.hpp"

#define ULLC_CHECK(cond)                                                                     \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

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

    // At bit_depth = 8, prec = 2 (x4 amplitude -> x16 energy) and G_fdct = 64 -> total energy x1024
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
    std::printf("[PASS] test_edct8x8_roundtrip_and_parseval (G_fdct=%.3f, max_err=%d)\n", ratio, max_err);
}

void test_dequant_saturation_and_symmetry() {
    const int16_t q_pos = quantize_deadzone_q4(1200, 32u, 21845u);
    const int16_t q_neg = quantize_deadzone_q4(-1200, 32u, 21845u);
    ULLC_CHECK(q_pos == -q_neg && q_pos > 0);

    const int16_t r_pos = dequantize_centroid_q4(q_pos, 32u, 24576u);
    const int16_t r_neg = dequantize_centroid_q4(q_neg, 32u, 24576u);
    ULLC_CHECK(r_pos == -r_neg);

    // Saturation check at ±32767
    const int16_t sat = dequantize_centroid_q4(30000, 1024u, 32768u);
    ULLC_CHECK(sat == 32767);
    const int16_t sat_neg = dequantize_centroid_q4(-30000, 1024u, 32768u);
    ULLC_CHECK(sat_neg == -32767);
    std::printf("[PASS] test_dequant_saturation_and_symmetry\n");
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
    ack[0] = 0x01u; // Confirm sb 0, NACK/missing sb 1 -> Dirty
    bank.apply_ack_mask(0, ack);
    ULLC_CHECK(bank.state(0, 0) == SuperblockCleanState::CleanConfirmed);
    ULLC_CHECK(bank.state(0, 1) == SuperblockCleanState::Dirty);

    const uint8_t ietf_vec[6] = {'f', 'o', 'o', 'b', 'a', 'r'};
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(ietf_vec) == 0x85944171F73967E8ull);
    const uint8_t sample[4] = {'U', 'L', 'L', 'C'};
    ULLC_CHECK(ReferenceSlotBank::fnv1a_hash64(sample) == 0x6A103BEFE1316071ull);
    std::printf("[PASS] test_slot_bank_and_fnv1a\n");
}

void test_delta_probe_grid_and_loglog_solver() {
    // 1) Static floor case: prev_delta = 1.5 (24 in Q4), Δ_min = 1.0 (16), Δ_emergency = 48.0 (768)
    const auto g_static = build_delta_probe_grid_q4(24u, 16u, 768u);
    ULLC_CHECK(g_static[0] == 16u);
    ULLC_CHECK(g_static[1] == 24u); // Exact prev_delta preserved!
    ULLC_CHECK(g_static[5] == 768u);
    for (size_t i = 1; i < kProbeCount; ++i) {
        ULLC_CHECK(g_static[i] > g_static[i - 1]);
        const double ratio = static_cast<double>(g_static[i]) / static_cast<double>(g_static[i - 1]);
        ULLC_CHECK(ratio < 3.0); // No 7.5x blind gap!
    }

    // 2) Active motion case: prev_delta = 12.0 (192 in Q4) -> Δ_hi = 72.0 (1152 in Q4)
    const auto g_motion = build_delta_probe_grid_q4(192u, 16u, 768u);
    for (size_t i = 1; i < kProbeCount; ++i) {
        ULLC_CHECK(g_motion[i] > g_motion[i - 1]);
    }
    ULLC_CHECK(g_motion[2] == 192u);
    ULLC_CHECK(g_motion[5] == 1152u);

    // 3) Log-log interpolation accuracy on synthetic R(Δ) = A * Δ^(-1.15)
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
    std::printf("[PASS] test_delta_probe_grid_and_loglog_solver (rel_err=%.4f%%)\n", rel_err * 100.0);
}

} // namespace

int main() {
    test_edct8x8_roundtrip_and_parseval();
    test_dequant_saturation_and_symmetry();
    test_slot_bank_and_fnv1a();
    test_delta_probe_grid_and_loglog_solver();
    std::printf("ALL ULLC CORE TESTS PASSED\n");
    return 0;
}
