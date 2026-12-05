#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "probe_host_common.hpp"
#include "ullc/rans4.hpp"
#include "ullc/types.hpp"

namespace {

uint64_t monotonic_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

void pin_current_thread_to_core_or_perf_cluster(int worker_idx = -1) noexcept {
#ifdef __linux__
    const long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 6) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (worker_idx >= 0 && (nprocs - 1 - worker_idx) >= 4) {
            // Pin worker 0 -> Prime core (cpu7: Cortex-X1), workers 1..3 -> Big cores (cpu6..4: Cortex-A78)
            CPU_SET(static_cast<size_t>(nprocs - 1 - worker_idx), &mask);
        } else {
            for (long c = 4; c < nprocs; ++c) {
                CPU_SET(static_cast<size_t>(c), &mask);
            }
        }
        (void)sched_setaffinity(0, sizeof(mask), &mask);
    }
#else
    (void)worker_idx;
#endif
}

// Quantizes all 4,080 superblocks of a 1080p frame at `delta_px` (matching normative v12.2 layer/DC scaling + RDO group zeroing),
// including 1 forced-Intra refresh wave row (`sby == 20`) and realistic 1/4-pel motion vector residuals.
void build_quantized_frame_1080p(
    const int16_t* spatial_res,
    double delta_px,
    std::vector<ullc::QuantizedSuperblock>& out_sbs)
{
    using namespace ullc;
    using namespace ullc::bench;

    out_sbs.assign(kTotalSb, QuantizedSuperblock{});
    const auto order = build_freq_order();

    static constexpr double   kYMul[3]   = {0.85, 1.00, 1.20};
    static constexpr double   kUvMul[3]  = {1.35, 1.55, 1.80};
    static constexpr uint16_t kXiQ16[3]  = {17039u, 14418u, 12452u};
    const double d_freq = 32.0 * delta_px;

    uint16_t dy_q4[4]{}, duv_q4[3]{};
    for (int lay = 0; lay < 3; ++lay) {
        dy_q4[lay]  = static_cast<uint16_t>(std::clamp(std::llround(d_freq * kYMul[lay]  * 16.0), 16LL, 65535LL));
        duv_q4[lay] = static_cast<uint16_t>(std::clamp(std::llround(d_freq * kUvMul[lay] * 16.0), 16LL, 65535LL));
    }
    dy_q4[3] = static_cast<uint16_t>(std::clamp(std::llround(d_freq * 0.75 * 16.0), 16LL, 65535LL)); // DC 0.75x

    const double lambda_y  = 0.085 * d_freq * d_freq;
    const double lambda_uv = 0.085 * (1.55 * d_freq) * (1.55 * d_freq);

    uint64_t mv_rng = 0x6A09E667F3BCC909ull;
    auto next_u32 = [&]() -> uint32_t {
        mv_rng ^= mv_rng >> 12u;
        mv_rng ^= mv_rng << 25u;
        mv_rng ^= mv_rng >> 27u;
        return static_cast<uint32_t>((mv_rng * 2685821657736338717ull) >> 32u);
    };

    for (uint32_t sb = 0; sb < kTotalSb; ++sb) {
        const uint32_t sby = sb / kSbCols;
        QuantizedSuperblock& qsb = out_sbs[sb];
        qsb.is_intra = (sby == 20u) ? 1u : 0u; // 1-row running Intra refresh wave (60 SBs)
        qsb.ref_slot = static_cast<uint8_t>((sb % 7u == 0u) ? 1u : 0u);
        if (!qsb.is_intra) {
            // ~68% ZeroMVD == 1 (smooth GMC/MVP pan), ~32% active local MVD
            const uint32_t r = next_u32() & 255u;
            if (r >= 174u) {
                qsb.mv_diff_qpel[0] = static_cast<int16_t>(static_cast<int>(next_u32() % 5u) - 2);
                qsb.mv_diff_qpel[1] = static_cast<int16_t>(static_cast<int>(next_u32() % 5u) - 2);
                if ((r & 3u) == 0u) {
                    qsb.mv_diff_qpel[2] = static_cast<int16_t>(static_cast<int>(next_u32() % 3u) - 1);
                }
            }
        }

        const int16_t* sp = spatial_res + static_cast<size_t>(sb) * 768u;
        int16_t blk_c[12][64];
        int16_t edct_grp[24][32];
        for (int b = 0; b < 12; ++b) {
            forward_edct8x8(sp + b * 64, blk_c[b], 8);
            if (qsb.is_intra && b < 8) {
                // Realistic Intra DC/low-freq residual boost on forced-refresh wave row
                blk_c[b][0] = static_cast<int16_t>(std::clamp(static_cast<int>(blk_c[b][0]) * 3, -32767, 32767));
            }
        }
        for (int g = 0; g < 16; ++g) {
            for (int f = 0; f < 4; ++f) {
                for (int b = 0; b < 8; ++b) {
                    edct_grp[g][f * 8 + b] = blk_c[b][order[static_cast<size_t>(g * 4 + f)]];
                }
            }
        }
        for (int g = 0; g < 8; ++g) {
            for (int f = 0; f < 8; ++f) {
                for (int b = 0; b < 4; ++b) {
                    edct_grp[16 + g][f * 4 + b] = blk_c[8 + b][order[static_cast<size_t>(g * 8 + f)]];
                }
            }
        }

        for (uint32_t g = 0u; g < 24u; ++g) {
            const bool is_uv = (g >= 16u);
            const uint32_t lay = is_uv ? ((g == 16u) ? 0u : ((g < 20u) ? 1u : 2u))
                                       : ((g < 2u)   ? 0u : ((g < 8u)  ? 1u : 2u));
            const bool can_rdo_zero = is_uv ? (g >= 17u) : (g >= 2u);
            const uint16_t xi = kXiQ16[lay];

            int16_t* dst_q = &qsb.q[g * 32u];
            int64_t dist_keep = 0, dist_zero = 0;
            uint32_t sum_abs = 0u;
            for (int i = 0; i < 32; ++i) {
                const bool is_dc = (!is_uv && g == 0u && i < 8);
                const uint16_t dq4 = is_uv ? duv_q4[lay] : (is_dc ? dy_q4[3] : dy_q4[lay]);
                const int16_t c = edct_grp[g][i];
                const int16_t q = quantize_deadzone_q4(c, dq4, xi);
                dst_q[i] = q;
                sum_abs += static_cast<uint32_t>(std::abs(static_cast<int>(q)));
                if (can_rdo_zero) {
                    const int16_t rec = dequantize_centroid_q4(q, dq4, kDefaultCentroidThetaQ16);
                    const int64_t err = static_cast<int64_t>(c) - static_cast<int64_t>(rec);
                    dist_keep += err * err;
                    dist_zero += static_cast<int64_t>(c) * static_cast<int64_t>(c);
                }
            }
            if (can_rdo_zero && sum_abs > 0u) {
                const double approx_bits = 5.0 + 2.2 * static_cast<double>(sum_abs);
                const double lam = is_uv ? lambda_uv : lambda_y;
                if (static_cast<double>(dist_zero) <= static_cast<double>(dist_keep) + lam * approx_bits) {
                    std::memset(dst_q, 0, 32u * sizeof(int16_t));
                }
            }
        }
    }
}

// Persistent spin-barrier thread pool for measuring exact zero-futex multi-core batch encoding across B=10 batches
class PersistentBatchPool {
public:
    explicit PersistentBatchPool(int num_threads)
        : n_threads_(std::max(1, num_threads))
    {
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~PersistentBatchPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void run_batches(const std::span<const ullc::QuantizedSuperblock> frame_sbs,
                     uint16_t delta_q4,
                     std::array<std::vector<ullc::AlfPacket>, 10>& batch_pkts) noexcept {
        frame_sbs_  = frame_sbs;
        delta_q4_   = delta_q4;
        batch_pkts_ = &batch_pkts;
        next_batch_.store(0u, std::memory_order_relaxed);
        done_cnt_.store(0u, std::memory_order_relaxed);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);

        // Thread 0 (pinned to Prime Cortex-X1) participates directly!
        execute_available_batches();
        while (done_cnt_.load(std::memory_order_acquire) < static_cast<uint32_t>(n_threads_ - 1)) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }

private:
    static constexpr size_t kBatchSbs = 408u; // 4080 / 10

    void execute_available_batches() noexcept {
        while (true) {
            const uint32_t b = next_batch_.fetch_add(1u, std::memory_order_relaxed);
            if (b >= 10u) break;
            auto& out = (*batch_pkts_)[b];
            out.clear();
            ullc::encode_batch_rans4_alf(
                frame_sbs_.subspan(b * kBatchSbs, kBatchSbs),
                180u, static_cast<uint8_t>(b),
                static_cast<uint16_t>(b * kBatchSbs),
                delta_q4_, 320, 0u, 8u, out);
        }
    }

    void worker_loop(int worker_idx) noexcept {
        pin_current_thread_to_core_or_perf_cluster(worker_idx);
        uint32_t seen_epoch = 0u;
        while (true) {
            uint32_t cur = epoch_.load(std::memory_order_acquire);
            while (cur == seen_epoch) {
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_epoch = cur;
            execute_available_batches();
            done_cnt_.fetch_add(1u, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::span<const ullc::QuantizedSuperblock> frame_sbs_{};
    uint16_t delta_q4_ = 80u;
    std::array<std::vector<ullc::AlfPacket>, 10>* batch_pkts_ = nullptr;
    std::atomic<uint32_t> next_batch_{0u};
    std::atomic<uint32_t> epoch_{0u};
    std::atomic<uint32_t> done_cnt_{0u};
    std::atomic<bool>     stop_{false};
};

struct ModeProfile {
    const char* label;
    double      delta_px;
};

} // namespace

int main(int argc, char** argv) {
    using namespace ullc;
    using namespace ullc::bench;

    pin_current_thread_to_core_or_perf_cluster(0);

    bool smoke_only = false;
    std::string res_bin_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke_only = true;
        } else if (std::strcmp(argv[i], "--residual-bin") == 0 && i + 1 < argc) {
            res_bin_path = argv[++i];
        }
    }

    std::vector<int16_t> spatial_res(kTotalCoeffs, 0);
    bool real_cam = false;
    if (!res_bin_path.empty() && load_spatial_residual_bin(res_bin_path, spatial_res.data())) {
        real_cam = true;
    } else {
        build_natural_ar1_spatial_residual(spatial_res.data());
    }

    std::printf("[Gate M3] Normative 4-Way Integer rANS + Conditional sb_skip + 32B ALF Benchmark\n");
    std::printf("[Input]   1920x1088 (4080 SBs, B=10 batches x 408 SBs) | Source: %s\n",
                real_cam ? res_bin_path.c_str() : "Synthetic 2D AR(1)+Laplacian 1080p camera residual");

    const std::array<ModeProfile, 2> profiles = {{
        {"30 Mbps @ 60fps (Prod)",   9.88},
        {"65 Mbps @ 60fps (Max M3)", 5.25}
    }};

    const int warmup_iters = smoke_only ? 2  : 20;
    const int bench_iters  = smoke_only ? 5  : 120;

    for (const ModeProfile& prof : profiles) {
        std::vector<QuantizedSuperblock> frame_sbs;
        build_quantized_frame_1080p(spatial_res.data(), prof.delta_px, frame_sbs);
        const uint16_t delta_q4 = static_cast<uint16_t>(std::llround(prof.delta_px * 32.0 * 16.0));

        // Measure unconditional vs conditional sb_skip theoretical bit overhead on this exact frame
        uint32_t cnt_zero_mvd = 0u, cnt_nonzero_mvd = 0u, cnt_skipped = 0u;
        for (const auto& sb : frame_sbs) {
            if (sb.is_intra) continue;
            const bool zm = (sb.mv_diff_qpel[0] == 0 && sb.mv_diff_qpel[1] == 0 &&
                             sb.mv_diff_qpel[2] == 0 && sb.mv_diff_qpel[3] == 0);
            if (zm) {
                ++cnt_zero_mvd;
                bool any_nz = false;
                for (int16_t v : sb.q) if (v != 0) { any_nz = true; break; }
                if (!any_nz) ++cnt_skipped;
            } else {
                ++cnt_nonzero_mvd;
            }
        }

        std::array<std::vector<AlfPacket>, 10> batch_pkts;
        for (auto& bp : batch_pkts) bp.reserve(64u);

        // Warmup 1-thread
        for (int w = 0; w < warmup_iters; ++w) {
            for (size_t b = 0; b < 10u; ++b) {
                batch_pkts[b].clear();
                encode_batch_rans4_alf(
                    std::span<const QuantizedSuperblock>(frame_sbs).subspan(b * 408u, 408u),
                    180u, static_cast<uint8_t>(b), static_cast<uint16_t>(b * 408u),
                    delta_q4, 320, 0u, 8u, batch_pkts[b]);
            }
        }

        std::vector<double> enc_1t_us;
        std::vector<double> batch_us;
        enc_1t_us.reserve(static_cast<size_t>(bench_iters));
        batch_us.reserve(static_cast<size_t>(bench_iters) * 10u);

        for (int it = 0; it < bench_iters; ++it) {
            const uint64_t f0 = monotonic_ns();
            for (size_t b = 0; b < 10u; ++b) {
                batch_pkts[b].clear();
                const uint64_t b0 = monotonic_ns();
                encode_batch_rans4_alf(
                    std::span<const QuantizedSuperblock>(frame_sbs).subspan(b * 408u, 408u),
                    180u, static_cast<uint8_t>(b), static_cast<uint16_t>(b * 408u),
                    delta_q4, 320, 0u, 8u, batch_pkts[b]);
                const uint64_t b1 = monotonic_ns();
                batch_us.push_back(static_cast<double>(b1 - b0) * 1e-3);
            }
            const uint64_t f1 = monotonic_ns();
            enc_1t_us.push_back(static_cast<double>(f1 - f0) * 1e-3);
        }

        size_t total_pkts = 0u, total_wire_bytes = 0u, total_pay_bytes = 0u;
        for (const auto& bp : batch_pkts) {
            total_pkts += bp.size();
            for (const auto& p : bp) {
                total_wire_bytes += p.size;
                total_pay_bytes  += (p.size - kAlfHeaderBytes);
            }
        }

        // Benchmark 2-thread & 4-thread persistent batch pool
        double enc_2t_p50_us = 0.0, enc_4t_p50_us = 0.0;
        double enc_2t_p95_us = 0.0, enc_4t_p95_us = 0.0;
        {
            PersistentBatchPool pool2(2);
            std::array<std::vector<AlfPacket>, 10> pkts_mt;
            for (auto& bp : pkts_mt) bp.reserve(64u);
            for (int w = 0; w < warmup_iters; ++w) pool2.run_batches(frame_sbs, delta_q4, pkts_mt);
            std::vector<double> t2;
            t2.reserve(static_cast<size_t>(bench_iters));
            for (int it = 0; it < bench_iters; ++it) {
                const uint64_t t0 = monotonic_ns();
                pool2.run_batches(frame_sbs, delta_q4, pkts_mt);
                t2.push_back(static_cast<double>(monotonic_ns() - t0) * 1e-3);
            }
            enc_2t_p50_us = percentile_us(t2, 50.0);
            enc_2t_p95_us = percentile_us(t2, 95.0);
        }
        {
            PersistentBatchPool pool4(4);
            std::array<std::vector<AlfPacket>, 10> pkts_mt;
            for (auto& bp : pkts_mt) bp.reserve(64u);
            for (int w = 0; w < warmup_iters; ++w) pool4.run_batches(frame_sbs, delta_q4, pkts_mt);
            std::vector<double> t4;
            t4.reserve(static_cast<size_t>(bench_iters));
            for (int it = 0; it < bench_iters; ++it) {
                const uint64_t t0 = monotonic_ns();
                pool4.run_batches(frame_sbs, delta_q4, pkts_mt);
                t4.push_back(static_cast<double>(monotonic_ns() - t0) * 1e-3);
            }
            enc_4t_p50_us = percentile_us(t4, 50.0);
            enc_4t_p95_us = percentile_us(t4, 95.0);
        }

        // Re-pin thread 0 cleanly for 1-thread decode benchmark + bit-exact check
        pin_current_thread_to_core_or_perf_cluster(0);
        std::vector<QuantizedSuperblock> dec_sbs(kTotalSb);
        ReferenceSlotBank dec_bank(1920, 1088);

        for (int w = 0; w < warmup_iters; ++w) {
            for (const auto& bp : batch_pkts) {
                for (const auto& p : bp) {
                    if (!decode_alf_packet_rans4(std::span<const uint8_t>(p.bytes.data(), p.size), 8u, dec_sbs, &dec_bank, 0)) {
                        std::fprintf(stderr, "[FAIL] ALF decode failed during warmup!\n");
                        return 1;
                    }
                }
            }
        }

        std::vector<double> dec_1t_us;
        dec_1t_us.reserve(static_cast<size_t>(bench_iters));
        for (int it = 0; it < bench_iters; ++it) {
            const uint64_t d0 = monotonic_ns();
            for (const auto& bp : batch_pkts) {
                for (const auto& p : bp) {
                    (void)decode_alf_packet_rans4(std::span<const uint8_t>(p.bytes.data(), p.size), 8u, dec_sbs, nullptr, 0);
                }
            }
            dec_1t_us.push_back(static_cast<double>(monotonic_ns() - d0) * 1e-3);
        }

        // Verify 100% bit-exactness across all 4,080 SBs (3,133,440 coeffs + MVs + flags)
        for (size_t sb = 0; sb < kTotalSb; ++sb) {
            const auto& a = frame_sbs[sb];
            const auto& b = dec_sbs[sb];
            if (a.is_intra != b.is_intra ||
                (!a.is_intra && (a.ref_slot != b.ref_slot ||
                                 std::memcmp(a.mv_diff_qpel, b.mv_diff_qpel, sizeof(a.mv_diff_qpel)) != 0)) ||
                std::memcmp(a.q, b.q, sizeof(a.q)) != 0) {
                std::fprintf(stderr, "[FAIL] Bit-exact mismatch at SB %zu!\n", sb);
                return 1;
            }
        }

        // Run deterministic Gilbert-Elliott burst Wi-Fi packet-loss check (2.5% burst start, mean burst = 4 pkts)
        GilbertElliottLossSim ge_sim(1638u, 16384u, 0xD1B54A32D192ED03ull);
        ReferenceSlotBank loss_bank(1920, 1088);
        loss_bank.invalidate_slot(0);
        std::vector<QuantizedSuperblock> loss_sbs(kTotalSb);
        size_t dropped_pkts = 0u;
        for (const auto& bp : batch_pkts) {
            for (const auto& p : bp) {
                if (ge_sim.drop_next_packet()) {
                    ++dropped_pkts;
                    continue;
                }
                if (!decode_alf_packet_rans4(std::span<const uint8_t>(p.bytes.data(), p.size), 8u, loss_sbs, &loss_bank, 0)) {
                    std::fprintf(stderr, "[FAIL] Surviving ALF packet failed to decode independently under burst loss!\n");
                    return 1;
                }
            }
        }
        size_t clean_sbs = 0u, dirty_sbs = 0u;
        for (size_t sb = 0; sb < kTotalSb; ++sb) {
            if (loss_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed) {
                ++clean_sbs;
                if (std::memcmp(frame_sbs[sb].q, loss_sbs[sb].q, sizeof(frame_sbs[sb].q)) != 0) {
                    std::fprintf(stderr, "[FAIL] Cross-packet rANS state contamination at Clean SB %zu!\n", sb);
                    return 1;
                }
            } else {
                ++dirty_sbs;
            }
        }

        const double wire_mbps_60 = (static_cast<double>(total_wire_bytes) * 8.0 * 60.0) * 1e-6;
        const double pay_mbps_60  = (static_cast<double>(total_pay_bytes)  * 8.0 * 60.0) * 1e-6;
        std::printf("\n=== Profile: %s | delta*=%.2f px ===\n", prof.label, prof.delta_px);
        std::printf("  [Stream]     %zu ALF pkts (<=1200B) | Payload=%.1f KB (%.2f Mbps @60) | Wire=%.1f KB (%.2f Mbps @60, hdr=%.2f%%)\n",
                    total_pkts,
                    static_cast<double>(total_pay_bytes) / 1024.0, pay_mbps_60,
                    static_cast<double>(total_wire_bytes) / 1024.0, wire_mbps_60,
                    100.0 * static_cast<double>(total_wire_bytes - total_pay_bytes) / static_cast<double>(total_wire_bytes));
        std::printf("  [sb_skip]    ZeroMVD=%u | NonZeroMVD=%u (0 overhead bits!) | Skipped=%u SBs\n",
                    cnt_zero_mvd, cnt_nonzero_mvd, cnt_skipped);
        std::printf("  [Batch 1T]   t_ent[b] (408 SBs): P50=%.1f us | P95=%.1f us | Max=%.1f us\n",
                    percentile_us(batch_us, 50.0), percentile_us(batch_us, 95.0), percentile_us(batch_us, 100.0));
        std::printf("  [Enc Frame]  1T: P50=%.3f ms (P95=%.3f ms, P99=%.3f ms) | 2T: P50=%.3f ms (P95=%.3f ms) | 4T: P50=%.3f ms (P95=%.3f ms)\n",
                    percentile_us(enc_1t_us, 50.0) * 1e-3,
                    percentile_us(enc_1t_us, 95.0) * 1e-3,
                    percentile_us(enc_1t_us, 99.0) * 1e-3,
                    enc_2t_p50_us * 1e-3, enc_2t_p95_us * 1e-3,
                    enc_4t_p50_us * 1e-3, enc_4t_p95_us * 1e-3);
        std::printf("  [Dec Frame]  1T: P50=%.3f ms (P95=%.3f ms, P99=%.3f ms) | Verify: BIT-EXACT (3,133,440 coeffs)\n",
                    percentile_us(dec_1t_us, 50.0) * 1e-3,
                    percentile_us(dec_1t_us, 95.0) * 1e-3,
                    percentile_us(dec_1t_us, 99.0) * 1e-3);
        std::printf("  [Wi-Fi Loss] Gilbert-Elliott dropped %zu/%zu pkts -> %zu Clean SBs bit-exact, %zu Dirty SBs isolated\n",
                    dropped_pkts, total_pkts, clean_sbs, dirty_sbs);
    }

    return 0;
}
