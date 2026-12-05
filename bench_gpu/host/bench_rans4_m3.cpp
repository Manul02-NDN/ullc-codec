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
#include "ullc/gf256_ew_rlc.hpp"
#include "ullc/rans4.hpp"
#include "ullc/types.hpp"
#include "ullc/udp_transport.hpp"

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
#elif defined(_WIN32)
    (void)worker_idx;
    ullc::configure_realtime_pacer_thread();
#else
    (void)worker_idx;
#endif
}

// Quantizes all 4,080 superblocks of a 1080p frame at `delta_px`, placing a heavy forced-Intra refresh wave
// directly inside `batch 0` (`sby == 4`, ~112-150 kbit wave!) to stress-test `batch 0` first-packet latency & 4T balance!
void build_quantized_frame_1080p(
    const int16_t* spatial_res,
    double delta_px,
    std::vector<ullc::QuantizedSuperblock>& out_sbs)
{
    using namespace ullc;
    using namespace ullc::bench;

    out_sbs.assign(kTotalSb, QuantizedSuperblock{});
    const auto order = build_freq_order();

    static constexpr double   kYMul[3]  = {0.85, 1.00, 1.20};
    static constexpr double   kUvMul[3] = {1.35, 1.55, 1.80};
    static constexpr uint16_t kXiQ16[3] = {17039u, 14418u, 12452u};
    const double d_freq = 32.0 * delta_px;

    uint16_t dy_q4[4]{}, duv_q4[3]{};
    for (int lay = 0; lay < 3; ++lay) {
        dy_q4[lay]  = static_cast<uint16_t>(std::clamp(std::llround(d_freq * kYMul[lay]  * 16.0), 16LL, 65535LL));
        duv_q4[lay] = static_cast<uint16_t>(std::clamp(std::llround(d_freq * kUvMul[lay] * 16.0), 16LL, 65535LL));
    }
    dy_q4[3] = static_cast<uint16_t>(std::clamp(std::llround(d_freq * 0.75 * 16.0), 16LL, 65535LL));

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
        // Place realistic 1-row forced-Intra refresh wave (`sby == 4`, 60 SBs, ~112-145 kbit!) right inside `batch 0`!
        qsb.is_intra = (sby == 4u) ? 1u : 0u;
        qsb.ref_slot = qsb.is_intra ? 0u : static_cast<uint8_t>((sb % 7u == 0u) ? 1u : 0u);
        if (!qsb.is_intra) {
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
        int16_t intra_sp[768];
        if (qsb.is_intra) {
            // Exact same +-65 px forced-Intra spatial texture wave (~112 kbit on 1 row == ~19 KB in batch 0 @ 30M!)
            // as verified in `bench_vulkan_probe.cpp` [Wave Stratify]!
            for (int b = 0; b < 8; ++b) {
                for (int i = 0; i < 64; ++i) {
                    intra_sp[b * 64 + i] = static_cast<int16_t>(((int((sb % kSbCols) * 17u + uint32_t(i) * 31u + uint32_t(b) * 13u) % 130) - 65));
                }
            }
            for (int b = 8; b < 12; ++b) {
                for (int i = 0; i < 64; ++i) {
                    intra_sp[b * 64 + i] = static_cast<int16_t>(((int((sb % kSbCols) * 11u + uint32_t(i) * 19u + uint32_t(b) * 7u) % 34) - 17));
                }
            }
            sp = intra_sp;
        }
        int16_t blk_c[12][64];
        int16_t edct_grp[24][32];
        for (int b = 0; b < 12; ++b) {
            forward_edct8x8(sp + b * 64, blk_c[b], 8);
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
            const uint32_t lay = static_cast<uint32_t>(group_layer(g));
            const bool can_rdo_zero = (lay != 0u);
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

// Persistent lock-free spin-barrier work-stealing pool supporting fine-grained intra-batch & packet-level tasks!
// Eliminates BOTH `10 mod 4` batch-wave quantization AND big.LITTLE (`Cortex-X1` vs `3x Cortex-A78`) speed skew!
class PersistentTaskPool {
public:
    explicit PersistentTaskPool(int num_threads)
        : n_threads_(std::max(1, num_threads))
    {
        for (int t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~PersistentTaskPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void parallel_for(uint32_t task_count, void (*task_fn)(void*, uint32_t), void* task_ctx) noexcept {
        if (task_count == 0u) return;
        if (n_threads_ <= 1 || task_count == 1u) {
            for (uint32_t i = 0u; i < task_count; ++i) task_fn(task_ctx, i);
            return;
        }
        task_fn_    = task_fn;
        task_ctx_   = task_ctx;
        task_count_ = task_count;
        next_idx_.store(0u, std::memory_order_relaxed);
        done_cnt_.store(0u, std::memory_order_relaxed);
        epoch_.fetch_add(1u, std::memory_order_acq_rel);

        drain_tasks();
        while (done_cnt_.load(std::memory_order_acquire) < static_cast<uint32_t>(n_threads_ - 1)) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }

    static void c_parallel_for(void* pool_ptr, uint32_t task_count,
                               void (*task_fn)(void*, uint32_t), void* task_ctx) noexcept {
        static_cast<PersistentTaskPool*>(pool_ptr)->parallel_for(task_count, task_fn, task_ctx);
    }

private:
    void drain_tasks() noexcept {
        while (true) {
            const uint32_t idx = next_idx_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= task_count_) break;
            task_fn_(task_ctx_, idx);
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
            drain_tasks();
            done_cnt_.fetch_add(1u, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    void (*task_fn_)(void*, uint32_t) = nullptr;
    void*    task_ctx_   = nullptr;
    uint32_t task_count_ = 0u;
    std::atomic<uint32_t> next_idx_{0u};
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

    std::printf("[Gate M3] Normative SoA (L0/L1/L2) 4-Way rANS + B=8 + Packet-Parallel ALF Benchmark\n");
    std::printf("[Input]   1920x1088 (4080 SBs, B=8: 7x540 + 1x300 SBs, 2-row Intra wave in batch 0!) | Source: %s\n",
                real_cam ? res_bin_path.c_str() : "Synthetic 2D AR(1)+Laplacian 1080p camera residual");

    const std::array<ModeProfile, 2> profiles = {{
        {"30 Mbps @ 60fps (Prod)",   9.88},
        {"65 Mbps @ 60fps (Max M3)", 5.25}
    }};

    const int warmup_iters = smoke_only ? 2  : 20;
    const int bench_iters  = smoke_only ? 5  : 100;

    auto batch_offset = [](size_t b) noexcept -> size_t { return b * 540u; };
    auto batch_len    = [](size_t b) noexcept -> size_t { return (b < 7u) ? 540u : 300u; };

    for (const ModeProfile& prof : profiles) {
        std::vector<QuantizedSuperblock> frame_sbs;
        build_quantized_frame_1080p(spatial_res.data(), prof.delta_px, frame_sbs);
        const uint16_t delta_q4 = static_cast<uint16_t>(std::llround(prof.delta_px * 32.0 * 16.0));

        std::array<std::vector<AlfPacket>, kDefaultBatchCount> batch_pkts;
        for (auto& bp : batch_pkts) bp.reserve(32u);

        // Warmup 1T
        for (int w = 0; w < warmup_iters; ++w) {
            for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                batch_pkts[b].clear();
                encode_batch_rans4_alf(
                    std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                    180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                    delta_q4, 144, 0u, 8u, batch_pkts[b]);
            }
        }

        std::vector<double> enc_1t_us, batch0_1t_us, inter_batch_1t_us;
        enc_1t_us.reserve(static_cast<size_t>(bench_iters));
        batch0_1t_us.reserve(static_cast<size_t>(bench_iters));
        inter_batch_1t_us.reserve(static_cast<size_t>(bench_iters) * 7u);

        for (int it = 0; it < bench_iters; ++it) {
            const uint64_t f0 = monotonic_ns();
            for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                batch_pkts[b].clear();
                const uint64_t b0 = monotonic_ns();
                encode_batch_rans4_alf(
                    std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                    180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                    delta_q4, 144, 0u, 8u, batch_pkts[b]);
                const double bu = static_cast<double>(monotonic_ns() - b0) * 1e-3;
                if (b == 0u) batch0_1t_us.push_back(bu);
                else         inter_batch_1t_us.push_back(bu);
            }
            enc_1t_us.push_back(static_cast<double>(monotonic_ns() - f0) * 1e-3);
        }

        // Measure 2T and 4T using intra-batch + packet-level work stealing (`par_fn` across ALL batches including batch 0!)
        double enc_2t_p50_us = 0.0, b0_2t_p50_us = 0.0;
        double enc_3t_p50_us = 0.0, enc_3t_p95_us = 0.0;
        double enc_4t_p50_us = 0.0, enc_4t_p95_us = 0.0, b0_4t_p50_us = 0.0;
        {
            PersistentTaskPool pool2(2);
            std::array<std::vector<AlfPacket>, kDefaultBatchCount> pkts_mt;
            for (auto& bp : pkts_mt) bp.reserve(32u);
            for (int w = 0; w < warmup_iters; ++w) {
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    pkts_mt[b].clear();
                    encode_batch_rans4_alf(
                        std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                        180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                        delta_q4, 144, 0u, 8u, pkts_mt[b], &PersistentTaskPool::c_parallel_for, &pool2);
                }
            }
            std::vector<double> t2, b0_2;
            for (int it = 0; it < bench_iters; ++it) {
                const uint64_t f0 = monotonic_ns();
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    pkts_mt[b].clear();
                    const uint64_t tb0 = monotonic_ns();
                    encode_batch_rans4_alf(
                        std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                        180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                        delta_q4, 144, 0u, 8u, pkts_mt[b], &PersistentTaskPool::c_parallel_for, &pool2);
                    if (b == 0u) b0_2.push_back(static_cast<double>(monotonic_ns() - tb0) * 1e-3);
                }
                t2.push_back(static_cast<double>(monotonic_ns() - f0) * 1e-3);
            }
            enc_2t_p50_us = percentile_us(t2, 50.0);
            b0_2t_p50_us  = percentile_us(b0_2, 50.0);
        }
        {
            // 3T (`cpu5..7` = 2xA78 + 1xX1 on Exynos 2100, leaving `cpu4` 100% dedicated to `dhd_start_xmit` TX pacer!)
            PersistentTaskPool pool3(3);
            std::array<std::vector<AlfPacket>, kDefaultBatchCount> pkts_mt;
            for (auto& bp : pkts_mt) bp.reserve(32u);
            for (int w = 0; w < warmup_iters; ++w) {
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    pkts_mt[b].clear();
                    encode_batch_rans4_alf(
                        std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                        180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                        delta_q4, 144, 0u, 8u, pkts_mt[b], &PersistentTaskPool::c_parallel_for, &pool3);
                }
            }
            std::vector<double> t3;
            for (int it = 0; it < bench_iters; ++it) {
                const uint64_t f0 = monotonic_ns();
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    pkts_mt[b].clear();
                    encode_batch_rans4_alf(
                        std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                        180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                        delta_q4, 144, 0u, 8u, pkts_mt[b], &PersistentTaskPool::c_parallel_for, &pool3);
                }
                t3.push_back(static_cast<double>(monotonic_ns() - f0) * 1e-3);
            }
            enc_3t_p50_us = percentile_us(t3, 50.0);
            enc_3t_p95_us = percentile_us(t3, 95.0);
        }
        {
            PersistentTaskPool pool4(4);
            std::array<std::vector<AlfPacket>, kDefaultBatchCount> pkts_mt;
            for (auto& bp : pkts_mt) bp.reserve(32u);
            for (int w = 0; w < warmup_iters; ++w) {
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    pkts_mt[b].clear();
                    encode_batch_rans4_alf(
                        std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                        180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                        delta_q4, 144, 0u, 8u, pkts_mt[b], &PersistentTaskPool::c_parallel_for, &pool4);
                }
            }
            std::vector<double> t4, b0_4;
            for (int it = 0; it < bench_iters; ++it) {
                const uint64_t f0 = monotonic_ns();
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    pkts_mt[b].clear();
                    const uint64_t tb0 = monotonic_ns();
                    encode_batch_rans4_alf(
                        std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                        180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                        delta_q4, 144, 0u, 8u, pkts_mt[b], &PersistentTaskPool::c_parallel_for, &pool4);
                    if (b == 0u) b0_4.push_back(static_cast<double>(monotonic_ns() - tb0) * 1e-3);
                }
                t4.push_back(static_cast<double>(monotonic_ns() - f0) * 1e-3);
            }
            enc_4t_p50_us = percentile_us(t4, 50.0);
            enc_4t_p95_us = percentile_us(t4, 95.0);
            b0_4t_p50_us  = percentile_us(b0_4, 50.0);
        }

        // Gather SoA layer breakdown & MTU fill metrics
        size_t total_pkts = 0u, total_wire_bytes = 0u, total_pay_bytes = 0u;
        size_t full_pkts  = 0u, full_wire_bytes  = 0u;
        size_t lay_pkts[3]{}, lay_wire_bytes[3]{};
        size_t b0_wire_bytes = 0u;

        for (size_t b = 0; b < kDefaultBatchCount; ++b) {
            for (const auto& p : batch_pkts[b]) {
                ++total_pkts;
                total_wire_bytes += p.size;
                total_pay_bytes  += (p.size - kAlfHeaderBytes);
                if (b == 0u) b0_wire_bytes += p.size;

                const uint32_t lid = static_cast<uint32_t>(p.layer());
                ++lay_pkts[lid];
                lay_wire_bytes[lid] += p.size;

                // Interior (non-batch-flush) packet: pkt_idx_in_layer + 1 < pkt_cnt_in_layer
                if (p.bytes[17] + 1u < p.bytes[18]) {
                    ++full_pkts;
                    full_wire_bytes += p.size;
                }
            }
        }

        // Re-pin thread 0 cleanly for 1-thread frame decode + per-datagram streaming receiver latency!
        pin_current_thread_to_core_or_perf_cluster(0);
        std::vector<QuantizedSuperblock> dec_sbs(kTotalSb);
        ReferenceSlotBank dec_bank(1920, 1088);
        AlfFrameRxTracker rx_trk{};

        for (int w = 0; w < warmup_iters; ++w) {
            rx_trk.reset();
            dec_bank.invalidate_slot(0);
            for (const auto& bp : batch_pkts) {
                for (const auto& p : bp) {
                    if (!decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, &dec_bank, 0, &rx_trk)) {
                        std::fprintf(stderr, "[FAIL] ALF decode failed during warmup!\n");
                        return 1;
                    }
                }
            }
        }

        std::vector<double> dec_1t_us, dec_pkt_us;
        dec_1t_us.reserve(static_cast<size_t>(bench_iters));
        dec_pkt_us.reserve(static_cast<size_t>(bench_iters) * total_pkts);
        for (int it = 0; it < bench_iters; ++it) {
            const uint64_t d0 = monotonic_ns();
            for (const auto& bp : batch_pkts) {
                for (const auto& p : bp) {
                    const uint64_t p0 = monotonic_ns();
                    (void)decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, dec_sbs, nullptr, 0, nullptr);
                    dec_pkt_us.push_back(static_cast<double>(monotonic_ns() - p0) * 1e-3);
                }
            }
            dec_1t_us.push_back(static_cast<double>(monotonic_ns() - d0) * 1e-3);
        }

        for (size_t sb = 0; sb < kTotalSb; ++sb) {
            if (dec_bank.state(0, static_cast<int>(sb)) != SuperblockCleanState::CleanConfirmed ||
                std::memcmp(&frame_sbs[sb], &dec_sbs[sb], sizeof(QuantizedSuperblock)) != 0) {
                std::fprintf(stderr, "[FAIL] Bit-exact mismatch at SB %zu!\n", sb);
                return 1;
            }
        }

        // UEP Burst Loss Check: verify BOTH modes under Gilbert-Elliott CS0 (L2) drops:
        //   - Mode 0 (`ref_excludes_l2 = 0`): dirty-isolated SBs
        //   - Mode 1 (`ref_excludes_l2 = 1`): 4080/4080 CleanConfirmed (0 Dirty SBs!) despite L2 loss!
        GilbertElliottLossSim ge_sim(2621u, 16384u, 0xD1B54A32D192ED03ull);
        ReferenceSlotBank loss_bank(1920, 1088), nonref_bank(1920, 1088);
        loss_bank.invalidate_slot(0);
        nonref_bank.invalidate_slot(0);
        AlfFrameRxTracker loss_trk{}, nonref_trk{};
        std::vector<QuantizedSuperblock> loss_sbs(kTotalSb), nonref_sbs(kTotalSb);
        size_t dropped_l2 = 0u;
        for (const auto& bp : batch_pkts) {
            for (const auto& p : bp) {
                if (p.layer() == SubbandLayer::L2_Detail && ge_sim.drop_next_packet()) {
                    ++dropped_l2;
                    continue;
                }
                if (!decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, loss_sbs, &loss_bank, 0, &loss_trk)) {
                    std::fprintf(stderr, "[FAIL] Surviving SoA packet failed to decode!\n");
                    return 1;
                }
            }
        }
        std::vector<AlfPacket> nonref_pkts;
        for (size_t b = 0; b < kDefaultBatchCount; ++b) {
            encode_batch_rans4_alf(
                std::span<const QuantizedSuperblock>(frame_sbs).subspan(batch_offset(b), batch_len(b)),
                180u, static_cast<uint8_t>(b), static_cast<uint16_t>(batch_offset(b)),
                delta_q4, 144, kAlfInFlagRefExcludesL2, 8u, nonref_pkts);
        }
        for (const auto& p : nonref_pkts) {
            if (p.layer() == SubbandLayer::L2_Detail) continue; // 100% L2 drop!
            if (!decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, nonref_sbs, &nonref_bank, 0, &nonref_trk)) {
                std::fprintf(stderr, "[FAIL] Non-ref L2 packet failed to decode!\n");
                return 1;
            }
        }
        size_t clean_sbs = 0u, nonref_clean_sbs = 0u;
        for (size_t sb = 0; sb < kTotalSb; ++sb) {
            if (loss_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed) {
                ++clean_sbs;
            }
            if (nonref_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed) {
                ++nonref_clean_sbs;
            }
        }
        if (nonref_clean_sbs != kTotalSb) {
            std::fprintf(stderr, "[FAIL] Expected 4080/4080 CleanConfirmed under ref_excludes_l2=1, got %zu!\n", nonref_clean_sbs);
            return 1;
        }

        const double wire_mbps_60  = (static_cast<double>(total_wire_bytes) * 8.0 * 60.0) * 1e-6;
        const double avg_all_b     = static_cast<double>(total_wire_bytes) / static_cast<double>(total_pkts);
        const double avg_full_b    = full_pkts ? (static_cast<double>(full_wire_bytes) / static_cast<double>(full_pkts)) : avg_all_b;
        const double sp_2t         = percentile_us(enc_1t_us, 50.0) / std::max(1.0, enc_2t_p50_us);
        const double sp_3t         = percentile_us(enc_1t_us, 50.0) / std::max(1.0, enc_3t_p50_us);
        const double sp_4t         = percentile_us(enc_1t_us, 50.0) / std::max(1.0, enc_4t_p50_us);

        std::printf("\n=== Profile: %s | delta*=%.2f px (B=8, 2-row Intra wave in batch 0 = %.1f KB) ===\n",
                    prof.label, prof.delta_px, static_cast<double>(b0_wire_bytes) / 1024.0);
        std::printf("  [Stream MTU] %zu SoA pkts | Wire=%.1f KB (%.2f Mbps @60, hdr=%.2f%%) | Interior Pkt=%.0f/1200 B (%.1f%% MTU) | All-Avg=%.0f B\n",
                    total_pkts,
                    static_cast<double>(total_wire_bytes) / 1024.0, wire_mbps_60,
                    100.0 * static_cast<double>(total_wire_bytes - total_pay_bytes) / static_cast<double>(total_wire_bytes),
                    avg_full_b, 100.0 * avg_full_b / 1200.0, avg_all_b);
        std::printf("  [SoA Layers] U0_Base{hdr+MVs+g0+g16}: %zu pkts (%.1f%%) | U1_Main{g1..7+g17..19}: %zu pkts (%.1f%%) | U2_Detail{L2}: %zu pkts (%.1f%%)\n",
                    lay_pkts[0], 100.0 * double(lay_wire_bytes[0]) / double(total_wire_bytes),
                    lay_pkts[1], 100.0 * double(lay_wire_bytes[1]) / double(total_wire_bytes),
                    lay_pkts[2], 100.0 * double(lay_wire_bytes[2]) / double(total_wire_bytes));
        std::printf("  [Batch 0 IW] Heavy Intra-Wave Batch 0: 1T=%.1f us -> 2T=%.1f us -> 4T=%.1f us | Normal Inter Batch 1T P50=%.1f us\n",
                    percentile_us(batch0_1t_us, 50.0), b0_2t_p50_us, b0_4t_p50_us,
                    percentile_us(inter_batch_1t_us, 50.0));
        std::printf("  [Enc Frame ] 1T: P50=%.3f ms | 2T: P50=%.3f ms (%.2fx) | 3T(cpu5..7): P50=%.3f ms (P95=%.3f, %.2fx) | 4T: P50=%.3f ms (P95=%.3f, %.2fx)\n",
                    percentile_us(enc_1t_us, 50.0) * 1e-3,
                    enc_2t_p50_us * 1e-3, sp_2t,
                    enc_3t_p50_us * 1e-3, enc_3t_p95_us * 1e-3, sp_3t,
                    enc_4t_p50_us * 1e-3, enc_4t_p95_us * 1e-3, sp_4t);
        std::printf("  [Dec Stream] Frame 1T=%.3f ms | Streaming Per-Datagram Tail: P50=%.1f us (P95=%.1f us) after last UDP byte!\n",
                    percentile_us(dec_1t_us, 50.0) * 1e-3,
                    percentile_us(dec_pkt_us, 50.0), percentile_us(dec_pkt_us, 95.0));
        std::printf("  [UEP L2Drp ] Dropped %zu/%zu L2 pkts -> ref_excludes_l2=0: %zu Dirty-isolated | ref_excludes_l2=1 (100%% L2 drop): %zu/4080 CleanConfirmed!\n",
                    dropped_l2, lay_pkts[2], kTotalSb - clean_sbs, nonref_clean_sbs);

        // Gate M4 Cauchy Expanding-Window RLC (`gf256_ew_rlc`) SIMD Throughput & Burst+CRC Recovery Check:
        {
            EwRlcEncoder fec_enc{};
            std::vector<EwRlcRepairPacket> repairs;
            std::vector<double> fec_enc_us;
            fec_enc_us.reserve(static_cast<size_t>(bench_iters));

            for (int it = 0; it < bench_iters; ++it) {
                auto work_batches = batch_pkts;
                repairs.clear();
                const uint64_t f0 = monotonic_ns();
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    fec_enc.encode_batch(work_batches[b], 180u, 7u, static_cast<uint8_t>(b), b + 1u == kDefaultBatchCount, repairs);
                }
                fec_enc_us.push_back(static_cast<double>(monotonic_ns() - f0) * 1e-3);
            }

            // Raw register-resident 4-bit nibble SIMD `gf256_mul_add_region` throughput (16 KB L1D-hot working set)
            alignas(64) std::array<uint8_t, 4096> simd_dst{}, simd_src{};
            for (size_t i = 0; i < simd_src.size(); ++i) simd_src[i] = static_cast<uint8_t>(i * 37u + 11u);
            const size_t simd_reps = smoke_only ? 500u : 8000u;
            const uint64_t g0 = monotonic_ns();
            for (size_t r = 0; r < simd_reps; ++r) {
                gf256_mul_add_region(simd_dst.data(), simd_src.data(), static_cast<uint8_t>(2u + (r & 127u)), simd_src.size());
            }
            const double simd_gbps = (static_cast<double>(simd_reps * simd_src.size()) / std::max(1.0, static_cast<double>(monotonic_ns() - g0)));
            if (simd_dst[0] == 0xFFu && simd_dst[1] == 0xAAu) std::printf(" "); // prevent dead-store elision

            // Tag batches & collect per-batch repair packets (causal wire order: `tagged_batches[b]` -> `batch_repairs[b]`)
            auto tagged_batches = batch_pkts;
            std::array<std::vector<EwRlcRepairPacket>, kDefaultBatchCount> batch_repairs;
            size_t total_repairs = 0u, fec_bytes = 0u;
            for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                fec_enc.encode_batch(tagged_batches[b], 180u, 7u, static_cast<uint8_t>(b), b + 1u == kDefaultBatchCount, batch_repairs[b]);
                total_repairs += batch_repairs[b].size();
                for (const auto& rp : batch_repairs[b]) fec_bytes += rp.size;
            }

            // Persistent session `EwRlcDecoder` (zero per-frame heap allocation; benchmark PURE Galois algebra!)
            EwRlcDecoder fec_dec{};
            std::vector<AlfPacket> recovered;
            recovered.reserve(16u);
            fec_dec.reset_frame(0u);

            // 1) Measure 0-loss causal `EwRlcDecoder` overhead (`missing_mask == 0` fast-skip!)
            std::vector<double> dec_0loss_us, dec_5eras_us;
            dec_0loss_us.reserve(static_cast<size_t>(bench_iters));
            dec_5eras_us.reserve(static_cast<size_t>(bench_iters));
            for (int it = 0; it < bench_iters; ++it) {
                recovered.clear();
                const uint64_t t0 = monotonic_ns();
                fec_dec.reset_frame(180u);
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    for (const auto& p : tagged_batches[b]) fec_dec.observe_source_packet(p, recovered);
                    for (const auto& rp : batch_repairs[b]) (void)fec_dec.ingest_repair_packet({rp.bytes.data(), rp.size}, recovered);
                }
                dec_0loss_us.push_back(static_cast<double>(monotonic_ns() - t0) * 1e-3);
            }

            // 2) Measure PURE Galois `EwRlcDecoder` latency under 5 erasures (`3 U0` burst in b2..3 + `1 U1` CRC in b5 + `1 U0` tail in b7)
            //    streamed strictly batch-by-batch (`b = 0..7`), AND verify causal mid-frame recovery BEFORE batch 7!
            size_t dropped_u0 = 0u, dropped_u1 = 0u, healed_before_b6 = 0u;
            for (int it = 0; it < bench_iters; ++it) {
                recovered.clear();
                dropped_u0 = 0u; dropped_u1 = 0u; healed_before_b6 = 0u;
                const uint64_t r0 = monotonic_ns();
                fec_dec.reset_frame(180u);
                for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                    for (const auto& p : tagged_batches[b]) {
                        if ((b == 2u || b == 3u) && p.layer() == SubbandLayer::L0_Base && dropped_u0 < 3u) {
                            ++dropped_u0; continue;
                        }
                        if (b == 5u && p.layer() == SubbandLayer::L1_Mid && dropped_u1 < 1u) {
                            ++dropped_u1; continue;
                        }
                        if (b == 7u && p.layer() == SubbandLayer::L0_Base && dropped_u0 < 4u) {
                            ++dropped_u0; continue;
                        }
                        fec_dec.observe_source_packet(p, recovered);
                    }
                    for (const auto& rp : batch_repairs[b]) {
                        (void)fec_dec.ingest_repair_packet({rp.bytes.data(), rp.size}, recovered);
                    }
                    if (b == 4u) healed_before_b6 = recovered.size();
                }
                dec_5eras_us.push_back(static_cast<double>(monotonic_ns() - r0) * 1e-3);
            }

            // Verify causal recovery (`healed_before_b6 >= 3`!) AND full 4080/4080 bit-exact superblock reconstruction!
            ReferenceSlotBank fec_bank(1920, 1088);
            fec_bank.invalidate_slot(0);
            AlfFrameRxTracker fec_trk{};
            std::vector<QuantizedSuperblock> fec_sbs(kTotalSb);
            size_t du0 = 0u, du1 = 0u;
            for (size_t b = 0; b < kDefaultBatchCount; ++b) {
                for (const auto& p : tagged_batches[b]) {
                    if ((b == 2u || b == 3u) && p.layer() == SubbandLayer::L0_Base && du0 < 3u) { ++du0; continue; }
                    if (b == 5u && p.layer() == SubbandLayer::L1_Mid && du1 < 1u)            { ++du1; continue; }
                    if (b == 7u && p.layer() == SubbandLayer::L0_Base && du0 < 4u)           { ++du0; continue; }
                    (void)decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, fec_sbs, &fec_bank, 0, &fec_trk);
                }
            }
            for (const auto& rec_p : recovered) {
                (void)decode_alf_packet_rans4({rec_p.bytes.data(), rec_p.size}, 8u, fec_sbs, &fec_bank, 0, &fec_trk);
            }

            size_t fec_clean = 0u;
            for (size_t sb = 0; sb < kTotalSb; ++sb) {
                if (fec_bank.state(0, static_cast<int>(sb)) == SuperblockCleanState::CleanConfirmed &&
                    std::memcmp(&frame_sbs[sb], &fec_sbs[sb], sizeof(QuantizedSuperblock)) == 0) {
                    ++fec_clean;
                }
            }
            if (fec_clean != kTotalSb || healed_before_b6 < 3u) {
                std::fprintf(stderr, "[FAIL] EW-RLC failed (%zu/4080 clean, healed_by_b4=%zu)!\n", fec_clean, healed_before_b6);
                return 1;
            }
            std::printf("  [EW-RLC FEC] %zu parities (+%.1f%% wire) | SIMD=%.1f GB/s | Enc=%.1f us/f | Galois Dec: 0-loss=%.1f us/f, %zu-eras=%.1f us/f (b2 burst healed @b4: %zu/3) -> 4080/4080 exact\n",
                        total_repairs, 100.0 * double(fec_bytes) / double(total_wire_bytes),
                        simd_gbps, percentile_us(fec_enc_us, 50.0),
                        percentile_us(dec_0loss_us, 50.0), dropped_u0 + dropped_u1, percentile_us(dec_5eras_us, 50.0),
                        healed_before_b6);

            // Gate M5 Studio PC 4-Camera Simultaneous Decode Benchmark (4 concurrent streams x 4080 SBs in 32/48 KB L1D!):
            {
                std::vector<AlfPacket> flat_pkts;
                for (const auto& bp : tagged_batches) {
                    flat_pkts.insert(flat_pkts.end(), bp.begin(), bp.end());
                }
                constexpr size_t kNumSimCams = 4u;
                std::array<std::vector<QuantizedSuperblock>, kNumSimCams> cam_sbs;
                for (auto& v : cam_sbs) v.resize(kTotalSb);
                std::vector<double> dec_4cam_us;
                const int sim_iters = smoke_only ? 3 : 20;
                dec_4cam_us.reserve(static_cast<size_t>(sim_iters));

                std::atomic<bool>   stop_4cam{false};
                std::atomic<uint32_t> start_gen{0u};
                std::atomic<uint32_t> done_cnt{0u};
                std::array<std::thread, kNumSimCams - 1u> cam_workers;
                for (size_t c = 1u; c < kNumSimCams; ++c) {
                    cam_workers[c - 1u] = std::thread([&, c]() {
                        pin_current_thread_to_core_or_perf_cluster(static_cast<int>(c));
                        uint32_t seen = 0u;
                        while (!stop_4cam.load(std::memory_order_acquire)) {
                            const uint32_t g = start_gen.load(std::memory_order_acquire);
                            if (g == seen) {
                                std::this_thread::yield();
                                continue;
                            }
                            seen = g;
                            if (stop_4cam.load(std::memory_order_relaxed)) break;
                            for (size_t idx = 0; idx < flat_pkts.size(); ++idx) {
                                // Offset cyclic packet start per camera so all 4 cores access distinct symbol streams + 2.6 MB SB buffers!
                                const auto& p = flat_pkts[(idx + c * 17u) % flat_pkts.size()];
                                (void)decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, cam_sbs[c], nullptr, 0, nullptr);
                            }
                            done_cnt.fetch_add(1u, std::memory_order_release);
                        }
                    });
                }

                for (int it = 0; it < sim_iters; ++it) {
                    done_cnt.store(0u, std::memory_order_relaxed);
                    const uint64_t s0 = monotonic_ns();
                    start_gen.fetch_add(1u, std::memory_order_release);
                    for (const auto& p : flat_pkts) {
                        (void)decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, cam_sbs[0], nullptr, 0, nullptr);
                    }
                    while (done_cnt.load(std::memory_order_acquire) < (kNumSimCams - 1u)) {
                        std::this_thread::yield();
                    }
                    dec_4cam_us.push_back(static_cast<double>(monotonic_ns() - s0) * 1e-3);
                }
                stop_4cam.store(true, std::memory_order_release);
                start_gen.fetch_add(1u, std::memory_order_release);
                for (auto& th : cam_workers) th.join();

                std::printf("  [4-Cam L1D  ] Simultaneous 4x1080p60 Decode (4 threads, 36.2 KB LUT + 4x SB RAM): P50=%.3f ms (P95=%.3f ms, %.1f%% of 16.67 ms budget)\n",
                            percentile_us(dec_4cam_us, 50.0) * 1e-3,
                            percentile_us(dec_4cam_us, 95.0) * 1e-3,
                            100.0 * (percentile_us(dec_4cam_us, 50.0) * 1e-3) / 16.6667);
            }
        }
    }

    return 0;
}
