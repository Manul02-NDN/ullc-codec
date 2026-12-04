#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ullc/delta_solver.hpp"
#include "ullc/types.hpp"

namespace {

struct alignas(16) ProbeParamsMetalHost {
    uint32_t dims[4];                // sb_cols, sb_rows, bit_depth, 0
    uint32_t inv_delta_y_q16[6][4];  // [p][lay], .w = DC 0.75 * d_Y
    uint32_t delta_y_q4[6][4];       // [p][lay], .w = DC 0.75 * d_Y
    uint32_t inv_delta_uv_q16[6][4]; // [p][lay] {1.35, 1.55, 1.80} * d_Y
    uint32_t delta_uv_q4[6][4];      // [p][lay]
    uint32_t xi_theta_q16[4];        // xi_L0, xi_L1, xi_L2, theta_q16 (2621u == 0.04)
    float    lambda_fdct_y[8];       // [0..5] active
    float    lambda_fdct_uv[8];      // [0..5] active
    uint32_t scale_hdr_q8[64];       // >= 512u
};

uint64_t monotonic_ns() noexcept {
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    return (mach_absolute_time() * tb.numer) / tb.denom;
}

double percentile_us(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(
        v.size() - 1u,
        static_cast<size_t>(std::llround((p / 100.0) * static_cast<double>(v.size() - 1u))));
    return v[idx];
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool smoke_only = false;
        std::string shader_path = ULLC_METAL_SHADER_PATH;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--smoke") == 0) {
                smoke_only = true;
            } else if (std::strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
                shader_path = argv[++i];
            }
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::printf("[SKIP] No Metal GPU device available on this host.\n");
            return 0;
        }

        NSError* err = nil;
        NSString* ns_path = [NSString stringWithUTF8String:shader_path.c_str()];
        NSString* src = [NSString stringWithContentsOfFile:ns_path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "[FAIL] Cannot read Metal shader '%s': %s\n",
                         shader_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[FAIL] Metal shader compile failed:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:@"obmc_fdct_probe_32x16"];
        if (!fn) {
            std::fprintf(stderr, "[FAIL] Kernel 'obmc_fdct_probe_32x16' not found in library.\n");
            return 1;
        }

        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "[FAIL] Pipeline state creation failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }

        std::printf("[Metal] Device: %s | simdWidth=%lu | maxThreadsPerTG=%lu\n",
                    [[device name] UTF8String],
                    static_cast<unsigned long>(pso.threadExecutionWidth),
                    static_cast<unsigned long>(pso.maxTotalThreadsPerThreadgroup));

        constexpr uint32_t kSbCols = 1920u / 32u; // 60
        constexpr uint32_t kSbRows = 1088u / 16u; // 68
        constexpr uint32_t kTotalSb = kSbCols * kSbRows; // 4080
        constexpr size_t   kTotalCoeffs = static_cast<size_t>(kTotalSb) * 768u; // 3,133,440 (6.27 MB)

        id<MTLBuffer> buf_in    = [device newBufferWithLength:kTotalCoeffs * sizeof(int16_t)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out   = [device newBufferWithLength:kTotalCoeffs * sizeof(int16_t)
                                                      options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_probe = [device newBufferWithLength:6u * sizeof(uint32_t)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_param = [device newBufferWithLength:sizeof(ProbeParamsMetalHost)
                                                      options:MTLResourceStorageModeShared];

        auto* in_ptr = static_cast<int16_t*>([buf_in contents]);
        for (size_t i = 0; i < kTotalCoeffs; ++i) {
            const uint32_t grp = static_cast<uint32_t>((i % 768u) >> 5u);
            const int32_t amp = (grp < 3u) ? 950 : ((grp < 12u) ? 260 : 85);
            const int32_t raw = static_cast<int32_t>((i * 1103515245u + 12345u) >> 16u) % (2 * amp + 1) - amp;
            in_ptr[i] = static_cast<int16_t>(raw);
        }

        const auto grid_q4 = ullc::build_delta_probe_grid_q4(192u, 16u, 768u);
        auto* params = static_cast<ProbeParamsMetalHost*>([buf_param contents]);
        std::memset(params, 0, sizeof(ProbeParamsMetalHost));
        params->dims[0] = kSbCols;
        params->dims[1] = kSbRows;
        params->dims[2] = 8u;
        params->xi_theta_q16[0] = 17039u; // 0.26 in Q16 (v12.2 L0 inter deadzone)
        params->xi_theta_q16[1] = 14418u; // 0.22 in Q16 (v12.2 L1 inter deadzone)
        params->xi_theta_q16[2] = 12452u; // 0.19 in Q16 (v12.2 L2 inter deadzone)
        params->xi_theta_q16[3] = ullc::kDefaultCentroidThetaQ16; // 2621u == 0.04 Laplacian MMSE centroid

        static constexpr double kYMul[3]  = {0.85, 1.00, 1.20};
        static constexpr double kUvMul[3] = {1.35, 1.55, 1.80};
        for (size_t p = 0; p < ullc::kProbeCount; ++p) {
            const double d_real = static_cast<double>(grid_q4[p]) / 16.0;
            for (size_t lay = 0; lay < 3u; ++lay) {
                const uint32_t dy_q4  = static_cast<uint32_t>(std::max(16.0, std::round(d_real * kYMul[lay]  * 16.0)));
                const uint32_t duv_q4 = static_cast<uint32_t>(std::max(16.0, std::round(d_real * kUvMul[lay] * 16.0)));
                params->delta_y_q4[p][lay]       = dy_q4;
                params->inv_delta_y_q16[p][lay]  = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(dy_q4))));
                params->delta_uv_q4[p][lay]      = duv_q4;
                params->inv_delta_uv_q16[p][lay] = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(duv_q4))));
            }
            const uint32_t dc_q4 = static_cast<uint32_t>(std::max(16.0, std::round(d_real * 0.75 * 16.0)));
            params->delta_y_q4[p][3]      = dc_q4;
            params->inv_delta_y_q16[p][3] = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(dc_q4))));

            params->lambda_fdct_y[p]  = static_cast<float>(0.085 * 1024.0 * d_real * d_real);
            params->lambda_fdct_uv[p] = static_cast<float>(0.085 * 1024.0 * (1.55 * d_real) * (1.55 * d_real));
        }
        for (uint32_t s = 0; s < 64u; ++s) {
            params->scale_hdr_q8[s] = (7u << 8u); // 1-bit all_zero=0 + 6-bit scale
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        const int warmup_iters = smoke_only ? 2 : 30;
        const int bench_iters  = smoke_only ? 6 : 90;

        auto run_pass = [&](int iters, bool paced_60fps, std::vector<double>& gpu_us, std::vector<double>& cpu_us) {
            gpu_us.clear();
            cpu_us.clear();
            gpu_us.reserve(static_cast<size_t>(iters));
            cpu_us.reserve(static_cast<size_t>(iters));

            for (int it = 0; it < iters; ++it) {
                if (paced_60fps) {
                    std::this_thread::sleep_for(std::chrono::microseconds(16667));
                }
                auto* probe_ptr = static_cast<uint32_t*>([buf_probe contents]);
                std::memset(probe_ptr, 0, 6u * sizeof(uint32_t));

                const uint64_t t0 = monotonic_ns();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_in    offset:0 atIndex:0];
                [enc setBuffer:buf_out   offset:0 atIndex:1];
                [enc setBuffer:buf_probe offset:0 atIndex:2];
                [enc setBuffer:buf_param offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(kTotalSb, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const uint64_t t1 = monotonic_ns();

                const double g_us = (cb.GPUEndTime > cb.GPUStartTime)
                                        ? ((cb.GPUEndTime - cb.GPUStartTime) * 1e6)
                                        : (static_cast<double>(t1 - t0) * 1e-3);
                gpu_us.push_back(g_us);
                cpu_us.push_back(static_cast<double>(t1 - t0) * 1e-3);
            }
        };

        std::vector<double> gpu_us, cpu_us;
        run_pass(warmup_iters, false, gpu_us, cpu_us);
        run_pass(bench_iters, false, gpu_us, cpu_us);

        const auto* probe_ptr = static_cast<const uint32_t*>([buf_probe contents]);
        std::array<uint32_t, ullc::kProbeCount> measured_bits{};
        for (size_t p = 0; p < ullc::kProbeCount; ++p) {
            measured_bits[p] = probe_ptr[p];
        }

        // Validate monotone decreasing rate curve R(Δ_0) >= R(Δ_1) >= ... >= R(Δ_5) > 0
        if (measured_bits[5] == 0u || measured_bits[0] <= measured_bits[5]) {
            std::fprintf(stderr, "[FAIL] Non-monotone or zero probe curve: [%u, %u, %u, %u, %u, %u]\n",
                         measured_bits[0], measured_bits[1], measured_bits[2],
                         measured_bits[3], measured_bits[4], measured_bits[5]);
            return 1;
        }
        for (size_t p = 1; p < ullc::kProbeCount; ++p) {
            if (measured_bits[p] > measured_bits[p - 1]) {
                std::fprintf(stderr, "[FAIL] Probe curve increased at p=%zu (%u > %u)\n",
                             p, measured_bits[p], measured_bits[p - 1]);
                return 1;
            }
        }

        const uint64_t s0 = monotonic_ns();
        const uint16_t solved_q4 = ullc::solve_frame_delta_q4(grid_q4, measured_bits, 500'000u); // 30 Mbps @ 60 fps
        const double solve_ns = static_cast<double>(monotonic_ns() - s0);

        std::printf("[Probe 1080p] R(Δ) bits = [%u, %u, %u, %u, %u, %u] -> Δ*=%.2f (CPU solve %.2f us)\n",
                    measured_bits[0], measured_bits[1], measured_bits[2],
                    measured_bits[3], measured_bits[4], measured_bits[5],
                    static_cast<double>(solved_q4) / 16.0,
                    solve_ns * 1e-3);
        std::printf("[Peak  4080 WG] GPU kernel P50=%.1f us P95=%.1f us | CPU submit+fence P50=%.1f us P95=%.1f us\n",
                    percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                    percentile_us(cpu_us, 50.0), percentile_us(cpu_us, 95.0));

        if (!smoke_only) {
            run_pass(60, true, gpu_us, cpu_us);
            std::printf("[Paced 60 fps ] GPU kernel P50=%.1f us P95=%.1f us | CPU submit+fence P50=%.1f us P95=%.1f us\n",
                        percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                        percentile_us(cpu_us, 50.0), percentile_us(cpu_us, 95.0));
        }
        return 0;
    }
}
