#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "probe_host_common.hpp"

namespace {

uint64_t monotonic_ns() noexcept {
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    return (mach_absolute_time() * tb.numer) / tb.denom;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        using namespace ullc::bench;
        bool smoke_only     = false;
        bool compare_atomic = false;
        int  sustained_sec  = 0;
        std::string shader_path = ULLC_METAL_SHADER_PATH;
        std::string res_bin_path;

        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--smoke") == 0) {
                smoke_only = true;
            } else if (std::strcmp(argv[i], "--compare-atomic") == 0) {
                compare_atomic = true;
            } else if (std::strcmp(argv[i], "--sustained-sec") == 0 && i + 1 < argc) {
                sustained_sec = std::max(0, std::atoi(argv[++i]));
            } else if (std::strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
                shader_path = argv[++i];
            } else if (std::strcmp(argv[i], "--residual-bin") == 0 && i + 1 < argc) {
                res_bin_path = argv[++i];
            }
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) {
            // Intel macOS VMs expose an "Apple Paravirtual device" (simdWidth=16): its timing curve is meaningless.
            std::printf("[SKIP] No Apple7+ Metal GPU on this host (%s).\n", device ? device.name.UTF8String : "none");
            return 0;
        }

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path.c_str()]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "[FAIL] Cannot read Metal shader '%s'\n", shader_path.c_str());
            return 1;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[FAIL] Metal compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"obmc_fdct_probe_32x16"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return 1;

        std::printf("[Metal] Device: %s | simdWidth=%lu | maxThreadsPerTG=%lu\n",
                    [[device name] UTF8String],
                    static_cast<unsigned long>(pso.threadExecutionWidth),
                    static_cast<unsigned long>(pso.maxTotalThreadsPerThreadgroup));

        id<MTLBuffer> buf_in      = [device newBufferWithLength:kTotalCoeffs * sizeof(int16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out     = [device newBufferWithLength:kTotalCoeffs * sizeof(int16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_priv_pr = [device newBufferWithLength:kProbeBufWords * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_read_pr = [device newBufferWithLength:kProbeBufWords * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_param   = [device newBufferWithLength:sizeof(ProbeParamsHost) options:MTLResourceStorageModeShared];

        auto* in_ptr = static_cast<int16_t*>([buf_in contents]);
        bool loaded_real = false;
        if (!res_bin_path.empty()) {
            loaded_real = load_spatial_residual_bin(res_bin_path, in_ptr);
            if (!loaded_real) {
                std::fprintf(stderr, "[FAIL] Cannot load residual binary '%s'\n", res_bin_path.c_str());
                return 1;
            }
            std::printf("[Input] Loaded REAL 1080p camera OBMC spatial residual: %s\n", res_bin_path.c_str());
        } else {
            build_natural_ar1_spatial_residual(in_ptr);
            std::printf("[Input] Generated natural 2D AR(1)+Laplacian 1080p spatial residual\n");
        }

        const auto grid_q4 = ullc::build_delta_probe_grid_q4(/*prev=9.625px*/154u, 16u, 768u);
        auto* params = static_cast<ProbeParamsHost*>([buf_param contents]);
        id<MTLCommandQueue> queue = [device newCommandQueue];

        auto run_mode = [&](bool private_32stripe, uint32_t sub_shift, int iters, bool paced_60fps,
                            std::vector<double>& gpu_us, std::vector<double>& fence_us) {
            const uint32_t dims_w = (private_32stripe ? 31u : 0u) | (sub_shift << 8u);
            fill_probe_params(*params, grid_q4, dims_w);
            gpu_us.clear();
            fence_us.clear();
            gpu_us.reserve(static_cast<size_t>(iters));
            fence_us.reserve(static_cast<size_t>(iters));

            const auto start_tp = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                if (paced_60fps && it > 0) {
                    std::this_thread::sleep_until(start_tp + std::chrono::microseconds(16667LL * it));
                }
                if (!private_32stripe) {
                    std::memset([buf_read_pr contents], 0, 16u * sizeof(uint32_t));
                }
                const uint64_t t0 = monotonic_ns();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (private_32stripe) {
                    id<MTLBlitCommandEncoder> blit0 = [cb blitCommandEncoder];
                    [blit0 fillBuffer:buf_priv_pr range:NSMakeRange(0, kProbeBufWords * sizeof(uint32_t)) value:0];
                    [blit0 endEncoding];
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_in offset:0 atIndex:0];
                [enc setBuffer:buf_out offset:0 atIndex:1];
                [enc setBuffer:(private_32stripe ? buf_priv_pr : buf_read_pr) offset:0 atIndex:2];
                [enc setBuffer:buf_param offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(kTotalSb, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                if (private_32stripe) {
                    id<MTLBlitCommandEncoder> blit1 = [cb blitCommandEncoder];
                    [blit1 copyFromBuffer:buf_priv_pr sourceOffset:0 toBuffer:buf_read_pr destinationOffset:0 size:kProbeBufWords * sizeof(uint32_t)];
                    [blit1 endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
                const uint64_t t1 = monotonic_ns();

                const double wall_u = static_cast<double>(t1 - t0) * 1e-3;
                const double g_u = (cb.GPUEndTime > cb.GPUStartTime) ? ((cb.GPUEndTime - cb.GPUStartTime) * 1e6) : wall_u;
                gpu_us.push_back(g_u);
                fence_us.push_back(std::max(0.0, wall_u - g_u));
            }
        };

        std::vector<double> gpu_us, fence_us;
        if (compare_atomic) {
            run_mode(false, 0u, 15, false, gpu_us, fence_us);
            run_mode(false, 0u, 60, false, gpu_us, fence_us);
            std::printf("[1/1 4080WG 1-Line Shr] GPU P50=%.1f us P95=%.1f us | Fence overhead P95=%.1f us\n",
                        percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0), percentile_us(fence_us, 95.0));
            run_mode(true, 0u, 60, false, gpu_us, fence_us);
            std::printf("[1/1 4080WG 32-Strp   ] GPU P50=%.1f us P95=%.1f us | Fence overhead P95=%.1f us\n",
                        percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0), percentile_us(fence_us, 95.0));
        }

        const uint32_t active_sub_shift = smoke_only ? 0u : 3u;
        run_mode(true, active_sub_shift, smoke_only ? 2 : 25, false, gpu_us, fence_us);
        run_mode(true, active_sub_shift, smoke_only ? 6 : 90, false, gpu_us, fence_us);

        // 1) Verify bit-exact GPU vs CPU 2D E-DCT!
        const int max_edct_err = verify_gpu_edct_bit_exact(in_ptr, static_cast<const int16_t*>([buf_out contents]), 512u);
        if (max_edct_err != 0) {
            std::fprintf(stderr, "[FAIL] GPU vs CPU forward_edct8x8 mismatch: max_abs_diff=%d\n", max_edct_err);
            return 1;
        }

        std::array<uint32_t, ullc::kProbeCount> measured_bits{};
        reduce_probe_stripes(static_cast<const uint32_t*>([buf_read_pr contents]), kProbeStripes, measured_bits);

        if (measured_bits[5] == 0u || measured_bits[0] <= measured_bits[5]) {
            std::fprintf(stderr, "[FAIL] Non-monotone probe curve\n");
            return 1;
        }
        for (size_t p = 1; p < ullc::kProbeCount; ++p) {
            if (measured_bits[p] > measured_bits[p - 1]) return 1;
        }

        const uint64_t s0 = monotonic_ns();
        const uint16_t solved_30m_q4 = ullc::solve_frame_delta_q4(grid_q4, measured_bits, 410'000u);
        const double solve_us = static_cast<double>(monotonic_ns() - s0) * 1e-3;

        std::printf("[Verify E-DCT ] GPU vs CPU normative forward_edct8x8 max_abs_diff = %d LSB (BIT-EXACT)\n", max_edct_err);
        std::printf("[Grid Δ_px    ] [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]\n",
                    grid_q4[0]/16.0, grid_q4[1]/16.0, grid_q4[2]/16.0, grid_q4[3]/16.0, grid_q4[4]/16.0, grid_q4[5]/16.0);
        std::printf("[Probe 1080p  ] R(Δ) bits = [%u, %u, %u, %u, %u, %u] -> Δ*(30M)=%.2f px (CPU solve %.2f us)\n",
                    measured_bits[0], measured_bits[1], measured_bits[2],
                    measured_bits[3], measured_bits[4], measured_bits[5],
                    solved_30m_q4 / 16.0, solve_us);
        std::printf("[Peak 32-Strp ] GPU kernel P50=%.1f us P95=%.1f us | Submit+fence overhead P50=%.1f us P95=%.1f us\n",
                    percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                    percentile_us(fence_us, 50.0), percentile_us(fence_us, 95.0));

        // Verify exact R_fact(Δ*) interpolation accuracy at 20 / 30 / 45 / 65 Mbps!
        if (!smoke_only) {
            const std::array<uint32_t, 4> targets = {970'000u, 650'000u, 410'000u, 250'000u};
            const char* labels[4] = {"65M", "45M", "30M", "20M"};
            std::array<uint16_t, 6> verify_grid{};
            for (size_t i = 0; i < 4; ++i) verify_grid[i] = ullc::solve_frame_delta_q4(grid_q4, measured_bits, targets[i]);
            verify_grid[4] = verify_grid[3];
            verify_grid[5] = verify_grid[3];
            fill_probe_params(*params, verify_grid, 31u);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> b0 = [cb blitCommandEncoder];
            [b0 fillBuffer:buf_priv_pr range:NSMakeRange(0, kProbeBufWords * sizeof(uint32_t)) value:0];
            [b0 endEncoding];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_in offset:0 atIndex:0];
            [enc setBuffer:buf_out offset:0 atIndex:1];
            [enc setBuffer:buf_priv_pr offset:0 atIndex:2];
            [enc setBuffer:buf_param offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kTotalSb, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> b1 = [cb blitCommandEncoder];
            [b1 copyFromBuffer:buf_priv_pr sourceOffset:0 toBuffer:buf_read_pr destinationOffset:0 size:kProbeBufWords * sizeof(uint32_t)];
            [b1 endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::array<uint32_t, 6> fact_bits{};
            reduce_probe_stripes(static_cast<const uint32_t*>([buf_read_pr contents]), kProbeStripes, fact_bits);
            std::printf("[Budget Acc 4080-WG GT]");
            for (int i = 3; i >= 0; --i) {
                const double err_pct = 100.0 * std::abs(double(fact_bits[static_cast<size_t>(i)]) - double(targets[static_cast<size_t>(i)]))
                                             / double(targets[static_cast<size_t>(i)]);
                std::printf(" %s: Δ*=%.2f R_fact=%u (err=%.2f%%) |",
                            labels[i], verify_grid[static_cast<size_t>(i)] / 16.0, fact_bits[static_cast<size_t>(i)], err_pct);
            }
            std::printf("\n");

            const int paced_iters = (sustained_sec > 0) ? (sustained_sec * 60) : 60;
            run_mode(true, active_sub_shift, paced_iters, true, gpu_us, fence_us);
            std::printf("[Paced 60 fps ] (%d frames) GPU kernel P50=%.1f us P95=%.1f us | Fence overhead P50=%.1f us P95=%.1f us\n",
                        paced_iters, percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                        percentile_us(fence_us, 50.0), percentile_us(fence_us, 95.0));
        }
        return 0;
    }
}
