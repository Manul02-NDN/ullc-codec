#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ullc/ios_live_tx.hpp"
#include "ullc/metal_encoder.hpp"

#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
    const char* pair_bin_path   = nullptr;
    const char* shader_override = nullptr;
    bool require_real_combo     = false;
    bool full_selftest          = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pair-bin") == 0 && i + 1 < argc) {
            pair_bin_path = argv[++i];
        } else if (std::strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
            shader_override = argv[++i];
        } else if (std::strcmp(argv[i], "--require-real-combo") == 0) {
            require_real_combo = true;
        } else if (std::strcmp(argv[i], "--full-selftest") == 0) {
            full_selftest = true;
        }
    }

    // The v12.2 Metal encoder targets Apple GPUs >= Apple7 (M1 / A14+: 32-wide simdgroups, simd_shuffle_xor lanes).
    // Hosted Intel macOS runners expose either no device or an "Apple Paravirtual device" (simdWidth=16, no Apple7):
    // report SKIP (ctest code 77) there; T30/T34 parity is enforced on Apple silicon Macs and the iPhone selftest.
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            std::printf("[SKIP] T30/T34: Metal device '%s' lacks MTLGPUFamilyApple7.\n",
                        dev ? dev.name.UTF8String : "none");
            return 77;
        }
    }

    if (full_selftest) {
        std::string report;
        const bool ok = ullc::run_ios_m6_on_device_selftest(pair_bin_path, report);
        std::printf("%s", report.c_str());
        if (!ok) return 1;
        if (require_real_combo && report.find("real_combo_a15=1") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] T30: --require-real-combo set, but pair_combo_a15.bin was not loaded.\n");
            return 2;
        }
        return 0;
    }

    const auto rep = ullc::run_silicon_test_t30(pair_bin_path, shader_override);
    std::printf("%s\n", rep.summary_text.c_str());
    if (!rep.passed) return 1;
    if (require_real_combo && !rep.used_real_combo_a15) {
        std::fprintf(stderr, "[FAIL] T30: --require-real-combo set, but pair_combo_a15.bin was not loaded.\n");
        return 2;
    }
    return 0;
}
