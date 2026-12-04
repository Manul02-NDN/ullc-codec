# ULLC — Ultra-Low-Latency Video Codec & Cross-Layer Wireless Transport (`v12.2`)

Autonomous C++20 library (`libullc`), GPU compute microbenchmarks (`bench_gpu/`, Vulkan + Metal), hardware capture/replay metrology (`lab/`), and normative specification (`spec/ULLC_codec_architecture.md`) for sub-frame wireless live production at 1080p60 / 4K60.

## Repository Layout

```text
ullc-codec/
├── CMakeLists.txt                       # Options: ULLC_BUILD_TESTS, ULLC_BUILD_LAB, ULLC_BUILD_GPU_BENCH
├── scripts/
│   ├── check_no_fp.sh                   # CI gate: forbids FP mnemonics in all normative decoder .o files
│   └── run_vulkan_m2_android.sh         # Cross-compiles & runs ARM64 Vulkan 1.1 Gate M2 probe via ADB
├── spec/
│   └── ULLC_codec_architecture.md       # Normative architecture & Gate M1/M2 specification (v12.2)
├── bench_gpu/
│   ├── shaders/                         # 32x16 superblock OBMC + FDCT + 16-lane 6-point R(Δ) probe (GLSL, SPIR-V & Metal)
│   └── host/                            # Standalone Metal (macOS) & Vulkan 1.1 (Android/Linux) 4080-WG microbenchmarks
├── lab/                                 # Gate M1 raw 1080p60 capture + RT-paced ASIC replay harness
└── libullc/
    ├── include/ullc/                    # Public C++20 headers (types, delta_solver, ois_observer)
    ├── src/normative/                   # Int-only (-fno-fast-math -ffp-contract=off): edct8x8, dequant, slot_bank, interp_obmc, deblock8x8
    ├── src/encoder/                     # CPU <5 us log-log Δ* solver, 4-DOF Virtual OIS Observer & H5 whip gate
    └── tests/                           # Deterministic normative, OIS observer & T08 blackout isolation tests
```

## Quick Build & Verification

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./scripts/check_no_fp.sh build/CMakeFiles/ullc_normative.dir
```
