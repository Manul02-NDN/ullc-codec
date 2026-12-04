# ULLC — Ultra-Low-Latency Video Codec & Cross-Layer Wireless Transport (`v12.1`)

Autonomous C++20 library (`libullc`), GPU compute microbenchmarks (`bench_gpu/`, Vulkan + Metal), hardware capture/replay metrology (`lab/`), and normative specification (`spec/ULLC_codec_architecture.md`) for sub-frame wireless live production at 1080p60 / 4K60.

## Repository Layout

```text
ullc-codec/
├── CMakeLists.txt                       # Options: ULLC_BUILD_TESTS, ULLC_BUILD_LAB, ULLC_BUILD_GPU_BENCH
├── scripts/
│   └── check_no_fp.sh                   # CI gate: forbids FP mnemonics in normative decoder object files
├── spec/
│   └── ULLC_codec_architecture.md       # Normative architecture & experimental specification (v12.1)
├── bench_gpu/
│   ├── shaders/                         # 32x16 superblock OBMC + FDCT + 16-lane 6-point R(Δ) probe (GLSL & Metal)
│   └── host/                            # Native Apple Metal 4080-workgroup microbenchmark & smoke test
├── lab/                                 # Gate M1 raw 1080p60 capture + RT-paced ASIC replay harness
└── libullc/
    ├── include/ullc/                    # Public C/C++20 headers (types, normative modules, delta_solver)
    ├── src/normative/                   # Strictly int-only (-fno-fast-math -ffp-contract=off): edct8x8, dequant, slot_bank
    ├── src/encoder/                     # CPU <5 us log-log Δ* solver & adaptive 6-point Δ_probe grid
    └── tests/                           # Deterministic normative & rate-control unit tests
```

## Quick Build & Verification

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./scripts/check_no_fp.sh build/CMakeFiles/ullc_normative.dir
```
