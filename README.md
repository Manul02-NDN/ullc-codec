# ULLC — Ultra-Low-Latency Video Codec & Cross-Layer Wireless Transport (`v12.2`)

Autonomous C++20 library (`libullc`), GPU compute microbenchmarks (`bench_gpu/`, Vulkan + Metal), hardware capture/replay metrology (`lab/`), and normative specification (`spec/ULLC_codec_architecture.md`) for sub-frame wireless live production at 1080p60 / 4K60.

## Repository Layout

```text
ullc-codec/
├── CMakeLists.txt                       # Options: ULLC_BUILD_TESTS, ULLC_BUILD_LAB, ULLC_BUILD_GPU_BENCH
├── scripts/
│   ├── check_no_fp.sh                   # CI gate: forbids FP mnemonics in all 6 normative .o files
│   ├── run_vulkan_m2_android.sh         # Cross-compiles & runs ARM64 Vulkan 1.1 Gate M2 probe via ADB
│   ├── run_rans4_m3_android.sh          # Cross-compiles & runs ARM64 NEON Gate M3 65 Mbps rANS+ALF via ADB
│   └── run_burst_probe_m4_android.sh    # Runs Gate M4 live Wi-Fi DSCP/A-MPDU/AWDL Burst Probe (Phone -> PC)
├── spec/
│   └── ULLC_codec_architecture.md       # Normative architecture & Gate M1/M2/M3/M4 specification (v12.2)
├── bench_gpu/
│   ├── shaders/                         # Pyr4(±64px), FineME, bit-exact ExactOBMC(T17), E-DCT, dual probe, t_q[0] & recon
│   └── host/                            # Metal/Vulkan Gate M2 & NEON Gate M3 (SoA U0/U1/U2 B=8 rANS4 + ALF) benchmarks
├── lab/                                 # Gate M1 raw capture/replay + Gate M4 4-socket Burst Probe (Topology A / B)
└── libullc/
    ├── include/ullc/                    # Public C++20 headers (types, rans4, tx_pacer, delta_solver, ois_observer, isp_ignition)
    ├── src/normative/                   # Int-only (-fno-fast-math -ffp-contract=off): edct8x8, dequant, slot_bank, interp_obmc, deblock8x8, rans4
    ├── src/encoder/                     # Dual-probe anti-inflation Δ* solver + 30f hysteresis, 4-DOF OIS & H5 whip gate
    └── tests/                           # Deterministic normative T01..T19 (T08/T09, T14..T19 OBMC shear, dual Δ*, ProFEC CS4)
```

## Quick Build & Verification

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./scripts/check_no_fp.sh build/CMakeFiles/ullc_normative.dir
```
