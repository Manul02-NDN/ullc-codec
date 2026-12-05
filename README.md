# ULLC — Ultra-Low-Latency Video Codec & Cross-Layer Wireless Transport (`v12.2`)

Autonomous C++20 library (`libullc`), GPU compute microbenchmarks (`bench_gpu/`, Vulkan + Metal), hardware capture/replay metrology (`lab/`), and normative specification (`spec/ULLC_codec_architecture.md`) for sub-frame wireless live production at 1080p60 / 4K60.

## Repository Layout

```text
ullc-codec/
├── CMakeLists.txt                       # Options: ULLC_BUILD_TESTS, ULLC_BUILD_LAB, ULLC_BUILD_GPU_BENCH
├── scripts/
│   ├── check_no_fp.sh                   # CI gate: forbids FP mnemonics in all 7 normative .o files
│   ├── run_vulkan_m2_android.sh         # Cross-compiles & runs ARM64 Vulkan 1.1 Gate M2 probe via ADB
│   ├── run_rans4_m3_android.sh          # Cross-compiles & runs ARM64 NEON Gate M3 65 Mbps rANS+ALF+EW-RLC via ADB
│   └── run_burst_probe_m4_android.sh    # Runs Gate M4 live Wi-Fi DSCP/A-MPDU/AWDL Burst Probe (Phone -> PC)
├── spec/
│   └── ULLC_codec_architecture.md       # Normative architecture & Gate M1/M2/M3/M4 specification (v12.2)
├── bench_gpu/
│   ├── shaders/                         # Wave-polymorphic (Mali 16w + Adreno 64w) Pyr4, FineME, ExactOBMC(T17), E-DCT, probe
│   └── host/                            # Metal/Vulkan Gate M2 & NEON/SSSE3 Gate M3/M4 (SoA rANS4 + O(e) Cauchy EW-RLC)
├── lab/                                 # Gate M1 capture/replay + Gate M4 ConnectedDscpTransport & OneWayDelayEnvelope (T24)
└── libullc/
    ├── include/ullc/                    # Public C++20 headers (types, rans4, gf256_ew_rlc, udp_transport, tx_pacer, ...)
    ├── src/normative/                   # Int-only (-fno-fast-math -ffp-contract=off): edct8x8..rans4 + gf256_ew_rlc (7/7)
    ├── src/encoder/                     # Dual-probe anti-inflation Δ* solver + 30f hysteresis, 4-DOF OIS & H5 whip gate
    └── tests/                           # Deterministic normative T01..T24 (ARM64 == x86_64 bit-exact, >192 FEC rollover, OWD)
```

## Quick Build & Verification

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./scripts/check_no_fp.sh build/CMakeFiles/ullc_normative.dir
```
