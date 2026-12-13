# ULLC Video Codec & Cross-Layer Wireless Transport — Architecture Specification (`v12.2`)

> **Status:** `v12.2` + Gates M1, M2, M3, M4, Gate M5 Studio Windows x64 , Gate M6 Apple Metal iOS Live TX, Gate M6.1 Multi-Process Hardening & Gate M6.2 A15 Clock Metrology / GPU `Δ*` Verified (`Tensor G3`, `Apple A15`, `Apple M1 Pro`, `Samsung Galaxy S21 / Exynos 2100`, `Google Pixel 3 / Snapdragon 845`, `AMD Ryzen 7 7700 / Realtek 2.5GbE / MSVC 19.44`); Annotated Tag `v12.2-spec` Preserved at Gate M1 Baseline  
> **Target Operating Point:** 1080p60 / 4K60 live multi-camera wireless production over Wi-Fi 5/6/6E (`20–75 Mbit/s`), sub-frame end-to-end codec + transport latency (`3.2–4.7 ms` transmitter critical path on `Exynos 2100`; `3.69 ms` P50 / `6.79 ms` P99 live over-the-air frame delivery under 2-camera contention), zero I-frame congestion spikes, bit-exact cross-ISA & cross-GPU slot reconstruction (`ARM64` $\leftrightarrow$ `x86_64`, `Mali-G78` $\leftrightarrow$ `Adreno 630`).

---

## 1. Design Principles & Architectural Overview

1. **Full-Frame RAM Capture Model + Sub-Frame Batch Streaming:**
   Mobile ISP pipelines (`Camera2` on Android, `AVCaptureVideoDataOutput` on iOS) deliver completed frames into system memory (`t_in`), whereas hardware H.264/HEVC encoders (`AMediaCodec`, `VideoToolbox`) emit a single callback only after the entire frame finishes ASIC encoding (`t_enc_hw`). ULLC performs a fast full-frame GPU front-end pass (`IMU-GMC + ME + 14-bit OBMC + 8x8 E-DCT + 6-point exact R(Δ) probe`), solves a single frame-wide step size $\Delta^*$ on CPU in `< 5 µs`, and immediately pipelines per-batch quantization, 4-way SIMD rANS packetization (`B = 8..12` horizontal superblock batches), paced UDP transmission (`~2 ms` spacing), and desktop GPU reconstruction.
2. **Equal Lagrangian Slope Across Batches (`v12`):**
   Replacing lagged heuristic batch weights $w_b(t-1)$ with a single frame-wide quantizer scale $\Delta^*$ derived from exact current-frame probe bits enforces equal Pareto slope $\lambda \propto \Delta^2$ across all spatial batches, eliminates 2-frame anti-phase oscillations, and closes event-frame quality drops.
3. **Strict Normative Integer Determinism (§9):**
   All decoder-normative operations (`edct8x8`, `dequant`, `interp_obmc`, `deblock8x8`, `rans4`, and the 5-slot reference state machine) execute strictly in bounded fixed-point integer arithmetic (`-fno-fast-math -ffp-contract=off`, verified in CI via disassembly gate `scripts/check_no_fp.sh`) so phone encoder reconstruction and studio PC decoder slots match bit-for-bit (`64-bit FNV-1a` slot hashes). Floating-point arithmetic is permitted exclusively in encoder-only non-normative decisions (`Δ*` probe interpolation, RDO group-zeroing threshold, and the 4-DOF Virtual OIS Observer).

---

## 2. Gate M1 Empirical Hardware Baseline (`Tensor G3` vs `Apple A15` vs `ULLC v12.2`)

Empirical 1080p60 420f Full-Range capture + 60 fps real-time hardware replay across two opposing mobile SoC architectures established the physical justification for ULLC:

| Physical Dimension (`1080p60`) | Samsung MFC (`Pixel 8 Pro` / `Tensor G3`) | Apple AVE (`iPhone 13 mini` / `A15 LLRC`) | Architectural Advantage of `ULLC v12.2` |
|---|---|---|---|
| **P-frame latency (P50 / P95)** | `13.3–14.8 ms` / `21.0–25.1 ms` ($\rho \approx 0.81$, intra-frame CBR feedback throttles CTU wavefront by `1.65–2.50×`) | `9.0–9.8 ms` / `10.1–13.4 ms` (`Q = 0`; `17.1 ms` hidden buffer in Standard RT @ 20M) | Sub-frame batch pipeline (`~4.5–5.5 ms` first-batch TX without waiting for full-frame completion) |
| **Lindley queues & Wi-Fi bursts** | `20–28%` queued frames; double bursts up to **`422.8 KB` in `< 2.5 ms`** (`> 1.35 Gbit/s`) | `0` double bursts, `0` `FrameDropped` even on `169°/s` whip-pan | Smooth `~2 ms` paced batch injection with zero AP buffer overflow |
| **Keyframe (`IDR`) stall** | Pipeline stall **`28.0–44.5 ms`**, up to `295 KB` | Pipeline stall **`31.7–65.9 ms`** (up to 4 frame periods!) | **Zero IDR frames** (rolling wave refresh + independent 5-slot recovery) |
| **Bitrate dynamic range** | Scales linearly `20..65 Mbit/s` | Hard ASIC `QP_min` ceiling at **`34.7 Mbit/s` (HEVC)** / **`38.8 Mbit/s` (H.264)** | Scales linearly to `65–80 Mbit/s` studio mezzanine in `ON AIR` tally state |
| **Closed-Loop Compression (H1)** | Reference baseline (`0.00%` H.264 / `-30.25%` HEVC) | Uncorrupted `LLRC` reference (`SpeedPriority=0`) | **`-5.00%` BD-rate beating hardware H.264 CBR (`-6.49%` VBR, `-6.99%` structural)** on textured 1080p60 (`+28.42%` VBR / `+27.30%` structural vs HEVC) |

---

## 3. Five Frozen `ULLC v12.2` Architectural & Normative Invariants

### §3.1 Matched Laplacian MMSE Dequantizer, DC Boost, & Perceptual Chroma Scaling
1. **Unbiased MMSE Centroid (`theta_q16 = 2621`, $\theta \approx 0.04$):**
   Because inter-frame deadzone quantization $q = \lfloor |c|/\Delta + \xi \rfloor$ ($\xi = \{0.26, 0.22, 0.19\}$) shifts the `|q|=1` bin down to $[(1-\xi)\Delta,\, (2-\xi)\Delta)$, reconstruction uses the matched Laplacian conditional centroid $\hat{c} = \operatorname{round}((|q| + \theta)\Delta)$ with `kDefaultCentroidThetaQ16 = 2621` (`0.04`), eliminating `+31%` `q=1` overshoot ringing (`-14.73 pp` closed-loop BD-rate gain).
2. **Luma DC Boost & Perceptual Chroma Multipliers:**
   - Luma `(0,0)` DC in `L0`: $\Delta_{\text{DC}} = 0.75\,\Delta_Y$ (`kDcStepScaleQ8 = 192`), preventing flat-wall step banding on low-gradient studio backdrops.
   - Luma subband layers `{L0, L1, L2}`: $\{0.85,\, 1.00,\, 1.20\}\cdot\Delta_Y$.
   - Chroma `Cb/Cr` subband layers `{L0, L1, L2}`: $\{1.35,\, 1.55,\, 1.80\}\cdot\Delta_Y$ (`kChromaLayerScaleQ8 = {346, 397, 461}`), reducing chroma bit share to `5.1–7.3%` while keeping `Cb/Cr PSNR` at `45.2–48.3 dB`.

### §3.2 14-Bit `OBMC`, Wiener-Contractive 4-Tap Kernel, `gmc_identity`, & `sb_skip`
1. **Wiener-Contractive 4-Tap `1/16`-pel Kernel + 14-Bit Accumulation:**
   Normative motion compensation retains the strictly contractive 4-tap Catmull-Rom `1/16`-pel integer kernel (`[-4, 36, 36, -4]/64` at half-pel, $\max_\omega |G(\omega)| = 1.000$, 2D noise variance transfer $\eta_4 = 0.410$ vs `8-tap HEVC` $\eta_8 = 0.720$ and $|G|_{\max} = 1.016 > 1$, yielding `-12.24%` BD-rate advantage on real camera photon noise at `4×` lower GPU texel bandwidth). All 5 `OBMC` taps retain `Q6` filter precision (`[0..16320]`) and accumulate with `Q8` boundary weights into `Q14`, rounding once via `(acc + 8192) >> 14`.
2. **Normative `1-bit gmc_identity` & Conditional `1-bit sb_skip` (`ZeroMVD == 1`):**
   - When net batch corner displacement $< 0.10\text{ px}$ (verified on post-whip settled frames `k = 325..359` on iPhone 13 mini), `gmc_identity = 1` bypasses sub-pixel filtering for an exact integer pixel copy.
   - To eliminate unnecessary header tax on active textured pans (`ZeroMVD == 0`), `1-bit sb_skip` is coded **conditionally strictly inside `ZeroMVD == 1`**: when `ZeroMVD == 1` and all `24` `8×4` groups are zero, the superblock collapses to `sb_skip = 1` with **zero extra overhead bits** on `ZeroMVD == 0` superblocks.

### §3.3 Normative 2-Tap Integer `8×8` In-Loop Deblocking & Isolation Rules (`T08` / `T09`)
To eliminate `8×8` block-edge pseudo-gradients that trap `1/4-pel` ME into deadzone limit cycles (`-10.94 pp` closed-loop BD-rate gain), ULLC applies a strictly integer 2-tap `8×8` boundary filter (`d = clamp((9(q0 - p0) - 3(q1 - p1) + 8) >> 4, -tc, tc)` with integer-derived `beta = max(4, (delta_q4 * 22 + 128) >> 8)` and `tc = max(1, (delta_q4 * 5 + 128) >> 8)`) governed by **three mandatory isolation rules**:
1. **Deterministic Pass Order:** Vertical edges (`x = 8, 16, ..., W - 8`) execute **strictly before** horizontal edges (`y = 8, 16, ..., H - 8`).
2. **Batch Boundary Independence:** Horizontal filtering is **unconditionally disabled** on batch boundaries (`y % batch_height_px == 0`), preserving zero-wait per-batch decoding and display.
3. **Wave & Packet-Loss Isolation (`T08` + `T09` Gates):** Filtering is **unconditionally disabled (`d = 0`)** across the wave refresh line `y == eff_y_clean` and across or inside any genuinely lost superblock (`state == Dirty`; `T08`), while treating `Pending == CleanConfirmed` identically on encoder and decoder so prolonged `C(t)` feedback blackouts (`100` consecutive frames with `0` ACKs; `T09`) maintain **zero encoder–decoder reconstruction drift**.

### §3.4 Whole-Frame Anchor-Slot Stepping (`K = 8`) & Temporal `MVP(d)` Scaling
Every `K = 8` frames, one full reconstructed frame (`Δ_anchor = 0.82 · Δ*`) is frozen in dedicated slot `S_anchor` without partial block overwrites. Intermediate frames `t = t_a + 1 .. t_a + K - 1` evaluate direct single-hop gyro homography $H_s(t_a \to t)$ from `S_anchor` alongside `S_{t-1}` (used for newly uncovered borders and non-rigid motion), scaling spatial neighbor motion vector predictors by integer frame distance `scale_mvp_temporal_qpel(mv, d_cur, d_nbr)`.

### §3.5 Non-Normative Gradient-Gated `4-DOF` Virtual OIS Observer & `H5` Post-Whip Law
1. **`4-DOF` Rolling-Shutter Virtual OIS Observer (`ois_observer.cpp`):**
   On closed-OIS platforms (iOS `Sensor-Shift OIS`, physical travel `±35.5 px` = `±127 µm`), the encoder selects the **top-12 highest-gradient `32×32` interior patches** (rejecting flat walls) and fits a Huber-robust linear vertical trend $(\delta x_0 + \delta x_1 \tilde{y}_b,\; \delta y_0 + \delta y_1 \tilde{y}_b)$ folded directly into each batch homography $H_b$ (`0` extra bitstream bits), canceling both anti-phase OIS drift (`+0.20 dB`) and `~3.1 px` intra-frame rolling-shutter rebound skew (`+1.27 dB`).
2. **`H5` Post-Whip Anchor Delay (`WhipAnchorDelayGate`):**
   After fast camera whips ($|\boldsymbol{\omega}| \ge 100^\circ/\text{s}$), clean `S_anchor` locking is held off for **`15` frames (`250 ms` @ 60 fps)** after $|\boldsymbol{\omega}| < 25^\circ/\text{s}$ until mechanical `Sensor-Shift OIS` spring relaxation finishes.

---

## 4. Gate M2 Decoupled GPU Pipeline, Row-Stratified Latin Probe, & Power Architecture

### §4.1 GPR-Decoupled Two-Stage GPU Front-End (`1.225 × 10^6` Invariant Valhall Cycles)
On mobile ARM Valhall GPUs (`Mali-G78`, `Mali-G715`, `subgroupSize = 16`), fusing `8×8 E-DCT` shared-memory transpose (`3 KB` LDS) with the 6-point RDO/rANS probe in a single kernel caps warp occupancy via GPR pressure. ULLC decouples the front-end into two back-to-back compute dispatches separated by a single L2 barrier (`0` host roundtrips):
1. **Stage A (`edct_only.comp`, `4,080` WGs):** `< 20` GPRs/thread, bank-conflict-free `33`-word shared-memory stride, `0` TLS stack spills, bit-exact (`0 LSB` max diff) with `libullc::forward_edct8x8`.
2. **Stage B (`probe_only.comp`, `1,020` WGs `1/4` or `510` WGs `1/8`):** `0 KB` coefficient shared memory, reading warm L2 `CoeffOut` directly into `16`-lane subgroup clusters with monotonic deadzone early-exit and `32`-stripe `DEVICE_LOCAL` cache-line reduction (`< 2 µs` CPU log-log $\Delta^*$ solve).
- **Verified Silicon Speedup & Cross-Vendor Wave Polymorphism (`16`-Wide `Mali-G78` + `64`-Wide `Adreno 630`):** Peak GPU time on `Samsung Galaxy S21` (`Mali-G78`) dropped **`2.80×`** (`4.07 ms -> 1.456 ms` @ `858 MHz` for `1/4` probe; `1.161 ms` for `1/8` probe; `1.838 ms` @ `667 MHz`), executing an invariant **`1.225 × 10^6` GPU cycles (`±2%`)** across `130..858 MHz` (`50.9 s / 3,000` frames @ `60.00 fps` thermal drift `-0.41%`). Using portable 4-step `subgroupShuffleXor` `16`-lane cluster reductions (`cluster16_add/max`, avoiding `VK_SUBGROUP_FEATURE_CLUSTERED_BIT`), explicit `gl_LocalInvocationID.x >> 4u` sub-tile indexing, and strict `64`-lane wave convergence across shuffles, the exact same SPIR-V shaders execute **`0 LSB` bit-exact (`FNV-1a = 0x78067B6DBE047CCC`)** on `Google Pixel 3` (`Qualcomm Adreno 630`, `Vulkan 1.1.128`, `subgroupSize = 64`, **`30.0 s / 1,800` frames @ `60.00 fps` thermal drift `+0.13%`**).

### §4.2 Row-Stratified `15 × 68` Latin Grid + Temporal Phase Rotation (`(frame_id & 3)`)
To prevent `±18%` `30 Hz` $\Delta^*$ pumping when a `1–2` row horizontal forced-Intra refresh wave (`16–32 px` tall) or `100 Hz` lighting flicker band crosses even vs odd superblock rows, `probe_only` replaces naive `2×2` even-row checkerboard subsampling with an **exact row-stratified `15 × 68` Latin grid**:
- Every single superblock row `sby ∈ [0..67]` samples **exactly `15` of `60` superblocks (`25.000%`)** via `sbx = col_cell * 4 + ((row_perm + (frame_id & 3)) & 3)` with `row_perm = ((sby & 1) << 1) ^ ((sby >> 1) & 1)`.
- **Verified on `Galaxy S21` (`k = 180` real camera residual + `1`-row forced-Intra wave):** Rate estimation error is **`-0.07%` (`Δ* = 10.25 px`)** on even row `20` vs **`-0.05%` (`Δ* = 10.19 px`)** on odd row `21` (`0.02%` inter-row spread!), and full-frame budget accuracy across `20..65 Mbit/s` is **`0.06% – 1.67%`**.

### §4.3 Optimistic Post-`Δ*` GPU Burst, Adaptive `P10` Pre-Ignition (`T13`), & Cycle Tachometer
1. **Single Post-`Δ*` Burst + Optimistic Tail Slot Reconstruction (`T09`, Off Network Critical Path):**
   Because wireless receiver acknowledgments `C(t)` return `3–6 ms` later, waiting for `C(t)` before reconstructing the reference slot would inject `~0.66–0.85 ms` directly onto the critical path of frame `t + 1`. Instead, post-`Δ*` GPU work executes as **one continuous burst**:
   - Quantize `batch 0` (`540` WGs = **`0.049 Mcycles`**: **`57 µs` @ `858 MHz` / `73 µs` @ `667 MHz`**) $\to$ signal Timeline Semaphore #1 so CPU NEON `rans4` starts immediately!
   - Immediately execute `slot_recon_deblock.comp` (`4,080` WGs = **`0.569 Mcycles`**: **`0.66 ms` @ `858 MHz` / `0.85 ms` @ `667 MHz`**) in parallel with CPU `rans4` & Wi-Fi transmission, optimistically reconstructing the full slot (`Pending == CleanConfirmed` per `T09`), and then release the GPU into **`0 MHz` power-gating for `> 10.5 ms` (`> 65%` of the frame)**.
2. **Piecewise-Regularized `1/4` Box-Pyramid ME (`±64 px`, `0.239–0.456 Mcycles`) + Barrier-Decoupled `FineME` (`0.548 Mcycles`) & Bit-Exact `ExactOBMC` (`0.362–0.586 Mcycles` Real Motion, `T17`):**
   - `pyr4_coarse_me.comp` builds `480×272` `1/4` Luma pyramids (`261 KB` in L2), preloads an `896 B` word-aligned `64×14` shared apron, applies a physical **piecewise CMOS shot-noise & aperture gate** (`sad_origin <= 80` stationary `(0,0)`; `80 < sad_origin <= 192` relative `25%` `max(28, sad_origin >> 2)`; `sad_origin > 192` bounded additive margin `tau_noise = 52` + contrast-adaptive L1 penalty so high-ISO / motion-blurred foreground motion is never suppressed), and evaluates a `53`-point stride-2 `±16` pyr-px (**`±64 px` full-pel**) search — locking `100.0%` of noisy flat walls to `(0, 0)`, capturing `100.0%` of `±48 px` counter-moving objects, and raising real handheld pan capture (`pair_pan_p8pro`) to **`mean(|vx|+|vy|) = 12.21 px`** in **`0.239–0.456 Mcycles`** (`0.28–0.53 ms @ 858 MHz`).
   - Stage 0b is split across a global Vulkan barrier into **`me_obmc.comp` (`FineME`, `0.548 Mcycles`)** followed by **`obmc_pred.comp` (`ExactOBMC`, `35.8 KB` SPIR-V, `OpVariable Function = 0`)** with exact `0-LSB` algebraic distributive neighbor-weight folding (`wc + sum_{mv_k == mc} w_k`) and uniform integer-pel shared-tile bypass. Verified **`max_abs_diff = 0 LSB` across all `2,088,960` pixels (`Mali-G78 == Adreno 630 == CPU`)** on both `T17` (`+48/-48 px` head-on shear: **`0.362 Mcycles`**) and real 1080p60 camera frame pairs (`Pixel 8 Pro` handheld pan & `iPhone 13 mini` A15 dynamic foreground: **`0.520–0.586 Mcycles`** = `0.61–0.68 ms @ 858 MHz`, `0.78–0.88 ms @ 667 MHz`).
3. **Adaptive `16`-Frame `P10` ISP Readout Jitter Pre-Ignition (`IspPreIgnitionTracker`, `T13`):**
   Because Camera2 arrival time $t_{\text{ready}} = t_{\text{start}} + t_{\text{exp}} + \tau_{\text{rs}} + \tau_{\text{ISP}}$ shifts by `8–9 ms` across outdoor/indoor AE exposure jumps (`1/500 s` $\leftrightarrow$ `1/100 s`) and fluctuates by `±300–500 µs` in ISP post-processing while `mali_kbase` autosuspends after `~1.0 ms`, `IspPreIgnitionTracker` subtracts per-request `t_exp`, schedules primary ignition at $t_{\text{start}} + t_{\text{exp}} + P_{10}(\tau_{\text{rs}} + \tau_{\text{ISP}}) - 780\,\mu\text{s}$, and fires a conditional keep-warm pulse if ISP lags `>= 820 µs` (`0` autosuspend re-sleeps verified in `T13`; `Fence P50 = 976 µs` even at cold `129 MHz`, `173 µs` at active `576–858 MHz`).
4. **Permissionless Cycle Tachometer ($\hat{f}_{\text{GPU}}$):**
   Computes effective GPU clock directly from `VK_QUERY_TYPE_TIMESTAMP` via $\hat{f}_{\text{GPU}} = C_{\text{cycles}} / t_{\text{GPU}}$ (`0` `/sys/` reads, `0` SELinux denials; `< 0.8%` error on `Mali-G78`), switching `1/4 -> 1/8` probe if $\hat{f}_{\text{GPU}} < 350\text{ MHz}$.

---

## 5. Gate M3 SoA `L0/L1/L2` `rans4 + ALF`, `94%+` MTU Fill, & Fully Silicon-Verified `T_ULLC`

### §5.1 SoA Layer-Separated (`L0 / L1 / L2`) Packet-Parallel `rans4` (`rans4.cpp`, `T10..T12`)
- **Strict SoA Layer Isolation (`T12`) for Gate M4 WMM (`DSCP`) & UEP:** Within each of the **`B = 8` batches** (`7 × 540 + 1 × 300 = 4,080` SBs, `batch_height = 144 px`), `encode_batch_rans4_alf` emits **separate self-decodable `<= 1,200 B` UDP datagrams** for `L0_Base` (`DSCP CS6`, `Y 0..1 + UV 16` + MVs/modes), `L1_Mid` (`DSCP CS4`, `Y 2..7 + UV 17..19`), and `L2_Detail` (`DSCP CS0`, `Y 8..15 + UV 20..23`). Each layer decodes in **any out-of-order WMM arrival sequence**; dropping `100%` of `L2 (CS0)` packets preserves **`4,080 / 4,080` hole-free `L0+L1` superblocks for display** while `AlfFrameRxTracker` keeps missing-`L2` superblocks `Dirty` in `ReferenceSlotBank` (`0` reference drift!).
- **Telescope Upper-Bound `94.1–94.6%` MTU Packing (`1,129–1,135 / 1,200 B` Interior Datagrams):** A `1.03 KB` L1D-resident `Q4` bit-cost LUT bounds `rANS` word output before emission (`0` trial-and-error retries), raising interior packet fill from `80.9%` (`971 B`) to **`94.1–94.6%` (`1,129–1,135 B`)** and keeping wire header overhead at **`3.06–3.33%`**.
- **Intra-Batch & Packet-Level Work Stealing (`1T == 4T` Bit-Exact):** Dynamic task stealing across `64`-SB prep chunks and individual `AlfPacket`s eliminates `10 mod 4` tail-wave stalls and crushes a **`3×` heavy forced-Intra refresh wave inside `batch 0` (`21.9–35.2 KB`)** on `Exynos 2100` from `366.8–541.1 µs` (`1T`) down to **`139.3–189.9 µs` (`4T`)** (`96.0–135.5 µs` on `M1 Pro`) with **100% bit-identical wire output**.
- **Streaming Per-Datagram Receiver (`~21–30 µs` Tail):** Although causal L1D table-lookup chains make full-frame `1T` `rANS` decode `~1.25–1.37×` slower than encode, independent per-datagram decoding in a receiver worker pool takes **`22.7–24.2 µs/pkt` on `M1 Pro`** (`26.3–30.1 µs/pkt` on `Exynos 2100`), leaving **only the final datagram (`~23 µs`)** after the last UDP byte exits the NIC!

### §5.2 Empirical Gate M3 Benchmark (`1080p60` Real `Pixel 8 Pro` Residual + Heavy Intra Wave in `Batch 0`)

| Platform & Mode (`B = 8`, Intra Wave in `Batch 0`) | Wire Bitrate & Interior MTU Fill | Heavy `Batch 0` (`1T -> 4T`) | Frame Encode `2T` (`P50 / P95`) | Frame Encode `4T` (`P50 / P95`) | Streaming Dec Tail (`P50 / P95`) |
|---|---|---|---|---|---|
| **`Galaxy S21` (`Exynos 2100`) — Prod + Wave** | `35.10 Mbps` (`76` pkts, **`1,135 B = 94.6%`**) | `366.8 ->` **`139.3 µs`** | **`1.131 / 1.191 ms`** | **`0.760 / 0.852 ms`** | **`30.1 / 64.3 µs`** |
| **`Galaxy S21` (`Exynos 2100`) — Max M3 + Wave** | **`74.25 Mbps`** (`148` pkts, **`1,129 B = 94.1%`**) | `541.1 ->` **`189.9 µs`** | **`1.880 / 1.899 ms`** | **`1.158 / 1.211 ms`** | **`26.3 / 47.4 µs`** |
| **`Apple M1 Pro` (`Firestorm`) — Prod + Wave** | `35.10 Mbps` (`76` pkts, **`1,135 B = 94.6%`**) | `261.1 ->` **`96.0 µs`** | **`0.792 / 0.869 ms`** | **`0.504 / 0.599 ms`** | **`24.2 / 44.0 µs`** |
| **`Apple M1 Pro` (`Firestorm`) — Max M3 + Wave** | **`74.25 Mbps`** (`148` pkts, **`1,129 B = 94.1%`**) | `385.5 ->` **`135.5 µs`** | **`1.328 / 1.444 ms`** | **`0.805 / 0.892 ms`** | **`22.7 / 35.4 µs`** |
| **`Google Pixel 3` (`Snapdragon 845`) — Prod + Wave** | `35.10 Mbps` (`76` pkts, **`1,135 B = 94.6%`**) | `812.0 ->` **`302.6 µs`** | **`3.621 / 3.812 ms`** | **`2.305 / 2.468 ms`** | **`76.4 / 141.2 µs`** |
| **`Google Pixel 3` (`Snapdragon 845`) — Max M3 + Wave** | **`74.25 Mbps`** (`148` pkts, **`1,129 B = 94.1%`**) | `1,196.4 ->` **`438.5 µs`** | **`5.318 / 5.590 ms`** | **`3.341 / 3.589 ms`** | **`90.3 / 162.8 µs`** |
| **`AMD Ryzen 7 7700` (`Zen 4`, `32 KB` L1D) — Prod + Wave** | `35.27 Mbps` (`79` pkts, **`1,137 B = 94.8%`**) | `484.4 ->` **`203.5 µs`** | **`1.326 / 1.380 ms`** | **`0.833 / 0.860 ms`** | **`25.0 / 39.1 µs`** (`4-Cam Sim = 2.139 ms`) |
| **`AMD Ryzen 7 7700` (`Zen 4`, `32 KB` L1D) — Max M3 + Wave** | **`74.55 Mbps`** (`151` pkts, **`1,124 B = 93.6%`**) | `744.3 ->` **`273.7 µs`** | **`2.421 / 2.480 ms`** | **`1.439 / 1.457 ms`** | **`26.4 / 34.6 µs`** (`4-Cam Sim = 3.954 ms`) |

> **Gate M4 UEP Discovery on Real `OBMC` Camera Residuals:** Because `4`-tap Wiener `OBMC` + camera optical MTF + `1.20·Δ*` RDO zeroing concentrate surviving temporal residual energy into low-to-mid radial frequencies (`L0 = 43.8–50.2%`, `L1 = 35.6–42.5%`, `L2 = 13.7–14.2%`), Gate M4 multi-camera Wi-Fi `EDCA` must **not** route all of `L0` (`~45%` of total bitrate) into `AC_VO (CS6)` across 4 cameras; instead, `AC_VO (CS6)` + strong RLC FEC should protect strictly `Headers + MVs + Group 0 DC` (`~15%` of bits), while `AC_VI (CS4)` carries `g1..g7` and `AC_BE (CS0)` carries `L2` (`0%` FEC).

### §5.3 Fully Silicon-Measured `T_ULLC` Hardware Budget (`Samsung Galaxy S21`: `Mali-G78` + `Exynos 2100`)

| Hardware Stage (`1920×1088`) | Measured Invariant Cycles | `@ 667 MHz` (Active Cam) | `@ 858 MHz` (Boost) | Critical Path Role |
|---|---|---|---|---|
| **Stage 0a: Regularized `1/4` Pyramid ME (`±64 px`, 53-pt + Gate)** | **`0.239 – 0.456 × 10^6` Mc** | `0.358 – 0.684 ms` | `0.279 – 0.531 ms` | On TX critical path |
| **Stage 0b-1: Decoupled `FineME` (`1/4-pel` + `(0,0)` lock)** | **`0.548 × 10^6` cycles** | `0.822 ms` | `0.639 ms` | Barrier before OBMC (`T17`) |
| **Stage 0b-2: Bit-Exact `ExactOBMC` (Real Cam Pan / Combo)** | **`0.520 – 0.584 × 10^6` Mc** | `0.780 – 0.876 ms` | `0.606 – 0.681 ms` | **`0 LSB` GPU==CPU (`T17` + Real Y4M)** |
| **Stage 1: Decoupled `E-DCT (4080) + Dual Probe (1020)`** | **`0.492` (L2-hot) – `1.225` Mc** | `0.738 – 1.837 ms` | `0.573 – 1.428 ms` | Emits `R_all` & `R_{U0+U1}` |
| **Host Fence + Dual `Δ*` Log-Log Solve** | CPU `< 2 µs` | `0.173 ms` | `0.173 ms` | Anti-inflation (`T18`) |
| **Stage 2: `t_q[0]` (`Batch 0` `540` WGs -> Sem #1)** | **`0.024 – 0.049 × 10^6` Mc** | **`0.036 – 0.073 ms`** | **`0.028 – 0.057 ms`** | On TX critical path |
| **Stage 3: `B = 8` NEON `rans4 + ALF` (`4T`) + `gf256_ew_rlc`** | `Cortex-X1 + 3×A78` | **`0.785 ms` (35M) / `1.271 ms` (75M)** | **`0.785 / 1.271 ms`** | `23.4 GB/s` NEON Cauchy RLC |
| **Stage 4: Optimistic Slot `Dequant+IDCT+Deblock` (`4080` WG)** | **`0.406 – 0.565 × 10^6` Mc** | `0.609 – 0.847 ms` | `0.473 – 0.659 ms` | **Off network path (`0.00 ms` TX cost!)** |
| **First UDP Datagram on Air (`batch 0`, Real Camera Motion)** | — | **`3.20 – 4.49 ms`** | **`2.56 – 3.57 ms`** | Sub-frame TX start |
| **Full-Frame TX Completion (`T_ULLC_TX`, `4T`, Real Motion)** | — | **`3.66 – 5.13 ms` (35M)** | **`3.21 – 4.21 ms` (35M) / `3.70 – 4.70 ms` (75M)** | **PASS (`0 LSB` bit-exact `T17`!)** |

---

## 6. Gate M4 Cross-Layer Wireless Architecture (`U0/U1/U2`, `gf256_ew_rlc`, `ConnectedDscpTransport`, & Topologies A/B)

1. **Compact `U0 / U1 / U2` Packet Partition + Canonical `16-bit stream_id` (`rans4.hpp/.cpp`, Zero RD Change vs `v12.2-spec`):**
   While keeping `v12.2` quantization step multipliers untouched (`g1` retains `0.90×`), `encode_batch_rans4_alf` splits wire packets into **`U0_Base` (`{hdr, MVs, Y g0, UV g16}` = `28.8–34.2%` w/ Intra wave = `3–6` pkts/batch)**, **`U1_Main` (`51.7–57.6%`)**, and **`U2_Detail` (`13.6–14.1%`)**. `AlfPacketHeader` carries an explicit **`16-bit stream_id` (`offset 26..27`)** so multi-camera Studio PC receivers demultiplex cameras strictly by `stream_id` (never by ephemeral `src_port`).
2. **Normative Non-Singular `GF(2^8)` Cauchy Expanding-Window RLC (`gf256_ew_rlc.hpp/.cpp`, `T20..T23`):**
   - **Invariant 1 (`true_len` Variable-Length Recovery):** Prepends `u16_le(true_len)` inside the Galois vector $\tilde{D}_i = [\text{len}_i \,\|\, D_i]$ so recovered short/interior `AlfPacket`s (`<= 1,200 B`) are trimmed to exact `true_len` before `FNV-1a` & `rans4` decode.
   - **Invariant 2 (Strict Intra-Frame Causal Window + `batch 7` Tail Flush):** Isolates decoder state strictly per `frame_id` (`0` cross-frame `+11.5 ms` head-of-line stalling) and appends mandatory tail-flush `W_0` (`tail_flush_u0_parities = 2`) & `W_{01}` (`tail_flush_u01_parities = 1`) parities right after `batch 7` in the same `CS4` burst.
   - **Invariant 3 (`100%` Non-Singular `192 + 64 = 256` Cauchy Matrix + Automatic `> 192`-Source Generation Rollover, `T20` & `T23`):** $y_i = i \in [0, 191]$, $x_m = 192 + (m \bmod 64) \in [192, 255]$, $C_{m,i} = (x_m \oplus y_i)^{-1}$ (`1,000 / 1,000` random `12×12` submatrices verified rank `12` in `T20`; `48`-byte repair header carries full `192`-bit `col_mask[3]`). Whenever jumbo/4K frames exceed `192` `U0+U1` packets (`y_i == 192` strictly forbidden so $x_m \oplus y_i \ne 0$ always holds), `EwRlcEncoder` emits boundary flush parities and rolls cleanly to `fec_gen_id + 1` with `fec_seq_in_gen = 0` (`T23` verified on `439`-packet frame across `gen = 0, 1, 2`).
   - **Invariant 4 (Sparse `O(e)` Causal Elimination & Cross-ISA Split-Nibble SIMD, `T21`):** `EwRlcDecoder` maintains `known_mask[3]` (`0-op` instant return when `(col_mask & ~known_mask) == 0`) and `active_pivot_mask[3]` (`O(1)` fast-exit on arriving source packets when no erasures are pending), healing intra-frame bursts causally right inside the batch (`+0` batch-7 wait!). Register split-nibble `NEON vqtbl1q_u8` / `x86_64 SSSE3 pshufb` (`0` FP ops across all `7/7` normative `.o` files; `100%` bit-identical `ARM64 == x86_64` across `T01..T24`) runs at **`23.4 GB/s` on `Exynos 2100`** (`30.5–35.5 GB/s` on `M1 Pro`, `5.1 GB/s` on `Snapdragon 845`), yielding **pure Galois decode latency of `8.3–12.2 µs/frame` (`0` loss) and `19.2–27.1 µs/frame` (`5` erasures) on `Exynos 2100`** (`10.7–26.6 µs/f` on `M1 Pro`, `25.1–103.2 µs/f` on `Pixel 3`).
3. **`ref_excludes_l2 = 1` (`T14`) + Dual-Probe `Δ*` Anti-Inflation & `30`-Frame Hysteresis (`delta_solver.hpp`, `T18`):**
   - Setting `ref_excludes_l2 = 1` excludes `L2` from `ReferenceSlotBank` on **both** Phone and PC (`0` `Dirty` SBs and `0` `FNV-1a` drift under `50–100%` `CS0` loss) while retaining surviving `L2` packets for display.
   - `probe_only.comp` outputs **both** `R_all(Δ)` (`slots 0..5`) and `R_{U0+U1}(Δ)` (`slots 6..11` in the same 64B cache line at `0%` extra GPU cycles). Under `ref_excludes_l2 = 1`, `solve_frame_delta_nonref_aware_q4` solves $\Delta^*$ **strictly from `R_{U0+U1}(Δ) <= F_rel`** (`0` $\Delta^*$ inflation on `U0+U1`!). The quantization and dequantization step of surviving `L2` packets stays the normative **`1.20× Δ*`** on every encoder (Android Vulkan, Apple Metal) and decoder (HLSL `cs_recon`, CPU `dequant.cpp`). The solver's `l2_step_scale_q8 = 2.10×` is an advisory budget figure only and is never applied to coefficients (audited in Gate M5.2). Excess `CS0` load under congestion is shed by `CapacityPacedTxQueue`. `ref_excludes_l2` returns `1 -> 0` only after `30` consecutive clean frames (`0.50 s` via `RefExcludesL2Hysteresis`).
4. **2D `(Sublayer, Tally, PacketRole)` `EDCA` Policy (`select_wmm_dscp_role`, `T15` & `T19`):**
   - `PreviewOffAir` cameras never exceed `CS4` (`U0 -> CS4`, `U1 -> CS1 (8, AC_BK)`, `U2 -> CS0 (0)`).
   - **Proactive FEC Parity Coalescing (`T19`):** Scheduled `PacketRole::ProactiveFecParity` uses **`CS4 (32, AC_VI)`** at the tail of `U0 + U1` inside the **same `sendmmsg()` and hardware `A-MPDU`**; `CS6 (48, AC_VO)` is reserved **exclusively** for reactive `PacketRole::UrgentNackRetxOrCtrl` (`<= 1–2%`).
5. **`ConnectedDscpTransport` + Realtime Pacer (`udp_transport.hpp`, `tx_pacer.hpp`, `T16` & `T22`):**
   - **Darwin / XNU (`macOS / iOS`):** Calls `connect()` once per immutable-`IP_TOS` socket at session startup, sends via `::send()`, and elevates the pacer thread to `QOS_CLASS_USER_INTERACTIVE` — caching `NECP` & `rtalloc` inside XNU's `inpcb`, cutting `75 Mbps` (`138` pkts/frame) syscall time **`3.1×` (`2,840 -> 924.8 µs/frame`, `20.04 -> 6.50 µs/pkt`)** and `P99` Frame Span from `10.38 ms` to **`4.15 ms`**, while exposing `canonical_ctrl_port()` (`fd_cs6`) for duplex `C(t)/NACK` return traffic.
   - **Linux / Android 15 (`Exynos 2100` & `Snapdragon 845`) + Dedicated Core Split (`cpu4` vs `cpu5..7`):** On `>= 8`-core Android SoCs, `configure_realtime_pacer_thread()` pins the TX pacer / `sendmmsg()` / `dhd_start_xmit` thread exclusively to **`cpu4` (`1st Cortex-A78`)** while dedicating **`cpu5..7` (`2× Cortex-A78 + 1× Cortex-X1`)** to the `3T` `rans4` pool (`1.430 ms` @ `74.55 Mbps`, `0` scheduler preemption). `ConnectedDscpTransport` opens **one single `connect()`ed UDP socket** (`src_ports == 1`, `DSCP keep = 100%`) pre-configured to baseline `CS4` (`IP_TOS = 128`) so `88%` of `SafeAmpdu` traffic (`U0 + U1 + ProactiveFEC`) enters `sendmmsg()` with `msg_controllen == 0` (`connected == 1`, avoiding `net/ipv4/udp.c`'s `msg_controllen -> connected = 0` `netd` FIB walk); live `ARP REACHABLE` `wlan0` transmission takes **`1.46–1.76 ms/frame` @ `35 Mbps`** (`1.58 ms/frame` on `Pixel 3`, `3.7–4.0` `sendmmsg`/f, `0` `EAGAIN`) and **`2.85–3.20 ms/frame` @ `75 Mbps`**.
6. **Normative Gate M4 Radio Topologies, Drift-Free `OneWayDelayEnvelope` (`T24`), & Live Over-the-Air Certification:**
   - **Drift-Free Sliding Lower-Envelope Queueing Metrology (`OneWayDelayEnvelope`, `T24`):** Because `Frame Span` ($t_{\text{last}} - t_{\text{first}}$) suffers burst-compression distortion when a delayed `A-MPDU` flushes back-to-back (`P4` live Wi-Fi proof: `Frame Span P50 = 0.38 ms` compressed burst vs **`True FrmDel P50 = 6.30 ms`**), ULLC strips TX–RX crystal skew ($\pm 100\text{ ppm}$ quartz-bounded Theil-Sen slope over `100 ms` minimum buckets + `1.0 s` lower envelope) to report true per-packet **One-Way Queueing Delay $d_k$** and **True Frame Delivery Latency $D_{\text{frame}}$**, alongside an exact post-WMM-reorder sequence bitmap so `CS4`-overtaking-`CS0` arrivals (`OoO`) are never miscounted as packet loss.
   - **Topology A vs Topology B Over-the-Air Verification:** Live testing confirmed **Topology B (`Phone Wi-Fi -> Router -> Studio Wi-Fi`)** is **100% blocked (`0` packets delivered)** on consumer/prosumer routers with default AP Client Isolation (and suffers `2×` airtime + AP `AC_VI` preemption when unisolated), whereas **Topology A (`Phone Wi-Fi -> Router -> Studio Gigabit Ethernet`)** passes `100%` of packets with **`100%` `DSCP` preservation (`CS6/CS4/CS1/CS0`)**.
   - **Locked Normative Gate M4 Profile (`P2_SafeAmpdu_ProFEC`):** Across live Topology A single-camera (`35 Mbps` & `75 Mbps`) and **simultaneous 2-camera contention (`Galaxy S21` Wi-Fi 6 + `Pixel 3` Wi-Fi 5 = `70 Mbps` combined over-the-air)**, **`P2_SafeAmpdu_ProFEC`** (`CS4` for `U0 + U1 + ProactiveFEC`, `CS0` for `U2`, `CS6` strictly for urgent `NACK/Ctrl`; `u0_parities_per_batch = 1`, `u01_period_batches = 2`, `tail_flush_u0_parities = 2`, `tail_flush_u01_parities = 1`) achieved **`0.00%` packet loss** and crushed both `P0_FlatCS4` (`U2` head-of-line blocking in `AC_VI`) and `P1_VoU0` (`CS6` `AC_VO` self-contention):

| Live Over-the-Air Topology A (`Phone Wi-Fi -> AP -> Studio Ethernet`) | `P2_SafeAmpdu` Loss & `DSCP` | `P2` One-Way Queue Delay (`P50 / P95 / P99`) | `P2` True Frame Delivery (`P50 / P95 / P99`) | `P0_FlatCS4` (`P99 / Max`) | `P1_VoU0 CS6` (`P99 / Max`) |
|---|---|---|---|---|---|
| **`Galaxy S21` (`Wi-Fi 6`) — `35 Mbps` Single Cam** | **`0.00%` (`100%` DSCP)** | **`2.07 / 4.48 / 6.07 ms`** | **`3.95 / 6.22 / 7.17 ms`** | `43.99 / 60.39 ms` (`0.12%` loss) | `8.63–23.56 / 39.82 ms` |
| **`Galaxy S21` (`Wi-Fi 6`) — `75 Mbps` Single Cam** | **`0.00%` (`17,070/17,070`)** | **`1.75 / 5.95 / 8.51 ms`** | **`6.74 / 10.31 / 11.16 ms`** (`-5.83 ms` vs unpaced `P3` `16.99 ms`) | `14.18 / 18.89 ms` (`2×19` bursts) | `14.47 / 17.64 ms` (`1×19` burst) |
| **`Google Pixel 3` (`Wi-Fi 5 802.11ac`) — `35 Mbps` Single Cam** | **`0.00%` (`8,190/8,190`)** | **`0.85 / 2.32 / 4.23 ms`** | **`3.62 / 4.30 / 7.34 ms`** (`Max = 7.74 ms`) | `6.82 / 24.46 ms` | `7.11 / 24.70 ms` |
| **2-Cam Contention (`70 Mbps`): `S21` (`Wi-Fi 6` Stream)** | **`0.00%` (`8,190/8,190`)** | **`1.92 / 4.18 / 5.79 ms`** | **`3.69 / 5.82 / 6.79 ms`** (`Max = 7.58 ms`) | `44.15 / 55.50 ms` | `8.44 / 15.03 ms` |
| **2-Cam Contention (`70 Mbps`): `Pixel 3` (`Wi-Fi 5` Stream)** | **`0.00%` (`8,190/8,190`)** | **`0.94 / 3.05 / 6.88 ms`** | **`3.67 / 5.15 / 8.70 ms`** (`Max = 9.12 ms`) | `8.91 / 13.44 ms` | `9.75 / 13.63 ms` |

---

## 7. Gate M5 Windows 11 Studio Receiver (`Winsock2 IOCP`, `QoS2 CS6`, `32 KB L1D`, `DXGI Shared Handle`, & `SHM TDMA`)

1. **Multi-Process Primary/Secondary Coordination (`shm_coordinator.hpp`, `T25` & `T26`):**
   - **Single-Socket Primary Election (`Local\LanVidUllcOwner_<stream_id>`, `T25`):** Prevents `obs64.exe` and `lanvid-monitor.exe` from doubling camera Wi-Fi airtime or sending conflicting `C(t)` packets. When the Primary exits or crashes abruptly, Windows NT hands `WAIT_ABANDONED` to the Secondary in **`< 1 µs` (`0.000 ms` measured on `Ryzen 7 7700`)** for `< 20 ms` seamless socket takeover.
   - **Zero-PCIe-Copy Triple-Buffered `DXGI Shared Handle` Ring (`Local\LanVidUllcShm_<stream_id>`, `<= 4 KB`):** Primary runs integer-only **Direct3D 11 HLSL CS 5.0** (`bench_gpu/shaders/hlsl/ullc_recon_cs50.hlsl`) directly on `ID3D11Device` (`gs_device_get_obj()` in OBS; `SDL_PROP_RENDERER_D3D11_DEVICE_POINTER` in `LanVid Monitor`), recording `AdapterLuid` so Secondary binds the matching physical GPU and opens the shared `DXGI_FORMAT_B8G8R8A8_UNORM` texture (`gs_texture_open_shared` / `OpenSharedResource`) with `0` `IDXGIKeyedMutex` stalls and `0` PCIe pixel copies.
   - **Shared Multi-Process Quasi-TDMA & OBS Tally Registry (`Local\LanVidTdmaTable`, `<= 1 KB`, `T26`):** Aggregates active `stream_id`s and OBS `ProgramOnAir` / `PreviewOffAir` Tally states across independent `.exe` processes (`500 ms` stale-heartbeat eviction), computing orthogonal camera TX phases $\phi_k = \lfloor k \cdot T_{\text{frame}} / N_{\text{active}} \rfloor$.
2. **Closing All Five Windows x86_64 Kernel & Microarchitectural Traps (`udp_transport.hpp`, `MSVC 19.44`):**
   - **`Win32UdpIocpRxPool` + `SIO_UDP_CONNRESET` + `QoS2 CS6` on Bound Server Socket:** Disables `SIO_UDP_CONNRESET` on every socket, pre-posts **`64` Overlapped `WSARecvMsg` buffers** reaped in batches of `32` via `GetQueuedCompletionStatusEx` (`IP_RECVTOS = 40` enabled), and attaches **`QoS2` `QOSTrafficTypeControl` (`CS6 / AC_VO`)** directly onto the bound `:listen_port` socket so outbound `C(t)` packets match the smartphone's `connect()` 4-tuple and bypass `tcpip.sys`'s `IP_TOS -> 0` bleaching.
   - **Sub-Millisecond Scheduling:** Elevates receiver/feedback threads via `MMCSS` (`AvSetMmThreadCharacteristicsW(L"Pro Audio")`, `AVRT_PRIORITY_CRITICAL`) + `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (`~0.5 ms` vs `15.625 ms` default NT tick).
   - **Real `32 KB` L1D Cache Verification (`AMD Ryzen 7 7700` Zen 4, `MSVC 19.44`):** `T01..T26` match `ARM64` bit-for-bit (`0x803BD29741A2C809`, `0x5D9B160BE6650767`); simultaneous **4-camera `4 × 1080p60` `rans4` decode** on real camera residuals takes **`2.139 ms` (`12.8%` of `16.67 ms`) @ `4 × 35 Mbps`** and **`3.954 ms` (`23.7%` of `16.67 ms`) @ `4 × 75 Mbps`**, with pure Galois `EwRlcDecoder` at **`6.6–18.0 µs/frame`**.
3. **Live Over-the-Air Smartphones $\to$ Router $\to$ Windows `Realtek Gaming 2.5GbE` Certification (`Interrupt Moderation = Enabled`):**

| Live Windows 11 Studio PC Campaign (`Realtek 2.5GbE`, `WSARecvMsg IOCP(64)`, `QoS2_CS6_Flow = ACTIVE`) | Loss & Inbound `DSCP` | `OneWay QDel` (`P50 / P95 / P99`) | `True FrmDel` (`P50 / P95 / P99`) | Duplex `QoS2 CS6 C(t)` on Phone (`rx_dscp`, `Keep`, `RTT P50`, `SHM phi`) |
|---|---|---|---|---|
| **`Galaxy S21` (`Wi-Fi 6`) — `75 Mbps` Single Cam (`P2_SafeAmpdu`)** | **`0.00%` (`17,070/17,070`, `100%` DSCP)** | **`0.89 / 3.01 / 7.49 ms`** | **`6.07 / 8.73 / 11.21 ms`** (`P0` lost `19`-pkt burst!) | **`120/120` `rx_dscp=48` (`100%` CS6), `RTT P50 = 6.11 ms`, `phi = 0 µs`** |
| **2-Cam (`70 Mbps`, 2 `.exe` Procs): `S21` (`Wi-Fi 6`, `:51221`)** | **`0.00%` (`8,190/8,190`, `100%` DSCP)** | **`1.28 / 3.83 / 7.24 ms`** | **`3.56 / 8.81 / 9.99 ms`** (`Max = 10.00 ms` vs `P0` `15.45 ms`) | **`120/120` `rx_dscp=48` (`100%` CS6), `RTT P50 = 7.54 ms`, `phi = 0 µs`** |
| **2-Cam (`70 Mbps`, 2 `.exe` Procs): `Pixel 3` (`Wi-Fi 5`, `:51222`)** | **`0.00%` (`8,190/8,190`, `100%` DSCP)** | **`0.97 / 3.42 / 6.64 ms`** | **`4.40 / 8.05 / 10.56 ms`** (`Max = 10.66 ms` vs `P3` `22.23 ms`) | **`120/120` `rx_dscp=48` (`100%` CS6), `RTT P50 = 4.14 ms`, `phi = 8,333 µs`** |

4. **`UllcD3d11ReceiverEngine` Discrete `Radeon RX 570` Silicon Parity, Zero-Copy Multi-Process Coexistence, & `0-µs` On-Air Quasi-TDMA (`d3d11_receiver.hpp`, `d3d11_receiver_win32.cpp`, `ullc_recon_cs50.hlsl`):**
   - **Strict Architectural Separation:** `ullc_d3d11_receiver` is built strictly as an optional `WIN32`-only target inside `ullc-codec` and linked directly into `obs-lanvid.dll` and `LanVidMonitor.exe`, keeping `lanvid_core` (`iOS` `LanVidCore.xcframework` & `Android` JNI) `100%` free of `d3d11.lib`, `dxgi.lib`, `qwave.lib`, and HLSL dependencies (`7/7` `ullc_normative` object files verified `0` floating-point instructions on both `MSVC x64` and `Clang ARM64`).
   - **Discrete `Radeon RX 570` (`AdapterLuid = 0x148CC`) Bit-Exact Reconstruction & Abrupt Kill Failover:** Across `20` closed-loop `1920×1088` frames (`S_anchor` + `4` rotating inter-prediction slots with `1/4-pel` `ExactOBMC`, `E-IDCT`, and two-axis integer deblocking), the 3-pass integer **HLSL CS 5.0** pipeline achieved **`max_abs_diff = 0 LSB`** and **exact 64-bit `FNV-1a` slot hash parity (`0xA200F4BD1D5D4BBD`, `GPU == CPU`)** at **`P50 = 1,868.5 µs` (`1.87 ms`), `P95 = 1,882.6 µs`** per `1080p` frame (`D3D11_QUERY_TIMESTAMP`). Abrupt `TerminateProcess` of the Primary process triggered `WAIT_ABANDONED` + Secondary socket/GPU promotion in **`15.79 ms` (`<= 25 ms` budget, `0` crashes)**.
   - **Free-Running Camera VSync Quasi-TDMA Law (`compute_vsync_tdma_hold_us`, `T26`):** Because mobile CMOS rolling-shutter VSync cannot be externally genlocked over Wi-Fi, **`ProgramOnAir` streams strictly receive `tx_hold_delay_us = 0` (`0 µs` Glass-to-Glass penalty)**, while only colliding `PreviewOffAir` cameras ($|\psi_i - \psi_{\text{prog}}| \le 4{,}500\ \mu\text{s}$) receive bounded `tx_hold_delay_us` $\in [0, 5{,}000\ \mu\text{s}]$ (`3,250 µs` verified at `1,250 µs` collision offset).
   - **`obs-lanvid` + `LanVid Monitor` Zero-Copy Coexistence:** `obs-lanvid` publishes OBS's `ID3D11Device` `AdapterLuid` into `Local\LanVidTdmaTable` so even if `LanVidMonitor.exe` launches first on a hybrid iGPU + dGPU desktop, both processes bind the identical physical discrete GPU (`Radeon RX 570`), share `3` kernel-mode (`KMT`) `D3D11_RESOURCE_MISC_SHARED` `BGRA8` textures (`kmt_opens = 3`, `0` per-frame handle churn, `1.0×` single UDP socket), and propagate live OBS `Preview <-> ProgramOnAir` Tally cuts into `QoS2 CS6 C(t)` feedback packets.

5. **Certified 60-Second Live Mobile Broadcast (`Samsung Galaxy S21` $\to$ `Wi-Fi 6` $\to$ `Realtek 2.5GbE` $\to$ Simultaneous `LanVid Monitor + OBS`):**
   - **Pipeline (`android_live_tx.cpp`):** Live `Camera2` `YUV_420_888` + `400 Hz` `ASensor` gyroscope (`29,985` IMU samples) + `IspPreIgnitionTracker` $\to$ `Mali-G78` Vulkan `E-DCT + 1/8 Latin Dual 6-Point Rate Probe` (`12.45 ms` under Samsung OneUI `130 MHz` camera GPU cap) overlapped in parallel with `3T` `Cortex-A78/X1` `rANS4 + ALF + GF(2^8) Cauchy EW-RLC` (`7.63 ms` on `cpu5..7`) + `ConnectedDscpTransport` (`cpu4`).
   - **End-to-End 60s Live Telemetry (`39.3 Mbps` wire, `1,883 / 1,883` frames):**
     - **Simultaneous Reception:** `LanVidMonitor.exe` (`Primary`, `allow_tearing = 1`) reconstructed **`1,883 / 1,883` (`100.0%`)** frames while simultaneous `OBS` (`Secondary-SHM`, `rx_pkts = 0`, `kmt_opens = 3`) acquired **`1,883 / 1,883` (`100.0%`)** zero-copy shared frames with **`0` IDR frames** across the entire 60-second session.
     - **Duplex `QoS2 CS6` Survival:** **`1,882 / 1,883` (`99.95%`)** `C(t)` feedback packets arrived on the smartphone with **`1,882 / 1,882` (`100.0%`) preserving `DSCP = 48 (CS6)`**.
     - **`8%` `U0/U1` Loss-Injection Self-Healing & Cross-Silicon `FNV-1a` Convergence:** During `t = 25..30 s`, `846` `U0/U1` packets were dropped on the wire; `EW-RLC` recovered `6,557` total lost packets with **`0` IDR frames**, and immediately after `t = 30 s` the `0-IDR` Rolling Intra Refresh Wave (`2` SB rows/frame = `34` frames) converged back to **`100.00%` (`165 / 165` consecutive audited frames from `t = 31..60 s`) exact 64-bit `FNV-1a` reference-slot parity (`0` post-recovery drift across `1,920×1,088` pixels between `Galaxy S21 Mali-G78` and `Windows 11 Radeon RX 570 HLSL CS 5.0`!)**.

6. **240 fps Optical Photon-to-Photon Glass-to-Glass Certification (`Google Pixel 3` @ `1280×720p240`, `4.167 ms` step, `0.844 ms` shutter, $\Delta y = 0\text{ px}$):**
   - **Zero-Rolling-Shutter-Bias Metrology:** A high-contrast QPC-timed `437.0 ms` non-harmonic `BLACK <-> WHITE` optical stimulus (`Column 1`), `LanVidMonitor.exe` (`Column 2`, `Present(0, DXGI_PRESENT_ALLOW_TEARING)`, `68,188` tearing presents, `AuditHash = OFF` pure VRAM), and `OBS Studio 33.0.3` (`Column 3`, `obs-lanvid.dll` `gs_texture_open_shared` Program output) were tiled side-by-side on the Studio PC monitor (`2880×1620 @ 60 Hz`) and recorded simultaneously by `Google Pixel 3` (`CameraConstrainedHighSpeedCaptureSession` @ `239.981 fps`, `4,215` frames, `ISO 55`, `exp = 0.844 ms <= 2.0 ms`), sampling all 3 ROIs along the **identical horizontal CMOS row band ($\Delta y = 0.0\text{ px} \implies 0.000\text{ ms}$ rolling-shutter bias)** across **`N = 38` optical transitions**:

| End-to-End Display Target (`Galaxy S21` OneUI `Camera2` $\to$ `Wi-Fi 6` $\to$ `2.5GbE` $\to$ `Radeon RX 570`) | Optical Transitions $N$ | `P50` Glass-to-Glass | `P95` Glass-to-Glass | `Max` Glass-to-Glass | `Min` Glass-to-Glass | Stage Budget Decomposition (`P50`) |
|---|---|---|---|---|---|---|
| **`LanVid Monitor` (`DXGI_PRESENT_ALLOW_TEARING`, Primary HLSL CS 5.0)** | **`38`** | **`182.58 ms`** (`44.0` fr @ `240 fps`) | **`205.52 ms`** | **`212.55 ms`** | **`159.85 ms`** | `~149.5 ms` OneUI `30 fps` `TEMPLATE_RECORD` multi-frame ISP + **`20.08 ms` ULLC TX (`130 MHz`-capped GPU)** + **`3.95 ms` LAN** + **`2.52 ms` RX (`rANS4` + `1.87 ms` RX 570 HLSL)** + **`~6.5 ms` Tearing Scanout/LC** (**`33.05 ms` total ULLC + Network + GPU + Display!**) |
| **`OBS Studio 33.0.3` (`obs-lanvid` Secondary Zero-Copy KMT Shared Ring)** | **`38`** | **`192.13 ms`** (`46.5` fr @ `240 fps`) | **`218.72 ms`** | **`224.69 ms`** | **`158.59 ms`** | Adds **`+9.55 ms` `P50` (`+3.95 ms` paired median, `< 1` `16.67 ms` 60 Hz compositor + DWM frame)** over tear-allowed `LanVid Monitor`, confirming `0` extra frame queues in `obs-lanvid` |

7. **Gate M5.1 — Nanosecond `SENSOR_TIMESTAMP` Telemetry, Low-Latency `TEMPLATE_PREVIEW 1080p60`, Kernel Event-Driven `Present(0, ALLOW_TEARING)`, & 4-Panel `240 fps` Before-vs-After Certification:**
   - **Hardware Sensor-Clock Instrumentation (`Camera2Streamer.kt` + `android_live_tx.cpp`):** Using `Image.getTimestamp()` (`SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME` on `CLOCK_BOOTTIME`) paired with post-`acquireFence` `CLOCK_MONOTONIC` timestamps, two exact hardware intervals were measured directly on silicon:
     - **`Google Pixel 8 Pro` (`Tensor G3` + `Mali-G715`, `TEMPLATE_PREVIEW`, `Range(60, 60)`, `maxImages = 3`, `NOISE_REDUCTION_MODE_MINIMAL`, `CONTROL_VIDEO_STABILIZATION_MODE_OFF`, `exp = 6.66 ms`):** **`sensor_fps = 60.01 Hz`** (`dt = 16.66 ms`), **`t_hal_ms` (`P50 / P95 / Max`) = `36.41–42.86 / 54.10 / 60.08 ms`**, **`t_queue_ms` (`P50 / P95 / Max`) = `0.04 / 4.96 / 13.88 ms`** (**`40 µs` `P50 << 0.50 ms` target — zero standing queue!**), `Vulkan + 3T NEON tot = 12.12 ms` (`gpu = 7.71 ms`), `rANS4 = 2.21 ms`, live duplex `rttP50 = 16.51 ms`.
     - **`Samsung Galaxy S21` (`Exynos 2100` + `Mali-G78`, `TEMPLATE_PREVIEW`, `NOISE_REDUCTION_MODE_FAST`, `exp = 6.67 ms`, `0` frame drops across `1,919 / 1,919` frames):** **`t_hal_ms` (`P50 / P95 / Max`) = `38.86–41.76 / 45.73 / 55.70 ms`** (eliminating OneUI `TEMPLATE_RECORD`'s 4-frame VDIS/MCTF buffer), **`t_queue_ms` (`P50 / P95 / Max`) = `0.05–0.11 / 0.49–1.80 / 3.26 ms`** (`drop = 0`).
     - **60 fps Multi-Slot & Scene-Cut Protections:** Added protected `pending_ack_slot` (`{prev_slot, pending_ack_slot, scratch_A, scratch_B}` preventing 4-slot wraparound when `RTT > 33.3 ms`), 16-slot `hello_ring` (`d3d11_receiver_win32.cpp`), persistent background reference reconstruction on efficiency cores (`cpu0..3`), and per-superblock Intra/Inter SAD mode decision (`sad_inter > sad_intra + 64`) for single-frame `0 -> 1` optical step response with `0` IDR frames.
   - **Windows Kernel Event-Driven Present (`Local\LanVidUllcFrameEvent_<stream_id>`):** `UllcD3d11ReceiverEngine` signals a named Win32 event (`SetEvent`) at the exact QPC microsecond `D3D11_QUERY_EVENT` completes and `published_seq` updates (`5,603 / 5,603` signals). `LanVidMonitor.exe` blocks on `WaitForSingleObject(frame_event, 16)` (`5,595` immediate event wakeups = `99.86%`) and invokes `SwapChain->Present(0, DXGI_PRESENT_ALLOW_TEARING)` (`8,711` tearing presents), while `obs-lanvid` (`OBS_SOURCE_VIDEO | OBS_SOURCE_SRGB`, zero `obs_source_output_video` async buffering) renders directly from the shared `Radeon RX 570` (`LUID = 0x148CC`) KMT ring.
   - **4-Panel `240 fps` Before-vs-After Optical Certification (`Google Pixel 3` @ `239.981 fps`, `4,227` frames, $\Delta y = 0.0\text{ px}$, $N = 33$ transitions across `Stimulus | LanVid Monitor | OBS PVW | OBS PGM`):**
     - **`LanVid Monitor`:** `182.64 ms` $\to$ **`160.35 ms`** (`ΔP50 = -22.29 ms`, `Min = 139.79 ms`, `P95 = 179.72 ms`, `P99 = 181.00 ms`, `Max = 181.51 ms` vs `213.05 ms` = **`-31.54 ms`**), now leading OBS by **`3.14–3.41 ms`**.
     - **`OBS Studio PVW`:** `200.92 ms` $\to$ **`163.49 ms`** (**`ΔP50 = -37.43 ms`**, `P95 = 192.00 ms` **`-47.60 ms`**, `P99 = 195.78 ms` **`-56.03 ms`**, `Max = 196.13 ms` **`-59.63 ms`**).
     - **`OBS Studio PGM`:** `192.13 ms` $\to$ **`163.76 ms`** (**`ΔP50 = -28.37 ms`**, `P95 = 195.41 ms` **`-23.31 ms`**, `P99 = 196.48 ms` **`-26.20 ms`**, `Max = 196.64 ms` **`-28.05 ms`**).
     - **Exact Causal Hardware Decomposition:** Hardware clocks prove Camera-Photon $\to$ `SwapChain->Present(0, ALLOW_TEARING)` on `studio-pc` VRAM is **`70.15 ms` `P50`** (`3.33 ms` half-shutter + `42.86 ms` Camera2 `t_hal` + `0.04 ms` `t_queue` + **`23.92 ms` total ULLC TX GPU + `rANS4` + Wi-Fi/2.5GbE + RX 570 HLSL + Kernel Event wakeup**). The remaining `~90.2 ms` (`~69.6 ms` at `Min = 139.79 ms`) is the non-canceling hybrid cross-adapter scanout (`Radeon RX 570` `0x148CC` PCIe $\to$ motherboard `Ryzen iGPU` `0x15CC2` HDMI output without WDDM 3.0 CASO) plus the `3840×2160 @ 59.94 Hz` UHD display/TV's internal scaler input lag $L_{\text{DWM+TV}}$ ($\Delta t_{\text{G2G}} = T_{\text{ULLC}} + L_{\text{DWM+TV}}$).

---

## 8. Gate M6 Apple Metal MSL 2.4 iOS Live Transmitter (`Apple A15`), AWDL / Darwin WMM Radio Immunity, Heterogeneous iOS + Android Production, & 240 fps Glass-to-Glass

1. **Seven-Stage Apple Metal MSL 2.4 Encoder on Apple Silicon Unified Memory (`ullc_encoder_v12_2.metal`, `ullc_metal_encoder.mm`):**
   - **Zero-Copy Ingest:** `AVCaptureVideoDataOutput` `'420f'` (full-range NV12) `CVPixelBuffer`s are wrapped by `CVMetalTextureCache` (no CPU copy) and fed through 11 compute kernels grouped into the 7 normative-compatible stages `k0..k7`: `k0_unpack_420f_to_planar_1088` $\to$ `k1a_pyr4_build` + `k1b_pyr4_coarse_me` $\to$ `k2_me_fine` $\to$ `k3_obmc_pred` $\to$ `k4_edct_only` $\to$ `k5_probe_only` $\to$ `k6_quant_batch` $\to$ `k7a_recon_idct_obmc` + `k7b_deblock_pass_v` + `k7c_deblock_pass_h_commit`.
   - **Three Command Buffers with CPU/GPU Overlap:** `cb0` (`k0..k5`) + `cb1a` (`k6` batch `0`, released to the CPU as soon as it completes) + `cb1b` (`k6` batches `1..7`, signalled through `on_rest_ready`) + `cb1c` (`k7a/k7b/k7c` reference-slot reconstruction). The 3-thread NEON `rANS4` + Wi-Fi UDP TX of batches `1..7` runs concurrently with `cb1c`, so reference reconstruction is removed from the frame critical path; P-frames carry no fixed inter-batch sleep.
   - **Exact 8-Bit Prediction Reuse:** `k3_obmc_pred` caches the exact 8-bit OBMC prediction in `buf_scratch_{y,cb,cr}`, and `k7a_recon_idct_obmc` reuses it (folded 3-way OBMC taps) instead of re-interpolating. This cut `k7_recon_deblock` on `Apple A15` from `~9.4 ms` to **`1.44 ms`** at **`0 LSB`**.
   - **Cluster Isolation in the 32-Wide Apple `simdgroup`:** Vulkan/Android kernels rely on 16-wide subgroups; on Apple GPUs (`simdWidth = 32`), every intra-cluster reduction uses `simd_shuffle_xor(v, mask)` with `mask` $\in \{1, 2, 4, 8\}$ only, so lanes `0..15` and `16..31` never exchange data (`0` cross-cluster leakage, verified bit-exact by `T30`).
   - **No Private Apple SPI:** `LanVidCore.xcframework` (`ios-arm64` + `ios-arm64_x86_64-simulator`, `MTLGPUFamilyApple7` guarded on the simulator) links only public SDK symbols (`nm -u`: no `sendmsg_x` / `recvmsg_x` / IOKit / private frameworks); all `7/7` `ullc_normative` objects for `iphoneos` contain **`0` floating-point instructions**.

2. **AWDL Radio-Excursion Immunity (`T31`, Clean Reference-Slot Pinning, `slot_bank.cpp`):** Apple Wireless Direct Link periodically parks the Wi-Fi radio on the AWDL social channel, producing multi-frame blackouts of the infrastructure link. `ReferenceSlotBank::pinned_clean_slot()` strictly protects the last receiver-confirmed (`last_confirmed_slot_`) and active reference slots from eviction, while the remaining slots act as a FIFO ring. `T31` holds the pin across a `1000 ms` (`60`-frame) two-way blackout and a `100`-frame bank-pressure run with **`0` IDR frames and `0` Dirty SBs** (first post-blackout frame `FNV-1a = 0xff71659b99cc0ead` on `Apple A15`). Physical camera switches on iOS (`1x Wide` $\to$ `0.5x Ultra-Wide` $\to$ `Front TrueDepth` $\to$ `1x Wide`) are signalled with `epoch_id` and likewise require **`0` IDR frames**.

3. **Four-Socket Darwin WMM Stack with Public XNU API (`udp_transport.hpp`):** Each traffic class gets its own socket, classified with public `SO_NET_SERVICE_TYPE` paired with BSD `IP_TOS`: `NET_SERVICE_TYPE_BE` + DSCP `0` (`CS0`, non-reference `U2`), `NET_SERVICE_TYPE_BK` + DSCP `8` (`CS1`, background `U1` in `PreviewOffAir`), `NET_SERVICE_TYPE_VI` + DSCP `32` (`CS4`, main video `U0 + U1 + ProactiveFEC`), and `NET_SERVICE_TYPE_VO` + DSCP `48` (`CS6`, `C(t)` & NACK). Because the four sockets have four different source ports, the transmitter advertises its `VO` socket as `canonical_ctrl_port` inside `LVSP_ULLC_START_ACK`; the Windows receiver (`d3d11_receiver_win32.cpp`), `obs-lanvid`, and `LanVid Monitor` pin `C(t)` feedback to that port, keeping a dual `C(t)` receive path (`fd_cs6` / `fd_cs4`).

4. **Hardware Verification (`T30` / `T31` on-device, `T01..T31` on all hosts):**

| Platform / Silicon | Gate checks | Result |
|---|---|---|
| **`macOS ARM64`** (`Apple M1 Pro`) | CTest (`ullc_tests` `T01..T31`, `rans4_m3_smoke`, `metal_probe_smoke`, `burst_probe_loopback_smoke`, `test_metal_m6`) + `check_no_fp.sh` | **`5/5` PASS**, `7/7` objects **`0` FP instructions** |
| **`iOS ARM64`** (`iPhone 13 mini`, `Apple A15 GPU`, `simdWidth = 32`, `Apple7`) | On-device `T30` (real A15 combo frame, `'420f'` / OBMC / E-DCT / Recon+Deblock) + `T17` `±48 px` shear + `T31` | **`0 LSB`** on all stages; `Metal FNV-1a = 0xfd07dccbda5d0854 == CPU`; shear `0x287e35ba36af885a == CPU`; `T31` PASS; `7/7` objects `0` FP; `0` private SPI |
| **`Android ARM64`** (`Pixel 8 Pro`, `Pixel 3`) | Signed release build + `check_no_fp.sh` | `7/7` objects **`0` FP instructions** |
| **`Windows x86_64`** (`Ryzen 7 7700` + discrete `Radeon RX 570`) | `ullc_tests.exe`, `lanvid_tests.exe`, `check_no_fp_win.ps1`, `ullc_test_d3d11_m5.exe` | `T01..T31` PASS; `2/2` PASS; `7/7` objects `0` FP; `T25-Silicon` `0 LSB` (`P50 = 1,868.8 µs`), kill-failover `16.46 ms`, `T27` epoch/resolution switch `0 LSB`, `T28` pool takeover `16.38 ms`, `T29` consumer refcount + urgent `C(t) = 0.107 ms` |

   **`Apple A15` stage profile (on-device `T30`, `1080p`, after `k3 -> k7a` prediction reuse):**

| `k0` unpack `'420f'` | `k1` pyr4 + coarse ME | `k2` fine ME | `k3` OBMC pred | `k4` E-DCT | `k5` probe `1/4` (`1/8`) | `k6` quant `b0` / rest | `k7` recon + deblock | `cb1b` |
|---|---|---|---|---|---|---|---|---|
| `251.2 µs` | `1,678.6 µs` | `1,706.8 µs` | `5,233.0 µs` | `380.4 µs` | `1,711.8 µs` (`842.1 µs`) | `64.0 / 480.6 µs` | **`1,437.3 µs`** | **`2,669.0 µs`** |

   The live `1080p60` GPU pipeline on `Apple A15` measured **`Metal = 8.86–10.62 ms` (`b0 = 6.64–7.54 ms`)** in steady state.

5. **Live Over-the-Air Topology A (`iPhone 13 mini` Wi-Fi 6 with Bluetooth + AirDrop enabled $\to$ Wi-Fi 6 router $\to$ Windows `Realtek 2.5GbE`, Primary `LanVid Monitor` on `Radeon RX 570` + Secondary SHM OBS consumer):**
   - **Cross-Silicon Bit-Exactness Over the Air:** `25 / 25` (`100.0%`, `hash_err = 0`) audited reference slots reconstructed by Apple Metal on `Apple A15` matched the 3-pass integer HLSL CS 5.0 reconstruction on `Radeon RX 570` exactly (64-bit `FNV-1a`).
   - **Duplex WMM Feedback:** `ctrl_rx = 854`, **`dscp48 = 854` (`100.0%`)** `C(t)` packets kept `CS6 / AC_VO` marking end-to-end (Windows `QoS2` $\to$ switch $\to$ Wi-Fi 6 AP $\to$ iOS canonical control port).
   - **AWDL & Lens Switching:** `AWDL_surv = 24` survived radio excursions and **`idr = 0`** across live `ep = 1 (1x) -> 2 (0.5x) -> 3 (Front) -> 4 (1x)` switching and a live `PREVIEW -> ON_AIR` Tally promotion.
   - **iOS Sensor & GPU Timing:** `HAL = 7.09–12.34 ms` (`hal_p95 = 8.71–13.44 ms`; the higher values occur on the front camera), `Metal = 10.62–13.12 ms` (`b0 = 7.54–10.26 ms`), `RTT = 30.9–38.3 ms`.
   - **Simultaneous Zero-Copy Reception:** Primary `LanVidMonitor.exe` reconstructed `855` frames (`event_wake_presents = 852`); the simultaneous Secondary SHM OBS consumer read the same KMT textures (`kmt_opens = 3`, `acquired_frames = 776`, `last_seq = 855`).

6. **Heterogeneous iOS (Apple Metal) + Android (Vulkan) Production in `OBS Studio 33.0.3` + Zero-Argument `LanVid Monitor`:**
   - `iPhone 13 mini + Pixel 8 Pro`: `66.55 Mbps` OBS-only vs `60.28 Mbps` OBS + Monitor (`ratio = 0.91×`); `iPhone 13 mini + Pixel 3`: `62.82 Mbps` vs `62.70 Mbps` (**`ratio = 1.00×`**, no duplicated UDP traffic: Monitor attaches as Secondary SHM).
   - `10` Studio Mode cuts between `Program (35 Mbps, 0 µs hold)` and `Preview (12 Mbps + Quasi-TDMA)` completed cleanly. Closing OBS while `LanVidMonitor.exe` stayed open triggered seamless `WAIT_ABANDONED` Primary takeover with **`0` `LVSP_ULLC_STOP`** sent to the cameras; reopening OBS re-attached both cameras as `SECONDARY SHM` (`60.00 / 60.00 FPS`).

7. **4-Panel 240 fps Optical Glass-to-Glass Certification (`Google Pixel 3` @ `1280×720p240`, `4.167 ms` step, `0.844 ms` shutter, `4,202` frames, $\Delta y = 0.0\text{ px}$, $N = 38$ transitions per target):** `iPhone 13 mini` (`1080p60` Apple Metal, `ON_AIR`) $\to$ Wi-Fi 6 $\to$ `2.5GbE` $\to$ OBS Studio Primary + `LanVid Monitor` Secondary Zero-Copy SHM (`ullc_is_primary = 0`, `64,392` tearing presents, `Radeon RX 570`). All four ROIs (`Stimulus | LanVid Monitor | OBS PVW | OBS PGM`) are sampled on the identical horizontal CMOS row. Display chain: the same `3840×2160 @ 59.94 Hz` UHD TV on the motherboard iGPU HDMI output (cross-adapter scanout from `Radeon RX 570`, see §7.7) that was used for the documented Gate M5 / M5.1 measurements.

| End-to-End Display Target (`3840×2160` UHD TV via iGPU, cross-adapter) | `Gate M5` `Galaxy S21` `30 fps` `P50` | `Gate M5.1` `Pixel 8 Pro` `60 fps` Vulkan `P50` | **`Gate M6` `iPhone 13 mini` `60 fps` Apple Metal** `P50 / P95 / P99 / Max / Min` | `Δ P50` vs `Gate M5.1` |
|---|---|---|---|---|
| **`LanVid Monitor`** (`ALLOW_TEARING`, Secondary SHM) | `182.64 ms` | `160.35 ms` | **`118.83 / 136.28 / 137.75 / 138.13 / 97.56 ms`** | **`-41.52 ms`** |
| **`OBS Studio PVW`** (`obs-lanvid` sync GPU `video_render`) | `200.92 ms` | `163.49 ms` | **`130.14 / 160.23 / 174.89 / 181.96 / 96.36 ms`** | **`-33.35 ms`** |
| **`OBS Studio PGM`** (`obs-lanvid` sync GPU `video_render`) | `192.13 ms` | `163.76 ms` | **`132.21 / 161.55 / 175.59 / 182.55 / 95.86 ms`** | **`-31.55 ms`** |

   - **Causal Budget Decomposition:** On the same display chain, the `iPhone 13 mini` path is `31.6–41.5 ms` faster at `P50` than `Pixel 8 Pro` (`Gate M5.1`), which points mainly at the capture front-end (`HAL = 7.09–12.34 ms` reported by the iOS transmitter vs `t_hal = 42.86 ms` on `Camera2 TEMPLATE_PREVIEW`; the two HAL counters are measured differently, so this attribution is indicative). The remaining G2G time is dominated by the display-side term $L_{\text{DWM+TV}}$ of §7.7 (cross-adapter DWM copy + UHD TV scaler), which a single-monitor optical loop cannot cancel ($\Delta t_{\text{G2G}} = T_{\text{ULLC}} + L_{\text{DWM+TV}}$). `OBS PVW / PGM` add `+11.3 / +13.4 ms` at `P50` over tear-allowed `LanVid Monitor` (< one `60 Hz` compositor frame), and `PVW` and `PGM` track each other to within `2.1 ms`, confirming no extra frame queue in the `obs-lanvid` shared ring.
   - **Display Chain Caveat:** An earlier `Pixel 8 Pro` reference of `61.40 ms` (`Monitor`) / `73.57 ms` (`OBS PGM`) was taken on a different `1920×1080` display configuration and is **not** directly comparable to the UHD-TV figures above; comparing against it requires re-measuring `Gate M6` on that same display.

## 9. Gate M6.1 Multi-Process Hardening, Chaotic Churn Certification & Multicam Alignment Delay

1. **`0xc0000409` Root Cause (`LanVidMonitor.exe` minidump post-mortem):** `__fastfail(5)` (`FAST_FAIL_INVALID_ARG`) raised by the MSVC STL `_Deallocate` big-block alignment check inside `std::vector<uint8_t>::~vector` at the epilogue of `qr_encode()` (UI thread: `tick_and_render -> render_monitor_view -> render_empty_state_card -> draw_qr_box -> qr_encode`). The vector's `_Myend` on the stack had a single byte overwritten with `0x01` (`...7d29 -> ...0129`). The writer was not the QR encoder: `UllcD3d11ReceiverEngine::start()` captured a **stack-local** `std::atomic<bool> initial_election_done` by reference into `rx_thread_`, and a Secondary keeps storing `true` into it every `1 ms` poll long after `start()` has returned, scribbling `0x01` into whatever UI frame later reuses that stack slot. **Fix:** the flag is owned by `Impl` (`initial_election_done_`); the same latent pattern (`tx_socket_init_done`, store after the `60 ms` start timeout) is fixed in the Android transmitter.
2. **Persistent Primary Re-Bind:** after `TerminateProcess` of a Primary, its threads die first (owner mutex `-> WAIT_ABANDONED` immediately) while its UDP socket is closed later during handle-table rundown. A newly elected Primary whose bounded bind retry expired previously stayed socket-less until its next restart; it now re-binds the inherited / configured port every `2 ms`.
3. **`T32` Chaotic Primary/Secondary Process Churn (`ullc_test_d3d11_m5`, `--t32-only [seed]`):** `20` cycles under a continuous `60 fps` sender: `3` concurrent process starts `0..200 ms` apart, a concurrent replacement start, `TerminateProcess` of the current Primary and of a Secondary at random `0..200 ms` offsets, plus random in-process engine restarts; every child opens the published KMT textures on the receiver's own adapter and runs a `32 KiB` stack canary in the exact frame depth of `start()`. The pre-fix receiver fails deterministically (**`2` canary hits in cycle `1`**); the fixed receiver passes on `RX 570` with **`0` crashes, `0` `0xc0000409`, `0` canary hits, `0` handle growth** (parent / children), hot Primary re-election + socket bind `P50 = 19.7–22.4 ms`, `Max = 26.8–35.96 ms` (bounded by OS process teardown, `exit = 10–46 ms`), across seeds `0x1F2E3D4C`, `0x00C0FFEE`, `0x5EED0032`.
4. **8-Slot KMT Ring & Multicam Alignment Delay (`T33`):** `UllcShmRingLayout` `v3` publishes `8` slots backed by `8` `D3D11_RESOURCE_MISC_SHARED` `BGRA8` textures (`+5 × 1080p ≈ 41.5 MB` VRAM). `acquire_shared_frame_delayed(min_seq, d)` returns slot `(published_seq − d) mod 8` for `d = 0..4` frames (`0..66.7 ms @ 60 fps`) — index arithmetic only, `0` copies / allocations — validated by `frame_seq`, a `2`-slot writer guard and the KMT `ring_generation`. `obs-lanvid` exposes it per source as *Multicam Alignment Delay (frames @ 60 fps)* (default `0`), e.g. `2` frames on an `iPhone 13 mini` source (`~42 ms` PGM) to line up with a `Pixel 8 Pro` source (`~74 ms`). OBS and Monitor KMT caches hold `8` textures so delayed reads never re-open shared resources.
5. **`Apple A15` entropy stage:** the live `IosUllcLiveTransmitter` smoke reports `rANS4 = 0.86 ms` (3-way NEON workers, overlapped with `k7` reconstruction) and `enc = 11.12 ms` total per `1080p` frame.

## 10. Gate M6.2 `Apple A15` Clock Metrology, GPU-Resident `Δ*` Solve & One-Burst Frame Submission

All numbers: `iPhone 13 mini` (`Apple A15 GPU`, `simdWidth = 32`, `Apple7`), real `combo_a15` `1080p` pair, hardware `GPUEndTime - GPUStartTime`. `T30` (real + `±48 px` shear) stays **`0 LSB`** with unchanged `FNV-1a` (`0xfd07dccbda5d0854`, `0x287e35ba36af885a`); `T34` `48 / 48` fields **`0 LSB`**.

1. **Apple AGX idle-clock law (measured, not modelled).** The fused `cb0` chain `k0..k5` submitted as one command buffer, queue depth 1, with an artificial CPU idle gap before each commit:

| GPU idle gap before the CB | `0` | `0.1 ms` | `0.3 ms` | `1 ms` | `3 ms` |
|---|---|---|---|---|---|
| `k0..k5` chain (`Apple A15`) | **`2.89 ms`** | `3.06–3.36 ms` | `4.64–5.88 ms` | **`10.81 ms`** | `10.85 ms` |
| `k0..k5` chain (`Apple M1 Pro`) | `1.19 ms` | `1.19 ms` | `1.20 ms` | `1.90–2.46 ms` | `3.80 ms` |

   After roughly `0.3 ms` of empty GPU queue the A15 firmware parks the GPU clock about `3.4–3.75x` lower and does not ramp it back up within a `10 ms` command buffer. The fused chain itself costs only `+2 %` over the sum of its isolated stages (`2.78` vs `2.72 ms`). Command-buffer encoding (serial, concurrent with `MTLBarrierScopeBuffers`, or one encoder per stage) makes no difference (`2.78 ms` each). The hypothesis that the SLC spills to LPDDR4X was measured and rejected.

2. **Invariant silicon ceiling (Mode A, `SustainedPeak`).** A `>= 300 ms` gap-free pre-heat is followed by each stage as a pipelined command-buffer stream (`<= 3` in flight).

| `k0` | `k1` | `k2` | `k3` OBMC | `k4` E-DCT | `k5` probe `1/4` | `k6` `b0` / rest | `k7` recon + deblock | `Σ k0..k7` |
|---|---|---|---|---|---|---|---|---|
| `105 µs` | `406 µs` | `794 µs` | **`510 µs`** | **`282 µs`** | `717 µs` | `50 / 290 µs` | `884 µs` | **`4.04 ms`** (`4.17 ms` @ `65 Mbps`) |

   `k3 / k4 = 1.81` on both clock shelves. The `k3_obmc_pred` rework cut its cycle count by `6.7–7.5x` versus Gate M6.1 (`k3 / k4 = 12.3–13.8`).

3. **GPU-resident `Δ*` solve and one-burst submission.**
   - `k5b_solve_delta` (`1 × 32` threads) is appended to `cb0` after `k5_probe_only` and a buffer barrier. It does the following:
     - sums the `32` probe stripes into the `12` bins (`R_all`, `R_U0+U1`);
     - reproduces `solve_frame_delta_nonref_aware_q4`: monotone envelope in exact integers, log–log interpolation in `precise` float, solved against the `R_U0+U1` curve (bins `6..11`) when `ref_excludes_l2 == 1`;
     - copies the `Δ`-dependent words from a host-built `LUT[Δ]` (`Δ ∈ [16, 768]`, `26` words per row) into `params_b0`, `params_rest` and `recon_params`.
   - The LUT is generated by the same `fill_step_tables_from_grid` and `scale_step_q4` code as the CPU path, so `k6` and `k7` consume bit-identical words for a given `Δ`.
   - `cb0`, `cb1a` and `cb1b` are committed back-to-back with no CPU wait inside the frame. The CPU reads `Δ*` from `rc_state` in the Batch 0 completion handler.
   - A CPU reference solve on the same GPU-summed probe bits checks every frame. Over `650+` real-content frames on A15 and `780+` on M1: **`max |Δgpu − Δcpu| = 0` q4**.

4. **Fused 3-CB frame timings (`Apple A15`).**

| Mode | `tx_crit = cb0 + cb1a` P50 (P95) | `total_gpu` P50 (P95) | Frames `> 16.67 ms` / drops | Note |
|---|---|---|---|---|
| A, back-to-back, CPU `Δ*` (before) | `9.75 ms` | `14.47 ms` | — | whole frame on the low clock shelf |
| **A, back-to-back, GPU `Δ*` one burst** | **`5.59 ms` (`6.35`)** | **`8.28 ms` (`9.16`)** | — | `~0.9 ms` CPU gap between frames still resets the clock |
| B, paced `60.00 fps` × `180` (no camera, reference) | `9.82 ms` | `14.52 ms` | `0` | `11 ms` idle per frame → low shelf; a `750 µs` 1-WG pre-ignition pulse has no effect |
| **C, live `AVCaptureSession` `1080p60`, fixed `35 Mbps`** | **`3.71 ms` (`3.80`)** | **`8.46 ms` (`8.74`)** | `drop_busy = 0`, `IDR = 0` | `span = 8.57 ms`; live `rANS4 = 1.82 ms`, queue P95 `0.69 ms` |

   In the live camera path the TX-critical part (`cb0 + cb1a`) already runs near the warm clock. The background `cb1b` (`k6` Batches `1..7` + `k7`) still takes `~4.7 ms` against `1.17 ms` at peak. The `5.5 ms` total-GPU target of Gate M6.2 is therefore met only at the silicon ceiling (`Σ k = 4.04 ms`), not in fused real-time cadence. Closing that gap needs cross-frame continuity of GPU work and stays an open item.

5. **NEON `rANS4` (`QOS_CLASS_USER_INTERACTIVE`, real quantized frames):** `35 Mbps`: `0.62 ms` (P95 `0.74`), `65 Mbps`: `0.97 ms` (P95 `1.05`), live `1 + 3`-thread layout.

## 11. Gate M5.2 Live Exam: Real Phones, 2 → 4 Cameras into One OBS + LanVid Monitor (`RX 570`)

**Setup.** One OBS 1080p60 session in studio mode on the Windows studio PC (`Radeon RX 570`, Realtek 2.5GbE, `5 GHz` Wi-Fi 6 router). Four `lanvid_source` items in Auto Tally `35M / 12M`; the iPhone has `+2` frames of multicam alignment. LanVid Monitor runs as a Zero-Copy Secondary. A scripted rig drives the run: Cut via an OBS hotkey, scene preview hotkeys, Monitor camera tabs `1..4`, and a graceful OBS close / relaunch. The Mac drives the phones on the same wall clock: `adb` taps for the Pixel 8 Pro lenses, and `--lens-cycle-at` / `--ullc-telemetry-log` launch arguments on the iPhone.

| Stage | Cameras | What ran |
|---|---|---|
| A (`0..95 s`) | iPhone 13 mini (`A15` Metal) + Pixel 8 Pro (`Mali-G715` Vulkan) | `9` Cuts iOS ↔ Android; lens `1x → 0.5x → Front → 1x` on both, a new `epoch_id` each time; Monitor pinned to the iPhone |
| B (`82..195 s`) | + Galaxy S21 (`Mali-G78`) + Pixel 3 (`Adreno 630`), joined over mDNS while A kept streaming | PGM rotates through all 4 cameras every `15 s` (`6` Cuts); Monitor switches camera tabs every `15 s` |
| Failover (`195..246 s`) | 4 cameras | OBS closed gracefully → Monitor takes over (`takeovers = 1`) → OBS relaunched (`0` LVSP reconfig) |

**Results (second run, room lit, iPhone on the studio Wi-Fi).** Bit rates are what left the phone's socket, including EW-RLC repairs. Partial = frames published with missing superblocks; the column covers both OBS sessions, before and after the relaunch.

| Camera | Resolution, fps | PGM / PVW Mbit/s | FEC-healed pkts | Partial frames | RTT P50 (DLSR, kernel RX stamp) | C(t) CS6 | IDR | RX 570 GPU / frame |
|---|---|---|---|---|---|---|---|---|
| iPhone 13 mini | 1080p **59.5** | **34.8 / 11.6** | 12 404 | 70 / 12 933 (`0.5 %`) | **2.25..2.84 ms** | 100 % DSCP 48 | **0** | 1.26 ms |
| Pixel 8 Pro | 1080p **59.7** | 34.2 / **26.0** | 15 117 | 473 / 12 707 (`3.7 %`) | 3.25..4.89 ms | 100 % DSCP 48 | 0 | 1.20 ms |
| Galaxy S21 | 1080p **29.8** (Camera2 max 30) | 25.2 / 15.1 | 5 837 | 302 / 4 047 (`7.5 %`) | 3.74..5.42 ms | 100 % DSCP 48 | 0 | 1.19 ms |
| Pixel 3 | **720p** ~20 (encode-bound) | 17.4 / 6.5 | 4 246 | **0** / 2 415 | 1.94..2.19 ms | 100 % DSCP 48 | 0 | 0.57 ms |

- **RX 570 GPU.** The sum is about `4.2 ms` per 60 fps frame period for four streams (`~2.5 ms` with two). Engine load during Stage B was `13..17 %`. Both OBS and Monitor ran on the RX 570.
- **Realtek NIC inbound.** About `74 Mbit/s` in Stage A (OBS + Monitor) and `85 Mbit/s` after the OBS relaunch with 4 cameras.
- **Monitor and the TDMA table.** The Secondary Monitor kept its camera live through the OBS close (`7.7 Mbit/s` while alone). `Local\LanVidTdmaTable` handed out Preview holds of `500..5000 µs`; ON AIR cameras got `hold = 0`.

**Findings — what the exam proved and what it did not.**
1. **The iPhone meets every M5.2 target live.**
   - `0` IDR, `0` FNV drift;
   - PGM `34.8` and PVW `11.6 Mbit/s`;
   - RTT under `3 ms`;
   - clean slots `3..4/5`;
   - `100 %` CS6 C(t).
2. **Android TX now has the Darwin wire-rate fixes.** Commits `9cd4972`, `1544e89`: 2 MB sndbuf, capacity gate, drained C(t) with a `SO_TIMESTAMPNS` → `CLOCK_MONOTONIC` kernel stamp, closed rate loop, Preview FEC profile, `kAlfInFlagDropL2`. The commits also fix the wire tally and FEC tag, which used to be inverted. The S21 and Pixel 3 then hold their Preview targets.
3. **The Pixel 8 Pro does not reach `12M` in Preview.**
   - The solver sits at `LUT[Δ = 768]` with L2 already cut (`rc = 0.86`, frozen by anti-windup).
   - Its sensor noise at night ISO leaves `L0 + L1` alone at `~25 Mbit/s`.
   - Correction from Gate M7 (section 12): noise was not the only cause. In this run the phone predicted from a single reference slot (`slots = 1/5` in 73 of 112 log lines), because early acks were dropped.
   - Gate M7 also halves the Preview cadence instead of raising `Δ`.
   - Its `3.7 %` partial frames were put down to the radio here. Gate M7 found a receiver fault that produces exactly this pattern; with it fixed, the M7.1 run measured `0.13 %`.
4. **Galaxy S21.** Its public Camera2 API tops out at `30 fps`. The app now picks the fastest fixed range (`[30, 30]` rather than `[8, 30]`), so a dark room no longer drops it to `25 fps`.
5. **Pixel 3 (`Adreno 630`).**
   - At 1080p60 it encodes in `~110 ms` per frame and hits thermal `4`.
   - At 720p it takes `~48 ms`, i.e. `~20 fps`, so it runs at 720p.
   - On the wire it has `0` partial frames.
6. **The first run showed two setup prerequisites, not codec faults.**
   - The iPhone must be on the studio Wi-Fi. When it is reachable only over USB link-local, OBS cannot resolve it.
   - The studio must be lit.

**Windows setup for the Suite installer.** `scripts/setup_windows_qos_firewall.ps1` in `lanvid` does three things idempotently:
- `NetQosPolicy` DSCP 48 for `obs64.exe` and `LanVidMonitor.exe` from UDP `51220..51235`;
- `QWAVE` service set to Automatic;
- an inbound firewall rule for UDP `51220..51235`.

Running it a second time changes nothing. The installer runs it on install and with `-Uninstall` on removal.

**Scheduler-sensitive gates.**
- T28 crash path: first frame after the bind `<= 35 ms`, total `<= 60 ms`. About two 60 fps frame periods: the bind can complete just after Batch 0 of the current frame was lost, so the receiver waits for the next frame's Batch 0, then decode and one Windows scheduler quantum.
- T36 cross-process cut → urgent C(t): `< 2.5 ms`; typically `0.2 ms`.
- Five back-to-back runs of the D3D11 suite, all `12 / 12` green:

| GPU | T28 rebind | T28 first frame after bind | T28 first GPU frame |
|---|---|---|---|
| `Radeon RX 570` | `13.1..14.5 ms` | `18.9..26.0 ms` | `34..40 ms` |
| `GeForce GTX 1070 Ti` | `27.5..38.1 ms` | `14.8..25.0 ms` | `51.2..52.9 ms` |

## 12. Gate M7.1: Android Preview Rate, Thermal Guard, Seamless Audio & Four-Camera Control Run

**Status: closed** by a six-minute run with all 4 phones into OBS + LanVid Monitor on the RX 570. Three figures miss their target and are listed at the end.

**What changed.**

| Area | Change |
|---|---|
| Preview cadence | 30 fps off air. The stride follows the real sensor rate, so a 30 fps sensor is not cut to 15 |
| Noise reduction | `NOISE_REDUCTION_MODE_MINIMAL` is the default on Pixel phones again (`ullc_nr fast` overrides). The S21 keeps `FAST`, as before M7 |
| Thermal guard | `SEVERE (3)`: 720p30 and the `1/8` probe. `CRITICAL (>= 4)`: 720p15, `1/8` probe, forced `RefExcludesL2` + `DropL2`. Back to 720p30 at `3`, to normal at `<= 1`. `3 <-> 4` keeps the epoch |
| Receiver: completion | A frame is complete when every superblock has all its layers. The old check used the layer mask of the last packet for the whole frame, so a frame could close before its L2 arrived (test `T39`) |
| Receiver: quiet gap | If L0 is complete, wait `4 ms` of silence before closing, because Preview sends L1 as `AC_BK` and it lands last |
| Android TX: early acks | The receiver acks a frame within a few ms, often before the phone has finished its own CPU reconstruction. That ack was dropped, and the encoder went on predicting from the last anchor. It is now applied when the reconstruction lands |
| LVSP counters | The plugin logs, every 10 s per ULLC source: microphone packets, PCM handed to OBS, jitter buffer, peak, intercom packets in and out, longest pause between microphone packets |
| Android intercom | Opening the intercom no longer changes the audio mode or opens a second recorder. Its output is opened once, playing silence, before the camera microphone starts; the intercom takes a copy of the same microphone stream |
| Receiver: iPhone audio | The hub accepted PCM16 microphones only. The iPhone sends Float32, so it was silent in OBS. Both formats now work |

**Early-ack fix, bench on the S21** (720p30 Preview, about `4.2 Mbit/s` both times): `Δ` fell from about `200` to `42`, clean slots rose from `2/5` to `5/5`, reference-slot hash drift `0` in 32 checks.

**Run №2 vs Gate M7.1.** Run №2 had no thermal guard, so the Galaxy S21 and Pixel 3 bit rates are not like for like. In this run the S21 was at `SEVERE` (720p30) from the start, because it was warm; the Pixel 3 went to `SEVERE` after about 1.5 min and to `CRITICAL` after about 3 min. Bit rates are what left the phone; partial frames cover both OBS sessions.

| | Run №2 | Gate M7.1 |
|---|---|---|
| **iPhone 13 mini**, 1080p60, PGM / PVW | 34.8 / 11.6 Mbit/s | 34.9 / **6.1** Mbit/s |
| partial frames | 70 / 12 933 (`0.5 %`) | 5 / 13 739 (**`0.04 %`**) |
| RTT P50 | 2.25..2.84 ms | 2.29..3.13 ms |
| clean slots, IDR | 3..4/5, 0 | 4..5/5 (2/5 in the first lines), 0 |
| **Pixel 8 Pro**, 1080p60, PGM / PVW | 34.2 / 26.0 Mbit/s | 34.7 / **10.2** Mbit/s |
| partial frames | 473 / 12 707 (`3.7 %`) | 15 / 11 343 (**`0.13 %`**) |
| RTT P50 | 3.25..4.89 ms | 4.31..4.56 ms |
| clean slots | mostly 1/5 | **5/5** |
| **Galaxy S21**, PGM / PVW | 1080p30: 25.2 / 15.1 Mbit/s | 720p30 (`SEVERE`): 12.2 / 4.3 Mbit/s |
| partial frames | 302 / 4 047 (`7.5 %`) | 83 / 10 193 (`0.8 %`) |
| RTT P50 | 3.74..5.42 ms | 4.00..4.59 ms |
| clean slots | mostly 1..3/5 | **5/5** |
| **Pixel 3**, 720p, normal, PGM / PVW | 17.4 / 6.5 Mbit/s | 35.6 / 6.0 Mbit/s |
| `SEVERE` / `CRITICAL`, PGM | — | 11.0 / 6.2 Mbit/s |
| partial frames | 0 / 2 415 | 1 / 7 262 |
| RTT P50 | 1.94..2.19 ms | 1.58..1.87 ms |
| clean slots | 5/5 | 4..5/5 |
| C(t) with DSCP 48, all phones | 100 % | 100 % |
| Realtek 2.5GbE inbound, 4 cameras | 74..85 Mbit/s | **54.9..62.3** with the iPhone or Pixel 8 Pro in PGM; 33.5..64.3 over all steps |
| RX 570 load, OBS + Monitor | 13..17 % | **10.4..11.7 %** |

- **PGM rotation:** 16 cuts, every camera in PGM four times, the other three in Preview.
- **Failover:** OBS closed, Monitor took over once (`6.1 Mbit/s` while alone), OBS came back.
- **Sensitivity to motion and heat:** an earlier run the same evening, with the Pixel 8 Pro being moved and the S21 at 1080p, gave `17 Mbit/s` Pixel 8 Pro Preview, `1.0 %` partial frames and `48..83 Mbit/s` on the NIC. The figures above are for phones that stand still.

**Microphone and intercom next to the video.** Intercom switched on and off twice on the three Android phones, in the air, with 4 cameras streaming.

| | Before | Gate M7.1 |
|---|---|---|
| Longest pause in the phone's microphone reads | 200..1 600 ms | **<= 34 ms**, the same as with the intercom closed |
| Longest pause between microphone packets at the PC, 10 s windows with a switch | 200..1 600 ms | **27..41 ms** |
| PCM handed to OBS per 10 s | 10.0 s, minus the dropout | 10.0 s |
| iPhone microphone in OBS | silent | peak `-29..-44 dBFS` |

The PC figure has about `4 ms` of measuring resolution. One pause of `83 ms` (Pixel 3) came with no intercom switch, so it belongs to the network.

**Missed targets.**
- Pixel 8 Pro Preview: `10.2 Mbit/s` against `6..9`. The solver is at `Δ = 768` with L2 cut, so there is nothing left to cut at 30 fps.
- Microphone pause: `27..41 ms` at the PC against `20..30 ms`. The phones read the microphone in bursts of up to 34 ms, with or without the intercom.
- Galaxy S21 partial frames: `0.8 %`. Not investigated; the `< 0.2 %` target was set for the Pixel 8 Pro.

**Not tested:** echo cancellation in the new intercom path (the app no longer enters `MODE_IN_COMMUNICATION`), and intercom switching on the iPhone.

**Deferred to Gate M8:** HEVC fallback at `CRITICAL`, zero-copy `AHardwareBuffer`, quantization on the Vulkan GPU.

## 13. Gate M8-A: Full-GPU Vulkan Encoder on Android

**Status:** pixel parity certified on desktop Vulkan (test `T40`). The live path compiles into the Android app but **has not run on a phone yet**; speed on the phones is measured at the start of M8-B.

**What used to run on the CPU in every frame**, and where it runs now:

| Stage | Before | Gate M8-A |
|---|---|---|
| Intra/inter decision and residual | 3 CPU threads | GPU `k1` |
| E-DCT and rate probe | GPU, then a blocking `vkWaitForFences` | GPU, no wait in the encoder thread |
| Probe and coefficient readback | about `6 MB` per 1080p frame | none |
| `Δ*` solve | CPU | GPU `k5b`; the step words come from a host-built `LUT[Δ]`, `Δ = 16..768` |
| Quantization | 3 CPU threads, whole frame before the first packet | GPU `k6a` (batch 0) and `k6b` (batches 1..7) |
| Reference slot and deblocking | CPU, background thread on the small cores | GPU `k7a` (dequantize, IDCT, OBMC), `k7b` (Pass V), `k7c` (Pass H) |
| Reference slots | CPU memory | `DEVICE_LOCAL` |

What stays on the CPU: the copy of the camera planes into the upload buffer (M8-B removes it with `AHardwareBuffer`), rANS4, FEC and sending.

**Frame layout.** Three command buffers are submitted one after another, each with its own fence: (1) `k1`..`k6a`, (2) `k6b`, (3) `k7`. The sending thread starts rANS4 on batch 0 at the first fence. The GPU writes `QuantizedSuperblock` directly, so the struct is now 387 whole words (1548 bytes). If the Vulkan device is lost, the encoder goes on with the CPU path from a new anchor.

**Test `T40`** (`ullc_test_vulkan_tx_m8`; the name `T39` was already taken in §12). Radeon RX 570, the PC's integrated Radeon, GeForce GTX 1070 Ti, each:

| Check | Result |
|---|---|
| Superblocks, GPU against a scalar CPU reference (1080p and 720p, `ref_excludes_l2` 0 and 1, `Δ` from 16) | 94 080 compared, **0** different |
| Reference slots Y/Cb/Cr, all five, incl. `±48 px` shear, random and out-of-frame motion vectors | **0 LSB** |
| `Δ*` GPU against CPU | 112 solves, largest difference **0** (limit 1) |
| Slot hash against Metal `T30`, 1080p frame | `90e56b57d3701ad6`, equal on Vulkan, Metal and CPU |
| Slot hash against Metal `T30`, `±48 px` shear | `287e35ba36af885a`, equal on Vulkan, Metal and CPU |

`T30` was recorded on an Apple silicon Mac with its synthetic frame pair (`ULLC_T30_VEC_DIR`).

### Gate M8-B: Android Zero-Copy (`AHardwareBuffer` → Vulkan) and Galaxy S21 1080p60

**Status:** closed and validated on Galaxy S21 (Mali-G78, Exynos 2100, SBWC), Pixel 8 Pro (Mali-G715, Tensor G3, AFBC), and Pixel 3 (Adreno 630) against the Windows D3D11 receiver on 2× NVIDIA GeForce GTX 1070 Ti.

**Zero-copy input (`k0_ahb_to_planar`):**
- Native `AImageReader_newWithUsage(..., AIMAGE_FORMAT_PRIVATE, ...)` with `AImage_acquireLatestImageAsync` replaces Java `ImageReader(YUV_420_888)` and eliminates CPU/JNI plane copies (`prep = 0.0 ms`); automatic fallback to `YUV_420_888` remains active when `VK_ANDROID_external_memory_android_hardware_buffer` is absent.
- Vendor-compressed formats (`VK_FORMAT_UNDEFINED`, `externalFormat != 0`: Samsung SBWC, Google Tensor AFBC) are sampled through an immutable `VkSamplerYcbcrConversion` configured from `VkAndroidHardwareBufferFormatPropertiesANDROID` (`suggestedYcbcrModel`, `suggestedYcbcrRange`, chroma offsets) and written directly into `r.cur` as planar full-range BT.709 `Y8 / Cb8 / Cr8` (exact inverse of the D3D11 receiver's BT.709 matrix: black `Y=0`, white `Y=255`, neutral gray `Cb=Cr=128`; hot `1080p → 720p` downscale runs in the same pass via normalized coordinates).
- Imported `VkImage` / `VkDeviceMemory` / `VkImageView` / `VkDescriptorSet` handles are cached in a 12-slot LRU pool keyed by `AHardwareBuffer*` (purged on camera session close/reopen). Each `AImage` is held until `CB_A` (`fence[0]`) completes and immediately returned via `AImage_delete`.

**Galaxy S21 1080p60 unlock (`ConstrainedHighSpeed`):**
- Regular Camera2 sessions on Galaxy S21 are capped at `30.00 fps` by Samsung HAL. Opening `CameraConstrainedHighSpeedCaptureSession` (`createHighSpeedRequestList` + `setRepeatingBurst`) with a `PRIVATE` `AImageReader` using pure `AHARDWAREBUFFER_USAGE_VIDEO_ENCODE` (`0x10000`, paired with the matching-size preview surface) switches Exynos HAL into the binned `2016x1134` high-speed sensor mode (`1920x1080 @ 120` → 1/2 decimation to `60 fps` at zero GPU cost, discarding every second `AImage` before Vulkan; `240 → 60` 1/4 also verified with `t_hal = 30.6 / 38.3 ms`). Lenses without HighSpeed `1080p120` (`0.5x` ultrawide, Front) automatically fall back to a regular `PRIVATE` 30 fps session without dropping the stream.

**Effect of 0-MV in `k1`:** on static scenes (S21) `intra ≈ 3.0%` and `Δ ≈ 126..131`; during smooth camera motion (Pixel 8 Pro) 0-MV raises `intra` to `7.5..10.8%` and pushes `Δ` to `626..768`, while the closed-loop RC holds wire bitrate at `34.8 Mbit/s` (brief peaks up to `45.5 Mbit/s` when `Δ` saturates at `768`).

**M7.1 vs M8-A vs M8-B (1080p ON AIR 35 Mbit/s, Windows GTX 1070 Ti receiver):**

| Metric | M7.1 (CPU quant/recon) | M8-A (full-GPU VK, 60 s) | M8-B (VK + AHB zero-copy, 1080p60) |
|---|---|---|---|
| **Galaxy S21** (Mali-G78) FPS | 30.00 (720p30 in `SEVERE`) | 30.00 (1080p) | **59.50** (120→60) / **60.02** (240→60) |
| S21 encoder CPU `tot` / `prep` | ~32 ms / ~2 ms | 2.05 ms / 1.5 ms | **2.5..8.1 ms** / **0.0 ms** |
| S21 GPU / rANS4 | CPU-bound | 15.99 ms / 10.20 ms | **4.99..6.52 ms** / **5.94..6.83 ms** |
| S21 `t_hal` P50 / P95 | ~51 / 65 ms | 50.2 / 64.9 ms | **49.7 / 64.1 ms** (120→60) · **30.6 / 38.3 ms** (240→60) |
| S21 slot hash drift / clean slots | 0 / 5/5 | **0** (`694/694`) / 5/5 | **0** (`8 762/8 762` in 10 min) / 5/5 |
| S21 60 s thermal | `SEVERE` in 25 s | `L0` (all 60 s) | `L0` in 60 s; 10 min run: `SKIN 36.9→44.1 °C` (`L1` at 2 m, never `CRITICAL`) |
| **Pixel 8 Pro** (Mali-G715) FPS | 60.0 | 60.01 | **60.01** |
| Pixel 8 Pro encoder CPU `tot` / `prep` | 12..15 ms | 1.45 ms / 1.0 ms | **0.4..0.57 ms** / **0.0 ms** |
| Pixel 8 Pro GPU / rANS4 | — | 7.45 ms / 5.06 ms | **8.22..9.00 ms** / **4.44..4.48 ms** |
| Pixel 8 Pro `t_hal` P50 / P95 | ~44 ms | 45.8 / 63.4 ms | **38.4..45.7 / 43.2..52.1 ms** |
| Pixel 8 Pro slot hash drift / clean slots | 0 / 5/5 | **0** (`995/995`) / 5/5 | **0** (`11 803/11 803` in 10 min) / 5/5 |

**10-minute simultaneous Gate M8 thermal exam** (Galaxy S21 + Pixel 8 Pro, both starting 1080p60 ON AIR 35 Mbit/s into two GTX 1070 Ti receivers, `audit_hash=1`):
- **Galaxy S21:** `18 964` frames, **`13` partial (`0.1%`)**, `0.01%` late drops, **`8 762/8 762` hash matches (0 drift)** across hot `1080p60 → 720p30` thermal step at `t=2 m` (`SKIN 36.9 → 44.1 °C`, `bat 35.5 → 41.4 °C`, never `CRITICAL`), `5/5` clean slots, `0` IDR.
- **Pixel 8 Pro:** `27 773` frames, **`132` partial (`0.5%`)**, `0.04%` late drops, `3/35 918` busy drops, **`11 803/11 803` hash matches (0 drift)** across hot `1080p60 → 720p30` thermal step at `t≈5.5 m` (`bat 41.8 → 43.2 °C`, never `CRITICAL`), `5/5` clean slots, `0` IDR.
- **GTX 1070 Ti (2× simultaneous receivers):** `~0.79 ms` GPU recon at 1080p60 / `~0.50 ms` at 720p30, `53..81%` load at 2×1080p60 (low P-state clock) → `21..25%` at 2×720p30, `1 388 MiB` VRAM, `56..62 °C`, `0` GPU overload drops.

---

## 14. Gate M9 — Director 2×2 Quad Multiview, End-to-End Health Telemetry, Touch Lock & Post-M8-B Studio Lip-Sync

### 14.1. 2×2 Quad Multiview Architecture (`LanVid-Monitor`)
- **Single-window D3D11 SwapChain (`DXGI_PRESENT_ALLOW_TEARING`)** with instant switching between **Solo** (1 camera fullscreen) and **2×2 Quad Multiview** (up to 4 simultaneous cameras):
  - Keys `1..4` or clicking any assigned tile expands that camera into Solo at **0 ms** (zero receiver restart, reusing the already-bound KMT shared texture ring); keys `G` / `0` / `Esc` or the rounded **`2x2 Grid`** pill in the auto-hiding top bar return to the 2×2 grid.
- **Strict 1.0× network traffic (Secondary Zero-Copy + Primary Failover):**
  - Each of the 4 tiles owns an independent `UllcD3d11ReceiverEngine` keyed by `stream_id`. When `obs-lanvid` already owns a camera, the corresponding tile attaches in **Secondary Zero-Copy** mode (reads the 8-slot BGRA8 KMT ring + `UllcLiveStats` from `Local\LanVidUllcRing_<sid>`, zero extra UDP sockets and zero extra LVSP TCP connections). If OBS is closed or does not hold that camera, the tile promotes seamlessly to **Primary** via `Local\LanVidUllcOwner_<sid>`.
  - Aspect ratio `16:9` is preserved per tile (`fit_aspect` letterbox/pillarbox across `1080p` and thermally downscaled `720p`), and `VideoTexture::update_ullc_d3d11` automatically reopens KMT handles on `ring_generation` increments.
  - Empty slots (when fewer than 4 cameras are discovered via `_lanvid._tcp`) allocate no receiver engine and render a static dark waiting card (`"Очікування камери..."` / `"Waiting for camera..."`).
- **Minimalist per-tile HUD:** thin Tally border (Red = `ON AIR` / PGM, Green = `PREVIEW` / PVW, Neutral Gray = `STANDBY`), compact rounded status pill (slot index, camera name, resolution/FPS, wire bitrate, `SHM`/`PRI` role, battery % + charging flag, thermal warning badge `SEV`/`CRIT`), and live vertical Peak/RMS dBFS mic audio level meter (green → amber at `-12 dBFS` → red clip at `-1.5 dBFS`).

### 14.2. End-to-End Battery/Thermal Telemetry, Touch Lock & Auto-Diagnostics
- **Backward-compatible LVSP & SHM transport:**
  - `LV_UllcEpochInfo::reserved` (`uint16_t`, wire bytes `22..23`) carries packed camera battery telemetry (`bit 8` = `valid`, `bit 7` = `charging`, `bits [6:0]` = `battery_pct 0..100`) populated from Android `BatteryManager` and iOS `UIDevice.current.batteryLevel`/`batteryState` alongside `thermal_level` (`0..4`).
  - `UllcLiveStats` in `Local\LanVidUllcRing_<sid>` publishes `battery_pct`, `battery_charging`, `obs_tally_state`, `audio_peak_dbfs_x10`, `audio_rms_dbfs_x10`, and `diag_flags` (`bit 0` = integrated iGPU while discrete GPU present, `bit 1` = Windows `QWAVE` service stopped) at 10 Hz so both `obs-lanvid` and `LanVid-Monitor` Secondary tiles show identical health, audio levels, and warnings (`<= 15%` battery or `thermal >= SEVERE`).
- **PC Auto-Diagnostics (`obs-lanvid` + `LanVid-Monitor`):**
  1. **UDP Blocked (`> 1.5 s`):** LVSP connected with `0` UDP packets on `51220–51235` → warns to check Windows Firewall or router AP Isolation.
  2. **Integrated iGPU with discrete GPU present:** DXGI adapter check (`<= 1 GiB` VRAM selected while a `>= 2 GiB` discrete adapter exists) → warns to select High-Performance GPU.
  3. **QWAVE stopped:** Windows SCM `QueryServiceStatus("QWAVE") != SERVICE_RUNNING` → warns that reverse `C(t)` feedback lacks CS6 / DSCP 48 priority.
- **Mobile Production UX (Android Jetpack Compose & iOS SwiftUI):**
  - Rounded **Touch Lock** button on the viewfinder (hold ~1 s to unlock): absorbs accidental taps on lens, stop, settings, and gestures while keeping Tally frame border and compact status pill visible.
  - Lab/bench tools (`.y4m` capture, selftest, ASIC replay) remain collapsed under **Developer Tools** (`Інструменти розробника`).
- **Android Hardware AEC (Intercom):** `AudioInputStreamer` explicitly attaches `AcousticEchoCanceler.create(recorder.audioSessionId)` (`enabled = true`) on `VOICE_COMMUNICATION` capture alongside the pre-warmed `USAGE_VOICE_COMMUNICATION` loudspeaker `IntercomAudioOut`, preventing acoustic feedback during active PTT/IFB.

### 14.3. Post-M8-B Studio Lip-Sync Calibration Passport (Photon-to-OBS PGM)

| Camera Profile | Capture + HAL ($t_{\text{hal}}$ P50) | Encoder (GPU + rANS4 overlapped) | Wi-Fi + QDel P99 | D3D11 Recon + KMT | OBS Compositor | **Total Photon-to-OBS PGM** | `align_frames` vs Fastest | External Audio Bus (X32 / REAPER) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **iPhone 13 mini** (Metal 1080p60) | ~14.7 ms | ~8.5 ms (`tx_crit` 3.7 ms) | ~5.0 ms | ~1.5 ms | ~3.4 ms | **~33–42 ms** (typ. **42 ms**) | `+1` fr (vs Pixel 8 Pro) / `+1..2` (vs S21 120→60) | **+40 ms** (all-iOS) |
| **Pixel 8 Pro** (VK+AHB 1080p60) | 38.4 ms | ~10.5 ms (GPU 8.2 + rANS4 4.4) | ~5.0 ms | ~1.5 ms | ~3.4 ms | **~59 ms** *(was ~74 ms in M7.1)* | `0` fr (reference) | **+58–60 ms** (iOS `+1 fr` + Pixel 8 Pro) |
| **Galaxy S21** (VK+AHB HS 120→60) | 49.7 ms | ~8.5 ms (GPU 5.0 + rANS4 4.5) | ~5.0 ms | ~1.5 ms | ~3.4 ms | **~68 ms** | `0` fr (slowest) | **+65–68 ms** (mixed w/ S21 120→60) |
| **Galaxy S21** (VK+AHB HS 240→60) | 30.6 ms | ~9.5 ms (GPU 6.5 + rANS4 4.5) | ~5.0 ms | ~1.5 ms | ~3.4 ms | **~50 ms** | `0..+1` fr | **+50–58 ms** |

- **Key Post-M8-B Change:** Reducing Android VK+AHB encoder latency by ~15 ms brings Pixel 8 Pro down to **~59 ms** (only **~17 ms** behind iPhone 13 mini's ~42 ms), so **`align_frames = +1`** (16.7 ms) on iPhone now aligns iOS + Android flagships within `±1 ms` (down from `+2` frames in M7.1).
- **Internal LVSP Camera Microphone Alignment:** `obs-lanvid` drains 48 kHz stereo PCM16 from the Multi-Cam Hub (:5006) with monotonic 100 ms drift clamping (`obs_source_output_audio`) and applies `mic_sync_offset_ms` (`obs_source_set_sync_offset`), keeping base A/V skew within `±10 ms` at calibrated trim.

---

## 15. ULLC-HE ("LU13") High-Efficiency Profile, Causal Slot Bank, Wi-Fi Closed-Loop Rate Control & Remote Camera Control

### 15.1. ULLC-HE (`"LU13"`, `0x3331554C`) Cross-Silicon Coding Tools (0 FP in `ullc_normative`, 0 LSB TX == RX)
Implemented with 100% bit-exact (`0 LSB`) parity across **Android Vulkan 1.1** (`vulkan_tx_encoder`), **Apple Metal MSL 2.4** (`ullc_metal_encoder`), **Windows D3D11 HLSL CS 5.0** (`ullc_recon_cs50`), and **`ullc_normative` CPU** (`7/7` objects strictly `0` floating-point instructions):
- **4-Corner Bilinear Planar Spatial Intra (`intra_planar_luma_px`):** Four `4×4` corner sums of each `32×16` luma superblock (`tl7, tr7, bl7, br7` in `[0..127]`) and full-SB `16×8` chroma means (`cb7, cr7`) are packed into `mv_diff_qpel[0..2]` when `is_intra != 0` and `reserved[0]` bit 2 (`0x04`) is set, with integer power-of-two interpolation `>> 9` and neighbor `(0, 0)` Intra MV guard in `14-bit` `ExactOBMC`.
- **4-Class Perceptual Adaptive Quantization (`kAqClassScaleQ8 = {256, 176, 216, 336}`, `kAqClassInvScaleQ8 = {256, 372, 303, 195}`) & Chroma Step Refinement (`208/256`):** Allocates finer steps to crisp UI/text edges (`0.6875×`, `+3.3 dB`) and clean midtones (`0.84375×`, `+1.5 dB`) while trimming flat dark shadows and chaotic high-energy regions (`1.3125×`). Zero-coefficient Inter SBs normalize `aq_class = 0` so stationary areas merge into **0-bit Skip Run-Length** sequences.
- **Boundary-Strength `bS == 0` In-Loop Deblock8x8 Gate (`deblock_8x8_luma_normative_he`):** Caches an 8-bit `luma_cbf_mask8` (`reserved[1]`) per SB and bypasses `8×8` luma edge filtering (`d = 0`) when both adjacent `8×8` blocks are Inter, share `ref_slot`, have `CBF == 0`, and satisfy `|ΔMV_x| < 4 && |ΔMV_y| < 4` qpel — eliminating 60 Hz iterative reference erosion while retaining progressive `L2` reference sharpening (`ref_excludes_l2 = false` ON AIR, `45+ dB` static lock).
- **Motion-Adaptive Temporal Sensor Denoiser (`k0b`):** Pre-filters uncorrelated CMOS shot/read noise (`±1..4 LSB`) on stationary words in-place (`k0b_temporal_clean.comp` / `k0b_temporal_clean_planar`) while 100% bypassing coherent 4-px changes or real motion (`0` motion trails).
- **Split-Fence Adaptive Slice Coalescing (`1 / 2 / 4 / 8` slices across `6..65 Mbit/s`) & Proportional Full-Layer `EW-RLC FEC`:** Coalesces low-bitrate streams (`<= 15 Mbit/s` → 1 slice `bid=7`; `16..28 Mbit/s` → 2 slices `{0, 7}`; `29..42 Mbit/s` → 4 slices `{0, 2, 4, 7}`; `> 42 Mbit/s` → 8 slices) to pack full ~1168 B MTU datagrams, enforcing strict `fence[0]` (`b0_sb`) vs `fence[1]` (`wait_rest` + host cache invalidation) boundaries so CPU `rANS4` workers never race GPU `k6b`.
- **Flexible Camera Cadence (`24 / 25 / 30 / 50 / 60 fps`) & Bitrate Profiles (`Auto 40/12M`, `6M..65M`):** Supported across Android Camera2 (`ConstrainedHighSpeed` fractional decimation + standard `PRIVATE` AHB) and iOS AVFoundation.

### 15.2. Causal `FeedbackCtV2` Reference Slot Bank & Closed-Loop Wi-Fi Adaptive Rate Control (`T36`)
- **Strict Causal Slot Bank (Zero Slot Poisoning, `T43 / T43b`):** Transmitters stamp every encoded destination slot with a non-zero 16-bit causal generation tag `slot_tag16` (`ULHI` V2 bytes `20..29`) and select `ref_slot` exclusively among slots cryptographically confirmed by the receiver's 10-byte `FeedbackCtV2` tail (`ack_slot_mask` & `rx_slot_hash16[s] == tx_slot_tag16[s]`). On any partial frame or missing reference slot, `UllcD3d11ReceiverEngine` immediately invalidates `slot_is_clean_[dst_slot] = false`, suppresses poisoned Inter output to the OBS/Monitor KMT ring, and emits an immediate `C(t)`.
- **Closed-Loop Wi-Fi Adaptive Rate Controller (`WifiClosedLoopRateController`, `T36`):** Driven by 60 Hz `C(t)` telemetry (`fec_recovered` deltas, `lost_l2_pkts`, `qdel_p99_ms` in `reserved[31:24]`, and partial SB counts), with a pre-loss `-6%` trim before packet drops become visible, `-15%` congestion backoff (`110 ms` RTT cooldown, `0.35×` floor), `+1.5%/frame` additive recovery after 12 clean frames, and `ULHI` V3 link-health advertisement (`bytes 30..31` → `wifi_rate_scale_pct`, `wifi_link_grade`) surfaced in `obs-lanvid` and `LanVid-Monitor` HUDs.
- **Tear-Free 60 Hz Display Engine (`LanVid-Monitor`):** Defaults to tear-free 60 Hz VSync presentation (`Present(1, 0)`, optional low-latency tearing override) and preserves live camera active state across `2×2 Quad <-> Solo` transitions.

### 15.3. Instant ARP-Unicast Discovery & Studio Remote Camera Control (`LVSP 0x58`)
- **Sub-15 ms Multi-Camera Discovery (`ullc_lvsp_control`):** Combines dual `QU`/`QM` `_lanvid._tcp` mDNS queries with OS ARP-neighbor table (`GetIpNetTable` / `/proc/net/arp`) and recent-IP cache unicast `LVCAM_PRB|` UDP probes on `:5028`, discovering all active LAN cameras in `~7–15 ms` even when routers filter multicast or multiple PC apps share `:5353`.
- **Studio Remote Camera Control (`kMsgUllcCameraCtrl = 0x58`, 16-byte LE wire message):** Enables live remote lens switching (`0.5× / 1× / 5× / Front`), smooth zoom (`0.5×..10.0×`), `AF / AF Lock`, `AE Lock`, exposure compensation (`-2.0..+2.0 EV`), and one-click `Auto` reset from both `LanVid-Monitor` (`Камера ▾` popup) and `obs-lanvid` source properties — operating in both Primary (persistent LVSP TCP) and Secondary Zero-Copy SHM (stateless `lv_ullc_pc_client_send_camera_ctrl_direct`) modes, even while operator `Touch Lock` is engaged on the smartphone.

---

## 16. Gate M10 — Unified `LanVid Suite` Packaging, `lanvid-doctor` Self-Diagnostics & Production Readiness

- **Unified Windows x64 Zero-Config Installer (`lanvid_suite.iss` + `build_windows_suite.ps1`):**
  - Packages `LanVidMonitor.exe` (`2×2 Quad Multiview` + `ULLC D3D11`), `obs-lanvid.dll` + `lanvid_core.dll` + locales (`uk-UA`, `en-US`) directly into `%ProgramData%\obs-studio\plugins\obs-lanvid`, `LanVidIntercom.exe`, `CrossLinkController.exe` + `CrossLinkASIO.dll` (64-ch Virtual ASIO), C/C++20 & Python SDKs, `vc_redist.x64.exe`, and the signed universal Android `LanVid-Camera` release APK.
  - Removes stale legacy `obs-lanvid.dll` duplicates from `%ProgramFiles%\obs-studio\obs-plugins\64bit`, configures `QWAVE` (`Automatic` + started), applies `NetQosPolicy` (`DSCP 48 / CS6` for `obs64.exe` and `LanVidMonitor.exe` on `UDP 51220–51235`), and opens Windows Defender Firewall rules (`Profile Any`) for ULLC video (`UDP 51220–51235`), LVSP discovery/control (`UDP 5028`, `TCP 5029`), mDNS (`UDP 5353`), and studio audio/tally/intercom (`UDP 5000–5100`).
- **Automated Post-Install Verification (`lanvid-doctor.ps1` / `lanvid-doctor.sh`):**
  - Audits VC++ Runtime, OBS Studio & global `obs-lanvid.dll` + `lanvid_core.dll` binary pairing (flagging/removing legacy duplicates), discrete GPU presence, `QWAVE` & `NetQosPolicy` CS6 active state, Windows Firewall ULLC/LVSP rules, network profile (`Private` vs `Public`), UDP port availability, and live SDK video/audio loopback self-tests (`lanvid-doctor -Fix` auto-repairs OS settings when elevated).
