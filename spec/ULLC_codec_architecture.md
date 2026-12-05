# ULLC Video Codec & Cross-Layer Wireless Transport — Architecture Specification (`v12.2`)

> **Status:** `v12.2` + Gates M1, M2, M3, M4 & Gate M5 Studio Windows x64 Verified (`Tensor G3`, `Apple A15`, `Apple M1 Pro`, `Samsung Galaxy S21 / Exynos 2100`, `Google Pixel 3 / Snapdragon 845`, `AMD Ryzen 7 7700 / Realtek 2.5GbE / MSVC 19.44`); Annotated Tag `v12.2-spec` Preserved at Gate M1 Baseline  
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
   - `probe_only.comp` outputs **both** `R_all(Δ)` (`slots 0..5`) and `R_{U0+U1}(Δ)` (`slots 6..11` in the same 64B cache line at `0%` extra GPU cycles). Under `ref_excludes_l2 = 1`, `solve_frame_delta_nonref_aware_q4` solves $\Delta^*$ **strictly from `R_{U0+U1}(Δ) <= F_rel`** (`0` $\Delta^*$ inflation on `U0+U1`!) and raises `L2` step to **`2.10× Δ*`** (`1.75×` extra), returning `1 -> 0` only after `30` consecutive clean frames (`0.50 s` via `RefExcludesL2Hysteresis`).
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
