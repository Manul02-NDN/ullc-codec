# ULLC Video Codec & Cross-Layer Wireless Transport — Architecture Specification (`v12.2`)

> **Status:** `v12.2` + Gate M2 & Gate M3 Verified (`Tensor G3`, `Apple A15`, `Apple M1 Pro`, `Samsung Galaxy S21 / Exynos 2100`); Annotated Tag `v12.2-spec` Preserved at Gate M1 Baseline  
> **Target Operating Point:** 1080p60 / 4K60 live multi-camera wireless production over Wi-Fi 5/6/6E (`20–65 Mbit/s`), sub-frame end-to-end codec + transport latency (`3.8–5.0 ms` transmitter critical path on `Exynos 2100`), zero I-frame congestion spikes, bit-exact cross-ISA slot reconstruction (`ARM64` $\leftrightarrow$ `x86_64`).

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
- **Verified Silicon Speedup (`Samsung Galaxy S21` / `Mali-G78`):** Peak GPU time dropped **`2.80×`** (`4.07 ms -> 1.456 ms` @ `858 MHz` for `1/4` probe; `1.161 ms` for `1/8` probe; `1.838 ms` @ `667 MHz`), executing an invariant **`1.225 × 10^6` GPU cycles (`±2%`)** across the entire `130..858 MHz` DVFS range (`50.9 s / 3,000` frames @ `60.00 fps` thermal drift `-0.41%`).

### §4.2 Row-Stratified `15 × 68` Latin Grid + Temporal Phase Rotation (`(frame_id & 3)`)
To prevent `±18%` `30 Hz` $\Delta^*$ pumping when a `1–2` row horizontal forced-Intra refresh wave (`16–32 px` tall) or `100 Hz` lighting flicker band crosses even vs odd superblock rows, `probe_only` replaces naive `2×2` even-row checkerboard subsampling with an **exact row-stratified `15 × 68` Latin grid**:
- Every single superblock row `sby ∈ [0..67]` samples **exactly `15` of `60` superblocks (`25.000%`)** via `sbx = col_cell * 4 + ((row_perm + (frame_id & 3)) & 3)` with `row_perm = ((sby & 1) << 1) ^ ((sby >> 1) & 1)`.
- **Verified on `Galaxy S21` (`k = 180` real camera residual + `1`-row forced-Intra wave):** Rate estimation error is **`-0.07%` (`Δ* = 10.25 px`)** on even row `20` vs **`-0.05%` (`Δ* = 10.19 px`)** on odd row `21` (`0.02%` inter-row spread!), and full-frame budget accuracy across `20..65 Mbit/s` is **`0.06% – 1.67%`**.

### §4.3 Single Post-`Δ*` GPU Burst, `onCaptureStarted` Pre-Ignition, & Permissionless Tachometer
1. **Single Fused Post-`Δ*` Quantize+Reconstruct Burst (`0 MHz` Sleep Preservation):**
   Rather than keeping the GPU awake with periodic `1.6–2.0 ms` micro-ticks (which defeats `0 MHz` power-gating and wastes `> 1 W` static leakage on `5LPE`), post-`Δ*` GPU work executes as **one continuous burst**: quantize `batch 0` (`~80 µs`) $\to$ signal timeline semaphore #1 so CPU NEON `rans4` starts immediately $\to$ quantize `batches 1..B-1` + slot IDCT/deblocking $\to$ release GPU into deep **`0 MHz` power-gating for the remaining `~11–12 ms` (`~70%` of the frame)**.
2. **ISP `onCaptureStarted` Pre-Ignition (`~0.9 ms` Lead Inside Driver Autosuspend Window):**
   A non-blocking `1`-WG compute pulse fired `~0.9 ms` before ISP frame readout completes wakes the Mali power domain & PLL in parallel with final sensor lines (`-513 µs` cold `0 MHz` fence wakeup eliminated on `Galaxy S21` without re-entering autosuspend).
3. **Permissionless Cycle Tachometer ($\hat{f}_{\text{GPU}}$):**
   Because Android SELinux blocks unprivileged reads to `/sys/kernel/gpu/*` (`EACCES`), ULLC computes effective GPU clock directly from standard `VK_QUERY_TYPE_TIMESTAMP` deltas via hardware cycle invariance $\hat{f}_{\text{GPU}} = C_{\text{cycles}} / t_{\text{GPU}}$ (`C = 1.225 × 10^6` for `1/4`, `0.996 × 10^6` for `1/8`; verified within `-0.77%` of true clock on `Mali-G78`), automatically switching `1/4 -> 1/8` probe if $\hat{f}_{\text{GPU}} < 350\text{ MHz}$.

---

## 5. Gate M3 Normative 4-Way Integer `rans4`, `32 B` ALF Framing, & Closed `T_ULLC` Budget

### §5.1 L1D-Resident 4-Wide Superscalar Integer `rans4` & `32-Byte` ALF Datagram (`rans4.cpp`)
- **Zero-FP Cache-Split Static ROM:** `32` models (`8` geometric scale bins $\times$ `4` causal `left + top` contexts, `M = 1024`, `L = 16384`), constructed in pure `Q10/Q16/Q24` fixed-point (`16.9 KB` `rcp42` encoder table + `36.2 KB` decoder `slot2sym` + `dec_info`, **100% L1D-resident** on `Cortex-X1`, `Cortex-A78`, and `Apple M1`). All `6/6` object files in `ullc_normative` pass `scripts/check_no_fp.sh` (`0` floating-point instructions on both macOS and Android NDK ARM64).
- **4-Wide Branchless Prefix-Sum Interleaving + Group-Packed Signs:** `8×4` subband groups interleave across `4` independent rANS states (`grp_k -> state[grp_k & 3]`) using 4-wide prefix-sum word offsets (`0` cross-lane pointer serializations, `0` per-symbol branches). Causal clamping `min(|q|, 32)` preserves exact neighbor context `min(msb(1 + left + top), 3)` (`1 + 32 >= 8 => ctx == 3`), decoupling Phase 2a rANS magnitude decoding from Phase 2b group-packed non-zero sign bits (`1` `BitReader` call per 32-coeff group).
- **Self-Decodable `<= 1,200 B` ALF UDP Datagrams (`T10` & `T11` Gates):** Each packet carries an explicit `32-byte` little-endian `AlfPacketHeader` (`3.29%` wire header overhead at `30–65 Mbit/s`), fresh `rANS` state initialization/termination (`L = 16384`), and a `32-bit` word-accelerated FNV-1a integrity digest, guaranteeing zero error propagation across surviving packets under Gilbert-Elliott burst Wi-Fi packet loss (`T11`).

### §5.2 Empirical Gate M3 CPU/NEON Benchmark (`1080p60` Real Camera Residual `k = 180`)

| Platform & Mode (`B = 10 × 408 SBs`) | Bitrate (`Wire`) | `t_ent[b]` 1T (`P50 / P95`) | Encode `1T` (`P50 / P95`) | Encode `2T` (`P50 / P95`) | Encode `4T` (`P50 / P95`) | Decode `1T` (`P50`) |
|---|---|---|---|---|---|---|
| **`Galaxy S21` (`Exynos 2100`: `X1+3×A78`) — Prod** | `28.98 Mbit/s` (`62` pkts) | `147.5 / 177.4 µs` | **`1.459 / 1.499 ms`** | **`0.778 / 0.921 ms`** | **`0.494 / 0.567 ms`** | `1.996 ms` |
| **`Galaxy S21` (`Exynos 2100`: `X1+3×A78`) — Max M3** | **`66.67 Mbit/s`** (`143` pkts) | `255.7 / 301.0 µs` | `2.574 / 2.603 ms` | **`1.374 / 1.472 ms`** | **`0.829 / 0.962 ms`** | `3.723 ms` |
| **`Apple M1 Pro` (`Firestorm`) — Prod** | `28.98 Mbit/s` (`62` pkts) | `103.0 / 155.4 µs` | **`1.072 / 1.216 ms`** | **`0.542 / 0.613 ms`** | **`0.308 / 0.374 ms`** | `1.567 ms` |
| **`Apple M1 Pro` (`Firestorm`) — Max M3** | **`66.67 Mbit/s`** (`143` pkts) | `194.8 / 265.8 µs` | **`1.961 / 2.242 ms`** | **`1.002 / 1.101 ms`** | **`0.590 / 0.676 ms`** | `3.125 ms` |

### §5.3 Closed Transmitter Critical-Path Equation (`T_ULLC` on `Samsung Galaxy S21`)

```text
T_ULLC_TX = t_ME_OBMC + t_EDCT_probe + t_fence + t_q[0] + Σ_{b=1..B} max(t_ent[b−1], t_q[b])
```

On `Exynos 2100` (`Mali-G78` @ `667 MHz` active camera band + `2`-core `Cortex-X1 + A78` NEON `rans4` worker pair):
- **`30 Mbit/s` Production:** `0.95 ms` (`ME+OBMC`) + `1.84 ms` (`Split 4080+1020`) + `0.17 ms` (`fence`) + `0.08 ms` (`t_q[0]`) + `0.85 ms` (`max(t_ent, t_q)` pipeline) = **`3.89 ms`** full-frame TX completion (**`3.12 ms` to first UDP batch on air**).
- **`65 Mbit/s` Studio Mezzanine (Worst-Case Gate M3):** `0.95 ms` + `1.84 ms` + `0.17 ms` + `0.08 ms` + **`1.38 ms`** (`2T rans4 + ALF`, or **`0.83 ms`** `4T` -> **`4.42 ms`**) = **`3.87 – 4.42 ms`** full-frame TX completion — comfortably inside the **`≤ 5.0–5.5 ms`** sub-frame Gate M3 target with `> 11 ms` of `0 MHz` GPU thermal/battery sleep margin per `16.67 ms` frame.
