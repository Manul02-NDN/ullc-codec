# ULLC Video Codec & Cross-Layer Wireless Transport — Architecture Specification (`v12.2`)

> **Status:** `v12.2-spec` (Gate M1 Verified on Tensor G3 & Apple A15; Normative Bitstream Frozen for Gate M2)  
> **Target Operating Point:** 1080p60 / 4K60 live multi-camera wireless production over Wi-Fi 5/6/6E (`20–65 Mbit/s`), sub-frame end-to-end codec + transport latency (`~4.5–5.5 ms` batch TX), zero I-frame congestion spikes, bit-exact cross-ISA slot reconstruction (`ARM64` $\leftrightarrow$ `x86_64`).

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
2. **Normative `1-bit gmc_identity` & `1-bit sb_skip`:**
   - When net batch corner displacement $< 0.10\text{ px}$ (verified on post-whip settled frames `k = 325..359` on iPhone 13 mini), `gmc_identity = 1` bypasses sub-pixel filtering for an exact integer pixel copy.
   - Each `32×16` superblock carries a `1-bit sb_skip` flag (`ZeroMVD == 1` and all `24` `8×4` groups zero), collapsing flat background superblocks to a single bit.

### §3.3 Normative 2-Tap Integer `8×8` In-Loop Deblocking & Three Isolation Rules (`T08`)
To eliminate `8×8` block-edge pseudo-gradients that trap `1/4-pel` ME into deadzone limit cycles (`-10.94 pp` closed-loop BD-rate gain), ULLC applies a strictly integer 2-tap `8×8` boundary filter (`d = clamp((9(q0 - p0) - 3(q1 - p1) + 8) >> 4, -tc, tc)` with integer-derived `beta = max(4, (delta_q4 * 22 + 128) >> 8)` and `tc = max(1, (delta_q4 * 5 + 128) >> 8)`) governed by **three mandatory isolation rules**:
1. **Deterministic Pass Order:** Vertical edges (`x = 8, 16, ..., W - 8`) execute **strictly before** horizontal edges (`y = 8, 16, ..., H - 8`).
2. **Batch Boundary Independence:** Horizontal filtering is **unconditionally disabled** on batch boundaries (`y % batch_height_px == 0`), preserving zero-wait per-batch decoding and display.
3. **Wave & Packet-Loss Isolation (`T08` Gate):** Filtering is **unconditionally disabled (`d = 0`)** across the wave refresh line `y == eff_y_clean` and across or inside any superblock whose `ReferenceSlotBank` state is not `CleanConfirmed`, preventing error bleed from lost/concealed superblocks while preserving `64-bit FNV-1a` slot-hash divergence under packet loss.

### §3.4 Whole-Frame Anchor-Slot Stepping (`K = 8`) & Temporal `MVP(d)` Scaling
Every `K = 8` frames, one full reconstructed frame (`Δ_anchor = 0.82 · Δ*`) is frozen in dedicated slot `S_anchor` without partial block overwrites. Intermediate frames `t = t_a + 1 .. t_a + K - 1` evaluate direct single-hop gyro homography $H_s(t_a \to t)$ from `S_anchor` alongside `S_{t-1}` (used for newly uncovered borders and non-rigid motion), scaling spatial neighbor motion vector predictors by integer frame distance `scale_mvp_temporal_qpel(mv, d_cur, d_nbr)`.

### §3.5 Non-Normative Gradient-Gated `4-DOF` Virtual OIS Observer & `H5` Post-Whip Law
1. **`4-DOF` Rolling-Shutter Virtual OIS Observer (`ois_observer.cpp`):**
   On closed-OIS platforms (iOS `Sensor-Shift OIS`, physical travel `±35.5 px` = `±127 µm`), the encoder selects the **top-12 highest-gradient `32×32` interior patches** (rejecting flat walls) and fits a Huber-robust linear vertical trend $(\delta x_0 + \delta x_1 \tilde{y}_b,\; \delta y_0 + \delta y_1 \tilde{y}_b)$ folded directly into each batch homography $H_b$ (`0` extra bitstream bits), canceling both anti-phase OIS drift (`+0.20 dB`) and `~3.1 px` intra-frame rolling-shutter rebound skew (`+1.27 dB`).
2. **`H5` Post-Whip Anchor Delay (`WhipAnchorDelayGate`):**
   After fast camera whips ($|\boldsymbol{\omega}| \ge 100^\circ/\text{s}$), clean `S_anchor` locking is held off for **`15` frames (`250 ms` @ 60 fps)** after $|\boldsymbol{\omega}| < 25^\circ/\text{s}$ until mechanical `Sensor-Shift OIS` spring relaxation finishes.

---

## 4. Pipeline Latency & Single-Pass 6-Point GPU `R(Δ)` Probe

```text
T_ULLC = t_ME + t_FDCT_probe + t_fence + t_q[0]
       + Σ_{b=1..B} max(t_ent[b−1], t_q[b])     (with t_q[B] = 0)
       + t_wire[B−1] + t_dec[B−1]
```

- **Fused `32×16` Superblock Probe (`obmc_fdct_probe.{comp,metal}`):** `1 workgroup = 64 threads = 4 clusters × 16 lanes = 4080 workgroups @ 1080p`, evaluating all `24` groups (`16 Y + 8 Cb/Cr`, including `DC 0.75·Δ_Y`, perceptual chroma `{1.35, 1.55, 1.80}·Δ_Y`, `θ = 0.04`, and `1-bit sb_skip`) across `6` probe points in a single register pass with `uint32` `codelen_q8 >> 8` global reduction (`< 5 µs` CPU log-log solve).
- **Gate M2 Target Hardware:** Apple Silicon (`Metal`) and Samsung `Galaxy S21` (`Exynos 2100` / `ARM Mali-G78` `subgroupSize = 16`, `5LPE` thermal envelope — worst-case GPU/NEON target in the verification fleet).
