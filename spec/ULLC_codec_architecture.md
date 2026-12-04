# ULLC Video Codec & Cross-Layer Wireless Transport — Architecture Specification (`v12.1`)

> **Status:** `v12.1-spec` (Frozen for Gate M1/M2 Mobile Hardware Verification)  
> **Target Operating Point:** 1080p60 / 4K60 live multi-camera wireless production over Wi-Fi 5/6/6E (`20–65 Mbit/s`), sub-frame end-to-end codec + transport latency (`< 8–10 ms`), zero I-frame congestion spikes, bit-exact cross-ISA slot reconstruction (`ARM64` $\leftrightarrow$ `x86_64`).

---

## 1. Design Principles & Architectural Overview

1. **Full-Frame RAM Capture Model + Sub-Frame Batch Streaming:**
   Mobile ISP pipelines (`Camera2` on Android, `AVCaptureVideoDataOutput` on iOS) deliver completed frames into system memory (`t_in`), whereas hardware H.264/HEVC encoders (`AMediaCodec`, `VideoToolbox`) emit a single callback only after the entire frame finishes ASIC encoding (`t_enc_hw`) and incur a 9–31% BD-rate penalty when sliced at 1080p. ULLC performs a fast full-frame GPU front-end pass (`IMU-GMC + ME + OBMC + 8x8 E-DCT + 6-point exact R(Δ) probe`), solves a single frame-wide step size $\Delta^*$ on CPU in `< 5 µs`, and immediately pipelines per-batch quantization, 4-way SIMD rANS packetization (`B = 8..12` horizontal superblock batches), paced UDP transmission, and desktop GPU reconstruction.
2. **Equal Lagrangian Slope Across Batches (`v12`):**
   Replacing lagged heuristic batch weights $w_b(t-1)$ with a single frame-wide quantizer scale $\Delta^*$ derived from exact current-frame probe bits enforces equal Pareto slope $\lambda \propto \Delta^2$ across all spatial batches, eliminates 2-frame anti-phase oscillations, and closes event-frame quality drops (`+3.7..4.2 dB` over `x264 VBV1`, `-8.0%` overall BD-rate).
3. **Strict Normative Integer Determinism (§9):**
   All decoder-normative operations (`edct8x8`, `dequant`, `gmc_warp`, `obmc`, `rans4`, and the 5-slot reference state machine) execute strictly in bounded fixed-point integer arithmetic (`-fno-fast-math -ffp-contract=off`, verified in CI via disassembly gate `scripts/check_no_fp.sh`) so telefon encoder reconstruction and studio PC decoder slots match bit-for-bit (`64-bit FNV-1a` slot hashes). Floating-point arithmetic is permitted exclusively in encoder-only non-normative decisions (`Δ*` probe interpolation and RDO group-zeroing threshold).

---

## 4. Pipeline Latency & Frame-Level Rate Control (`v12.1`)

### §4.1 End-to-End Pipelined Latency with Full-Frame Camera Delivery

On mobile OSes the camera HAL delivers a full frame into RAM, while VSync presentation on the studio PC waits for reconstruction of the final batch $B-1$. When GPU quantization/compaction of batch $b$ (`t_q[b]`) overlaps via `MTLSharedEvent` / Vulkan timeline semaphore with 4-stream NEON rANS encoding of batch $b-1$ on CPU (`t_ent[b-1]`), total time from phone RAM readiness to reconstructed frame texture in PC GPU memory is:

```text
T_ULLC = t_ME + t_FDCT_probe + t_fence + t_q[0]
       + Σ_{b=1..B} max(t_ent[b−1], t_q[b])     (with t_q[B] = 0)
       + t_wire[B−1] + t_dec[B−1]
```

On an uncongested Wi-Fi channel ($\hat{C} \gg R$, where transmission and PC decoding of batches `0..B−2` are hidden beneath `1..B−1` encoding and `t_q[b] <= t_ent[b−1]`), the overlapped sum collapses to the total frame rANS time $\sum_{b=0}^{B-1} t_{\text{ent}}[b]$. Under channel contention, network serialization $T_{\text{wire}}$ lower-bounds pacing cadence.

### §4.3 Rolling-Shutter GMC Homography, Normative `gmc_identity`, & 2-DOF Virtual OIS Observer

Each horizontal superblock batch $s$ is warped from its chosen reference slot by an explicit `3×3` fixed-point projective homography $H_s$ carried in the `L0` batch header:
$$H_s = K(t_{1,s})\, R(t_{0,s} \to t_{1,s})\, K(t_{0,s})^{-1}$$
1. **Normative `1-bit gmc_identity` Flag (`§5.1` Bitstream Header):**
   - Each batch/frame `L0` header carries a `1-bit` `gmc_identity` flag. When `gmc_identity == 1`, the decoder bypasses the 4-tap `1/16`-pel interpolation kernel and executes a direct integer pixel copy ($H_s \equiv I$), saving GPU memory bandwidth and preventing multi-generation low-pass blurring of reference slots under sub-`0.15 px` residual jitter on static/OIS-locked shots.
2. **Encoder-Only OIS Compensation (Non-Normative):**
   - **Open OIS Telemetry (Android `STATISTICS_OIS_SAMPLES`):** Principal-point offsets $(c_x + s \cdot o_x(t_s),\; c_y + s \cdot o_y(t_s))$ are interpolated directly at strip exposure midpoint $t_s = t_{\text{sensor}} + \frac{1}{2}t_{\text{exp}} + \tau_{\text{rs}}\frac{y_s}{H} + \tau_{\text{hub}}$ (`+0.4..1.0 ms` at `400 Hz` gyro).
   - **Closed OIS Telemetry (iOS Sensor-Shift OIS — 2-DOF/4-DOF Virtual OIS Observer):** Because hardware OIS cancels `6–12 Hz` hand tremor in anti-phase with the body gyroscope (`6.1×` MSE penalty if raw $H(\text{IMU})$ is applied blindly), the encoder evaluates $H(\text{IMU}+\text{RS})$ on `8–12` sparse `1/4`-pyramid patches before full ME to estimate the `2-DOF` (or top/bottom `4-DOF`) residual principal-point translation $(\hat{\delta x}, \hat{\delta y})$ — preserving exact 3D roll/pan/rolling-shutter from the gyro while canceling orthogonal OIS anti-tremor and post-whip spring relaxation, and setting `gmc_identity = 1` whenever net displacement $< 0.15\text{ px}$.

### §4.5 Superblock `32×16` Hierarchy & Layered `8×4` Subband Groups

Each `32×16` luma superblock (`4×2 = 8` luma `8×8` blocks + `2` Cb `8×8` blocks + `2` Cr `8×8` blocks in 4:2:0 = `12` blocks = `768` `int16` coefficients = `1536 B`) is partitioned into **`24` groups of `8×4` (`32` coefficients each)** across three priority layers:
- **`L0` (Groups `0..2`):** `2×2` low-frequency DC/near-DC coefficients gathered across all `8` Y and `4` Cb/Cr blocks (protected by highest FEC/retransmission priority; never RDO-zeroed).
- **`L1` (Groups `3..11`):** mid-frequency structural AC subbands (subject to RDO group zeroing).
- **`L2` (Groups `12..23`):** high-frequency detail/texture AC subbands (subject to RDO group zeroing and first to shed under thermal or RF body-shadowing pressure).

Each `8×4` group signals a `1-bit` `all_zero` flag; non-zero groups carry a `6-bit` scale index `s` (`0..62` table-driven rANS with local neighbor context `ctx = min(msb(1 + |left| + |top|), 3)`, or `s = 63` fixed-width bitplane bypass `4-bit w + 32*(w+1)` bits).

### §4.6 Single-Pass 6-Point GPU `R(Δ)` Probe

To determine $\Delta^*$ for frame bit budget $F$ with a single DRAM write of the `6.27 MB` `1920×1088` `int16` coefficient buffer, `Δ*` probing is fused directly into the `OBMC + FDCT 8×8` compute shader (`1 workgroup = 64 threads = 1 superblock 32×16 = 4080 workgroups @ 1080p`, `1536 B` shared/threadgroup memory):

1. **Adaptive 6-Point Probe Grid (`Δ_probe[0..5]` on CPU):**
   ```text
   Δ_hi = max(round(6.0 · Δ_{t-1}), Δ_emergency)    (default Δ_emergency = 48 for 8-bit)
   ```
   - Lower anchors follow `{0.35, 0.65, 1.00} · Δ_{t-1}` clamped to `>= Δ_min`, preserving exact node `Δ_{t-1}` at static floor (`0.65 · Δ_{t-1} <= Δ_min` sets `Δ_0 = Δ_min`, `Δ_1 = max(Δ_min + step_min, Δ_{t-1})`, and stretches remaining upper anchors geometrically to `Δ_hi`) with strict monotonicity `Δ_probe[i] > Δ_probe[i-1]`.
   - Upper anchors stretch geometrically without blind gaps:
     `r = (Δ_hi / Δ_2)^(1/3)`, `Δ_3 = Δ_2 · r`, `Δ_4 = Δ_2 · r^2`, `Δ_5 = Δ_hi`.

2. **Barrier-Free 16-Thread Cluster Probe (Phase 2):**
   - `64` threads split into `4` logical clusters of `16` lanes (`2` horizontally adjacent coefficients per lane, `6` iterations × `4` groups = `24` groups without loop barriers).
   - Matches native `16`-wide warps on ARM Mali Valhall (`Mali-G78`, `Mali-G715`) and executes safely as independent `16`-lane half/quarter clusters via `subgroupShuffleXor` masks `{8, 4, 2, 1}` and convergent `subgroupAll(sum_a == 0u)` early-out on Apple Silicon (`32`) and Qualcomm Adreno (`64/128`).
   - RDO group zeroing on `L1/L2` (`g >= 3`) evaluates distortion gain in `float` (`gain_ssd <= u_lambda_fdct[p] * net_bits`, incorporating Parseval factor $G_{\text{fdct}} = 64$ at `prec = 10 - bit_depth`) using a shared shader header across both Phase 2 probe and `quant_compact_batch` (`t_q[b]`).

3. **Overflow-Proof Global Reduction & `< 5 µs` CPU Solve:**
   - Workgroup `codelen_q8` sums round to whole bits before coherent device `atomicAdd`:
     `atomicAdd(global_bits[p], (wg_bits_q8[p] + 128u) >> 8u)`
     raising the `uint32` ceiling from `16.77 Mbit` to `4.29 Gbit/frame` (`< 0.05%` rounding error).
   - CPU reads `24 bytes` (`6 × uint32`) and solves $\Delta^*$ via piecewise linear interpolation in $(\log \Delta, \log R)$.

---

## 5. Reference Slot Bank, Transport & Field Verification Hypotheses

- **5-Slot Reference Bank & Wave Refresh:** Asynchronous `100 B` receiver bitmasks `C(t)` track `CleanConfirmed / Pending / Dirty` superblocks across 5 reference slots; rolling wave intra/clean refresh uses `3-bit wave_id` virtual boundary clamping.
- **Transport (`LV/ULLC`):** Application-Layer Framing (`<= 1200 B`), `GF(2^8)` sliding RLC FEC (`vtbl` NEON / `pshufb` AVX2), DSCP prioritization (`CS6/EF` for `L0`, `CS4` for `L1`, `CS0` for `L2`), and Tally-aware multi-camera bitrate allocation.
- **Empirical Gate M1–M5 Hypotheses:**
  - **H1 (Compression & Photon-Noise Ceiling):** Evaluate both standard BD-rate and sensor noise-floor-adjusted structural distortion $D_{\text{struct}} = \max(\text{MSE}_{\text{raw}} - \sigma_n^2(Y), \epsilon)$ against hardware H.264 and HEVC (`A15`, `Exynos 2100 MFC`, `Tensor G3 BigWave`).
  - **H2 (IMU Homography & Photometric/Lens Residuals):** Quantify rolling-shutter quaternion homography $H_s$ (100 Hz Hermite spline on iOS vs 500 Hz uncalibrated gyro + OIS shift on Android), lever-arm parallax, focus breathing $\Delta f_t$, and per-batch DC offset $\beta_b$.
  - **H5 (Zero-Latency IMU Whip-Pan RF Precoding):** Use $|\boldsymbol{\omega}(t)|$ spike detection to preempt Wi-Fi 5/6 GHz operator body-shadowing drops (`10–18 dB`) by suppressing blurred `L2` bursts during fast camera whips and deferring sharp detail refresh until $|\boldsymbol{\omega}| \to 0$.
