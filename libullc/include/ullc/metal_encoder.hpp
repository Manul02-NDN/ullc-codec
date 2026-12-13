#pragma once

// ==============================================================================
// Gate M6 §1 — Live Apple Metal (MSL 2.4) ULLC v12.2 Encoder Pipeline
//   - Zero-copy bi-planar `CVPixelBufferRef` (`'420f'`) ingest via `CVMetalTextureCache`
//     (`MTLPixelFormatR8Uint` + `MTLPixelFormatRG8Uint` -> `MTLStorageModeShared` planar).
//   - 7 integer-deterministic Metal compute stages (`0` float/half types, `0` stack spills,
//     32-wide Apple `simdgroup` reductions strictly via 4-step `simd_shuffle_xor` {1,2,4,8},
//     zero `simd_all` / `simd_any`).
//   - Dual-command-buffer subframe execution (`cb1a` quantizes Batch 0 and wakes
//     `QOS_CLASS_USER_INTERACTIVE` NEON `rans4` immediately while `cb1b` quantizes
//     Batches 1..7 + executes 3-pass integer optimistic slot reconstruction + Deblock8x8).
//   - Hardware GPU tachometer (`cb.GPUEndTime - cb.GPUStartTime`) for `1/4 -> 1/8` probe
//     thermal adaptation, 100% public Apple SDK (`App Store Review Safe`).
// ==============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "ullc/rans4.hpp"
#include "ullc/types.hpp"

namespace ullc {

struct UllcMetalStageProfile {
    double k0_unpack_420f_us    = 0.0;
    double k1_pyr4_coarse_me_us = 0.0;
    double k2_me_fine_us        = 0.0;
    double k3_obmc_pred_us      = 0.0;
    double k4_edct_only_us      = 0.0;
    double k5_probe_q4_us       = 0.0;
    double k5_probe_q8_us       = 0.0;
    double k6_quant_b0_us       = 0.0;
    double k6_quant_rest_us     = 0.0;
    double k7_recon_deblock_us  = 0.0;
    double fused_cb0_gpu_us     = 0.0;
    double fused_cb1a_gpu_us    = 0.0;
    double fused_cb1b_gpu_us    = 0.0;
    double fused_total_gpu_us   = 0.0;
    double fused_b0_wall_us     = 0.0;
    double fused_total_wall_us  = 0.0;
    // Gate M6.2 clock metrology (filled for `UllcMetalProfileClock::SustainedPeak`)
    double fused_crit_gpu_us     = 0.0;   // cb0 + cb1a (TX critical path; cb1b recon is off the TX path)
    double fused_crit_p95_us     = 0.0;
    double fused_total_p95_us    = 0.0;
    double gpu_busy_pct          = 0.0;   // sum(GPU time) / wall over the measured back-to-back frames
    double preheat_ms            = 0.0;   // wall time of the gap-free pre-heat flood
    int    fused_frames          = 0;
    double fused_span_us         = 0.0;   // p50 of cb1b.GPUEnd - cb0.GPUStart (one-burst frame occupancy)
    // Diagnostic (SustainedPeak only): the cb0 chain k0..k5 as ONE pipelined CB, encoded three ways.
    double cb0_chain_serial_us     = 0.0;   // one serial compute encoder
    double cb0_chain_concurrent_us = 0.0;   // one concurrent encoder + `memoryBarrierWithScope:Buffers` (production)
    double cb0_chain_split_us      = 0.0;   // one compute encoder per stage
    double cb0_prefix_k0_k3_us     = 0.0;   // concurrent+barriers, k0..k3 only
    double cb0_prefix_k0_k4_us     = 0.0;   // k0..k4
    double cb0_chain_depth1_us     = 0.0;   // k0..k5 concurrent, queue depth 1 (commit -> wait -> commit)
    double cb0_chain_depth2_us     = 0.0;   // k0..k5 concurrent, queue depth 2
    double cb0_chain_gap_us[5]     = {};    // depth 1 with CPU idle gap 0 / 100 / 300 / 1000 / 3000 us between CBs
};

// `Cold`: legacy single-stage bursts (GPU drains between stages -> AGX DVFS parks low; kept for M6.1 comparability).
// `SustainedPeak`: >= 300 ms gap-free pre-heat, then every stage as a pipelined CB stream (<= 3 in flight, the
// queue never drains) and 60 back-to-back fused frames -> invariant clock ceiling of the silicon.
enum class UllcMetalProfileClock : uint8_t { Cold = 0, SustainedPeak = 1 };

// Fused 3-CB path paced at a fixed frame period (60.00 fps = 16 666.7 us), optional 1-WG pre-ignition pulse.
struct UllcMetalPacedProfile {
    int    frames          = 0;
    int    overruns        = 0;       // frames whose wall time exceeded the period
    double pulse_lead_us   = 0.0;
    double cb0_p50_us      = 0.0;
    double crit_p50_us     = 0.0;     // cb0 + cb1a
    double crit_p95_us     = 0.0;
    double total_p50_us    = 0.0;     // cb0 + cb1a + cb1b
    double total_p95_us    = 0.0;
    double wall_p50_us     = 0.0;
    double span_p50_us     = 0.0;     // cb1b.GPUEnd - cb0.GPUStart
};

// Optional real-content frame for `profile_stages_us` (planar 1920x1088 Y + 960x544 Cb/Cr, top 1080 rows visible).
// The caller must have seeded reference slot 0 with the previous real frame (`upload_seed_slot_yuv`).
struct UllcMetalProfileFrame {
    const uint8_t* y                  = nullptr;
    const uint8_t* cb                 = nullptr;
    const uint8_t* cr                 = nullptr;
    uint32_t       y_stride           = 1920u;
    uint32_t       uv_stride          = 960u;
    uint32_t       target_frame_bytes = 72000u; // 72,917 B @ 35 Mbps / 135,417 B @ 65 Mbps (60 fps)
};

struct UllcMetalFrameInput {
    // Either `cv_pixel_buffer_420f` (zero-copy `CVPixelBufferRef` `'420f'`) OR `planar_y/cb/cr`
    void*          cv_pixel_buffer_420f = nullptr;
    const uint8_t* planar_y             = nullptr;
    const uint8_t* planar_cb            = nullptr;
    const uint8_t* planar_cr            = nullptr;
    uint32_t       src_width            = 1920u;
    uint32_t       src_visible_height   = 1080u;
    uint32_t       src_y_stride         = 1920u;
    uint32_t       src_uv_stride        = 960u;

    uint32_t       encode_width          = 1920u;
    uint32_t       encode_visible_height = 1080u;
    uint32_t       frame_id              = 1u;
    uint32_t       dst_slot              = 0u;
    uint32_t       ref_slot              = 0u;
    int32_t        temporal_dist_frames  = 1;     // `cur_fid - slot_frame_id(ref_slot)` for AWDL recovery
    bool           is_anchor_frame       = false;
    bool           ref_excludes_l2       = true;
    bool           high_efficiency       = false;  // ULLC High-Efficiency ("LU13") profile (Planar Intra + 4-class AQ + bS=0 Deblock)
    bool           temporal_denoise      = false;  // Motion-adaptive k0b temporal sensor denoiser (0 trails)
    bool           force_thermal_q8_probe= false;

    int32_t        intra_row_begin       = -1;    // Optional Rolling-Intra clean wave [begin, end) in SB rows
    int32_t        intra_row_end         = -1;
    int32_t        eff_y_clean           = -1;    // Deblock horizontal wave isolation boundary
    int32_t        batch_height_px       = 144;   // 144 @ 1080p, 96 @ 720p

    uint32_t       target_frame_bytes    = 72000u;// Used by dual non-ref-aware log-log solver when fixed_delta_q4 == 0
    uint16_t       fixed_delta_q4        = 0u;    // Non-zero => deterministic fixed step Q4 (for T30 bit-exact tests)

    // Per-batch (B=8) rolling-shutter 100 Hz CoreMotion + 4-DOF Virtual OIS coarse ME seed (in full-pel px)
    std::array<int32_t, 8> batch_seed_dx_px{};
    std::array<int32_t, 8> batch_seed_dy_px{};

    // Fired immediately on `cb1a` completion (`Batch 0` ready in coherent Unified Memory) while `cb1b` runs on GPU!
    std::function<void(std::span<const QuantizedSuperblock> batch0_sbs, uint16_t solved_delta_q4)> on_batch0_ready{};
    // Optional: fired immediately on `cb1b` (`Batches 1..7` quant) completion while `cb1c` (`k7` Recon+Deblock) runs on GPU!
    std::function<void(std::span<const QuantizedSuperblock> full_frame_sbs, uint16_t solved_delta_q4)> on_rest_ready{};
};

struct UllcMetalFrameOutput {
    bool     ok                     = false;
    uint16_t solved_delta_q4        = 96u;
    uint16_t cpu_check_delta_q4     = 96u;    // CPU reference solve on the same GPU-summed probe bits (|diff| <= 1)
    uint32_t probe_sub_shift        = 2u;   // 2 = 1/4 (1020 WG), 3 = 1/8 (510 WG), 0 = full (1800 WG @ 720p)
    bool     auto_thermal_throttled = false;
    double   cb0_gpu_us             = 0.0;
    double   cb1a_gpu_us            = 0.0;
    double   cb1b_gpu_us            = 0.0;
    double   total_gpu_us           = 0.0;
    double   batch0_ready_wall_us   = 0.0;
    double   total_wall_us          = 0.0;
    double   gpu_span_us            = 0.0;    // cb1b.GPUEndTime - cb0.GPUStartTime (one-burst frame occupancy)
    uint64_t dst_slot_fnv1a64       = 0ull; // Populated when `compute_slot_hash` is requested
};

struct UllcT30Report {
    bool                 passed                = false;
    bool                 used_real_combo_a15   = false;
    std::string          device_name{};
    uint32_t             simd_width            = 0u;
    bool                 apple7_family         = false;
    int                  max_err_unpack_420f   = -1;
    int                  max_err_obmc_combo    = -1;
    int                  max_err_edct_combo    = -1;
    int                  max_err_recon_combo   = -1;
    int                  max_err_obmc_shear48  = -1;
    int                  max_err_recon_shear48 = -1;
    uint64_t             metal_fnv1a_combo     = 0ull;
    uint64_t             cpu_fnv1a_combo       = 0ull;
    uint64_t             metal_fnv1a_shear48   = 0ull;
    uint64_t             cpu_fnv1a_shear48     = 0ull;
    int                  max_err_recon_he      = -1;
    uint64_t             metal_fnv1a_he        = 0ull;
    uint64_t             cpu_fnv1a_he          = 0ull;
    bool                 he_alf_roundtrip_ok   = false;
    UllcMetalStageProfile profile{};             // synthetic aliased pattern vs. slot 0 (chaotic-MV stress)
    UllcMetalStageProfile profile_real35{};      // real `combo_a15` pair @ 35 Mbps (72,916 B/frame @ 60 fps)
    UllcMetalStageProfile profile_real65{};      // real `combo_a15` pair @ 65 Mbps (135,416 B/frame @ 60 fps)
    UllcMetalStageProfile profile_peak35{};      // Gate M6.2 mode A: SustainedPeak clock, real pair @ 35 Mbps
    UllcMetalStageProfile profile_peak65{};      // Gate M6.2 mode A: SustainedPeak clock, real pair @ 65 Mbps
    UllcMetalPacedProfile paced60_plain{};       // Gate M6.2 mode B: 60.00 fps, 180 frames, no pulse
    UllcMetalPacedProfile paced60_pulse{};       // Gate M6.2 mode B: 60.00 fps, 180 frames, 1-WG pulse 750 us ahead
    uint64_t             delta_check_frames    = 0u; // GPU `k5b_solve_delta` vs CPU reference solve
    uint32_t             delta_check_max_abs   = 0u;
    uint64_t             delta_check_over1     = 0u;
    int                  k3_adv_cases          = 0;  // T34: adversarial MV fields checked (k3 GPU vs CPU normative)
    int                  k3_adv_mismatching    = -1;
    int                  k3_adv_max_err        = -1;
    std::string          summary_text{};
};

#if defined(__APPLE__)

class UllcMetalEncoder {
public:
    UllcMetalEncoder();
    ~UllcMetalEncoder();

    UllcMetalEncoder(const UllcMetalEncoder&) = delete;
    UllcMetalEncoder& operator=(const UllcMetalEncoder&) = delete;

    // Initializes Metal device, command queue, `CVMetalTextureCache`, 10 PSOs (`k0..k7c`), and Unified Memory buffers.
    // Optional `metal_source_override_path`: if non-empty, compiles `.metal` from disk (verified identical in T30).
    bool init(uint32_t max_width = 1920u,
              uint32_t max_visible_height = 1080u,
              const char* metal_source_override_path = nullptr);

    void shutdown() noexcept;
    bool is_ready() const noexcept;

    std::string device_name() const;
    uint32_t    simd_execution_width() const noexcept;
    bool        supports_apple7_family() const noexcept;
    double      ema_gpu_phase_us() const noexcept;
    // GPU `k5b_solve_delta` vs CPU reference solver over every non-fixed-Δ frame since init.
    void        delta_solver_check(uint64_t& frames, uint32_t& max_abs_diff, uint64_t& over1) const noexcept;

    // Resets all 5 VRAM reference slots to neutral mid-gray `128` (and resets `k0b` temporal denoiser seed)
    void clear_reference_slots() noexcept;

    // Uploads planar YUV420 seed frame into `slot` (duplicating visible bottom row to 16-aligned height if needed)
    bool upload_seed_slot_yuv(uint32_t slot,
                              uint32_t width,
                              uint32_t visible_height,
                              const uint8_t* y_plane,
                              const uint8_t* cb_plane,
                              const uint8_t* cr_plane,
                              uint32_t y_stride = 0u,
                              uint32_t uv_stride = 0u) noexcept;

    // Full dual-command-buffer (`cb0` -> Δ* solve -> `cb1a` Batch 0 + `cb1b` Batches 1..7 & Slot Recon) frame encode!
    // Populates `out_frame_sbs` (`total_sb` elements) and updates `slot` in Unified Memory.
    bool encode_frame(const UllcMetalFrameInput& in,
                      std::vector<QuantizedSuperblock>& out_frame_sbs,
                      UllcMetalFrameOutput& out_stats,
                      bool compute_slot_hash = false);

    // Zero-copy Unified Memory views into reconstructed planar reference slots & intermediate buffers (for T30)
    std::span<const uint8_t> slot_luma_bytes(uint32_t slot) const noexcept;
    std::span<const uint8_t> slot_cb_bytes(uint32_t slot) const noexcept;
    std::span<const uint8_t> slot_cr_bytes(uint32_t slot) const noexcept;
    uint64_t                 compute_slot_fnv1a64(uint32_t slot) const noexcept;

    std::span<const int32_t> last_residual_packed() const noexcept;
    std::span<const int32_t> last_coeff_packed() const noexcept;
    std::span<const int32_t> last_mv_scratch() const noexcept;

    uint32_t active_width() const noexcept;
    uint32_t active_aligned_height() const noexcept;

    // Hardware `GPUEndTime - GPUStartTime` microsecond profiler across all individual kernels + dual-CB pipeline
    // Test `T34`: runs `k3_obmc_pred` alone on `cases` seeded adversarial MV fields (integer / quarter-pel /
    // far / frame-clamped / equal-MV folding mixes, 1920x1088 .. 64x48, random intra flags & anchor) and
    // compares residuals + cached 8-bit predictions against `ullc_normative` CPU OBMC. Returns the number
    // of mismatching fields (0 == bit-exact); `out_max_err_lsb` receives the largest absolute error.
    // Overwrites the current-frame planes, every reference slot and the analysis scratch buffers.
    int verify_k3_adversarial_parity(uint32_t seed, int cases, int& out_max_err_lsb);

    // `real_frame == nullptr` => synthetic aliased pattern against slot 0 (chaotic-MV stress, worst case for `k3`).
    UllcMetalStageProfile profile_stages_us(int warmup_iters = 12, int measure_iters = 40,
                                            const UllcMetalProfileFrame* real_frame = nullptr,
                                            UllcMetalProfileClock clock = UllcMetalProfileClock::Cold);

    // Real-time pacing: `frames` fused encodes released on absolute `mach_wait_until` deadlines `period_us` apart.
    // `pulse_lead_us > 0` commits a 1-threadgroup `k4` CB that long before each frame (pre-ignition of the AGX
    // power/clock domain). Must run after any parity check that reads intermediate buffers.
    UllcMetalPacedProfile profile_paced_us(const UllcMetalProfileFrame* real_frame,
                                           int frames = 180,
                                           double period_us = 1.0e6 / 60.0,
                                           double pulse_lead_us = 0.0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Loads the real `combo_a15` 1080p pair (2 x planar 1920x1088 Y + 960x544 Cb/Cr) from an explicit path, the
// app bundle, Documents or the temporary directory. Returns false if not found.
bool load_combo_a15_pair(const char* explicit_bin_path, std::vector<uint8_t>& f0_yuv_1088, std::vector<uint8_t>& f1_yuv_1088);

// Executes Gate M6 Silicon Test `T30` (CVMetalTextureCache `'420f'` zero-copy unpack + `combo_a15` real camera pair
// + `T17` +-48 px counter-shear -> verifies `max_abs_diff == 0 LSB` for ExactOBMC, E-DCT, and Deblock8x8 slot FNV-1a
// against `ullc_normative` CPU, plus measures full microsecond per-stage GPU profile).
UllcT30Report run_silicon_test_t30(const char* pair_combo_bin_path = nullptr,
                                   const char* metal_shader_path = nullptr);

#endif // defined(__APPLE__)

} // namespace ullc
