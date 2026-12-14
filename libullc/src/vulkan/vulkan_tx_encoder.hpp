#pragma once

// Gate M8-A: full-GPU Vulkan 1.1 TX encoder (Android live TX, desktop test T40).
//   CB_A  k1 residual + intra/inter decision -> k4 E-DCT -> k5 probe -> k5b delta* solve -> k6a batch 0 quant
//   CB_B  k6b batches 1..7 quant
//   CB_C  k7a dequant + IDCT + OBMC -> k7b Pass V -> k7c Pass H, into a DEVICE_LOCAL reference slot
// The three command buffers are submitted back-to-back with one fence each. Nothing returns to the CPU inside a frame:
// the rANS4 workers start batch 0 on the first fence and read the quantized superblocks in place from host-cached
// memory; delta* and the probe bits land in the host-visible frame state.
// Vulkan is loaded at run time (libvulkan.so / vulkan-1.dll), so the binary needs no Vulkan import library.

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "ullc/delta_solver.hpp"
#include "ullc/rans4.hpp"
#include "ullc/types.hpp"

namespace ullc::vktx {

inline constexpr int kFrameRing = 3;

struct FrameParams {
    uint32_t width  = 1920u; // multiple of 32
    uint32_t height = 1088u; // multiple of 16
    uint32_t ref_slot = 0u;
    uint32_t dst_slot = 0u;
    int32_t  eff_y_clean = -1;
    int32_t  batch_height_px = 144;
    bool     is_anchor = false;
    bool     ref_excludes_l2 = true;
    bool     high_efficiency = false; // "LU13" High-Efficiency profile (Planar Intra, Perceptual AQ, bS=0 Deblock)
    bool     temporal_denoise = false;// k0b Edge-Preserving Motion-Adaptive Temporal Sensor Denoiser
    bool     thermal_eco_me = false;  // kFlagThermalEco: fast 25+9+18+10 ME for thermally throttled mobile GPUs
    bool     reconstruct = true;      // run k7 (reference candidates only)
    bool     recon_only = false;      // test hook: host-written superblocks, k5b (fixed delta) + k7 only
    bool     read_back_slot_y = false;// copy the reconstructed luma plane to host memory (slot-hash audit)
    std::array<uint16_t, kProbeCount> probe_grid_q4{};
    uint32_t probe_sub_shift = 2u;    // 2 = 1/4, 3 = 1/8 of the superblocks
    uint32_t frame_phase = 0u;
    uint32_t target_total_bits = 0u;
    uint32_t target_reliable_bits = 0u;
    uint32_t fixed_delta_q4 = 0u;     // non-zero => skip the solve
};

struct FrameTimes { // GPU timestamps, ms; 0 when the queue has no timestamp support
    double crit_ms  = 0.0; // CB_A
    double rest_ms  = 0.0; // CB_B
    double recon_ms = 0.0; // CB_C
};

class VulkanTxEncoder {
public:
    VulkanTxEncoder();
    ~VulkanTxEncoder();
    VulkanTxEncoder(const VulkanTxEncoder&) = delete;
    VulkanTxEncoder& operator=(const VulkanTxEncoder&) = delete;

    // Number of Vulkan 1.1 physical devices (0 when there is no loader or driver).
    // When `allow_software == false` (live 60fps streaming), rejects CPU/WARP/Dozen software adapters.
    static uint32_t device_count(bool allow_software = true);
    static std::string device_name(uint32_t device_index, bool allow_software = true);
    // Fast (< 2 ms) physical-device extension probe for Android AHB + YCbCr conversion (no pipeline compilation).
    static bool probe_ahb_extension_fast() noexcept;

    bool init(uint32_t device_index = 0u, bool allow_software = true);
    bool ready() const noexcept;
    bool ahb_supported() const noexcept;
    const std::string& gpu_name() const noexcept;
    uint32_t subgroup_size() const noexcept;

    // Claims a free ring entry whose GPU work has finished; -1 when the consumers still hold all of them.
    int  acquire() noexcept;
    void release(int ring) noexcept;

    // Planar I420 input of the ring entry: Y (w*h), Cb, Cr (w*h/4 each), write-combined host memory.
    uint8_t* input_planes(int ring) noexcept;

    // Records and submits the frame. Single-threaded (encoder thread). False => the device is lost or unusable.
    bool submit(int ring, const FrameParams& p);
    // Gate M8-B: Zero-copy Android AHardwareBuffer input -> k0_ahb_to_planar -> k1..k7.
    // `ahb` is AHardwareBuffer*; `release_cb(release_ctx)` is invoked once CB_A (k0) finishes or on error/release.
    bool submit_ahb(int ring, const FrameParams& p, void* ahb, uint32_t src_w, uint32_t src_h,
                    void (*release_cb)(void*) = nullptr, void* release_ctx = nullptr);
    // Destroys cached AHB VkImage/VkDeviceMemory/VkImageView entries (call when camera session closes/reopens).
    void clear_ahb_cache() noexcept;

    // Blocking waits, callable from any thread while the ring entry is held. False => timeout / device lost.
    bool wait_batch0(int ring) noexcept;
    bool wait_rest(int ring) noexcept;
    int  poll_batch0(int ring, uint64_t timeout_ns) noexcept; // 1 ready, 0 timeout, -1 device lost
    bool wait_recon(int ring) noexcept;

    std::span<const QuantizedSuperblock> superblocks(int ring) const noexcept; // valid after wait_*
    uint32_t b0_sb_count(int ring) const noexcept;                              // SBs quantized & invalidated by wait_batch0
    uint16_t delta_q4(int ring) const noexcept;                                // valid after wait_batch0
    void     probe_bits(int ring, std::array<uint32_t, kProbeCount>& all,
                        std::array<uint32_t, kProbeCount>& u0u1) const noexcept;
    bool     frame_times(int ring, FrameTimes& out) noexcept;                  // after wait_recon
    std::span<const uint8_t> recon_luma(int ring) noexcept;                    // read_back_slot_y, after wait_recon

    // Non-blocking one-workgroup dispatch that keeps the GPU clock up between frames.
    void keep_warm() noexcept;

    // Blocking helpers (encoder thread, no frame in flight on the caller's side).
    bool clear_slots();
    bool write_slot(uint32_t slot, uint32_t width, uint32_t height, std::span<const uint8_t> i420);
    bool read_slot(uint32_t slot, uint32_t width, uint32_t height, std::vector<uint8_t>& i420);
    QuantizedSuperblock* host_superblocks(int ring) noexcept; // recon_only test input

    // Builds the step words that k5b copies for `delta_q4` (exact CPU functions).
    static std::array<uint32_t, 16> lut_row(uint16_t delta_q4);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Returns the ring entry when the last consumer is done; keeps the encoder alive until then.
struct FrameLease {
    std::shared_ptr<VulkanTxEncoder> enc;
    int ring = -1;
    FrameLease(std::shared_ptr<VulkanTxEncoder> e, int r) : enc(std::move(e)), ring(r) {}
    ~FrameLease() { if (enc && ring >= 0) enc->release(ring); }
    FrameLease(const FrameLease&) = delete;
    FrameLease& operator=(const FrameLease&) = delete;
};

} // namespace ullc::vktx
