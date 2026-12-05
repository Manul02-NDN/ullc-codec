#include "ullc/android_live_tx.hpp"

#include "ullc/d3d11_receiver.hpp"
#include "ullc/delta_solver.hpp"
#include "ullc/gf256_ew_rlc.hpp"
#include "ullc/isp_ignition.hpp"
#include "ullc/ois_observer.hpp"
#include "ullc/rans4.hpp"
#include "ullc/tx_pacer.hpp"
#include "ullc/types.hpp"
#include "ullc/udp_transport.hpp"

#include "../../../bench_gpu/host/probe_host_common.hpp"
#include "../../../bench_gpu/shaders/obmc_fdct_probe_spv.hpp"

#if defined(__ANDROID__)
#include <android/log.h>
#include <android/looper.h>
#include <android/sensor.h>
#include <sched.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ullc {

namespace {

inline uint64_t mono_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline void pin_thread_to_core(int core_id) noexcept {
#if defined(__ANDROID__) || defined(__linux__)
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (core_id >= 0 && core_id < nprocs) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(static_cast<size_t>(core_id), &mask);
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#else
    (void)core_id;
#endif
}

inline uint32_t pack_i16_pair_u32(int16_t lo, int16_t hi) noexcept {
    return (static_cast<uint32_t>(static_cast<uint16_t>(lo))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16u);
}

#if defined(__ANDROID__)
struct VkBuf {
    VkBuffer       buf    = VK_NULL_HANDLE;
    VkDeviceMemory mem    = VK_NULL_HANDLE;
    void*          mapped = nullptr;
    VkDeviceSize   size   = 0;
};

struct VulkanTxPipe {
    VkInstance            inst        = VK_NULL_HANDLE;
    VkPhysicalDevice      phys        = VK_NULL_HANDLE;
    VkDevice              dev         = VK_NULL_HANDLE;
    VkQueue               queue       = VK_NULL_HANDLE;
    uint32_t              qfam        = 0;
    VkCommandPool         cpool       = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_ep      = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_q       = VK_NULL_HANDLE;
    VkFence               fence       = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl         = VK_NULL_HANDLE;
    VkPipelineLayout      playout     = VK_NULL_HANDLE;
    VkDescriptorPool      dpool       = VK_NULL_HANDLE;
    VkDescriptorSet       ds_ep       = VK_NULL_HANDLE;
    VkDescriptorSet       ds_q        = VK_NULL_HANDLE;
    VkShaderModule        mod_edct    = VK_NULL_HANDLE;
    VkShaderModule        mod_probe   = VK_NULL_HANDLE;
    VkShaderModule        mod_quant   = VK_NULL_HANDLE;
    VkPipeline            pipe_edct   = VK_NULL_HANDLE;
    VkPipeline            pipe_probe  = VK_NULL_HANDLE;
    VkPipeline            pipe_quant  = VK_NULL_HANDLE;

    VkBuf b_res_in{};
    VkBuf b_coeff{};
    VkBuf b_quant{};
    VkBuf b_probe{};
    VkBuf b_params{};

    std::string gpu_name;
    bool ready = false;

    uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                      VkMemoryPropertyFlags req) const noexcept {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool make_buf(const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz,
                  VkBufferUsageFlags usage, VkMemoryPropertyFlags mflags, bool map_it, VkBuf& out) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage,
                               VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = find_mem(mp, mr.memoryTypeBits, mflags);
        if (mt == UINT32_MAX && (mflags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u) {
            mt = find_mem(mp, mr.memoryTypeBits, mflags & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        }
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS) return false;
        out.size = sz;
        if (map_it) {
            if (vkMapMemory(dev, out.mem, 0, sz, 0, &out.mapped) != VK_SUCCESS) return false;
        }
        return true;
    }

    bool make_pipe(const uint32_t* spv, size_t words, VkShaderModule& sm, VkPipeline& pipe) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      words * sizeof(uint32_t), spv};
        if (vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = playout;
        return vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS;
    }

    bool init() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "UllcLiveTx", 1, "ULLC", 1,
                             VK_API_VERSION_1_1};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        uint32_t gcnt = 0;
        vkEnumeratePhysicalDevices(inst, &gcnt, nullptr);
        if (gcnt == 0) { shutdown(); return false; }
        std::vector<VkPhysicalDevice> gpus(gcnt);
        vkEnumeratePhysicalDevices(inst, &gcnt, gpus.data());
        phys = gpus[0];

        VkPhysicalDeviceProperties dp{};
        vkGetPhysicalDeviceProperties(phys, &dp);
        gpu_name = dp.deviceName;

        uint32_t qcnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qcnt);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcnt, qps.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < qcnt; ++i) {
            if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) { qfam = i; break; }
        }
        if (qfam == UINT32_MAX) { shutdown(); return false; }

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) { shutdown(); return false; }
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        const VkMemoryPropertyFlags host_coh =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags host_cached =
            host_coh | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkDeviceSize coeff_bytes = bench::kTotalCoeffs * sizeof(int16_t);
        const VkDeviceSize probe_bytes = bench::kProbeBufWords * sizeof(uint32_t);

        if (!make_buf(mp, coeff_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_cached, true, b_res_in) ||
            !make_buf(mp, coeff_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, b_coeff) ||
            !make_buf(mp, coeff_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_cached, true, b_quant) ||
            !make_buf(mp, probe_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_cached, true, b_probe) ||
            !make_buf(mp, sizeof(bench::ProbeParamsHost), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_coh, true, b_params)) {
            shutdown();
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t b = 0; b < 4u; ++b) {
            bindings[b].binding = b;
            bindings[b].descriptorType = (b == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bindings};
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) { shutdown(); return false; }

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &playout) != VK_SUCCESS) { shutdown(); return false; }

        if (!make_pipe(kEdctOnlySpv, kEdctOnlySpvWordCount, mod_edct, pipe_edct) ||
            !make_pipe(kProbeOnlySpv, kProbeOnlySpvWordCount, mod_probe, pipe_probe) ||
            !make_pipe(kQuantBatchSpv, kQuantBatchSpvWordCount, mod_quant, pipe_quant)) {
            shutdown();
            return false;
        }

        VkDescriptorPoolSize psizes[2]{{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 2, psizes};
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) != VK_SUCCESS) { shutdown(); return false; }

        VkDescriptorSetLayout layouts[2]{dsl, dsl};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 2, layouts};
        VkDescriptorSet dsets[2]{};
        if (vkAllocateDescriptorSets(dev, &dsai, dsets) != VK_SUCCESS) { shutdown(); return false; }
        ds_ep = dsets[0];
        ds_q  = dsets[1];

        auto write_ds = [&](VkDescriptorSet ds, VkBuffer b0, VkBuffer b1, VkBuffer b2, VkBuffer b3) {
            VkDescriptorBufferInfo dbis[4]{{b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE},
                                           {b2, 0, VK_WHOLE_SIZE}, {b3, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet ws[4]{};
            for (uint32_t i = 0; i < 4u; ++i) {
                ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[i].dstSet = ds;
                ws[i].dstBinding = i;
                ws[i].descriptorCount = 1;
                ws[i].descriptorType = (i == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                ws[i].pBufferInfo = &dbis[i];
            }
            vkUpdateDescriptorSets(dev, 4, ws, 0, nullptr);
        };
        write_ds(ds_ep, b_res_in.buf, b_coeff.buf, b_probe.buf, b_params.buf);
        write_ds(ds_q,  b_res_in.buf, b_coeff.buf, b_quant.buf, b_params.buf);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) { shutdown(); return false; }

        VkCommandBuffer cmds[2]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
        if (vkAllocateCommandBuffers(dev, &cbai, cmds) != VK_SUCCESS) { shutdown(); return false; }
        cmd_ep = cmds[0];
        cmd_q  = cmds[1];

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) { shutdown(); return false; }

        // Pre-record cmd_ep (Zero probe -> E-DCT -> 1/4 Probe) and cmd_q (Quantize all 4080 SBs at solved delta*)
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};

        vkBeginCommandBuffer(cmd_ep, &bi);
        vkCmdFillBuffer(cmd_ep, b_probe.buf, 0, VK_WHOLE_SIZE, 0u);
        vkCmdPipelineBarrier(cmd_ep, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
        vkCmdBindDescriptorSets(cmd_ep, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &ds_ep, 0, nullptr);
        vkCmdBindPipeline(cmd_ep, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdDispatch(cmd_ep, bench::kTotalSb, 1, 1);
        vkCmdPipelineBarrier(cmd_ep, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd_ep, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_probe);
        vkCmdDispatch(cmd_ep, bench::kTotalSb >> 2u, 1, 1);
        vkEndCommandBuffer(cmd_ep);

        vkBeginCommandBuffer(cmd_q, &bi);
        vkCmdBindDescriptorSets(cmd_q, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &ds_q, 0, nullptr);
        vkCmdBindPipeline(cmd_q, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant);
        vkCmdDispatch(cmd_q, bench::kTotalSb, 1, 1);
        vkEndCommandBuffer(cmd_q);

        ready = true;
        return true;
    }

    void run_cmd(VkCommandBuffer cb) {
        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    void free_buf(VkBuf& b) {
        if (b.mapped && b.mem) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    }

    void shutdown() {
        ready = false;
        if (dev) {
            vkDeviceWaitIdle(dev);
            free_buf(b_res_in); free_buf(b_coeff); free_buf(b_quant); free_buf(b_probe); free_buf(b_params);
            if (fence) vkDestroyFence(dev, fence, nullptr);
            if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
            if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
            if (pipe_edct) vkDestroyPipeline(dev, pipe_edct, nullptr);
            if (pipe_probe) vkDestroyPipeline(dev, pipe_probe, nullptr);
            if (pipe_quant) vkDestroyPipeline(dev, pipe_quant, nullptr);
            if (mod_edct) vkDestroyShaderModule(dev, mod_edct, nullptr);
            if (mod_probe) vkDestroyShaderModule(dev, mod_probe, nullptr);
            if (mod_quant) vkDestroyShaderModule(dev, mod_quant, nullptr);
            if (playout) vkDestroyPipelineLayout(dev, playout, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
            vkDestroyDevice(dev, nullptr);
            dev = VK_NULL_HANDLE;
        }
        if (inst) { vkDestroyInstance(inst, nullptr); inst = VK_NULL_HANDLE; }
    }
};
#endif

} // namespace

struct UllcAndroidLiveTransmitter::Impl {
    AndroidLiveTxConfig cfg{};
    std::atomic<bool>   running{false};
    uint64_t            start_mono_ns = 0ull;

    // Double-buffered Camera2 YUV420 ingress
    std::mutex              in_mu;
    std::condition_variable in_cv;
    bool                    in_ready = false;
    std::vector<uint8_t>    in_y;
    std::vector<uint8_t>    in_cb;
    std::vector<uint8_t>    in_cr;
    int64_t                 in_ts_ns  = 0;
    int64_t                 in_exp_ns = 8'000'000;

    // Sensors & Pre-Ignition
    std::mutex            sensor_mu;
    WhipAnchorDelayGate   whip_gate;
    IspPreIgnitionTracker pre_ign;
    double                last_omega_deg_s = 0.0;
    float                 last_ois_dx = 0.0f, last_ois_dy = 0.0f;
    std::thread           gyro_thread;

    // Encoder & TX threads
    std::thread enc_thread;
    std::thread tx_thread;

    // Ready encoded frame mailbox -> TX thread (`cpu4`)
    struct EncodedFrameJob {
        uint32_t               frame_id      = 0u;
        uint64_t               capture_ts_ns = 0ull;
        uint64_t               tx_slot_hash  = 0ull;
        std::vector<AlfPacket> batch_pkts[8];
    };
    std::mutex              tx_mu;
    std::condition_variable tx_cv;
    bool                    tx_has_job = false;
    EncodedFrameJob         tx_job{};

    // Feedback / hash verification ring (`frame_id % 128 -> tx_slot_fnv1a64`)
    std::mutex                hash_mu;
    std::array<uint32_t, 128> hash_fid{};
    std::array<uint64_t, 128> hash_val{};

    std::atomic<uint32_t> active_hold_us{0u};
    std::atomic<uint8_t>  active_tally_on_air{1u};

    mutable std::mutex stats_mu;
    AndroidLiveTxStats stats{};
    std::vector<double> rtt_samples_ms;
    uint64_t total_wire_bytes = 0ull;
};

UllcAndroidLiveTransmitter::UllcAndroidLiveTransmitter() : impl_(std::make_unique<Impl>()) {}
UllcAndroidLiveTransmitter::~UllcAndroidLiveTransmitter() { stop(); }

bool UllcAndroidLiveTransmitter::start(const AndroidLiveTxConfig& cfg) {
    stop();
    impl_->cfg = cfg;
    impl_->start_mono_ns = mono_ns();
    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu);
        impl_->stats = AndroidLiveTxStats{};
        impl_->rtt_samples_ms.clear();
        impl_->total_wire_bytes = 0ull;
    }

    constexpr uint32_t kW = 1920u, kH = 1088u, kCW = 960u, kCH = 544u;
    impl_->in_y.assign(size_t(kW) * kH, 128u);
    impl_->in_cb.assign(size_t(kCW) * kCH, 128u);
    impl_->in_cr.assign(size_t(kCW) * kCH, 128u);
    impl_->in_ready = false;
    impl_->tx_has_job = false;

    impl_->running.store(true, std::memory_order_release);

#if defined(__ANDROID__)
    // 1) 400 Hz Gyro thread feeding VirtualOis4DofObserver
    impl_->gyro_thread = std::thread([this]() {
        ALooper* looper = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
        ASensorManager* mgr = ASensorManager_getInstanceForPackage("com.lanvid.app");
        if (!looper || !mgr) return;
        const ASensor* gyro = ASensorManager_getDefaultSensor(mgr, ASENSOR_TYPE_GYROSCOPE_UNCALIBRATED);
        const bool uncal = (gyro != nullptr);
        if (!gyro) gyro = ASensorManager_getDefaultSensor(mgr, ASENSOR_TYPE_GYROSCOPE);
        if (!gyro) return;
        ASensorEventQueue* q = ASensorManager_createEventQueue(mgr, looper, 1, nullptr, nullptr);
        if (!q) return;
        const int32_t md = ASensor_getMinDelay(gyro);
        const int32_t per = std::max<int32_t>(2500, (md > 0) ? md : 2500); // 400 Hz
        ASensorEventQueue_enableSensor(q, gyro);
        ASensorEventQueue_setEventRate(q, gyro, per);
        ASensorEvent evs[32];
        while (impl_->running.load(std::memory_order_acquire)) {
            ALooper_pollOnce(10, nullptr, nullptr, nullptr);
            ssize_t n = 0;
            while ((n = ASensorEventQueue_getEvents(q, evs, 32)) > 0) {
                std::lock_guard<std::mutex> lk(impl_->sensor_mu);
                for (ssize_t i = 0; i < n; ++i) {
                    const float wx = uncal ? evs[i].uncalibrated_gyro.x_uncalib : evs[i].vector.x;
                    const float wy = uncal ? evs[i].uncalibrated_gyro.y_uncalib : evs[i].vector.y;
                    const float wz = uncal ? evs[i].uncalibrated_gyro.z_uncalib : evs[i].vector.z;
                    const double rad_s = std::sqrt(double(wx) * wx + double(wy) * wy + double(wz) * wz);
                    impl_->last_omega_deg_s = rad_s * (180.0 / 3.14159265358979323846);
                }
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.imu_samples_rx += static_cast<uint64_t>(n);
            }
        }
        ASensorEventQueue_disableSensor(q, gyro);
        ASensorManager_destroyEventQueue(mgr, q);
    });
#endif

    // 2) Dedicated Network TX + EW-RLC + QoS2 CS6 C(t) Rx Thread (`cpu4`)
    impl_->tx_thread = std::thread([this]() {
        pin_thread_to_core(4);
        ConnectedDscpTransport tx{};
        const bool opened = tx.open_connected(impl_->cfg.dst_ipv4.c_str(), impl_->cfg.dst_port);
        if (!opened) {
#if defined(__ANDROID__)
            __android_log_print(ANDROID_LOG_ERROR, "UllcLiveTx", "ConnectedDscpTransport open failed for %s:%u",
                                impl_->cfg.dst_ipv4.c_str(), unsigned(impl_->cfg.dst_port));
#endif
            return;
        }
        EwRlcEncoder fec_enc{};
        std::vector<EwRlcRepairPacket> reps;
        reps.reserve(16u);
        uint8_t cbuf[128]{};
        const uint16_t cport = tx.canonical_ctrl_port();
        uint32_t drop_rng = 0x13579BDFu;
        uint64_t last_log_ns = mono_ns();

        while (impl_->running.load(std::memory_order_acquire)) {
            Impl::EncodedFrameJob job{};
            {
                std::unique_lock<std::mutex> lk(impl_->tx_mu);
                impl_->tx_cv.wait_for(lk, std::chrono::milliseconds(4), [&]() {
                    return impl_->tx_has_job || !impl_->running.load(std::memory_order_acquire);
                });
                if (!impl_->tx_has_job) {
                    // Drain C(t) while idle
                    uint8_t rx_dscp = 0u;
                    const size_t n = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp);
                    if (n > 0u) {
                        UllcCtrlFeedbackWire fb{};
                        if (parse_ctrl_feedback(cbuf, n, fb)) {
                            impl_->active_tally_on_air.store(fb.tally_on_air, std::memory_order_relaxed);
                            impl_->active_hold_us.store(fb.tally_on_air ? 0u : fb.tx_hold_delay_us, std::memory_order_relaxed);
                        }
                    }
                    continue;
                }
                job = std::move(impl_->tx_job);
                impl_->tx_has_job = false;
            }

            // Apply bounded VSync Quasi-TDMA hold ONLY for PreviewOffAir (`0 us` strictly for ProgramOnAir!)
            const uint32_t hold_us = impl_->active_tally_on_air.load(std::memory_order_relaxed)
                                         ? 0u
                                         : std::min<uint32_t>(5000u, impl_->active_hold_us.load(std::memory_order_relaxed));
            if (hold_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
            }

            // Send 20-byte ULHI pre-ignition beacon carrying canonical ctrl_port + applied_hold_us + echo_tx_ns
            const uint64_t t_send_ns = mono_ns();
            uint8_t hello[20]{};
            hello[0] = 0x55u; hello[1] = 0x4Cu; hello[2] = 0x48u; hello[3] = 0x49u; // "ULHI"
            hello[4] = uint8_t(impl_->cfg.stream_id);
            hello[5] = uint8_t(impl_->cfg.stream_id >> 8u);
            hello[6] = uint8_t(cport);
            hello[7] = uint8_t(cport >> 8u);
            hello[8] = uint8_t(hold_us);
            hello[9] = uint8_t(hold_us >> 8u);
            for (int k = 0; k < 8; ++k) hello[12 + k] = uint8_t(t_send_ns >> (k * 8));
            (void)tx.send_one(hello, sizeof(hello), 48u); // CS6 beacon

            const double elapsed_s = double(t_send_ns - impl_->start_mono_ns) * 1e-9;
            const bool in_loss_win =
                (impl_->cfg.loss_inject_pct > 0u) &&
                (elapsed_s >= double(impl_->cfg.loss_start_sec)) &&
                (elapsed_s <= double(impl_->cfg.loss_end_sec));

            uint64_t frame_pkts = 0ull, frame_reps = 0ull, frame_inj_drop = 0ull, frame_bytes = 0ull;
            fec_enc.reset_frame(job.frame_id);
            for (uint8_t b = 0u; b < 8u; ++b) {
                auto& pkts = job.batch_pkts[b];
                reps.clear();
                fec_enc.encode_batch(pkts, job.frame_id, impl_->cfg.stream_id, b, b == 7u, reps);

                for (const auto& p : pkts) {
                    const SubbandLayer layer = p.layer();
                    const uint8_t dscp = p.dscp(); // U0/U1 -> CS4 (AC_VI), L2 -> CS0 (AC_BE)
                    if (in_loss_win && layer != SubbandLayer::L2_Detail) {
                        drop_rng ^= drop_rng << 13u; drop_rng ^= drop_rng >> 17u; drop_rng ^= drop_rng << 5u;
                        if ((drop_rng % 100u) < impl_->cfg.loss_inject_pct) {
                            ++frame_inj_drop;
                            continue; // Intentionally drop U0/U1 on wire -> EW-RLC heals it on studio-pc!
                        }
                    }
                    (void)tx.send_one(p.bytes.data(), p.size, dscp);
                    ++frame_pkts;
                    frame_bytes += p.size + 42u;
                }
                for (const auto& r : reps) {
                    (void)tx.send_one(r.bytes.data(), r.size, 32u); // Proactive EW-RLC repair coalesced in CS4
                    ++frame_reps;
                    frame_bytes += r.size + 42u;
                }
            }

            // Poll incoming QoS2 CS6 C(t) feedback datagrams from studio-pc
            for (int poll = 0; poll < 16; ++poll) {
                uint8_t rx_dscp = 0u;
                const size_t n = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp);
                if (n == 0u) break;
                UllcCtrlFeedbackWire fb{};
                if (parse_ctrl_feedback(cbuf, n, fb)) {
                    const uint64_t now_rx = mono_ns();
                    impl_->active_tally_on_air.store(fb.tally_on_air, std::memory_order_relaxed);
                    impl_->active_hold_us.store(fb.tally_on_air ? 0u : fb.tx_hold_delay_us, std::memory_order_relaxed);

                    bool hash_checked = false, hash_ok = false;
                    if (impl_->cfg.audit_slot_hash && fb.rx_slot_fnv1a64 != 0ull) {
                        std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                        const size_t slot_h = fb.acked_frame_id & 127u;
                        if (impl_->hash_fid[slot_h] == fb.acked_frame_id && impl_->hash_val[slot_h] != 0ull) {
                            hash_checked = true;
                            hash_ok = (impl_->hash_val[slot_h] == fb.rx_slot_fnv1a64);
                        }
                    }

                    std::lock_guard<std::mutex> slk(impl_->stats_mu);
                    ++impl_->stats.ctrl_cs6_rx;
                    if (rx_dscp == 48u) ++impl_->stats.ctrl_dscp48_rx;
                    impl_->stats.last_rx_fec_healed = fb.fec_recovered;
                    impl_->stats.last_hold_delay_us = fb.tx_hold_delay_us;
                    impl_->stats.last_tally_on_air  = fb.tally_on_air;
                    if (fb.echo_tx_ns > 0ull && now_rx > fb.echo_tx_ns && (now_rx - fb.echo_tx_ns) < 200'000'000ULL) {
                        impl_->rtt_samples_ms.push_back(double(now_rx - fb.echo_tx_ns) * 1e-6);
                    }
                    if (hash_checked) {
                        ++impl_->stats.hash_checks;
                        if (hash_ok) ++impl_->stats.hash_matches;
                        else ++impl_->stats.hash_mismatches;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.pkts_sent          += frame_pkts;
                impl_->stats.fec_repair_sent    += frame_reps;
                impl_->stats.pkts_injected_loss += frame_inj_drop;
                impl_->total_wire_bytes         += frame_bytes;
                const double dur_s = std::max(0.1, double(mono_ns() - impl_->start_mono_ns) * 1e-9);
                impl_->stats.avg_bitrate_mbps = (double(impl_->total_wire_bytes) * 8.0) / (dur_s * 1e6);
            }

            const uint64_t now_l = mono_ns();
            if (now_l - last_log_ns >= 2'000'000'000ULL) {
                last_log_ns = now_l;
#if defined(__ANDROID__)
                __android_log_print(ANDROID_LOG_INFO, "UllcLiveTx", "%s", format_summary().c_str());
#endif
            }
        }
    });

    // 3) Main Encoder Thread (Vulkan Mali-G78 + 3T cpu5..7 rANS4 + Normative Closed-Loop Reference Bank)
    impl_->enc_thread = std::thread([this]() {
        pin_thread_to_core(7); // Prime X1 / big core
        constexpr int W = 1920, H = 1088, CW = 960, CH = 544;
        constexpr int SB_COLS = W / 32, SB_ROWS = H / 16, TOTAL_SB = SB_COLS * SB_ROWS;
        const auto freq_order = bench::build_freq_order();

#if defined(__ANDROID__)
        VulkanTxPipe vk{};
        const bool vk_ok = vk.init();
        {
            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            impl_->stats.vulkan_active = vk_ok;
            impl_->stats.gpu_name = vk_ok ? vk.gpu_name : "CPU-Fallback";
        }
#endif

        std::array<std::vector<uint8_t>, 5> slots_y, slots_cb, slots_cr;
        for (size_t s = 0; s < 5u; ++s) {
            slots_y[s].assign(size_t(W) * H, 128u);
            slots_cb[s].assign(size_t(CW) * CH, 128u);
            slots_cr[s].assign(size_t(CW) * CH, 128u);
        }
        std::vector<uint8_t> cur_y(size_t(W) * H, 128u);
        std::vector<uint8_t> cur_cb(size_t(CW) * CH, 128u);
        std::vector<uint8_t> cur_cr(size_t(CW) * CH, 128u);
        std::vector<uint8_t> next_y(size_t(W) * H, 128u);
        std::vector<uint8_t> next_cb(size_t(CW) * CH, 128u);
        std::vector<uint8_t> next_cr(size_t(CW) * CH, 128u);
        std::vector<QuantizedSuperblock> frame_sbs(TOTAL_SB);
        ReferenceSlotBank slot_bank(W, H);

        uint32_t fid = 1u;
        uint32_t prev_slot = 0u;
        uint16_t cur_delta_q4 = 160u;
        const double target_frame_bytes = (double(impl_->cfg.target_mbps) * 1e6 / 8.0) / 60.0;

        // Persistent 2-worker big-core pool (`cpu5`, `cpu6`) assisting `cpu7` -> 0 pthread_create per frame!
        struct SlicePool {
            std::mutex              mu;
            std::condition_variable cv_go;
            std::condition_variable cv_done;
            uint64_t                gen = 0ull;
            uint32_t                done_cnt = 0u;
            bool                    quit = false;
            std::function<void(int)> fn;
            std::thread             t0, t1;

            SlicePool() {
                auto worker = [this](int wid, int core) {
                    pin_thread_to_core(core);
                    uint64_t my_gen = 0ull;
                    while (true) {
                        std::function<void(int)> task;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() { return quit || gen > my_gen; });
                            if (quit) return;
                            my_gen = gen;
                            task = fn;
                        }
                        task(wid);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (++done_cnt == 2u) cv_done.notify_one();
                        }
                    }
                };
                t0 = std::thread(worker, 0, 5);
                t1 = std::thread(worker, 1, 6);
            }
            void run_3way(const std::function<void(int)>& task) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    fn = task;
                    done_cnt = 0u;
                    ++gen;
                }
                cv_go.notify_all();
                task(2);
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return done_cnt == 2u; });
            }
            ~SlicePool() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    quit = true;
                }
                cv_go.notify_all();
                if (t0.joinable()) t0.join();
                if (t1.joinable()) t1.join();
            }
        } pool;

        double sum_gpu_ms = 0.0, sum_rans_ms = 0.0, sum_tot_ms = 0.0;

        while (impl_->running.load(std::memory_order_acquire)) {
            int64_t cap_ts = 0, exp_ns = 8'000'000;
            {
                std::unique_lock<std::mutex> lk(impl_->in_mu);
                impl_->in_cv.wait_for(lk, std::chrono::milliseconds(15), [&]() {
                    return impl_->in_ready || !impl_->running.load(std::memory_order_acquire);
                });
                if (!impl_->in_ready) continue;
                cur_y.swap(impl_->in_y);
                cur_cb.swap(impl_->in_cb);
                cur_cr.swap(impl_->in_cr);
                cap_ts = impl_->in_ts_ns;
                exp_ns = impl_->in_exp_ns;
                impl_->in_ready = false;
            }

            const uint64_t t0 = mono_ns();
            {
                std::lock_guard<std::mutex> slk(impl_->sensor_mu);
                impl_->pre_ign.observe_completed_frame(cap_ts, std::max<int64_t>(100'000, exp_ns), int64_t(t0));
                (void)impl_->whip_gate.step_and_can_lock_anchor(impl_->last_omega_deg_s);
            }
            const bool is_anchor = (fid == 1u); // Only frame 1 initializes S_anchor; zero IDR thereafter!
            const uint32_t dst_slot = is_anchor ? 0u : (((fid - 1u) % 4u) + 1u);

            // Rolling Intra refresh wave (2 SB rows per frame -> full frame refresh every 34 frames = 0.56 s, 0 IDR!)
            const int eff_y_clean = is_anchor ? -1 : int(((fid * 2u) % uint32_t(SB_ROWS)) * 16u);
            const bool ref_excl_l2 = true; // T14: L2 non-reference -> 0 slot drift even under CS0 loss!

#if defined(__ANDROID__)
            int32_t* vk_res_packed = vk.ready ? static_cast<int32_t*>(vk.b_res_in.mapped) : nullptr;
#else
            int32_t* vk_res_packed = nullptr;
#endif

            // Step A: Build spatial residual (3T parallel on cpu5..7)
            auto prep_slice = [&](int sby0, int sby1) {
                for (int sby = sby0; sby < sby1; ++sby) {
                    const bool wave_intra = is_anchor || (sby * 16 == eff_y_clean) || (sby * 16 == ((eff_y_clean + 16) % H));
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                        qsb.is_intra = wave_intra ? 1u : 0u;
                        qsb.ref_slot = wave_intra ? 0u : static_cast<uint8_t>(prev_slot);
                        qsb.mv_diff_qpel[0] = qsb.mv_diff_qpel[1] = qsb.mv_diff_qpel[2] = qsb.mv_diff_qpel[3] = 0;

                        if (vk_res_packed) {
                            int32_t* dst_p = vk_res_packed + size_t(idx) * 384u;
                            const uint8_t* ref_y  = slots_y[prev_slot].data();
                            const uint8_t* ref_cb = slots_cb[prev_slot].data();
                            const uint8_t* ref_cr = slots_cr[prev_slot].data();
                            for (int b = 0; b < 8; ++b) {
                                const int bx = sbx * 32 + (b & 3) * 8;
                                const int by = sby * 16 + (b >> 2) * 8;
                                for (int r = 0; r < 8; ++r) {
                                    const size_t row_off = size_t(by + r) * W + bx;
                                    for (int c = 0; c < 8; c += 2) {
                                        const int16_t p0 = wave_intra ? 128 : int16_t(ref_y[row_off + c]);
                                        const int16_t p1 = wave_intra ? 128 : int16_t(ref_y[row_off + c + 1]);
                                        const int16_t d0 = int16_t(int(cur_y[row_off + c]) - p0);
                                        const int16_t d1 = int16_t(int(cur_y[row_off + c + 1]) - p1);
                                        dst_p[b * 32 + r * 4 + (c >> 1)] = static_cast<int32_t>(pack_i16_pair_u32(d0, d1));
                                    }
                                }
                            }
                            for (int p = 0; p < 2; ++p) {
                                const uint8_t* sc = (p == 0) ? cur_cb.data() : cur_cr.data();
                                const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                                for (int hb = 0; hb < 2; ++hb) {
                                    const int b  = 8 + p * 2 + hb;
                                    const int cx = sbx * 16 + hb * 8;
                                    const int cy = sby * 8;
                                    for (int r = 0; r < 8; ++r) {
                                        const size_t row_off = size_t(cy + r) * CW + cx;
                                        for (int c = 0; c < 8; c += 2) {
                                            const int16_t p0 = wave_intra ? 128 : int16_t(rc[row_off + c]);
                                            const int16_t p1 = wave_intra ? 128 : int16_t(rc[row_off + c + 1]);
                                            const int16_t d0 = int16_t(int(sc[row_off + c]) - p0);
                                            const int16_t d1 = int16_t(int(sc[row_off + c + 1]) - p1);
                                            dst_p[b * 32 + r * 4 + (c >> 1)] = static_cast<int32_t>(pack_i16_pair_u32(d0, d1));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };

            pool.run_3way([&](int wid) {
                const int y0 = (wid == 0) ? 0 : (wid == 1 ? 23 : 46);
                const int y1 = (wid == 0) ? 23 : (wid == 1 ? 46 : SB_ROWS);
                prep_slice(y0, y1);
            });

            // Step B: Vulkan Mali-G78 E-DCT + 6-Point Rate Probe -> NonRef-Aware Delta* Solver -> QuantBatch
            const uint64_t t_gpu0 = mono_ns();
#if defined(__ANDROID__)
            if (vk.ready) {
                auto grid = build_delta_probe_grid_q4(cur_delta_q4);
                auto* params = static_cast<bench::ProbeParamsHost*>(vk.b_params.mapped);
                const uint32_t probe_w = 31u | (2u << 8u) | ((fid & 3u) << 16u); // 32 stripes + 1/4 Latin sub_shift=2
                bench::fill_probe_params(*params, grid, probe_w);
                vk.run_cmd(vk.cmd_ep);

                // Aggregate 32-stripe probe bit-counts (probe_only.comp ALREADY outputs integer frame bits!)
                const auto* pbuf = static_cast<const uint32_t*>(vk.b_probe.mapped);
                std::array<uint32_t, kProbeCount> probe_all_bits{};
                std::array<uint32_t, kProbeCount> probe_u0u1_bits{};
                for (size_t p = 0; p < kProbeCount; ++p) {
                    uint64_t all_b = 0ull, u01_b = 0ull;
                    for (uint32_t st = 0; st < bench::kProbeStripes; ++st) {
                        all_b += pbuf[st * bench::kStripeStrideU32 + p];
                        u01_b += pbuf[st * bench::kStripeStrideU32 + 6u + p];
                    }
                    probe_all_bits[p]  = static_cast<uint32_t>(std::clamp<uint64_t>(all_b, 1ull, 0xFFFFFFFFull));
                    probe_u0u1_bits[p] = static_cast<uint32_t>(std::clamp<uint64_t>(u01_b, 1ull, 0xFFFFFFFFull));
                }
                const uint32_t target_total_bits    = static_cast<uint32_t>(std::max(10000.0, target_frame_bytes * 8.0 * 0.78));
                const uint32_t target_reliable_bits = static_cast<uint32_t>(double(target_total_bits) * 0.72);
                const auto dual = solve_frame_delta_nonref_aware_q4(
                    grid, probe_all_bits, probe_u0u1_bits, target_reliable_bits, target_total_bits, ref_excl_l2);
                cur_delta_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(dual.delta_q4, 48u, 768u));

                // Put solved delta* into slot p=2 of ProbeParams and dispatch kQuantBatchSpv!
                grid[2] = cur_delta_q4;
                bench::fill_probe_params(*params, grid, 0u);
                vk.run_cmd(vk.cmd_q);
            }
#endif
            const double gpu_ms = double(mono_ns() - t_gpu0) * 1e-6;

            // Step C: 3T Parallel Un-Group + Sparse Normative Reconstruction + 3T rANS4 ALF Encoding
            const uint64_t t_rans0 = mono_ns();
            const uint16_t base_freq_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(uint32_t(cur_delta_q4) * 32u, 1u, 65535u));
            const uint16_t dy_dc_q4     = scale_step_q4(base_freq_q4, kDcStepScaleQ8);
            const uint16_t dy_lay[3]    = {
                scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[0]),
                scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[1]),
                scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[2])
            };
            const uint16_t duv_lay[3]   = {
                scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[0]),
                scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[1]),
                scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[2])
            };

#if defined(__ANDROID__)
            const int32_t* vk_q_packed = vk.ready ? static_cast<const int32_t*>(vk.b_quant.mapped) : nullptr;
#else
            const int32_t* vk_q_packed = nullptr;
#endif

            auto unpack_and_recon_slice = [&](int sby0, int sby1) {
                for (int sby = sby0; sby < sby1; ++sby) {
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                        slot_bank.set_state_direct(int(dst_slot), idx, SuperblockCleanState::CleanConfirmed);

                        if (vk_q_packed) {
                            const int32_t* src_p = vk_q_packed + size_t(idx) * 384u;
                            for (int g = 0; g < 16; ++g) {
                                for (int sub = 0; sub < 16; ++sub) {
                                    const int32_t pair = src_p[g * 16 + sub];
                                    const int rank = g * 4 + (sub >> 2);
                                    const int b0 = (sub & 3) * 2;
                                    qsb.q[b0 * 64 + rank]       = static_cast<int16_t>(pair & 0xFFFF);
                                    qsb.q[(b0 + 1) * 64 + rank] = static_cast<int16_t>(pair >> 16);
                                }
                            }
                            for (int g = 16; g < 24; ++g) {
                                for (int sub = 0; sub < 16; ++sub) {
                                    const int32_t pair = src_p[g * 16 + sub];
                                    const int rank = (g - 16) * 8 + (sub >> 1);
                                    const int b0 = 8 + (sub & 1) * 2;
                                    qsb.q[b0 * 64 + rank]       = static_cast<int16_t>(pair & 0xFFFF);
                                    qsb.q[(b0 + 1) * 64 + rank] = static_cast<int16_t>(pair >> 16);
                                }
                            }
                        }

                        // Sparse normative closed-loop slot reconstruction (0 LSB identical to RX 570 HLSL CS 5.0!)
                        const uint8_t* ref_y  = slots_y[qsb.ref_slot].data();
                        const uint8_t* ref_cb = slots_cb[qsb.ref_slot].data();
                        const uint8_t* ref_cr = slots_cr[qsb.ref_slot].data();
                        for (int b = 0; b < 8; ++b) {
                            int16_t coeff[64]{};
                            bool any_nz = false;
                            const int16_t* qb = &qsb.q[b * 64];
                            for (int rk = 0; rk < 32; ++rk) { // ref_excl_l2 == true => only ranks 0..31!
                                const int16_t qv = qb[rk];
                                if (qv != 0) {
                                    any_nz = true;
                                    const uint16_t dq4 = (rk == 0) ? dy_dc_q4 : ((rk < 8) ? dy_lay[0] : dy_lay[1]);
                                    coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                }
                            }
                            const int bx = sbx * 32 + (b & 3) * 8;
                            const int by = sby * 16 + (b >> 2) * 8;
                            if (!any_nz) {
                                for (int r = 0; r < 8; ++r) {
                                    const size_t off = size_t(by + r) * W + bx;
                                    if (qsb.is_intra) std::memset(&next_y[off], 128, 8u);
                                    else std::memcpy(&next_y[off], &ref_y[off], 8u);
                                }
                            } else {
                                int16_t res[64]{};
                                inverse_edct8x8(coeff, res, 8);
                                for (int r = 0; r < 8; ++r) {
                                    const size_t off = size_t(by + r) * W + bx;
                                    for (int c = 0; c < 8; ++c) {
                                        const int pred = qsb.is_intra ? 128 : int(ref_y[off + c]);
                                        next_y[off + c] = static_cast<uint8_t>(std::clamp(pred + int(res[r * 8 + c]), 0, 255));
                                    }
                                }
                            }
                        }
                        for (int p = 0; p < 2; ++p) {
                            uint8_t* dst_c = (p == 0) ? next_cb.data() : next_cr.data();
                            const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                            for (int hb = 0; hb < 2; ++hb) {
                                const int b = 8 + p * 2 + hb;
                                int16_t coeff[64]{};
                                bool any_nz = false;
                                const int16_t* qb = &qsb.q[b * 64];
                                for (int rk = 0; rk < 32; ++rk) {
                                    const int16_t qv = qb[rk];
                                    if (qv != 0) {
                                        any_nz = true;
                                        const uint16_t dq4 = (rk < 8) ? duv_lay[0] : duv_lay[1];
                                        coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                    }
                                }
                                const int cx = sbx * 16 + hb * 8;
                                const int cy = sby * 8;
                                if (!any_nz) {
                                    for (int r = 0; r < 8; ++r) {
                                        const size_t off = size_t(cy + r) * CW + cx;
                                        if (qsb.is_intra) std::memset(&dst_c[off], 128, 8u);
                                        else std::memcpy(&dst_c[off], &rc[off], 8u);
                                    }
                                } else {
                                    int16_t res[64]{};
                                    inverse_edct8x8(coeff, res, 8);
                                    for (int r = 0; r < 8; ++r) {
                                        const size_t off = size_t(cy + r) * CW + cx;
                                        for (int c = 0; c < 8; ++c) {
                                            const int pred = qsb.is_intra ? 128 : int(rc[off + c]);
                                            dst_c[off + c] = static_cast<uint8_t>(std::clamp(pred + int(res[r * 8 + c]), 0, 255));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };

            Impl::EncodedFrameJob out_job{};
            out_job.frame_id      = fid;
            out_job.capture_ts_ns = static_cast<uint64_t>(cap_ts);
            const bool tally_air  = (impl_->active_tally_on_air.load(std::memory_order_relaxed) != 0u);
            const uint8_t pkt_flags = pack_alf_flags(is_anchor, SubbandLayer::L0_Base, 7u, ref_excl_l2, tally_air);

            pool.run_3way([&](int wid) {
                const int y0 = (wid == 0) ? 0 : (wid == 1 ? 23 : 46);
                const int y1 = (wid == 0) ? 23 : (wid == 1 ? 46 : SB_ROWS);
                unpack_and_recon_slice(y0, y1);
            });

            // Normative 2-pass deblock (identical to RX 570 HLSL CS 5.0!)
            deblock_8x8_luma_normative(next_y.data(), W, H, W, cur_delta_q4,
                                       kDefaultBatchHeightPx, eff_y_clean, &slot_bank, int(dst_slot));

            slots_y[dst_slot].swap(next_y);
            slots_cb[dst_slot].swap(next_cb);
            slots_cr[dst_slot].swap(next_cr);
            prev_slot = dst_slot;

            uint64_t tx_hash = 0ull;
            if (impl_->cfg.audit_slot_hash) {
                tx_hash = ReferenceSlotBank::fnv1a_hash64(slots_y[dst_slot]);
                std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                const size_t sh = fid & 127u;
                impl_->hash_fid[sh] = fid;
                impl_->hash_val[sh] = tx_hash;
            }
            out_job.tx_slot_hash = tx_hash;

            // 3T Parallel rANS4 ALF encoding across batches 0..7 (`cpu5, cpu6, cpu7`)
            pool.run_3way([&](int wid) {
                const int b0 = (wid == 0) ? 0 : (wid == 1 ? 3 : 6);
                const int b1 = (wid == 0) ? 3 : (wid == 1 ? 6 : 8);
                for (int b = b0; b < b1; ++b) {
                    const uint16_t sb0 = static_cast<uint16_t>(b * 540);
                    const uint16_t cnt = (b == 7) ? 300u : 540u;
                    encode_batch_rans4_alf({&frame_sbs[sb0], cnt}, fid, static_cast<uint8_t>(b), sb0,
                                           cur_delta_q4, static_cast<int16_t>(eff_y_clean), pkt_flags, 8u,
                                           out_job.batch_pkts[b]);
                }
            });

            const uint64_t t_end = mono_ns();
            const double rans_ms = double(t_end - t_rans0) * 1e-6;
            const double tot_ms  = double(t_end - t0) * 1e-6;
            sum_gpu_ms += gpu_ms;
            sum_rans_ms += rans_ms;
            sum_tot_ms += tot_ms;

            {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                impl_->tx_job = std::move(out_job);
                impl_->tx_has_job = true;
            }
            impl_->tx_cv.notify_one();

            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                ++impl_->stats.frames_encoded;
                const double n = double(impl_->stats.frames_encoded);
                impl_->stats.last_delta_q4    = cur_delta_q4;
                impl_->stats.avg_gpu_ms       = sum_gpu_ms / n;
                impl_->stats.avg_rans_ms      = sum_rans_ms / n;
                impl_->stats.avg_total_enc_ms = sum_tot_ms / n;
            }
            ++fid;
        }

#if defined(__ANDROID__)
        vk.shutdown();
#endif
    });

    return true;
}

void UllcAndroidLiveTransmitter::stop() {
    impl_->running.store(false, std::memory_order_release);
    impl_->in_cv.notify_all();
    impl_->tx_cv.notify_all();
    if (impl_->gyro_thread.joinable()) impl_->gyro_thread.join();
    if (impl_->enc_thread.joinable()) impl_->enc_thread.join();
    if (impl_->tx_thread.joinable()) impl_->tx_thread.join();
}

bool UllcAndroidLiveTransmitter::push_camera_yuv420(const uint8_t* y_src, int y_stride,
                                                    const uint8_t* u_src, const uint8_t* v_src,
                                                    int uv_row_stride, int uv_pixel_stride,
                                                    int src_w, int src_h,
                                                    int64_t frame_ts_ns,
                                                    int64_t exposure_ns) {
    if (!impl_->running.load(std::memory_order_acquire) || !y_src || !u_src || !v_src) return false;
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_captured;
    }

    std::unique_lock<std::mutex> lk(impl_->in_mu, std::try_to_lock);
    if (!lk.owns_lock() || impl_->in_ready) {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_dropped_busy;
        return false;
    }

    constexpr int W = 1920, H = 1088, CW = 960, CH = 544;
    const int copy_w  = std::min(W, src_w);
    const int copy_h  = std::min(1080, src_h);
    const int copy_cw = copy_w / 2;
    const int copy_ch = copy_h / 2;

    for (int y = 0; y < copy_h; ++y) {
        std::memcpy(&impl_->in_y[size_t(y) * W], y_src + size_t(y) * y_stride, size_t(copy_w));
    }
    for (int y = copy_h; y < H; ++y) {
        std::memcpy(&impl_->in_y[size_t(y) * W], &impl_->in_y[size_t(copy_h - 1) * W], size_t(W));
    }

    if (uv_pixel_stride == 1) {
        for (int y = 0; y < copy_ch; ++y) {
            std::memcpy(&impl_->in_cb[size_t(y) * CW], u_src + size_t(y) * uv_row_stride, size_t(copy_cw));
            std::memcpy(&impl_->in_cr[size_t(y) * CW], v_src + size_t(y) * uv_row_stride, size_t(copy_cw));
        }
    } else {
        for (int y = 0; y < copy_ch; ++y) {
            const uint8_t* su = u_src + size_t(y) * uv_row_stride;
            const uint8_t* sv = v_src + size_t(y) * uv_row_stride;
            uint8_t* du = &impl_->in_cb[size_t(y) * CW];
            uint8_t* dv = &impl_->in_cr[size_t(y) * CW];
            for (int x = 0; x < copy_cw; ++x) {
                du[x] = su[x * uv_pixel_stride];
                dv[x] = sv[x * uv_pixel_stride];
            }
        }
    }
    for (int y = copy_ch; y < CH; ++y) {
        std::memcpy(&impl_->in_cb[size_t(y) * CW], &impl_->in_cb[size_t(copy_ch - 1) * CW], size_t(CW));
        std::memcpy(&impl_->in_cr[size_t(y) * CW], &impl_->in_cr[size_t(copy_ch - 1) * CW], size_t(CW));
    }

    impl_->in_ts_ns  = frame_ts_ns;
    impl_->in_exp_ns = exposure_ns;
    impl_->in_ready  = true;
    lk.unlock();
    impl_->in_cv.notify_one();
    return true;
}

void UllcAndroidLiveTransmitter::push_ois_shift(int64_t /*ts_ns*/, float shift_x_px, float shift_y_px) {
    if (!impl_->running.load(std::memory_order_acquire)) return;
    {
        std::lock_guard<std::mutex> lk(impl_->sensor_mu);
        impl_->last_ois_dx = shift_x_px;
        impl_->last_ois_dy = shift_y_px;
    }
    std::lock_guard<std::mutex> slk(impl_->stats_mu);
    ++impl_->stats.ois_samples_rx;
}

AndroidLiveTxStats UllcAndroidLiveTransmitter::stats() const {
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    AndroidLiveTxStats s = impl_->stats;
    if (!impl_->rtt_samples_ms.empty()) {
        std::vector<double> r = impl_->rtt_samples_ms;
        std::sort(r.begin(), r.end());
        s.rtt_p50_ms = r[r.size() / 2u];
    }
    return s;
}

std::string UllcAndroidLiveTransmitter::format_summary() const {
    const auto s = stats();
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "GPU=%s(%s) cap=%llu enc=%llu drop=%llu idr=%llu | %.1f Mbps delta=%u | "
                  "gpu=%.2fms rans+recon=%.2fms tot=%.2fms | pkts=%llu inj_drop=%llu fec_tx=%llu rx_healed=%u | "
                  "C(t)=%llu(CS6:%llu) rttP50=%.2fms tally=%u hold=%uus | hash=%llu/%llu(drift=%llu) | imu=%llu ois=%llu",
                  s.gpu_name.c_str(), s.vulkan_active ? "VK" : "CPU",
                  static_cast<unsigned long long>(s.frames_captured),
                  static_cast<unsigned long long>(s.frames_encoded),
                  static_cast<unsigned long long>(s.frames_dropped_busy),
                  static_cast<unsigned long long>(s.idr_frames_sent),
                  s.avg_bitrate_mbps, unsigned(s.last_delta_q4),
                  s.avg_gpu_ms, s.avg_rans_ms, s.avg_total_enc_ms,
                  static_cast<unsigned long long>(s.pkts_sent),
                  static_cast<unsigned long long>(s.pkts_injected_loss),
                  static_cast<unsigned long long>(s.fec_repair_sent),
                  unsigned(s.last_rx_fec_healed),
                  static_cast<unsigned long long>(s.ctrl_cs6_rx),
                  static_cast<unsigned long long>(s.ctrl_dscp48_rx),
                  s.rtt_p50_ms, unsigned(s.last_tally_on_air), unsigned(s.last_hold_delay_us),
                  static_cast<unsigned long long>(s.hash_matches),
                  static_cast<unsigned long long>(s.hash_checks),
                  static_cast<unsigned long long>(s.hash_mismatches),
                  static_cast<unsigned long long>(s.imu_samples_rx),
                  static_cast<unsigned long long>(s.ois_samples_rx));
    return buf;
}

} // namespace ullc
