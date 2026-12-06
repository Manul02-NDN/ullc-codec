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
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <dlfcn.h>
#include <sched.h>
#include <sys/resource.h>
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

inline void pin_to_perf_cluster(bool urgent_prio = true) noexcept {
#if defined(__ANDROID__) || defined(__linux__)
#if defined(__ANDROID__)
    if (urgent_prio) {
        (void)::setpriority(PRIO_PROCESS, 0, -8); // ANDROID_PRIORITY_URGENT_DISPLAY -> unlocks 2.8-2.9 GHz OPP!
    }
#else
    (void)urgent_prio;
#endif
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 6) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (long c = 4; c < nprocs; ++c) {
            CPU_SET(static_cast<size_t>(c), &mask);
        }
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#else
    (void)urgent_prio;
#endif
}

[[maybe_unused]] inline uint32_t pack_i16_pair_u32(int16_t lo, int16_t hi) noexcept {
    return (static_cast<uint32_t>(static_cast<uint16_t>(lo))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16u);
}

#if defined(__ANDROID__)
struct AdpfHintGuard {
    void* lib = nullptr;
    void* session = nullptr;
    using ReportFn = void (*)(void*, int64_t);
    using CloseFn  = void (*)(void*);
    ReportFn report_fn = nullptr;
    CloseFn  close_fn  = nullptr;

    AdpfHintGuard(const int32_t* tids, size_t tid_count, int64_t target_ns) noexcept {
        lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return;
        using GetMgrFn    = void* (*)();
        using CreateSesFn = void* (*)(void*, const int32_t*, size_t, int64_t);
        auto get_mgr  = reinterpret_cast<GetMgrFn>(dlsym(lib, "APerformanceHint_getManager"));
        auto create_s = reinterpret_cast<CreateSesFn>(dlsym(lib, "APerformanceHint_createSession"));
        report_fn = reinterpret_cast<ReportFn>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
        close_fn  = reinterpret_cast<CloseFn>(dlsym(lib, "APerformanceHint_closeSession"));
        if (get_mgr && create_s && report_fn && close_fn && tids && tid_count > 0u) {
            void* mgr = get_mgr();
            if (mgr) {
                session = create_s(mgr, tids, tid_count, target_ns);
            }
        }
    }
    void report(int64_t actual_ns) const noexcept {
        if (session && report_fn) report_fn(session, actual_ns);
    }
    ~AdpfHintGuard() {
        if (session && close_fn) close_fn(session);
        if (lib) dlclose(lib);
    }
};

struct VkBuf {
    VkBuffer       buf       = VK_NULL_HANDLE;
    VkDeviceMemory mem       = VK_NULL_HANDLE;
    void*          mapped    = nullptr;
    VkDeviceSize   size      = 0;
    VkDeviceSize   alloc_sz  = 0;
    bool           coherent  = false;
};

struct VulkanTxPipe {
    VkInstance            inst        = VK_NULL_HANDLE;
    VkPhysicalDevice      phys        = VK_NULL_HANDLE;
    VkDevice              dev         = VK_NULL_HANDLE;
    VkQueue               queue       = VK_NULL_HANDLE;
    uint32_t              qfam        = 0;
    VkDeviceSize          atom_sz     = 64;
    VkCommandPool         cpool       = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_ep      = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_q       = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_tick    = VK_NULL_HANDLE;
    VkFence               fence       = VK_NULL_HANDLE;
    VkFence               fence_ign   = VK_NULL_HANDLE;
    bool                  ign_pending = false;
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
    VkBuf b_dev_probe{};
    VkBuf b_stg_probe{};
    VkBuf b_params{};

    std::string gpu_name;
    bool ready = false;

    uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits,
                      VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid = 0u) const noexcept {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) != 0u && (f & req) == req && (f & avoid) == 0u) {
                return i;
            }
        }
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool make_buf(const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz,
                  VkBufferUsageFlags usage, VkMemoryPropertyFlags mflags,
                  VkMemoryPropertyFlags avoid_flags, bool map_it, VkBuf& out) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage,
                               VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = find_mem(mp, mr.memoryTypeBits, mflags, avoid_flags);
        if (mt == UINT32_MAX && (mflags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u) {
            mt = find_mem(mp, mr.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0u);
        }
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt};
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS) return false;
        out.size     = sz;
        out.alloc_sz = mr.size;
        out.coherent = (mp.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
        if (map_it) {
            if (vkMapMemory(dev, out.mem, 0, mr.size, 0, &out.mapped) != VK_SUCCESS) return false;
        }
        return true;
    }

    void flush_buf(const VkBuf& b) const noexcept {
        if (!b.mapped || b.coherent) return;
        const VkDeviceSize aligned = std::min(b.alloc_sz, ((b.size + atom_sz - 1u) / atom_sz) * atom_sz);
        VkMappedMemoryRange rng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, aligned};
        (void)vkFlushMappedMemoryRanges(dev, 1, &rng);
    }

    void invalidate_buf(const VkBuf& b) const noexcept {
        if (!b.mapped || b.coherent) return;
        const VkDeviceSize aligned = std::min(b.alloc_sz, ((b.size + atom_sz - 1u) / atom_sz) * atom_sz);
        VkMappedMemoryRange rng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, aligned};
        (void)vkInvalidateMappedMemoryRanges(dev, 1, &rng);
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
        atom_sz  = std::max<VkDeviceSize>(1u, dp.limits.nonCoherentAtomSize);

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
        // Zero-copy UMA cached memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED`, avoiding `HOST_COHERENT`!):
        // keeps BOTH Mali-G78 L2 cache AND Cortex-A78/X1 L1/L2 cache enabled with zero 6.27 MB DMA copies!
        // Crucial on ARM Mali-G78: `STORAGE_BUFFER_BIT` excludes the `HOST_CACHED` heap!
        // Using pure `TRANSFER_SRC_BIT` / `TRANSFER_DST_BIT` staging buffers unlocks true CPU L1/L2 `HOST_CACHED` RAM!
        const VkMemoryPropertyFlags uma_cached =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags avoid_coh = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkDeviceSize coeff_bytes = bench::kTotalCoeffs * sizeof(int16_t);
        const VkDeviceSize probe_bytes = bench::kProbeBufWords * sizeof(uint32_t);

        if (!make_buf(mp, coeff_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uma_cached, avoid_coh, true, b_res_in) ||
            !make_buf(mp, coeff_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, uma_cached, avoid_coh, true, b_coeff) ||
            !make_buf(mp, probe_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, avoid_coh, false, b_dev_probe) ||
            !make_buf(mp, probe_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, uma_cached, 0u, true, b_stg_probe) ||
            !make_buf(mp, sizeof(bench::ProbeParamsHost), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_coh, 0u, true, b_params)) {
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
        write_ds(ds_ep, b_res_in.buf, b_coeff.buf, b_dev_probe.buf, b_params.buf);
        write_ds(ds_q,  b_res_in.buf, b_coeff.buf, b_dev_probe.buf, b_params.buf);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) { shutdown(); return false; }

        VkCommandBuffer cmds[3]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 3};
        if (vkAllocateCommandBuffers(dev, &cbai, cmds) != VK_SUCCESS) { shutdown(); return false; }
        cmd_ep   = cmds[0];
        cmd_q    = cmds[1];
        cmd_tick = cmds[2];

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) { shutdown(); return false; }
        if (vkCreateFence(dev, &fci, nullptr, &fence_ign) != VK_SUCCESS) { shutdown(); return false; }

        // Pre-record cmd_ep (Zero probe -> E-DCT -> 1/4 Probe) and cmd_q (Quantize all 4080 SBs at solved delta*)
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        VkMemoryBarrier to_xfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_TRANSFER_READ_BIT};
        VkMemoryBarrier host_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_ACCESS_HOST_READ_BIT};
        VkBufferCopy copy_probe{0, 0, probe_bytes};
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};

        vkBeginCommandBuffer(cmd_ep, &bi);
        vkCmdFillBuffer(cmd_ep, b_dev_probe.buf, 0, VK_WHOLE_SIZE, 0u);
        vkCmdPipelineBarrier(cmd_ep, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
        vkCmdBindDescriptorSets(cmd_ep, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &ds_ep, 0, nullptr);
        vkCmdBindPipeline(cmd_ep, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdDispatch(cmd_ep, bench::kTotalSb, 1, 1);
        vkCmdPipelineBarrier(cmd_ep, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cmd_ep, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_probe);
        vkCmdDispatch(cmd_ep, bench::kTotalSb >> 3u, 1, 1); // 1/8 Latin sub_shift=3 (510 WGs)
        vkCmdPipelineBarrier(cmd_ep, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &to_xfer, 0, nullptr, 0, nullptr);
        vkCmdCopyBuffer(cmd_ep, b_dev_probe.buf, b_stg_probe.buf, 1, &copy_probe);
        vkCmdPipelineBarrier(cmd_ep, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &host_bar, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(cmd_ep);

        vkBeginCommandBuffer(cmd_q, &bi);
        vkEndCommandBuffer(cmd_q);

        // 1-WG keep-alive pulse preventing Exynos Mali-G78 1 ms autosuspend power-gating to 0/130 MHz!
        vkBeginCommandBuffer(cmd_tick, &bi);
        vkCmdBindDescriptorSets(cmd_tick, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &ds_ep, 0, nullptr);
        vkCmdBindPipeline(cmd_tick, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdDispatch(cmd_tick, 1, 1, 1);
        vkEndCommandBuffer(cmd_tick);

        // Warm up Mali-G78 DVFS before first camera frame arrives
        auto* params = static_cast<bench::ProbeParamsHost*>(b_params.mapped);
        const auto warm_grid = build_delta_probe_grid_q4(160u);
        bench::fill_probe_params(*params, warm_grid, 31u | (2u << 8u));
        for (int w = 0; w < 24; ++w) {
            run_cmd(cmd_ep);
        }

        ready = true;
        return true;
    }

    void submit_async_tick() {
        if (!ready || ign_pending) return;
        vkResetFences(dev, 1, &fence_ign);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_tick, 0, nullptr};
        if (vkQueueSubmit(queue, 1, &si, fence_ign) == VK_SUCCESS) {
            ign_pending = true;
        }
    }

    void wait_async_tick() {
        if (!ign_pending) return;
        (void)vkWaitForFences(dev, 1, &fence_ign, VK_TRUE, 10'000'000ULL);
        ign_pending = false;
    }

    void run_cmd(VkCommandBuffer cb) {
        wait_async_tick();
        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        vkQueueSubmit(queue, 1, &si, fence);
        (void)vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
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
            free_buf(b_res_in); free_buf(b_coeff);
            free_buf(b_dev_probe); free_buf(b_stg_probe); free_buf(b_params);
            if (fence_ign) vkDestroyFence(dev, fence_ign, nullptr);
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

    // Zero-Standing-Backlog 3-slot atomic drop-oldest Camera2 YUV420 ingress
    struct InFrameSlot {
        std::vector<uint8_t> y;
        std::vector<uint8_t> cb;
        std::vector<uint8_t> cr;
        int64_t              ts_ns            = 0;
        int64_t              exp_ns           = 8'000'000;
        int64_t              t_hal_ns         = -1;
        uint64_t             on_avail_mono_ns = 0ull;
    };
    std::mutex                 in_prod_mu;
    std::mutex                 in_mu;
    std::condition_variable    in_cv;
    std::condition_variable    in_direct_done_cv;
    std::atomic<bool>          in_work_hint{false};
    std::array<InFrameSlot, 3> in_slots{};
    int                        in_ready_slot   = -1; // Latest unconsumed slot [0..2], overwritten on overflow (drop-oldest!)
    int                        in_enc_slot     = -1; // Slot currently read in-place by enc_thread
    int                        in_writing_slot = -1; // Slot currently filled by push_camera_yuv420

    struct DirectCamView {
        const uint8_t* y_ptr            = nullptr;
        const uint8_t* u_ptr            = nullptr;
        const uint8_t* v_ptr            = nullptr;
        int            y_stride         = 1920;
        int            uv_row_stride    = 960;
        int            uv_pixel_stride  = 1;
        int            src_w            = 1920;
        int            src_h            = 1080;
        int64_t        ts_ns            = 0;
        int64_t        exp_ns           = 8'000'000;
        int64_t        t_hal_ns         = -1;
        uint64_t       on_avail_mono_ns = 0ull;
    };
    bool          in_enc_waiting  = false;
    bool          in_direct_ready = false;
    bool          in_direct_busy  = false;
    DirectCamView in_direct_view{};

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

    // Ready quantized superblock mailbox -> RANS4 + Network TX pipeline stage (runs IN PARALLEL with next Mali-G78 frame!)
    struct EncodedFrameJob {
        uint32_t                                          frame_id      = 0u;
        uint8_t                                           dst_slot      = 0u;
        uint16_t                                          delta_q4      = 160u;
        int16_t                                           eff_y_clean   = -1;
        uint8_t                                           pkt_flags     = 0u;
        uint64_t                                          capture_ts_ns = 0ull;
        uint64_t                                          tx_slot_hash  = 0ull;
        std::shared_ptr<std::vector<QuantizedSuperblock>> sbs_ptr;
    };
    std::mutex                                        tx_mu;
    std::condition_variable                           tx_cv;
    bool                                              tx_has_job = false;
    EncodedFrameJob                                   tx_job{};
    std::shared_ptr<std::vector<QuantizedSuperblock>> recycle_sbs_ptr;

    // Feedback / hash verification ring (`frame_id % 128 -> tx_slot_fnv1a64`)
    std::mutex                hash_mu;
    std::array<uint32_t, 128> hash_fid{};
    std::array<uint64_t, 128> hash_val{};

    std::atomic<uint8_t>  last_acked_clean_slot{0u};
    std::atomic<uint8_t>  pending_ack_slot{0u};
    std::atomic<bool>     slot0_acked{false};
    std::array<std::atomic<uint32_t>, 5> slot_owner_fid{};
    std::atomic<uint32_t> active_hold_us{0u};
    std::atomic<uint8_t>  active_tally_on_air{1u};

    mutable std::mutex stats_mu;
    AndroidLiveTxStats stats{};
    std::vector<double> rtt_samples_ms;
    std::vector<double> hal_samples_ms;
    std::vector<double> queue_samples_ms;
    std::vector<double> sensor_dt_ms;
    int64_t             prev_sensor_sof_ns = 0;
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
        impl_->hal_samples_ms.clear();
        impl_->queue_samples_ms.clear();
        impl_->sensor_dt_ms.clear();
        impl_->prev_sensor_sof_ns = 0;
        impl_->total_wire_bytes = 0ull;
    }

    constexpr uint32_t kW = 1920u, kH = 1088u, kCW = 960u, kCH = 544u;
    for (auto& sl : impl_->in_slots) {
        sl.y.assign(size_t(kW) * kH, 128u);
        sl.cb.assign(size_t(kCW) * kCH, 128u);
        sl.cr.assign(size_t(kCW) * kCH, 128u);
        sl.ts_ns = 0;
        sl.exp_ns = 8'000'000;
        sl.t_hal_ns = -1;
        sl.on_avail_mono_ns = 0ull;
    }
    impl_->in_ready_slot   = -1;
    impl_->in_enc_slot     = -1;
    impl_->in_writing_slot = -1;
    impl_->in_enc_waiting  = false;
    impl_->in_direct_ready = false;
    impl_->in_direct_busy  = false;
    impl_->in_work_hint.store(false, std::memory_order_relaxed);
    impl_->tx_has_job      = false;
    impl_->recycle_sbs_ptr.reset();
    impl_->last_acked_clean_slot.store(0u, std::memory_order_relaxed);
    impl_->pending_ack_slot.store(0u, std::memory_order_relaxed);
    impl_->slot0_acked.store(false, std::memory_order_relaxed);
    for (auto& so : impl_->slot_owner_fid) so.store(0u, std::memory_order_relaxed);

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
        pin_to_perf_cluster(true);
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
        std::vector<AlfPacket> batch_pkts[8];
        std::vector<EwRlcRepairPacket> reps;
        reps.reserve(16u);
        uint8_t cbuf[128]{};
        const uint16_t cport = tx.canonical_ctrl_port();
        uint32_t drop_rng = 0x13579BDFu;
        uint64_t last_log_ns = mono_ns();
        double sum_rans_stage_ms = 0.0;
        uint64_t rans_stage_cnt = 0ull;

        // 2 helper big-core threads for 3-way parallel rANS4 ALF encoding while `enc_thread` sleeps on Mali-G78 fence!
        struct RansSlicePool {
            std::mutex              mu;
            std::condition_variable cv_go;
            std::condition_variable cv_done;
            uint64_t                gen = 0ull;
            uint32_t                done_cnt = 0u;
            bool                    quit = false;
            std::function<void(int)> fn;
            std::thread             t0, t1;
            RansSlicePool() {
                auto worker = [this](int wid) {
                    pin_to_perf_cluster(true);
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
                t0 = std::thread(worker, 0);
                t1 = std::thread(worker, 1);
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
            ~RansSlicePool() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    quit = true;
                }
                cv_go.notify_all();
                if (t0.joinable()) t0.join();
                if (t1.joinable()) t1.join();
            }
        } rans_pool;

        // Warm up Wi-Fi ARP + router bridge table + RX `ctrl_peer` BEFORE Frame 1 (`S_anchor`) transmits!
        for (int w = 0; w < 5; ++w) {
            uint8_t warm[20]{};
            warm[0] = 0x55u; warm[1] = 0x4Cu; warm[2] = 0x48u; warm[3] = 0x49u; // "ULHI"
            warm[4] = uint8_t(impl_->cfg.stream_id);
            warm[5] = uint8_t(impl_->cfg.stream_id >> 8u);
            warm[6] = uint8_t(cport);
            warm[7] = uint8_t(cport >> 8u);
            const uint64_t tw = mono_ns();
            for (int k = 0; k < 8; ++k) warm[12 + k] = uint8_t(tw >> (k * 8));
            (void)tx.send_one(warm, sizeof(warm), 48u);
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }

        auto handle_rx_feedback = [&](const UllcCtrlFeedbackWire& fb, uint8_t rx_dscp) {
            const uint64_t now_rx = mono_ns();
            impl_->active_tally_on_air.store(fb.tally_on_air, std::memory_order_relaxed);
            impl_->active_hold_us.store(fb.tally_on_air ? 0u : fb.tx_hold_delay_us, std::memory_order_relaxed);

            // Closed-loop reference slot promotion: ONLY advance `last_acked_clean_slot` when all 4080 SBs are clean
            // AND `slot_owner_fid[fb.acked_slot] == fb.acked_frame_id` (never promote a slot already reused in flight!).
            if (fb.clean_sb_count >= 4080u && fb.acked_slot < 5u) {
                if (impl_->slot_owner_fid[fb.acked_slot].load(std::memory_order_acquire) == fb.acked_frame_id) {
                    if (fb.acked_slot == 0u) {
                        impl_->slot0_acked.store(true, std::memory_order_release);
                        impl_->last_acked_clean_slot.store(0u, std::memory_order_release);
                    } else if (fb.acked_slot == impl_->pending_ack_slot.load(std::memory_order_acquire)) {
                        impl_->last_acked_clean_slot.store(fb.acked_slot, std::memory_order_release);
                        impl_->pending_ack_slot.store(0u, std::memory_order_release);
                    }
                }
            }

            bool hash_checked = false, hash_ok = false;
            if (impl_->cfg.audit_slot_hash && fb.clean_sb_count >= 4080u && fb.rx_slot_fnv1a64 != 0ull) {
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
        };

        while (impl_->running.load(std::memory_order_acquire)) {
            Impl::EncodedFrameJob job{};
            {
                std::unique_lock<std::mutex> lk(impl_->tx_mu);
                impl_->tx_cv.wait_for(lk, std::chrono::milliseconds(2), [&]() {
                    return impl_->tx_has_job || !impl_->running.load(std::memory_order_acquire);
                });
                if (!impl_->tx_has_job) {
                    for (int poll = 0; poll < 8; ++poll) {
                        uint8_t rx_dscp = 0u;
                        const size_t n = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp);
                        if (n == 0u) break;
                        UllcCtrlFeedbackWire fb{};
                        if (parse_ctrl_feedback(cbuf, n, fb)) {
                            handle_rx_feedback(fb, rx_dscp);
                        }
                    }
                    continue;
                }
                job = std::move(impl_->tx_job);
                impl_->tx_has_job = false;
            }
            if (!job.sbs_ptr || job.sbs_ptr->empty()) continue;
            const auto& job_sbs = *job.sbs_ptr;

            // 3T Parallel rANS4 ALF encoding across batches 0..7 (`cpu4..7`, overlapped with Mali-G78 + Recon/Deblock!)
            const uint64_t t_r0 = mono_ns();
            rans_pool.run_3way([&](int wid) {
                const int b0 = (wid == 0) ? 0 : (wid == 1 ? 3 : 6);
                const int b1 = (wid == 0) ? 3 : (wid == 1 ? 6 : 8);
                for (int b = b0; b < b1; ++b) {
                    const uint16_t sb0 = static_cast<uint16_t>(b * 540);
                    const uint16_t cnt = (b == 7) ? 300u : 540u;
                    batch_pkts[b].clear();
                    encode_batch_rans4_alf({&job_sbs[sb0], cnt}, job.frame_id, static_cast<uint8_t>(b), sb0,
                                           job.delta_q4, job.eff_y_clean, job.pkt_flags, 8u,
                                           batch_pkts[b]);
                }
            });
            sum_rans_stage_ms += double(mono_ns() - t_r0) * 1e-6;
            ++rans_stage_cnt;

            if (job.sbs_ptr.use_count() == 1) {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                if (!impl_->recycle_sbs_ptr) {
                    impl_->recycle_sbs_ptr = std::move(job.sbs_ptr);
                }
            }
            job.sbs_ptr.reset();

            // Apply bounded VSync Quasi-TDMA hold ONLY for PreviewOffAir (`0 us` strictly for ProgramOnAir!)
            const uint32_t hold_us = impl_->active_tally_on_air.load(std::memory_order_relaxed)
                                         ? 0u
                                         : std::min<uint32_t>(5000u, impl_->active_hold_us.load(std::memory_order_relaxed));
            if (hold_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
            }

            // Send 20-byte ULHI pre-ignition beacon carrying canonical ctrl_port + applied_hold_us + dst_slot + echo_tx_ns
            const uint64_t t_send_ns = mono_ns();
            uint8_t hello[20]{};
            hello[0]  = 0x55u; hello[1] = 0x4Cu; hello[2] = 0x48u; hello[3] = 0x49u; // "ULHI"
            hello[4]  = uint8_t(impl_->cfg.stream_id);
            hello[5]  = uint8_t(impl_->cfg.stream_id >> 8u);
            hello[6]  = uint8_t(cport);
            hello[7]  = uint8_t(cport >> 8u);
            hello[8]  = uint8_t(hold_us);
            hello[9]  = uint8_t(hold_us >> 8u);
            hello[10] = static_cast<uint8_t>(0x80u | (job.dst_slot & 0x07u));
            hello[11] = static_cast<uint8_t>(job.frame_id & 0xFFu);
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
                if (b == 4u) {
                    (void)tx.send_one(hello, sizeof(hello), 48u); // Mid-frame redundant CS6 ULHI
                }
                auto& pkts = batch_pkts[b];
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
                    handle_rx_feedback(fb, rx_dscp);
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
                if (rans_stage_cnt > 0ull) {
                    impl_->stats.avg_rans_ms = sum_rans_stage_ms / double(rans_stage_cnt);
                }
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
        pin_to_perf_cluster(true); // Cortex-A78 + Cortex-X1 cluster {4..7}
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
        std::vector<uint8_t> next_y(size_t(W) * H, 128u);
        std::vector<uint8_t> next_cb(size_t(CW) * CH, 128u);
        std::vector<uint8_t> next_cr(size_t(CW) * CH, 128u);
        std::vector<uint16_t> sb_blk_nz_mask(TOTAL_SB, 0x0FFFu);
        ReferenceSlotBank slot_bank(W, H);

        uint32_t fid = 1u;
        uint32_t ring_slot = 0u;
        uint32_t prev_dst_slot = 0u;
        uint64_t pending_ack_sent_ns = 0ull;
        uint16_t cur_delta_q4 = 64u;
        double smooth_dt_s = 1.0 / 60.0;
        uint64_t prev_enc_start_ns = 0ull;

        // Persistent 2-worker big-core pool (`cpu5`, `cpu6`) assisting `cpu7` -> 0 pthread_create per frame!
        struct SlicePool {
            std::mutex              mu;
            std::condition_variable cv_go;
            std::condition_variable cv_done;
            std::atomic<uint64_t>   gen{0ull};
            std::atomic<uint32_t>   done_cnt{0u};
            std::atomic<bool>       quit{false};
            std::atomic<int32_t>    worker_tids[2]{{0}, {0}};
            std::function<void(int)> fn;
            std::thread             t0, t1;

            SlicePool() {
                auto worker = [this](int wid) {
                    pin_to_perf_cluster(true);
#if defined(__ANDROID__)
                    worker_tids[wid].store(static_cast<int32_t>(gettid()), std::memory_order_release);
#endif
                    uint64_t my_gen = 0ull;
                    while (true) {
                        // Brief user-space spin avoids 0.3 ms Android futex wake lag between Step A/B/C!
                        bool woke = false;
                        for (int sp = 0; sp < 400; ++sp) {
                            if (quit.load(std::memory_order_relaxed)) return;
                            if (gen.load(std::memory_order_acquire) > my_gen) { woke = true; break; }
                        }
                        if (!woke) {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() {
                                return quit.load(std::memory_order_relaxed) ||
                                       gen.load(std::memory_order_acquire) > my_gen;
                            });
                            if (quit.load(std::memory_order_relaxed)) return;
                        }
                        my_gen = gen.load(std::memory_order_acquire);
                        fn(wid);
                        if (done_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == 2u) {
                            std::lock_guard<std::mutex> lk(mu);
                            cv_done.notify_one();
                        }
                    }
                };
                t0 = std::thread(worker, 0);
                t1 = std::thread(worker, 1);
            }
            void run_3way(const std::function<void(int)>& task) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    fn = task;
                    done_cnt.store(0u, std::memory_order_relaxed);
                    gen.fetch_add(1ull, std::memory_order_release);
                }
                cv_go.notify_all();
                task(2);
                for (int sp = 0; sp < 400; ++sp) {
                    if (done_cnt.load(std::memory_order_acquire) == 2u) return;
                }
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return done_cnt.load(std::memory_order_acquire) == 2u; });
            }
            ~SlicePool() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    quit.store(true, std::memory_order_release);
                }
                cv_go.notify_all();
                if (t0.joinable()) t0.join();
                if (t1.joinable()) t1.join();
            }
        } pool;

#if defined(__ANDROID__)
        for (int wait_it = 0; wait_it < 50; ++wait_it) {
            if (pool.worker_tids[0].load(std::memory_order_acquire) != 0 &&
                pool.worker_tids[1].load(std::memory_order_acquire) != 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        int32_t adpf_tids[3]{
            static_cast<int32_t>(gettid()),
            pool.worker_tids[0].load(std::memory_order_acquire),
            pool.worker_tids[1].load(std::memory_order_acquire)
        };
        const size_t adpf_cnt = (adpf_tids[1] > 0 && adpf_tids[2] > 0) ? 3u : 1u;
        AdpfHintGuard adpf(adpf_tids, adpf_cnt, 1'600'000); // 1.6 ms target (Gate M2 proven) boosts Mali-G78 + Cortex-X1/A78!
#endif

        double sum_gpu_ms = 0.0, sum_tot_ms = 0.0;
        uint64_t last_vk_keepwarm_ns = mono_ns();
        std::mutex recon_mu;
        std::condition_variable recon_cv;
        std::function<void()> recon_task;
        std::atomic<bool> recon_busy{false};
        bool recon_stop = false;
        std::thread bg_recon_worker([&]() {
#if defined(__ANDROID__) || defined(__linux__)
            cpu_set_t mask;
            CPU_ZERO(&mask);
            for (int c = 0; c < 4; ++c) CPU_SET(static_cast<size_t>(c), &mask);
            (void)::sched_setaffinity(0, sizeof(mask), &mask);
#endif
            while (true) {
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> rlk(recon_mu);
                    recon_cv.wait(rlk, [&]() { return recon_stop || static_cast<bool>(recon_task); });
                    if (recon_stop && !recon_task) break;
                    fn = std::move(recon_task);
                    recon_task = nullptr;
                }
                if (fn) fn();
                recon_busy.store(false, std::memory_order_release);
            }
        });

        while (impl_->running.load(std::memory_order_acquire)) {
            if (prev_enc_start_ns != 0ull) {
                const uint64_t since_prev = mono_ns() - prev_enc_start_ns;
                if (since_prev >= 11'500'000ULL && since_prev <= 18'500'000ULL) {
                    {
                        std::lock_guard<std::mutex> lk(impl_->in_mu);
                        if (!impl_->in_direct_ready && impl_->in_ready_slot < 0) {
                            impl_->in_enc_waiting = true;
                        }
                    }
                    const uint64_t spin_deadline = prev_enc_start_ns + 18'200'000ULL;
                    while (mono_ns() < spin_deadline &&
                           !impl_->in_work_hint.load(std::memory_order_acquire) &&
                           impl_->running.load(std::memory_order_relaxed)) {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#else
                        std::this_thread::yield();
#endif
                    }
                }
            }
            int enc_slot_idx = -1;
            bool use_direct_cam = false;
            Impl::DirectCamView dview{};
            int64_t cap_ts = 0, exp_ns = 8'000'000, t_hal_ns = -1;
            uint64_t on_avail_mono_ns = 0ull;
            {
                std::unique_lock<std::mutex> lk(impl_->in_mu);
                impl_->in_enc_slot = -1;
                if (!impl_->in_direct_ready && impl_->in_ready_slot < 0) {
                    impl_->in_enc_waiting = true;
                    impl_->in_cv.wait_for(lk, std::chrono::microseconds(1800), [&]() {
                        return impl_->in_direct_ready || impl_->in_ready_slot >= 0 ||
                               !impl_->running.load(std::memory_order_acquire);
                    });
                }
                impl_->in_enc_waiting = false;
                impl_->in_work_hint.store(false, std::memory_order_relaxed);
                if (!impl_->running.load(std::memory_order_acquire)) {
                    if (impl_->in_direct_busy) {
                        impl_->in_direct_busy = false;
                        impl_->in_direct_ready = false;
                        impl_->in_direct_done_cv.notify_all();
                    }
                    break;
                }
                if (impl_->in_direct_ready) {
                    use_direct_cam         = true;
                    dview                  = impl_->in_direct_view;
                    impl_->in_direct_ready = false;
                    cap_ts                 = dview.ts_ns;
                    exp_ns                 = dview.exp_ns;
                    t_hal_ns               = dview.t_hal_ns;
                    on_avail_mono_ns       = dview.on_avail_mono_ns;
                } else if (impl_->in_ready_slot >= 0) {
                    enc_slot_idx = impl_->in_ready_slot;
                    impl_->in_ready_slot = -1;
                    impl_->in_enc_slot   = enc_slot_idx;
                    const auto& sl       = impl_->in_slots[size_t(enc_slot_idx)];
                    cap_ts               = sl.ts_ns;
                    exp_ns               = sl.exp_ns;
                    t_hal_ns             = sl.t_hal_ns;
                    on_avail_mono_ns     = sl.on_avail_mono_ns;
                } else {
#if defined(__ANDROID__)
                    const uint64_t now_kw = mono_ns();
                    if (vk.ready && (now_kw - last_vk_keepwarm_ns) >= 4'000'000ULL) {
                        vk.wait_async_tick();
                        vk.submit_async_tick();
                        last_vk_keepwarm_ns = now_kw;
                    }
#endif
                    continue;
                }
            }

            const uint8_t* const cur_y  = use_direct_cam ? dview.y_ptr : impl_->in_slots[size_t(enc_slot_idx)].y.data();
            const uint8_t* const cur_cb = use_direct_cam ? dview.u_ptr : impl_->in_slots[size_t(enc_slot_idx)].cb.data();
            const uint8_t* const cur_cr = use_direct_cam ? dview.v_ptr : impl_->in_slots[size_t(enc_slot_idx)].cr.data();
            const int cur_y_stride      = use_direct_cam ? dview.y_stride : W;
            const int cur_uv_row_stride = use_direct_cam ? dview.uv_row_stride : CW;
            const int cur_uv_pix_stride = use_direct_cam ? dview.uv_pixel_stride : 1;
            const int cur_src_h         = use_direct_cam ? std::min(1080, dview.src_h) : H;
            const int cur_src_ch        = use_direct_cam ? std::min(540, dview.src_h / 2) : CH;

            const uint64_t t0 = mono_ns(); // Exact t_vulkan_start!
            last_vk_keepwarm_ns = t0;
            if (on_avail_mono_ns > 0ull && t0 >= on_avail_mono_ns) {
                const double q_ms = double(t0 - on_avail_mono_ns) * 1e-6;
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                if (impl_->queue_samples_ms.size() < 8192u) {
                    impl_->queue_samples_ms.push_back(q_ms);
                }
                if (t_hal_ns >= 0 && impl_->hal_samples_ms.size() < 8192u) {
                    impl_->hal_samples_ms.push_back(double(t_hal_ns) * 1e-6);
                }
                impl_->stats.last_exposure_ms = double(exp_ns) * 1e-6;
            }
            if (prev_enc_start_ns != 0ull) {
                const double inst_dt = std::clamp(double(t0 - prev_enc_start_ns) * 1e-9, 0.010, 0.050);
                smooth_dt_s = 0.85 * smooth_dt_s + 0.15 * inst_dt;
            }
            prev_enc_start_ns = t0;
            const double target_frame_bytes = (double(impl_->cfg.target_mbps) * 1e6 / 8.0) * smooth_dt_s;
#if defined(__ANDROID__)
            // Pre-ignite Mali-G78 IN PARALLEL with CPU `prep_slice` so PLL wakes from autosuspend before `cmd_ep`!
            if (vk.ready) vk.submit_async_tick();
#endif
            {
                std::lock_guard<std::mutex> slk(impl_->sensor_mu);
                impl_->pre_ign.observe_completed_frame(cap_ts, std::max<int64_t>(100'000, exp_ns), int64_t(t0));
                (void)impl_->whip_gate.step_and_can_lock_anchor(impl_->last_omega_deg_s);
            }
            // Acquire recycled superblock vector (or allocate once)
            std::shared_ptr<std::vector<QuantizedSuperblock>> sbs_ptr;
            {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                sbs_ptr = std::move(impl_->recycle_sbs_ptr);
            }
            if (!sbs_ptr || sbs_ptr->size() != size_t(TOTAL_SB)) {
                sbs_ptr = std::make_shared<std::vector<QuantizedSuperblock>>(size_t(TOTAL_SB));
            }
            auto& frame_sbs = *sbs_ptr;
            // Closed-loop slot selection: Frame 1 initializes `S_anchor` (slot 0); if peer wasn't listening yet,
            // re-seed slot 0 once every 15 frames ONLY until the first `C(t)` ACK arrives, then strictly 0 IDRs!
            const bool need_init_anchor = (fid == 1u) ||
                                          (!impl_->slot0_acked.load(std::memory_order_acquire) && (fid % 15u == 0u));
            const bool is_anchor = need_init_anchor;
            const uint32_t prev_slot = is_anchor
                                           ? 0u
                                           : static_cast<uint32_t>(impl_->last_acked_clean_slot.load(std::memory_order_acquire));
            uint32_t dst_slot = 0u;
            bool is_ref_candidate = is_anchor;
            if (!is_anchor) {
                uint8_t pend = impl_->pending_ack_slot.load(std::memory_order_acquire);
                if (pend != 0u && (t0 - pending_ack_sent_ns) > 90'000'000ULL) {
                    pend = 0u;
                    impl_->pending_ack_slot.store(0u, std::memory_order_release);
                }
                if (pend == 0u && !recon_busy.load(std::memory_order_acquire)) {
                    // Promote a new protected reference candidate slot (never overwritten until ACKed or 90ms timeout!)
                    do {
                        ring_slot = (ring_slot % 4u) + 1u;
                    } while (ring_slot == prev_slot || ring_slot == prev_dst_slot);
                    dst_slot = ring_slot;
                    is_ref_candidate = true;
                    pending_ack_sent_ns = t0;
                    impl_->slot_owner_fid[dst_slot].store(0u, std::memory_order_release); // Published ONLY after async recon finishes!
                    impl_->pending_ack_slot.store(static_cast<uint8_t>(dst_slot), std::memory_order_release);
                } else {
                    // Non-reference scratch display frame: never touches `prev_slot` OR in-flight `pending_ack_slot`!
                    do {
                        ring_slot = (ring_slot % 4u) + 1u;
                    } while (ring_slot == prev_slot || ring_slot == pend || ring_slot == prev_dst_slot);
                    dst_slot = ring_slot;
                    is_ref_candidate = false;
                    impl_->slot_owner_fid[dst_slot].store(0u, std::memory_order_release);
                }
            } else {
                impl_->slot_owner_fid[0].store(fid, std::memory_order_release);
            }
            prev_dst_slot = dst_slot;

            // Rolling Intra refresh wave (2 SB rows per frame -> full frame refresh every 34 frames = 0.56 s, 0 IDR!)
            const int eff_y_clean = is_anchor ? -1 : int(((fid * 2u) % uint32_t(SB_ROWS)) * 16u);
            const bool ref_excl_l2 = true; // T14: L2 non-reference -> 0 slot drift even under CS0 loss!

#if defined(__ANDROID__)
            int32_t* vk_res_packed = vk.ready ? static_cast<int32_t*>(vk.b_res_in.mapped) : nullptr;
#else
            int32_t* vk_res_packed = nullptr;
#endif

            // Step A: Build spatial residual with fast Per-Superblock Intra/Inter SAD Mode Decision (3T parallel)
            auto prep_slice = [&](int sby0, int sby1) {
                for (int sby = sby0; sby < sby1; ++sby) {
                    const bool wave_intra = is_anchor || (sby * 16 == eff_y_clean) || (sby * 16 == ((eff_y_clean + 16) % H));
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                        const uint8_t* ref_y  = slots_y[prev_slot].data();
                        const uint8_t* ref_cb = slots_cb[prev_slot].data();
                        const uint8_t* ref_cr = slots_cr[prev_slot].data();

                        bool use_intra = wave_intra;
                        if (!use_intra) {
                            uint32_t sad_inter = 0u, sad_intra = 0u;
                            for (int r = 0; r < 16; r += 4) {
                                const int sy = std::min(sby * 16 + r, cur_src_h - 1);
                                const size_t ro_src = size_t(sy) * size_t(cur_y_stride) + sbx * 32;
                                const size_t ro_ref = size_t(sby * 16 + r) * W + sbx * 32;
                                for (int c = 0; c < 32; c += 4) {
                                    const int cv = int(cur_y[ro_src + c]);
                                    sad_inter += static_cast<uint32_t>(std::abs(cv - int(ref_y[ro_ref + c])));
                                    sad_intra += static_cast<uint32_t>(std::abs(cv - 128));
                                }
                            }
                            // Instant scene-cut / optical-flash switch: 100% single-frame step response with 0 IDR!
                            if (sad_inter > sad_intra + 64u) {
                                use_intra = true;
                            }
                        }

                        qsb.is_intra = use_intra ? 1u : 0u;
                        qsb.ref_slot = use_intra ? 0u : static_cast<uint8_t>(prev_slot);
                        qsb.mv_diff_qpel[0] = qsb.mv_diff_qpel[1] = qsb.mv_diff_qpel[2] = qsb.mv_diff_qpel[3] = 0;

                        if (vk_res_packed) {
                            int32_t* dst_p = vk_res_packed + size_t(idx) * 384u;
                            for (int b = 0; b < 8; ++b) {
                                const int bx = sbx * 32 + (b & 3) * 8;
                                const int by = sby * 16 + (b >> 2) * 8;
#if defined(__ARM_NEON)
                                const uint8x8_t v128 = vdup_n_u8(128u);
                                for (int r = 0; r < 8; ++r) {
                                    const int sy = std::min(by + r, cur_src_h - 1);
                                    const size_t src_off = size_t(sy) * size_t(cur_y_stride) + bx;
                                    const size_t ref_off = size_t(by + r) * W + bx;
                                    const uint8x8_t vc = vld1_u8(&cur_y[src_off]);
                                    const uint8x8_t vp = use_intra ? v128 : vld1_u8(&ref_y[ref_off]);
                                    const int16x8_t vd = vreinterpretq_s16_u16(vsubl_u8(vc, vp));
                                    vst1q_s16(reinterpret_cast<int16_t*>(&dst_p[b * 32 + r * 4]), vd);
                                }
#else
                                for (int r = 0; r < 8; ++r) {
                                    const int sy = std::min(by + r, cur_src_h - 1);
                                    const size_t src_off = size_t(sy) * size_t(cur_y_stride) + bx;
                                    const size_t ref_off = size_t(by + r) * W + bx;
                                    for (int c = 0; c < 8; c += 2) {
                                        const int16_t p0 = use_intra ? 128 : int16_t(ref_y[ref_off + c]);
                                        const int16_t p1 = use_intra ? 128 : int16_t(ref_y[ref_off + c + 1]);
                                        const int16_t d0 = int16_t(int(cur_y[src_off + c]) - p0);
                                        const int16_t d1 = int16_t(int(cur_y[src_off + c + 1]) - p1);
                                        dst_p[b * 32 + r * 4 + (c >> 1)] = static_cast<int32_t>(pack_i16_pair_u32(d0, d1));
                                    }
                                }
#endif
                            }
                            for (int p = 0; p < 2; ++p) {
                                const uint8_t* sc = (p == 0) ? cur_cb : cur_cr;
                                const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                                for (int hb = 0; hb < 2; ++hb) {
                                    const int b  = 8 + p * 2 + hb;
                                    const int cx = sbx * 16 + hb * 8;
                                    const int cy = sby * 8;
#if defined(__ARM_NEON)
                                    const uint8x8_t v128 = vdup_n_u8(128u);
                                    for (int r = 0; r < 8; ++r) {
                                        const int scy = std::min(cy + r, cur_src_ch - 1);
                                        const size_t src_row = size_t(scy) * size_t(cur_uv_row_stride);
                                        const size_t ref_off = size_t(cy + r) * CW + cx;
                                        uint8x8_t vc;
                                        if (cur_uv_pix_stride == 1) {
                                            vc = vld1_u8(&sc[src_row + cx]);
                                        } else if (cur_uv_pix_stride == 2 && (scy + 1 < cur_src_ch || cx + 8 < CW)) {
                                            vc = vld2_u8(&sc[src_row + cx * 2]).val[0];
                                        } else {
                                            uint8_t tmp8[8];
                                            for (int c = 0; c < 8; ++c) tmp8[c] = sc[src_row + (cx + c) * cur_uv_pix_stride];
                                            vc = vld1_u8(tmp8);
                                        }
                                        const uint8x8_t vp = use_intra ? v128 : vld1_u8(&rc[ref_off]);
                                        const int16x8_t vd = vreinterpretq_s16_u16(vsubl_u8(vc, vp));
                                        vst1q_s16(reinterpret_cast<int16_t*>(&dst_p[b * 32 + r * 4]), vd);
                                    }
#else
                                    for (int r = 0; r < 8; ++r) {
                                        const int scy = std::min(cy + r, cur_src_ch - 1);
                                        const size_t src_row = size_t(scy) * size_t(cur_uv_row_stride);
                                        const size_t ref_off = size_t(cy + r) * CW + cx;
                                        for (int c = 0; c < 8; c += 2) {
                                            const int16_t p0 = use_intra ? 128 : int16_t(rc[ref_off + c]);
                                            const int16_t p1 = use_intra ? 128 : int16_t(rc[ref_off + c + 1]);
                                            const int16_t d0 = int16_t(int(sc[src_row + (cx + c) * cur_uv_pix_stride]) - p0);
                                            const int16_t d1 = int16_t(int(sc[src_row + (cx + c + 1) * cur_uv_pix_stride]) - p1);
                                            dst_p[b * 32 + r * 4 + (c >> 1)] = static_cast<int32_t>(pack_i16_pair_u32(d0, d1));
                                        }
                                    }
#endif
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
            if (use_direct_cam) {
                {
                    std::lock_guard<std::mutex> lk(impl_->in_mu);
                    impl_->in_direct_busy = false;
                }
                impl_->in_direct_done_cv.notify_all();
            }

            // Step B: Vulkan Mali-G78 E-DCT + 1/8 Latin 6-Point Rate Probe -> NonRef-Aware Delta* Solver
            const uint64_t t_gpu0 = mono_ns();
            bench::ProbeParamsHost qparams{};
#if defined(__ANDROID__)
            if (vk.ready) {
                vk.flush_buf(vk.b_res_in);
                if (is_anchor) cur_delta_q4 = std::max<uint16_t>(cur_delta_q4, 160u);
                auto grid = build_delta_probe_grid_q4(cur_delta_q4);
                auto* params = static_cast<bench::ProbeParamsHost*>(vk.b_params.mapped);
                const uint32_t probe_w = 31u | (3u << 8u) | ((fid & 7u) << 16u); // 32 stripes + 1/8 Latin sub_shift=3
                bench::fill_probe_params(*params, grid, probe_w);
                vk.run_cmd(vk.cmd_ep);
                vk.invalidate_buf(vk.b_stg_probe);
                vk.invalidate_buf(vk.b_coeff);

                // Aggregate 32-stripe probe bit-counts (probe_only.comp ALREADY outputs integer frame bits!)
                const auto* pbuf = static_cast<const uint32_t*>(vk.b_stg_probe.mapped);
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
                const uint32_t target_total_bits    = static_cast<uint32_t>(std::max(10000.0, target_frame_bytes * 8.0 * 0.82));
                const uint32_t target_reliable_bits = static_cast<uint32_t>(double(target_total_bits) * 0.72);
                const auto dual = solve_frame_delta_nonref_aware_q4(
                    grid, probe_all_bits, probe_u0u1_bits, target_reliable_bits, target_total_bits, ref_excl_l2);
                cur_delta_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(dual.delta_q4, 16u, 768u));

                grid[2] = cur_delta_q4;
                bench::fill_probe_params(qparams, grid, 0u);
            }
#else
            {
                auto grid = build_delta_probe_grid_q4(cur_delta_q4);
                grid[2] = cur_delta_q4;
                bench::fill_probe_params(qparams, grid, 0u);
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
            const int32_t* vk_c_packed = vk.ready ? static_cast<const int32_t*>(vk.b_coeff.mapped) : nullptr;
#else
            const int32_t* vk_c_packed = nullptr;
#endif
            const uint32_t* iy_v = qparams.inv_delta_y_q16[2];
            const uint32_t* ic_v = qparams.inv_delta_uv_q16[2];
            const uint32_t* xi_v = qparams.xi_theta_q16;

            // Step C1 (ON CRITICAL PATH): 3T Parallel Quantize ONLY (< 0.9 ms), then IMMEDIATELY wake tx_thread!
            auto quantize_slice = [&](int sby0, int sby1) {
                for (int sby = sby0; sby < sby1; ++sby) {
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                        slot_bank.set_state_direct(int(dst_slot), idx, SuperblockCleanState::CleanConfirmed);

                        uint16_t blk_nz_ref_mask = 0x0FFFu;
                        if (vk_c_packed) {
                            const int32_t* src_p = vk_c_packed + size_t(idx) * 384u;
                            blk_nz_ref_mask = 0u;

                            for (int g = 0; g < 16; ++g) {
                                const uint32_t lay = (g < 2) ? 0u : ((g < 8) ? 1u : 2u);
                                const uint32_t xi_q16 = xi_v[lay];
                                const uint32_t inv_ac = iy_v[lay];
                                const uint32_t inv_dc = iy_v[3];
                                const uint32_t inv_max = (g == 0) ? std::max(inv_ac, inv_dc) : inv_ac;
                                const int zero_thr = (inv_max > 0u && xi_q16 < 65536u)
                                                         ? int(((65535u - xi_q16) / inv_max) + 1u)
                                                         : 1;
                                alignas(16) int16_t grp_c[32];
#if defined(__ARM_NEON)
                                const auto* gp = reinterpret_cast<const int16_t*>(src_p + g * 16);
                                const int16x8_t v0 = vld1q_s16(gp + 0);
                                const int16x8_t v1 = vld1q_s16(gp + 8);
                                const int16x8_t v2 = vld1q_s16(gp + 16);
                                const int16x8_t v3 = vld1q_s16(gp + 24);
                                const int16x8_t vm = vmaxq_s16(vmaxq_s16(vqabsq_s16(v0), vqabsq_s16(v1)),
                                                               vmaxq_s16(vqabsq_s16(v2), vqabsq_s16(v3)));
                                if (int(vmaxvq_s16(vm)) < zero_thr) {
                                    std::memset(&qsb.q[g * 32], 0, 32u * sizeof(int16_t));
                                    continue;
                                }
                                vst1q_s16(grp_c + 0,  v0);
                                vst1q_s16(grp_c + 8,  v1);
                                vst1q_s16(grp_c + 16, v2);
                                vst1q_s16(grp_c + 24, v3);
#else
                                std::memcpy(grp_c, src_p + g * 16, 64u);
                                (void)zero_thr;
#endif
                                int16_t qtmp[32];
                                uint32_t sum_a = 0u;
                                for (int sub = 0; sub < 16; ++sub) {
                                    const int c0 = grp_c[sub * 2 + 0];
                                    const int c1 = grp_c[sub * 2 + 1];
                                    const uint32_t inv_d = (g == 0 && (sub >> 2) == 0) ? inv_dc : inv_ac;
                                    const uint32_t m0 = static_cast<uint32_t>(std::abs(c0));
                                    const uint32_t m1 = static_cast<uint32_t>(std::abs(c1));
                                    const uint32_t a0 = (m0 == 0u) ? 0u : std::min<uint32_t>((m0 * inv_d + xi_q16) >> 16u, 32767u);
                                    const uint32_t a1 = (m1 == 0u) ? 0u : std::min<uint32_t>((m1 * inv_d + xi_q16) >> 16u, 32767u);
                                    sum_a += a0 + a1;
                                    qtmp[sub * 2 + 0] = static_cast<int16_t>((c0 < 0) ? -int(a0) : int(a0));
                                    qtmp[sub * 2 + 1] = static_cast<int16_t>((c1 < 0) ? -int(a1) : int(a1));
                                }
                                if (lay != 0u && sum_a == 1u) {
                                    sum_a = 0u;
                                }
                                if (sum_a != 0u) {
                                    std::memcpy(&qsb.q[g * 32], qtmp, 32u * sizeof(int16_t));
                                    if (g < 8) {
                                        for (int sub = 0; sub < 16; ++sub) {
                                            const int b0 = (sub & 3) * 2;
                                            if (qtmp[sub * 2 + 0] != 0) blk_nz_ref_mask |= static_cast<uint16_t>(1u << b0);
                                            if (qtmp[sub * 2 + 1] != 0) blk_nz_ref_mask |= static_cast<uint16_t>(1u << (b0 + 1));
                                        }
                                    }
                                } else {
                                    std::memset(&qsb.q[g * 32], 0, 32u * sizeof(int16_t));
                                }
                            }
                            for (int g = 16; g < 24; ++g) {
                                const uint32_t lay = (g == 16) ? 0u : ((g < 20) ? 1u : 2u);
                                const uint32_t xi_q16 = xi_v[lay];
                                const uint32_t inv_d  = ic_v[lay];
                                const int zero_thr = (inv_d > 0u && xi_q16 < 65536u)
                                                         ? int(((65535u - xi_q16) / inv_d) + 1u)
                                                         : 1;
                                alignas(16) int16_t grp_c[32];
#if defined(__ARM_NEON)
                                const auto* gp = reinterpret_cast<const int16_t*>(src_p + g * 16);
                                const int16x8_t v0 = vld1q_s16(gp + 0);
                                const int16x8_t v1 = vld1q_s16(gp + 8);
                                const int16x8_t v2 = vld1q_s16(gp + 16);
                                const int16x8_t v3 = vld1q_s16(gp + 24);
                                const int16x8_t vm = vmaxq_s16(vmaxq_s16(vqabsq_s16(v0), vqabsq_s16(v1)),
                                                               vmaxq_s16(vqabsq_s16(v2), vqabsq_s16(v3)));
                                if (int(vmaxvq_s16(vm)) < zero_thr) {
                                    std::memset(&qsb.q[g * 32], 0, 32u * sizeof(int16_t));
                                    continue;
                                }
                                vst1q_s16(grp_c + 0,  v0);
                                vst1q_s16(grp_c + 8,  v1);
                                vst1q_s16(grp_c + 16, v2);
                                vst1q_s16(grp_c + 24, v3);
#else
                                std::memcpy(grp_c, src_p + g * 16, 64u);
                                (void)zero_thr;
#endif
                                int16_t qtmp[32];
                                uint32_t sum_a = 0u;
                                for (int sub = 0; sub < 16; ++sub) {
                                    const int c0 = grp_c[sub * 2 + 0];
                                    const int c1 = grp_c[sub * 2 + 1];
                                    const uint32_t m0 = static_cast<uint32_t>(std::abs(c0));
                                    const uint32_t m1 = static_cast<uint32_t>(std::abs(c1));
                                    const uint32_t a0 = (m0 == 0u) ? 0u : std::min<uint32_t>((m0 * inv_d + xi_q16) >> 16u, 32767u);
                                    const uint32_t a1 = (m1 == 0u) ? 0u : std::min<uint32_t>((m1 * inv_d + xi_q16) >> 16u, 32767u);
                                    sum_a += a0 + a1;
                                    qtmp[sub * 2 + 0] = static_cast<int16_t>((c0 < 0) ? -int(a0) : int(a0));
                                    qtmp[sub * 2 + 1] = static_cast<int16_t>((c1 < 0) ? -int(a1) : int(a1));
                                }
                                if (lay != 0u && sum_a == 1u) {
                                    sum_a = 0u;
                                }
                                if (sum_a != 0u) {
                                    std::memcpy(&qsb.q[g * 32], qtmp, 32u * sizeof(int16_t));
                                    if (g < 20) {
                                        for (int sub = 0; sub < 16; ++sub) {
                                            const int b0 = 8 + (sub & 1) * 2;
                                            if (qtmp[sub * 2 + 0] != 0) blk_nz_ref_mask |= static_cast<uint16_t>(1u << b0);
                                            if (qtmp[sub * 2 + 1] != 0) blk_nz_ref_mask |= static_cast<uint16_t>(1u << (b0 + 1));
                                        }
                                    }
                                } else {
                                    std::memset(&qsb.q[g * 32], 0, 32u * sizeof(int16_t));
                                }
                            }
                        }
                        sb_blk_nz_mask[size_t(idx)] = blk_nz_ref_mask;
                    }
                }
            };

            pool.run_3way([&](int wid) {
                const int y0 = (wid == 0) ? 0 : (wid == 1 ? 23 : 46);
                const int y1 = (wid == 0) ? 23 : (wid == 1 ? 46 : SB_ROWS);
                quantize_slice(y0, y1);
            });

            // IMMEDIATELY dispatch immutable `sbs_ptr` to `tx_thread` (rANS4 + EW-RLC + Wi-Fi TX starts ~4 ms EARLIER!)
            const bool tally_air    = (impl_->active_tally_on_air.load(std::memory_order_relaxed) != 0u);
            const uint8_t pkt_flags = pack_alf_flags(is_anchor, SubbandLayer::L0_Base, 7u, ref_excl_l2, tally_air);
            {
                Impl::EncodedFrameJob out_job{};
                out_job.frame_id      = fid;
                out_job.dst_slot      = static_cast<uint8_t>(dst_slot);
                out_job.delta_q4      = cur_delta_q4;
                out_job.eff_y_clean   = static_cast<int16_t>(eff_y_clean);
                out_job.pkt_flags     = pkt_flags;
                out_job.capture_ts_ns = static_cast<uint64_t>(cap_ts);
                out_job.sbs_ptr       = sbs_ptr;

                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                impl_->tx_job     = std::move(out_job);
                impl_->tx_has_job = true;
            }
            impl_->tx_cv.notify_one();

            // Step C2 (ASYNC BACKGROUND THREAD FOR fid >= 2 — 0.00 ms cost on enc_thread!):
            // Keeps `enc_thread` <= 9.2 ms (<< 16.67 ms at 60 fps) so `t_queue_ms < 0.5 ms`!
            auto run_slot_recon = [&, fid_c = fid, dst_c = dst_slot, delta_c = cur_delta_q4,
                                   eff_c = eff_y_clean, dy_dc = dy_dc_q4,
                                   dy0 = dy_lay[0], dy1 = dy_lay[1],
                                   duv0 = duv_lay[0], duv1 = duv_lay[1],
                                   sbs_hold = sbs_ptr, nz_copy = sb_blk_nz_mask]() {
                const auto& const_sbs = *sbs_hold;
                for (int sby = 0; sby < SB_ROWS; ++sby) {
                    for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                        const int idx = sby * SB_COLS + sbx;
                        const QuantizedSuperblock& qsb = const_sbs[size_t(idx)];
                        const uint16_t blk_nz_ref_mask = nz_copy[size_t(idx)];
                        const uint8_t* ref_y  = slots_y[qsb.ref_slot].data();
                        const uint8_t* ref_cb = slots_cb[qsb.ref_slot].data();
                        const uint8_t* ref_cr = slots_cr[qsb.ref_slot].data();
                        for (int b = 0; b < 8; ++b) {
                            const int bx = sbx * 32 + (b & 3) * 8;
                            const int by = sby * 16 + (b >> 2) * 8;
                            if ((blk_nz_ref_mask & (1u << b)) == 0u) {
                                for (int r = 0; r < 8; ++r) {
                                    const size_t off = size_t(by + r) * W + bx;
                                    if (qsb.is_intra) std::memset(&next_y[off], 128, 8u);
                                    else std::memcpy(&next_y[off], &ref_y[off], 8u);
                                }
                                continue;
                            }
                            int16_t coeff[64]{};
                            for (int rk = 0; rk < 32; ++rk) {
                                const int g = rk >> 2;
                                const int16_t qv = qsb.q[g * 32 + (rk & 3) * 8 + b];
                                if (qv != 0) {
                                    const uint16_t dq4 = (rk == 0) ? dy_dc : ((rk < 8) ? dy0 : dy1);
                                    coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                }
                            }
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
                        for (int p = 0; p < 2; ++p) {
                            uint8_t* dst_ch = (p == 0) ? next_cb.data() : next_cr.data();
                            const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                            for (int hb = 0; hb < 2; ++hb) {
                                const int b = 8 + p * 2 + hb;
                                const int cx = sbx * 16 + hb * 8;
                                const int cy = sby * 8;
                                if ((blk_nz_ref_mask & (1u << b)) == 0u) {
                                    for (int r = 0; r < 8; ++r) {
                                        const size_t off = size_t(cy + r) * CW + cx;
                                        if (qsb.is_intra) std::memset(&dst_ch[off], 128, 8u);
                                        else std::memcpy(&dst_ch[off], &rc[off], 8u);
                                    }
                                    continue;
                                }
                                int16_t coeff[64]{};
                                const int buv = p * 2 + hb;
                                for (int rk = 0; rk < 32; ++rk) {
                                    const int g = 16 + (rk >> 3);
                                    const int16_t qv = qsb.q[g * 32 + (rk & 7) * 4 + buv];
                                    if (qv != 0) {
                                        const uint16_t dq4 = (rk < 8) ? duv0 : duv1;
                                        coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                    }
                                }
                                int16_t res[64]{};
                                inverse_edct8x8(coeff, res, 8);
                                for (int r = 0; r < 8; ++r) {
                                    const size_t off = size_t(cy + r) * CW + cx;
                                    for (int c = 0; c < 8; ++c) {
                                        const int pred = qsb.is_intra ? 128 : int(rc[off + c]);
                                        dst_ch[off + c] = static_cast<uint8_t>(std::clamp(pred + int(res[r * 8 + c]), 0, 255));
                                    }
                                }
                            }
                        }
                    }
                }
                deblock_8x8_luma_normative(next_y.data(), W, H, W, delta_c, kDefaultBatchHeightPx, eff_c, nullptr, 0);
                slots_y[dst_c].swap(next_y);
                slots_cb[dst_c].swap(next_cb);
                slots_cr[dst_c].swap(next_cr);
                if (impl_->cfg.audit_slot_hash) {
                    const uint64_t tx_hash = ReferenceSlotBank::fnv1a_hash64(slots_y[dst_c]);
                    std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                    const size_t sh = fid_c & 127u;
                    impl_->hash_fid[sh] = fid_c;
                    impl_->hash_val[sh] = tx_hash;
                }
                impl_->slot_owner_fid[dst_c].store(fid_c, std::memory_order_release);
            };

            if (is_ref_candidate) {
                if (fid == 1u) {
                    run_slot_recon();
                } else if (!recon_busy.exchange(true, std::memory_order_acq_rel)) {
                    {
                        std::lock_guard<std::mutex> rlk(recon_mu);
                        recon_task = std::move(run_slot_recon);
                    }
                    recon_cv.notify_one();
                }
            }

#if defined(__ANDROID__)
            if (vk.ready) vk.submit_async_tick();
#endif

            if (sbs_ptr.use_count() == 1) {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                if (!impl_->recycle_sbs_ptr) {
                    impl_->recycle_sbs_ptr = std::move(sbs_ptr);
                }
            }
            sbs_ptr.reset();

            const uint64_t t_end = mono_ns();
#if defined(__ANDROID__)
            adpf.report(static_cast<int64_t>(t_end - t0));
#endif
            const double tot_ms = double(t_end - t0) * 1e-6;
            (void)t_rans0;
            sum_gpu_ms += gpu_ms;
            sum_tot_ms += tot_ms;

            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                ++impl_->stats.frames_encoded;
                const double n = double(impl_->stats.frames_encoded);
                impl_->stats.last_delta_q4    = cur_delta_q4;
                impl_->stats.avg_gpu_ms       = sum_gpu_ms / n;
                impl_->stats.avg_total_enc_ms = sum_tot_ms / n;
            }
            ++fid;
        }

        {
            std::lock_guard<std::mutex> rlk(recon_mu);
            recon_stop = true;
        }
        recon_cv.notify_all();
        if (bg_recon_worker.joinable()) bg_recon_worker.join();
#if defined(__ANDROID__)
        vk.shutdown();
#endif
    });

    return true;
}

void UllcAndroidLiveTransmitter::stop() {
    impl_->running.store(false, std::memory_order_release);
    impl_->in_work_hint.store(true, std::memory_order_release);
    impl_->in_cv.notify_all();
    impl_->in_direct_done_cv.notify_all();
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
                                                    int64_t exposure_ns,
                                                    int64_t t_hal_ns,
                                                    int64_t on_avail_mono_ns) {
    if (!impl_->running.load(std::memory_order_acquire) || !y_src || !u_src || !v_src) return false;

    thread_local bool s_cam_pinned = false;
    if (!s_cam_pinned) {
        pin_to_perf_cluster(true);
        s_cam_pinned = true;
    }

    const uint64_t eff_avail_mono = (on_avail_mono_ns > 0) ? static_cast<uint64_t>(on_avail_mono_ns) : mono_ns();
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_captured;
        if (impl_->prev_sensor_sof_ns > 0 && frame_ts_ns > impl_->prev_sensor_sof_ns) {
            const double dt_ms = double(frame_ts_ns - impl_->prev_sensor_sof_ns) * 1e-6;
            if (dt_ms >= 4.0 && dt_ms <= 100.0 && impl_->sensor_dt_ms.size() < 8192u) {
                impl_->sensor_dt_ms.push_back(dt_ms);
            }
        }
        impl_->prev_sensor_sof_ns = frame_ts_ns;
    }

    std::lock_guard<std::mutex> plk(impl_->in_prod_mu);
    int write_slot = -1;
    {
        std::lock_guard<std::mutex> lk(impl_->in_mu);
        for (int k = 0; k < 3; ++k) {
            if (k != impl_->in_enc_slot && k != impl_->in_ready_slot) {
                write_slot = k;
                break;
            }
        }
        if (write_slot < 0) return false;
        impl_->in_writing_slot = write_slot;
    }

    auto& dst_sl = impl_->in_slots[size_t(write_slot)];
    constexpr int W = 1920, H = 1088, CW = 960, CH = 544;
    const int copy_w  = std::min(W, src_w);
    const int copy_h  = std::min(1080, src_h);
    const int copy_cw = copy_w / 2;
    const int copy_ch = copy_h / 2;

    if (y_stride == W && copy_w == W) {
        std::memcpy(dst_sl.y.data(), y_src, size_t(copy_h) * W);
    } else {
        for (int y = 0; y < copy_h; ++y) {
            std::memcpy(&dst_sl.y[size_t(y) * W], y_src + size_t(y) * y_stride, size_t(copy_w));
        }
    }
    for (int y = copy_h; y < H; ++y) {
        std::memcpy(&dst_sl.y[size_t(y) * W], &dst_sl.y[size_t(copy_h - 1) * W], size_t(W));
    }

    if (uv_pixel_stride == 1) {
        for (int y = 0; y < copy_ch; ++y) {
            std::memcpy(&dst_sl.cb[size_t(y) * CW], u_src + size_t(y) * uv_row_stride, size_t(copy_cw));
            std::memcpy(&dst_sl.cr[size_t(y) * CW], v_src + size_t(y) * uv_row_stride, size_t(copy_cw));
        }
    } else if (uv_pixel_stride == 2) {
        for (int y = 0; y < copy_ch; ++y) {
            const uint8_t* su = u_src + size_t(y) * uv_row_stride;
            const uint8_t* sv = v_src + size_t(y) * uv_row_stride;
            uint8_t* du = &dst_sl.cb[size_t(y) * CW];
            uint8_t* dv = &dst_sl.cr[size_t(y) * CW];
            int x = 0;
#if defined(__ARM_NEON)
            if (sv == su + 1) {
                for (; x + 16 <= copy_cw; x += 16) {
                    const uint8x16x2_t uv = vld2q_u8(su + x * 2);
                    vst1q_u8(du + x, uv.val[0]);
                    vst1q_u8(dv + x, uv.val[1]);
                }
            } else if (su == sv + 1) {
                for (; x + 16 <= copy_cw; x += 16) {
                    const uint8x16x2_t vu = vld2q_u8(sv + x * 2);
                    vst1q_u8(dv + x, vu.val[0]);
                    vst1q_u8(du + x, vu.val[1]);
                }
            } else {
                for (; x + 16 <= copy_cw; x += 16) {
                    const uint8x16x2_t u2 = vld2q_u8(su + x * 2);
                    const uint8x16x2_t v2 = vld2q_u8(sv + x * 2);
                    vst1q_u8(du + x, u2.val[0]);
                    vst1q_u8(dv + x, v2.val[0]);
                }
            }
#endif
            for (; x < copy_cw; ++x) {
                du[x] = su[x * 2];
                dv[x] = sv[x * 2];
            }
        }
    } else {
        for (int y = 0; y < copy_ch; ++y) {
            const uint8_t* su = u_src + size_t(y) * uv_row_stride;
            const uint8_t* sv = v_src + size_t(y) * uv_row_stride;
            uint8_t* du = &dst_sl.cb[size_t(y) * CW];
            uint8_t* dv = &dst_sl.cr[size_t(y) * CW];
            for (int x = 0; x < copy_cw; ++x) {
                du[x] = su[x * uv_pixel_stride];
                dv[x] = sv[x * uv_pixel_stride];
            }
        }
    }
    for (int y = copy_ch; y < CH; ++y) {
        std::memcpy(&dst_sl.cb[size_t(y) * CW], &dst_sl.cb[size_t(copy_ch - 1) * CW], size_t(CW));
        std::memcpy(&dst_sl.cr[size_t(y) * CW], &dst_sl.cr[size_t(copy_ch - 1) * CW], size_t(CW));
    }

    const uint64_t post_dma_mono = mono_ns();
    const int64_t dma_delta_ns = (post_dma_mono >= eff_avail_mono) ? int64_t(post_dma_mono - eff_avail_mono) : 0;
    dst_sl.ts_ns            = frame_ts_ns;
    dst_sl.exp_ns           = exposure_ns;
    dst_sl.t_hal_ns         = (t_hal_ns >= 0) ? (t_hal_ns + dma_delta_ns) : t_hal_ns;
    dst_sl.on_avail_mono_ns = post_dma_mono;

    bool dropped_older = false;
    {
        std::lock_guard<std::mutex> lk(impl_->in_mu);
        dropped_older          = (impl_->in_ready_slot >= 0);
        impl_->in_ready_slot   = write_slot; // Drop-oldest atomic supersede: enc_thread ALWAYS gets newest frame!
        impl_->in_writing_slot = -1;
        impl_->in_work_hint.store(true, std::memory_order_release);
    }
    if (dropped_older) {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        ++impl_->stats.frames_dropped_busy;
    }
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
    auto pct_stats = [](const std::vector<double>& src, double& p50, double& p95, double& pmax) {
        if (src.empty()) return;
        std::vector<double> v = src;
        std::sort(v.begin(), v.end());
        p50  = v[v.size() / 2u];
        p95  = v[std::min(v.size() - 1u, (v.size() * 95u) / 100u)];
        pmax = v.back();
    };
    if (!impl_->rtt_samples_ms.empty()) {
        std::vector<double> r = impl_->rtt_samples_ms;
        std::sort(r.begin(), r.end());
        s.rtt_p50_ms = r[r.size() / 2u];
    }
    pct_stats(impl_->hal_samples_ms, s.t_hal_p50_ms, s.t_hal_p95_ms, s.t_hal_max_ms);
    pct_stats(impl_->queue_samples_ms, s.t_queue_p50_ms, s.t_queue_p95_ms, s.t_queue_max_ms);
    if (!impl_->sensor_dt_ms.empty()) {
        std::vector<double> d = impl_->sensor_dt_ms;
        std::sort(d.begin(), d.end());
        const double med_dt = d[d.size() / 2u];
        if (med_dt > 0.1) s.sensor_fps = 1000.0 / med_dt;
    }
    return s;
}

std::string UllcAndroidLiveTransmitter::format_summary() const {
    const auto s = stats();
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "GPU=%s(%s) fps=%.2f exp=%.2fms cap=%llu enc=%llu drop=%llu idr=%llu | "
                  "t_hal=%.2f/%.2f/%.2fms t_queue=%.2f/%.2f/%.2fms | "
                  "%.1f Mbps delta=%u gpu=%.2fms rans=%.2fms tot=%.2fms | "
                  "pkts=%llu inj_drop=%llu fec_tx=%llu rx_healed=%u | "
                  "C(t)=%llu(CS6:%llu) rttP50=%.2fms tally=%u hold=%uus | hash=%llu/%llu(drift=%llu) | imu=%llu ois=%llu",
                  s.gpu_name.c_str(), s.vulkan_active ? "VK" : "CPU",
                  s.sensor_fps, s.last_exposure_ms,
                  static_cast<unsigned long long>(s.frames_captured),
                  static_cast<unsigned long long>(s.frames_encoded),
                  static_cast<unsigned long long>(s.frames_dropped_busy),
                  static_cast<unsigned long long>(s.idr_frames_sent),
                  s.t_hal_p50_ms, s.t_hal_p95_ms, s.t_hal_max_ms,
                  s.t_queue_p50_ms, s.t_queue_p95_ms, s.t_queue_max_ms,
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
