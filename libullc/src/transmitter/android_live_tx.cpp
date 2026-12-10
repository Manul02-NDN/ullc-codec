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

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#include <android/looper.h>
#include <android/sensor.h>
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

inline uint8_t next_nonzero_epoch(uint8_t cur) noexcept {
    const uint8_t nxt = static_cast<uint8_t>(cur + 1u);
    return (nxt == 0u) ? 1u : nxt;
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
inline double read_sysfs_gpu_freq_mhz() noexcept {
    static const char* const kPaths[] = {
        "/sys/class/kgsl/kgsl-3d0/gpuclk",
        "/sys/devices/platform/1c500000.mali/cur_freq",
        "/sys/devices/platform/28000000.mali/cur_freq",
        "/sys/class/misc/mali0/device/cur_freq",
        "/sys/kernel/gpu/gpu_clock"
    };
    for (const char* p : kPaths) {
        if (FILE* f = std::fopen(p, "r")) {
            unsigned long long v = 0ull;
            const int got = std::fscanf(f, "%llu", &v);
            std::fclose(f);
            if (got == 1 && v > 0ull) {
                if (v > 10'000'000ull) return double(v) / 1e6;
                if (v > 10'000ull) return double(v) / 1e3;
                return double(v);
            }
        }
    }
    return 0.0;
}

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
    VkInstance            inst           = VK_NULL_HANDLE;
    VkPhysicalDevice      phys           = VK_NULL_HANDLE;
    VkDevice              dev            = VK_NULL_HANDLE;
    VkQueue               queue          = VK_NULL_HANDLE;
    uint32_t              qfam           = 0;
    VkDeviceSize          atom_sz        = 64;
    VkCommandPool         cpool          = VK_NULL_HANDLE;
    VkCommandBuffer       cmd_ep_1080_q4 = VK_NULL_HANDLE; // 1080p: 4080 E-DCT + 1/4 Probe (1020 WG, sub_shift=2)
    VkCommandBuffer       cmd_ep_1080_q8 = VK_NULL_HANDLE; // 1080p Thermal Severe: 4080 E-DCT + 1/8 Probe (510 WG, sub_shift=3)
    VkCommandBuffer       cmd_ep_720     = VK_NULL_HANDLE; // 720p:  1800 E-DCT + 1/4 Probe (450 WG, sub_shift=2)
    VkCommandBuffer       cmd_ep_720_q8  = VK_NULL_HANDLE; // 720p Thermal Severe: 1800 E-DCT + 1/8 Probe (225 WG)
    VkCommandBuffer       cmd_tick       = VK_NULL_HANDLE;
    VkFence               fence          = VK_NULL_HANDLE;
    VkFence               fence_ign      = VK_NULL_HANDLE;
    bool                  ign_pending    = false;
    VkDescriptorSetLayout dsl            = VK_NULL_HANDLE;
    VkPipelineLayout      playout        = VK_NULL_HANDLE;
    VkDescriptorPool      dpool          = VK_NULL_HANDLE;
    VkDescriptorSet       ds_ep          = VK_NULL_HANDLE;
    VkDescriptorSet       ds_q           = VK_NULL_HANDLE;
    VkShaderModule        mod_edct       = VK_NULL_HANDLE;
    VkShaderModule        mod_probe      = VK_NULL_HANDLE;
    VkShaderModule        mod_quant      = VK_NULL_HANDLE;
    VkPipeline            pipe_edct      = VK_NULL_HANDLE;
    VkPipeline            pipe_probe     = VK_NULL_HANDLE;
    VkPipeline            pipe_quant     = VK_NULL_HANDLE;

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

    void record_ep_cmd(VkCommandBuffer cb, uint32_t edct_wgs, uint32_t probe_wgs, VkDeviceSize probe_bytes) {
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

        vkBeginCommandBuffer(cb, &bi);
        vkCmdFillBuffer(cb, b_dev_probe.buf, 0, VK_WHOLE_SIZE, 0u);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &ds_ep, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdDispatch(cb, edct_wgs, 1, 1);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_probe);
        vkCmdDispatch(cb, probe_wgs, 1, 1);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &to_xfer, 0, nullptr, 0, nullptr);
        vkCmdCopyBuffer(cb, b_dev_probe.buf, b_stg_probe.buf, 1, &copy_probe);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &host_bar, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(cb);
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

        VkCommandBuffer cmds[5]{};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 5};
        if (vkAllocateCommandBuffers(dev, &cbai, cmds) != VK_SUCCESS) { shutdown(); return false; }
        cmd_ep_1080_q4 = cmds[0];
        cmd_ep_1080_q8 = cmds[1];
        cmd_ep_720     = cmds[2];
        cmd_tick       = cmds[3];
        cmd_ep_720_q8  = cmds[4];

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) { shutdown(); return false; }
        if (vkCreateFence(dev, &fci, nullptr, &fence_ign) != VK_SUCCESS) { shutdown(); return false; }

        record_ep_cmd(cmd_ep_1080_q4, bench::kTotalSb, bench::kTotalSb >> 2u, probe_bytes); // 4080 E-DCT + 1020 Probe (1/4)
        record_ep_cmd(cmd_ep_1080_q8, bench::kTotalSb, bench::kTotalSb >> 3u, probe_bytes); // 4080 E-DCT + 510 Probe  (1/8 Severe)
        // Gate M7: 720p uses the row-stratified 40x45 probe grids (was a full 1800-WG probe: 3600 WG per frame).
        record_ep_cmd(cmd_ep_720,     40u * 45u,       (40u * 45u) >> 2u,     probe_bytes); // 1800 E-DCT + 450 Probe (1/4)
        record_ep_cmd(cmd_ep_720_q8,  40u * 45u,       (40u * 45u) >> 3u,     probe_bytes); // 1800 E-DCT + 225 Probe (1/8)

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        vkBeginCommandBuffer(cmd_tick, &bi);
        vkCmdBindDescriptorSets(cmd_tick, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &ds_ep, 0, nullptr);
        vkCmdBindPipeline(cmd_tick, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdDispatch(cmd_tick, 1, 1, 1);
        vkEndCommandBuffer(cmd_tick);

        auto* params = static_cast<bench::ProbeParamsHost*>(b_params.mapped);
        const auto warm_grid = build_delta_probe_grid_q4(160u);
        bench::fill_probe_params(*params, warm_grid, 31u | (2u << 8u));
        for (int w = 0; w < 24; ++w) {
            run_cmd(cmd_ep_1080_q4);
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

    // Live hot-reconfigurable parameters (LVSP_ULLC_RECONFIG, Lens Epoch, Tally Promotion, Thermal, Warm Standby)
    std::atomic<uint32_t> target_on_air_kbps{35000u};
    std::atomic<uint32_t> target_preview_kbps{12000u};
    std::atomic<bool>     auto_tally_bitrate{true};
    std::atomic<uint32_t> desired_width{1920u};
    std::atomic<uint32_t> desired_height{1080u};
    // Gate M7 thermal guard: the resolution OBS asked for, and the guard level (0 = normal, 1 = SEVERE 720p30,
    // 2 = CRITICAL 720p15 + forced DropL2).
    std::atomic<uint32_t> user_width{1920u};
    std::atomic<uint32_t> user_height{1080u};
    std::atomic<uint32_t> thermal_level{0u};
    std::atomic<uint64_t> thermal_switches{0ull};
    std::atomic<uint8_t>  active_epoch_id{1u};
    std::atomic<bool>     force_anchor_req{false};
    std::atomic<bool>     epoch_reset_req{false};
    std::atomic<int32_t>  thermal_status{0};
    std::atomic<uint16_t> bound_ctrl_port{0u};
    std::atomic<uint64_t> last_peer_alive_ns{0ull};
    std::atomic<bool>     in_warm_standby{false};
    std::atomic<uint32_t> consecutive_clean_l2_frames{16u};

    // Zero-Standing-Backlog 3-slot atomic drop-oldest Camera2 YUV420 ingress
    struct InFrameSlot {
        std::vector<uint8_t> y;
        std::vector<uint8_t> cb;
        std::vector<uint8_t> cr;
        int                  w                = 1920;
        int                  h                = 1088;
        int                  vis_h            = 1080;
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
    int                        in_ready_slot   = -1;
    int                        in_enc_slot     = -1;
    int                        in_writing_slot = -1;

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

    // Sensors & Pre-Ignition + CameraIntrinsicMatrix (updated on lens switch!)
    struct CameraIntrinsicMatrix {
        double fx = 1400.0;
        double fy = 1400.0;
        double cx = 960.0;
        double cy = 540.0;
    };
    std::mutex            sensor_mu;
    CameraIntrinsicMatrix cam_K{};
    WhipAnchorDelayGate   whip_gate;
    IspPreIgnitionTracker pre_ign;
    double                last_omega_deg_s = 0.0;
    float                 last_ois_dx = 0.0f, last_ois_dy = 0.0f;
    std::thread           gyro_thread;

    // Encoder & TX threads
    std::thread enc_thread;
    std::thread tx_thread;
    std::atomic<bool> tx_socket_init_done{false}; // Impl-owned: tx_thread may publish after start() times out

    struct EncodedFrameJob {
        uint32_t                                          frame_id      = 0u;
        uint8_t                                           dst_slot      = 0u;
        uint8_t                                           epoch_id      = 1u;
        bool                                              is_720p       = false;
        uint16_t                                          delta_q4      = 160u;
        int16_t                                           eff_y_clean   = -1;
        uint8_t                                           pkt_flags     = 0u;
        uint8_t                                           tally_air     = 0u;
        uint32_t                                          target_frame_bytes = 0u; // tally/thermal target before rc_corr
        uint64_t                                          capture_ts_ns = 0ull;
        uint64_t                                          tx_slot_hash  = 0ull;
        std::shared_ptr<std::vector<QuantizedSuperblock>> sbs_ptr;
    };
    std::mutex                                        tx_mu;
    std::condition_variable                           tx_cv;
    bool                                              tx_has_job = false;
    EncodedFrameJob                                   tx_job{};
    std::shared_ptr<std::vector<QuantizedSuperblock>> recycle_sbs_ptr;

    // Wire-rate control (Gate M5.2 #3, same loop as the Darwin TX): the TX thread measures what really leaves the socket
    // per frame (source + EW-RLC repairs + headers) per tally state and publishes a solver-budget correction (x1000);
    // the encoder thread scales its rANS target by it and drops L2 in Preview while the solver sits at LUT[Delta=768].
    std::atomic<uint32_t> rc_corr_milli[2]{1000u, 1000u}; // [0] Preview, [1] Program
    std::atomic<bool>     preview_l2_cut{false};

    std::mutex                hash_mu;
    std::array<uint32_t, 128> hash_fid{};
    std::array<uint64_t, 128> hash_val{};

    std::atomic<uint8_t>  last_acked_clean_slot{0u};
    std::atomic<uint8_t>  pending_ack_slot{0u};
    std::atomic<bool>     slot0_acked{false};
    std::array<std::atomic<uint32_t>, 5> slot_owner_fid{};
    std::array<std::atomic<bool>, 5>     slot_clean_acked{};
    // A LAN receiver acks a frame in a few ms, often before this side has finished the CPU reconstruction of the same
    // frame. Such an ack is kept here and applied when the reconstruction lands; dropping it left the encoder predicting
    // from an old anchor. `ack_mu` makes "apply the ack" atomic between the RX thread and the reconstruction.
    std::mutex                           ack_mu;
    std::array<uint32_t, 5>              slot_early_ack_fid{};
    std::atomic<uint64_t>                early_acks{0ull};
    void apply_slot_ack_locked(uint8_t slot) {
        slot_clean_acked[slot].store(true, std::memory_order_release);
        if (slot == 0u) {
            slot0_acked.store(true, std::memory_order_release);
            last_acked_clean_slot.store(0u, std::memory_order_release);
        } else if (slot == pending_ack_slot.load(std::memory_order_acquire)) {
            last_acked_clean_slot.store(slot, std::memory_order_release);
            pending_ack_slot.store(0u, std::memory_order_release);
        }
    }
    std::atomic<uint32_t> active_hold_us{0u};
    std::atomic<uint8_t>  active_tally_on_air{1u};
    std::atomic<uint32_t> cadence_phase{0u};
    std::atomic<uint32_t> cadence_stride{1u};   // current camera-frame decimation (1 = every frame)
    std::atomic<uint32_t> sensor_dt_us{16667u}; // EMA of the camera frame period

    mutable std::mutex stats_mu;
    AndroidLiveTxStats stats{};
    std::vector<double> rtt_samples_ms;
    std::vector<double> hal_samples_ms;
    std::vector<double> queue_samples_ms;
    std::vector<double> sensor_dt_ms;
    int64_t             prev_sensor_sof_ns = 0;
    uint64_t            total_wire_bytes   = 0ull;
    uint64_t            win_wire_bytes     = 0ull;
    uint64_t            win_wire_start_ns  = 0ull;
    // Wire breakdown since the previous format_summary(): source bytes per SubbandLayer (U0/U1/U2), proactive
    // EW-RLC repair bytes, frames, and intra superblocks (all incl. 42 B IP/UDP/Ethernet overhead per packet).
    uint64_t            bd_layer_bytes[3]  = {0ull, 0ull, 0ull};
    uint64_t            bd_fec_bytes       = 0ull;
    uint64_t            bd_frames          = 0ull;
    uint64_t            bd_intra_sbs       = 0ull;
    uint64_t            bd_total_sbs       = 0ull;
    uint64_t            bd_start_ns        = 0ull;
    uint64_t            bd_frames_preview  = 0ull;
};

UllcAndroidLiveTransmitter::UllcAndroidLiveTransmitter() : impl_(std::make_unique<Impl>()) {}
UllcAndroidLiveTransmitter::~UllcAndroidLiveTransmitter() { stop(); }

bool UllcAndroidLiveTransmitter::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

uint16_t UllcAndroidLiveTransmitter::canonical_ctrl_port() const noexcept {
    return impl_->bound_ctrl_port.load(std::memory_order_acquire);
}

uint8_t UllcAndroidLiveTransmitter::reconfigure(uint32_t on_air_kbps,
                                                uint32_t preview_kbps,
                                                bool     auto_tally_bitrate,
                                                uint32_t width,
                                                uint32_t height) noexcept {
    if (on_air_kbps >= 4000u) {
        impl_->target_on_air_kbps.store(on_air_kbps, std::memory_order_relaxed);
    }
    if (preview_kbps >= 2000u) {
        impl_->target_preview_kbps.store(preview_kbps, std::memory_order_relaxed);
    }
    impl_->auto_tally_bitrate.store(auto_tally_bitrate, std::memory_order_relaxed);
    impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
    impl_->in_warm_standby.store(false, std::memory_order_release);

    const uint32_t user_w = (width > 0u && width <= 1280u) ? 1280u : 1920u;
    const uint32_t user_h = (user_w == 1280u || (height > 0u && height <= 720u)) ? 720u : 1080u;
    impl_->user_width.store(user_w, std::memory_order_relaxed);
    impl_->user_height.store(user_h, std::memory_order_relaxed);
    // While the thermal guard holds 720p30, an OBS-side resolution request only updates what is restored later.
    const bool hot = impl_->thermal_level.load(std::memory_order_acquire) >= 1u;
    const uint32_t norm_w = hot ? 1280u : user_w;
    const uint32_t norm_h = hot ? 720u : user_h;
    const uint32_t prev_w = impl_->desired_width.exchange(norm_w, std::memory_order_acq_rel);
    const uint32_t prev_h = impl_->desired_height.exchange(norm_h, std::memory_order_acq_rel);

    uint8_t ep = impl_->active_epoch_id.load(std::memory_order_acquire);
    if (norm_w != prev_w || norm_h != prev_h) {
        ep = next_nonzero_epoch(ep);
        impl_->active_epoch_id.store(ep, std::memory_order_release);
        impl_->epoch_reset_req.store(true, std::memory_order_release);
        impl_->force_anchor_req.store(true, std::memory_order_release);
    }
    impl_->in_cv.notify_all();
    return ep;
}

uint8_t UllcAndroidLiveTransmitter::bump_epoch_for_lens_switch(float fx_px, float fy_px) noexcept {
    if (fx_px > 100.0f && fy_px > 100.0f) {
        std::lock_guard<std::mutex> lk(impl_->sensor_mu);
        impl_->cam_K.fx = double(fx_px);
        impl_->cam_K.fy = double(fy_px);
        impl_->cam_K.cx = double(impl_->desired_width.load(std::memory_order_relaxed)) * 0.5;
        impl_->cam_K.cy = double(impl_->desired_height.load(std::memory_order_relaxed)) * 0.5;
    }
    const uint8_t ep = next_nonzero_epoch(impl_->active_epoch_id.load(std::memory_order_acquire));
    impl_->active_epoch_id.store(ep, std::memory_order_release);
    impl_->epoch_reset_req.store(true, std::memory_order_release);
    impl_->force_anchor_req.store(true, std::memory_order_release);
    impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
    impl_->in_warm_standby.store(false, std::memory_order_release);
    impl_->in_cv.notify_all();
    return ep;
}

void UllcAndroidLiveTransmitter::set_thermal_status(int android_thermal_status) noexcept {
    const int st = std::clamp(android_thermal_status, 0, 6);
    impl_->thermal_status.store(st, std::memory_order_release);
    // Gate M7 thermal guard, three levels:
    //   0 normal   : OBS-requested resolution, full cadence;
    //   1 SEVERE(3): 720p30 (zero-reopen 3:2 downscale), 1/8 probe;
    //   2 CRITICAL(4+): 720p15, 1/8 probe, forced RefExcludesL2 + DropL2. No codec switch, so the Monitor KMT ring and
    //     the LVSP session stay up.
    // CRITICAL -> SEVERE returns to 720p30, LIGHT (1) or below returns to normal; MODERATE (2) never enters the guard and
    // holds level 1 (the OS status already has hysteresis). A resolution change bumps the epoch and forces an anchor,
    // exactly like an OBS resolution change, so receivers re-ring in one frame; 1 <-> 2 keeps the epoch and only forces
    // an anchor.
    uint32_t cur = impl_->thermal_level.load(std::memory_order_acquire);
    uint32_t next = cur;
    do {
        if (st >= 4) next = 2u;
        else if (st == 3) next = 1u;
        else if (st == 2) next = std::min(cur, 1u);
        else next = 0u;
        if (next == cur) return;
    } while (!impl_->thermal_level.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));
    const bool want_hot = (next >= 1u);
    impl_->thermal_switches.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t w = want_hot ? 1280u : impl_->user_width.load(std::memory_order_relaxed);
    const uint32_t h = want_hot ? 720u : impl_->user_height.load(std::memory_order_relaxed);
    const uint32_t prev_w = impl_->desired_width.exchange(w, std::memory_order_acq_rel);
    const uint32_t prev_h = impl_->desired_height.exchange(h, std::memory_order_acq_rel);
    if (w != prev_w || h != prev_h) {
        impl_->active_epoch_id.store(next_nonzero_epoch(impl_->active_epoch_id.load(std::memory_order_acquire)),
                                     std::memory_order_release);
        impl_->epoch_reset_req.store(true, std::memory_order_release);
    }
    impl_->force_anchor_req.store(true, std::memory_order_release);
    impl_->in_cv.notify_all();
}

void UllcAndroidLiveTransmitter::notify_lvsp_keepalive() noexcept {
    impl_->last_peer_alive_ns.store(mono_ns(), std::memory_order_release);
    if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
        impl_->force_anchor_req.store(true, std::memory_order_release);
        impl_->in_cv.notify_all();
    }
}

bool UllcAndroidLiveTransmitter::start(const AndroidLiveTxConfig& cfg) {
    stop();
    impl_->cfg = cfg;
    const uint64_t now0 = mono_ns();
    impl_->start_mono_ns = now0;

    const uint32_t init_w = (cfg.width <= 1280u || cfg.height <= 720u) ? 1280u : 1920u;
    const uint32_t init_h = (init_w == 1280u) ? 720u : 1080u;
    const uint32_t init_on_air_kbps = (cfg.on_air_kbps > 0u) ? cfg.on_air_kbps : (std::max(4u, cfg.target_mbps) * 1000u);
    const uint32_t init_pvw_kbps    = (cfg.preview_kbps > 0u) ? cfg.preview_kbps : 12000u;
    const uint8_t  init_ep          = (cfg.initial_epoch_id == 0u) ? 1u : cfg.initial_epoch_id;

    impl_->target_on_air_kbps.store(init_on_air_kbps, std::memory_order_relaxed);
    impl_->target_preview_kbps.store(init_pvw_kbps, std::memory_order_relaxed);
    impl_->auto_tally_bitrate.store(cfg.auto_tally_bitrate, std::memory_order_relaxed);
    impl_->desired_width.store(init_w, std::memory_order_relaxed);
    impl_->desired_height.store(init_h, std::memory_order_relaxed);
    impl_->user_width.store(init_w, std::memory_order_relaxed);
    impl_->user_height.store(init_h, std::memory_order_relaxed);
    impl_->thermal_level.store(0u, std::memory_order_relaxed);
    impl_->cadence_phase.store(0u, std::memory_order_relaxed);
    impl_->cadence_stride.store(1u, std::memory_order_relaxed);
    impl_->sensor_dt_us.store(16667u, std::memory_order_relaxed);
    impl_->active_epoch_id.store(init_ep, std::memory_order_relaxed);
    impl_->force_anchor_req.store(true, std::memory_order_relaxed);
    impl_->epoch_reset_req.store(false, std::memory_order_relaxed);
    impl_->bound_ctrl_port.store(0u, std::memory_order_relaxed);
    impl_->last_peer_alive_ns.store(now0, std::memory_order_relaxed);
    impl_->in_warm_standby.store(false, std::memory_order_relaxed);
    impl_->consecutive_clean_l2_frames.store(16u, std::memory_order_relaxed);
    impl_->active_tally_on_air.store(cfg.initial_tally_on_air ? 1u : 0u, std::memory_order_relaxed);
    impl_->active_hold_us.store(0u, std::memory_order_relaxed);
    impl_->rc_corr_milli[0].store(1000u, std::memory_order_relaxed);
    impl_->rc_corr_milli[1].store(1000u, std::memory_order_relaxed);
    impl_->preview_l2_cut.store(false, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu);
        impl_->stats                   = AndroidLiveTxStats{};
        impl_->stats.active_width      = init_w;
        impl_->stats.active_height     = init_h;
        impl_->stats.active_epoch_id   = init_ep;
        impl_->stats.last_tally_on_air = cfg.initial_tally_on_air ? 1u : 0u;
        impl_->stats.target_kbps       = (cfg.initial_tally_on_air || !cfg.auto_tally_bitrate) ? init_on_air_kbps : init_pvw_kbps;
        impl_->rtt_samples_ms.clear();
        impl_->hal_samples_ms.clear();
        impl_->queue_samples_ms.clear();
        impl_->sensor_dt_ms.clear();
        impl_->prev_sensor_sof_ns = 0;
        impl_->total_wire_bytes   = 0ull;
        impl_->win_wire_bytes     = 0ull;
        impl_->win_wire_start_ns  = now0;
    }

    constexpr uint32_t kMaxW = 1920u, kMaxH = 1088u, kMaxCW = 960u, kMaxCH = 544u;
    for (auto& sl : impl_->in_slots) {
        sl.y.assign(size_t(kMaxW) * kMaxH, 128u);
        sl.cb.assign(size_t(kMaxCW) * kMaxCH, 128u);
        sl.cr.assign(size_t(kMaxCW) * kMaxCH, 128u);
        sl.w                = int(init_w);
        sl.h                = (init_h == 720u) ? 720 : 1088;
        sl.vis_h            = int(init_h);
        sl.ts_ns            = 0;
        sl.exp_ns           = 8'000'000;
        sl.t_hal_ns         = -1;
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
    for (size_t s = 0u; s < 5u; ++s) {
        impl_->slot_owner_fid[s].store(0u, std::memory_order_relaxed);
        impl_->slot_clean_acked[s].store(false, std::memory_order_relaxed);
        impl_->slot_early_ack_fid[s] = 0u;
    }
    impl_->early_acks.store(0ull, std::memory_order_relaxed);

    impl_->tx_socket_init_done.store(false, std::memory_order_relaxed);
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
        const int32_t per = std::max<int32_t>(2500, (md > 0) ? md : 2500);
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
        // 2 MB SO_SNDBUF: a full 35 Mbit/s anchor frame + repairs never hits EAGAIN mid-batch (Linux caps it at
        // net.core.wmem_max; the capacity gate below keeps the real queue short either way).
        static constexpr int kTxSndBufBytes = 2 * 1024 * 1024;
        const bool opened = tx.open_connected(impl_->cfg.dst_ipv4.c_str(), impl_->cfg.dst_port, kTxSndBufBytes);
        if (!opened) {
            impl_->tx_socket_init_done.store(true, std::memory_order_release);
#if defined(__ANDROID__)
            __android_log_print(ANDROID_LOG_ERROR, "UllcLiveTx", "ConnectedDscpTransport open failed for %s:%u",
                                impl_->cfg.dst_ipv4.c_str(), unsigned(impl_->cfg.dst_port));
#endif
            return;
        }
        const uint16_t cport = tx.canonical_ctrl_port();
        impl_->bound_ctrl_port.store(cport, std::memory_order_release);
        {
            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            impl_->stats.canonical_ctrl_port = cport;
        }
        impl_->tx_socket_init_done.store(true, std::memory_order_release);

        EwRlcEncoder fec_enc{};
        // Preview parity profile (Darwin TX parity): EW-RLC emits ~15 repairs per frame regardless of rate, ~25% of
        // 35 Mbit/s but ~70% of 12 Mbit/s. U0 stays covered by W_01 + the tail flush (Invariant 2 kept).
        EwRlcConfig preview_fec_cfg{};
        preview_fec_cfg.u0_parities_per_batch   = 0u;
        preview_fec_cfg.u01_period_batches      = 4u;
        preview_fec_cfg.tail_flush_u0_parities  = 1u;
        preview_fec_cfg.tail_flush_u01_parities = 1u;
        uint8_t  fec_profile_air = 0xFFu;
        double   rc_corr[2]      = {1.0, 1.0};
        double   rc_wire_ema[2]  = {0.0, 0.0};
        uint32_t dq4_sat_frames  = 0u;
        bool     l2_cut          = false;
        CapacityPacedTxQueue pacer(160'000'000ULL);
        std::vector<AlfPacket> batch_pkts[8];
        std::vector<EwRlcRepairPacket> reps;
        reps.reserve(16u);
        uint8_t cbuf[128]{};
        uint32_t drop_rng = 0x13579BDFu;
        uint64_t last_log_ns = mono_ns();
        uint64_t last_standby_probe_ns = last_log_ns;
        double sum_rans_stage_ms = 0.0;
        uint64_t rans_stage_cnt = 0ull;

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

        auto send_ulhi_beacon = [&](uint16_t hold_us, uint8_t slot_byte, uint8_t fid_lsb, uint64_t ts_ns) {
            uint8_t hello[20]{};
            hello[0]  = 0x55u; hello[1] = 0x4Cu; hello[2] = 0x48u; hello[3] = 0x49u; // "ULHI"
            hello[4]  = uint8_t(impl_->cfg.stream_id);
            hello[5]  = uint8_t(impl_->cfg.stream_id >> 8u);
            hello[6]  = uint8_t(cport);
            hello[7]  = uint8_t(cport >> 8u);
            hello[8]  = uint8_t(hold_us);
            hello[9]  = uint8_t(hold_us >> 8u);
            hello[10] = slot_byte;
            hello[11] = fid_lsb;
            for (int k = 0; k < 8; ++k) hello[12 + k] = uint8_t(ts_ns >> (k * 8));
            (void)tx.send_one(hello, sizeof(hello), 48u);
        };

        for (int w = 0; w < 5; ++w) {
            send_ulhi_beacon(0u, 0u, 0u, mono_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }

        auto handle_rx_feedback = [&](const UllcCtrlFeedbackWire& fb, uint8_t rx_dscp, uint64_t rx_kernel_ns) {
            // Kernel arrival stamp (CLOCK_MONOTONIC, same clock as the echoed `t_send_ns`), else the poll time.
            const uint64_t now_poll = mono_ns();
            const uint64_t now_rx   = (rx_kernel_ns != 0ull && rx_kernel_ns <= now_poll &&
                                       (now_poll - rx_kernel_ns) < 1'000'000'000ULL)
                                          ? rx_kernel_ns
                                          : now_poll;
            impl_->last_peer_alive_ns.store(now_rx, std::memory_order_release);
            if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
                impl_->force_anchor_req.store(true, std::memory_order_release);
                impl_->in_cv.notify_all();
            }

            const uint8_t new_air  = fb.tally_on_air ? 1u : 0u;
            const uint8_t prev_air = impl_->active_tally_on_air.exchange(new_air, std::memory_order_acq_rel);
            impl_->active_hold_us.store(new_air ? 0u : fb.tx_hold_delay_us, std::memory_order_release);

            if (fb.lost_l2_pkts == 0u) {
                const uint32_t cur_cl = impl_->consecutive_clean_l2_frames.load(std::memory_order_relaxed);
                if (cur_cl < 1000u) {
                    impl_->consecutive_clean_l2_frames.store(cur_cl + 1u, std::memory_order_relaxed);
                }
            } else {
                impl_->consecutive_clean_l2_frames.store(0u, std::memory_order_relaxed);
            }

            // Gate M5.2 2.4: Instant 1-Frame Promotion (`PreviewOffAir -> ProgramOnAir`):
            // immediately zero `tx_hold_delay_us`, jump to `on_air_kbps`, enable L2 in ref if clean, and force `S_anchor`!
            if (prev_air == 0u && new_air == 1u) {
                impl_->force_anchor_req.store(true, std::memory_order_release);
            }

            const bool cur_720 = (impl_->desired_width.load(std::memory_order_relaxed) <= 1280u);
            const uint16_t fallback_sbs = cur_720 ? 1800u : 4080u;
            const uint16_t exp_sbs = ((fb.reserved >> 8u) != 0u)
                                         ? static_cast<uint16_t>((fb.reserved >> 8u) & 0xFFFFu)
                                         : fallback_sbs;

            if (fb.clean_sb_count >= exp_sbs && fb.acked_slot < 5u) {
                if (fb.acked_frame_id != 0u) {
                    std::lock_guard<std::mutex> alk(impl_->ack_mu);
                    if (impl_->slot_owner_fid[fb.acked_slot].load(std::memory_order_acquire) == fb.acked_frame_id) {
                        impl_->apply_slot_ack_locked(fb.acked_slot);
                    } else {
                        impl_->slot_early_ack_fid[fb.acked_slot] = fb.acked_frame_id;
                    }
                }
            }

            bool hash_checked = false, hash_ok = false;
            if (impl_->cfg.audit_slot_hash && fb.clean_sb_count >= exp_sbs && fb.rx_slot_fnv1a64 != 0ull) {
                std::lock_guard<std::mutex> hlk(impl_->hash_mu);
                const size_t slot_h = fb.acked_frame_id & 127u;
                if (impl_->hash_fid[slot_h] == fb.acked_frame_id && impl_->hash_val[slot_h] != 0ull) {
                    hash_checked = true;
                    hash_ok = (impl_->hash_val[slot_h] == fb.rx_slot_fnv1a64);
                }
            }

            uint8_t clean_slots = 0u;
            for (size_t s = 0u; s < 5u; ++s) {
                if (impl_->slot_clean_acked[s].load(std::memory_order_relaxed)) ++clean_slots;
            }

            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            ++impl_->stats.ctrl_cs6_rx;
            if (rx_dscp == 48u) ++impl_->stats.ctrl_dscp48_rx;
            impl_->stats.last_rx_fec_healed = fb.fec_recovered;
            impl_->stats.last_hold_delay_us = new_air ? 0u : fb.tx_hold_delay_us;
            impl_->stats.last_tally_on_air  = new_air;
            impl_->stats.clean_slot_count   = clean_slots;
            if (fb.echo_tx_ns > 0ull && now_rx > fb.echo_tx_ns && (now_rx - fb.echo_tx_ns) < 200'000'000ULL) {
                impl_->rtt_samples_ms.push_back(double(now_rx - fb.echo_tx_ns) * 1e-6);
            }
            if (hash_checked) {
                ++impl_->stats.hash_checks;
                if (hash_ok) ++impl_->stats.hash_matches;
                else ++impl_->stats.hash_mismatches;
            }
        };

        // Drain to EAGAIN: a backlog of C(t) (several cameras, urgent tally bursts) must never age in the socket.
        auto poll_feedback_ct = [&]() {
            for (int poll = 0; poll < 1024; ++poll) {
                uint8_t  rx_dscp      = 0u;
                uint64_t rx_kernel_ns = 0ull;
                const size_t n = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp, &rx_kernel_ns);
                if (n == 0u) break;
                UllcCtrlFeedbackWire fb{};
                if (parse_ctrl_feedback(cbuf, n, fb)) {
                    handle_rx_feedback(fb, rx_dscp, rx_kernel_ns);
                }
            }
        };

        // Mandatory capacity pacing: every ALF datagram and repair passes the token-bucket gate (~8x the target rate,
        // bursts of a quarter quantum), so a frame leaves as an even ~2 ms stream instead of a line-rate burst.
        auto paced_send = [&](const uint8_t* d, size_t n, uint8_t dscp) {
            for (;;) {
                const int64_t w = pacer.gate_wait_ns(n, static_cast<int64_t>(mono_ns()));
                if (w <= 0) break;
                if (w > 200'000) std::this_thread::sleep_for(std::chrono::nanoseconds(w - 100'000));
                else std::this_thread::yield();
            }
            const auto sr = tx.send_one(d, n, dscp);
            pacer.gate_consume(n);
            if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) {
                std::this_thread::sleep_for(std::chrono::microseconds(150));
                (void)tx.send_one(d, n, dscp);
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
                    poll_feedback_ct();
                    // Warm Standby lightweight 80 ms beacon so PC responds with C(t) within < 20 ms upon reconnection!
                    const uint64_t now_idle = mono_ns();
                    if (impl_->in_warm_standby.load(std::memory_order_acquire) &&
                        (now_idle - last_standby_probe_ns) >= 80'000'000ULL) {
                        last_standby_probe_ns = now_idle;
                        send_ulhi_beacon(0u, 0u, 0u, now_idle);
                    }
                    continue;
                }
                job = std::move(impl_->tx_job);
                impl_->tx_has_job = false;
            }
            if (!job.sbs_ptr || job.sbs_ptr->empty()) continue;
            const auto& job_sbs = *job.sbs_ptr;
            const uint16_t batch_stride = job.is_720p ? 240u : 540u;
            const uint16_t last_cnt     = job.is_720p ? 120u : 300u;

            uint64_t frame_intra_sbs = 0ull;
            const uint64_t frame_total_sbs = job.sbs_ptr ? uint64_t(job.sbs_ptr->size()) : 0ull;
            if (job.sbs_ptr) {
                for (const auto& q : *job.sbs_ptr) frame_intra_sbs += q.is_intra ? 1ull : 0ull;
            }
            const uint64_t t_r0 = mono_ns();
            rans_pool.run_3way([&](int wid) {
                const int b0 = (wid == 0) ? 0 : (wid == 1 ? 3 : 6);
                const int b1 = (wid == 0) ? 3 : (wid == 1 ? 6 : 8);
                for (int b = b0; b < b1; ++b) {
                    const uint16_t sb0 = static_cast<uint16_t>(b * batch_stride);
                    const uint16_t cnt = (b == 7) ? last_cnt : batch_stride;
                    batch_pkts[b].clear();
                    encode_batch_rans4_alf({&job_sbs[sb0], cnt}, job.frame_id, static_cast<uint8_t>(b), sb0,
                                           job.delta_q4, job.eff_y_clean, job.pkt_flags, 8u,
                                           batch_pkts[b]);
                    if (job.epoch_id != 0u || job.is_720p) {
                        for (auto& pkt : batch_pkts[b]) {
                            stamp_alf_epoch_and_res(pkt, job.epoch_id, job.is_720p);
                        }
                    }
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

            const uint32_t hold_us = impl_->active_tally_on_air.load(std::memory_order_relaxed)
                                         ? 0u
                                         : std::min<uint32_t>(5000u, impl_->active_hold_us.load(std::memory_order_relaxed));
            if (hold_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(hold_us));
            }

            const uint64_t t_send_ns = mono_ns();
            send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                             static_cast<uint8_t>(0x80u | (job.dst_slot & 0x07u)),
                             static_cast<uint8_t>(job.frame_id & 0xFFu),
                             t_send_ns);

            const double elapsed_s = double(t_send_ns - impl_->start_mono_ns) * 1e-9;
            const bool in_loss_win =
                (impl_->cfg.loss_inject_pct > 0u) &&
                (elapsed_s >= double(impl_->cfg.loss_start_sec)) &&
                (elapsed_s <= double(impl_->cfg.loss_end_sec));

            uint64_t frame_pkts = 0ull, frame_reps = 0ull, frame_inj_drop = 0ull, frame_bytes = 0ull;
            uint64_t frame_layer_bytes[3] = {0ull, 0ull, 0ull}, frame_fec_bytes = 0ull;
            if (fec_profile_air != job.tally_air) {
                fec_enc.set_config((job.tally_air != 0u) ? EwRlcConfig{} : preview_fec_cfg);
                fec_profile_air = job.tally_air;
                dq4_sat_frames  = 0u;
                l2_cut          = false;
                impl_->preview_l2_cut.store(false, std::memory_order_relaxed);
            }
            if (job.target_frame_bytes != 0u) {
                const uint64_t tgt_bps = uint64_t(job.target_frame_bytes) * 8ull * 60ull;
                pacer.set_estimated_capacity_bps(std::clamp<uint64_t>(tgt_bps * 8ull, 160'000'000ULL, 400'000'000ULL));
            }
            fec_enc.reset_frame(job.frame_id);
            for (uint8_t b = 0u; b < 8u; ++b) {
                if (b == 4u) {
                    send_ulhi_beacon(static_cast<uint16_t>(hold_us),
                                     static_cast<uint8_t>(0x80u | (job.dst_slot & 0x07u)),
                                     static_cast<uint8_t>(job.frame_id & 0xFFu),
                                     t_send_ns);
                }
                auto& pkts = batch_pkts[b];
                reps.clear();
                fec_enc.encode_batch(pkts, job.frame_id, impl_->cfg.stream_id, b, b == 7u, reps);

                for (const auto& p : pkts) {
                    const SubbandLayer layer = p.layer();
                    const uint8_t dscp = p.dscp();
                    if (in_loss_win && layer != SubbandLayer::L2_Detail) {
                        drop_rng ^= drop_rng << 13u; drop_rng ^= drop_rng >> 17u; drop_rng ^= drop_rng << 5u;
                        if ((drop_rng % 100u) < impl_->cfg.loss_inject_pct) {
                            ++frame_inj_drop;
                            continue;
                        }
                    }
                    paced_send(p.bytes.data(), p.size, dscp);
                    ++frame_pkts;
                    frame_bytes += p.size + 42u;
                    frame_layer_bytes[std::min<unsigned>(unsigned(layer), 2u)] += p.size + 42u;
                }
                for (const auto& r : reps) {
                    paced_send(r.bytes.data(), r.size, 32u); // Proactive FEC -> CS4
                    ++frame_reps;
                    frame_bytes += r.size + 42u;
                    frame_fec_bytes += r.size + 42u;
                }
            }

            poll_feedback_ct();

            // Closed wire-rate loop (Darwin TX parity): EMA of the real wire bytes per frame vs this tally state's
            // target. Integral step ~0.03/frame (~0.5 s), frozen while the solver is pinned at a LUT end.
            if (job.target_frame_bytes != 0u && frame_bytes > 0ull) {
                const int rc_idx = (job.tally_air != 0u) ? 1 : 0;
                double& ema = rc_wire_ema[rc_idx];
                ema = (ema <= 0.0) ? double(frame_bytes) : (0.9 * ema + 0.1 * double(frame_bytes));
                const double ratio = double(job.target_frame_bytes) / std::max(1.0, ema);
                const bool pinned_hi = (job.delta_q4 >= 760u) && (ratio < 1.0);
                const bool pinned_lo = (job.delta_q4 <= 16u) && (ratio > 1.0);
                if (!pinned_hi && !pinned_lo) {
                    rc_corr[rc_idx] = std::clamp(rc_corr[rc_idx] * std::pow(ratio, 0.03), 0.3, 2.0);
                    impl_->rc_corr_milli[rc_idx].store(static_cast<uint32_t>(rc_corr[rc_idx] * 1000.0 + 0.5),
                                                       std::memory_order_relaxed);
                }
                if (job.tally_air == 0u) {
                    dq4_sat_frames = (job.delta_q4 >= 760u) ? (dq4_sat_frames + 1u) : 0u;
                    if (dq4_sat_frames >= 3u) l2_cut = true;
                    else if (job.delta_q4 <= 384u) l2_cut = false;
                    impl_->preview_l2_cut.store(l2_cut, std::memory_order_relaxed);
                }
            }

            const uint64_t now_l = mono_ns();
            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                impl_->stats.pkts_sent          += frame_pkts;
                impl_->stats.fec_repair_sent    += frame_reps;
                impl_->stats.pkts_injected_loss += frame_inj_drop;
                impl_->total_wire_bytes         += frame_bytes;
                impl_->win_wire_bytes           += frame_bytes;
                for (int l = 0; l < 3; ++l) impl_->bd_layer_bytes[l] += frame_layer_bytes[l];
                impl_->bd_fec_bytes      += frame_fec_bytes;
                impl_->bd_frames         += 1ull;
                impl_->bd_frames_preview += (job.tally_air == 0u) ? 1ull : 0ull;
                impl_->bd_intra_sbs      += frame_intra_sbs;
                impl_->bd_total_sbs      += frame_total_sbs;
                if (impl_->bd_start_ns == 0ull) impl_->bd_start_ns = t_send_ns;
                const double dur_s = std::max(0.1, double(now_l - impl_->start_mono_ns) * 1e-9);
                impl_->stats.avg_bitrate_mbps = (double(impl_->total_wire_bytes) * 8.0) / (dur_s * 1e6);
                const double win_s = double(now_l - impl_->win_wire_start_ns) * 1e-9;
                if (win_s >= 0.40) {
                    impl_->stats.inst_bitrate_mbps = (double(impl_->win_wire_bytes) * 8.0) / (win_s * 1e6);
                    impl_->win_wire_bytes          = 0ull;
                    impl_->win_wire_start_ns       = now_l;
                } else if (impl_->stats.inst_bitrate_mbps <= 0.01) {
                    impl_->stats.inst_bitrate_mbps = impl_->stats.avg_bitrate_mbps;
                }
                if (rans_stage_cnt > 0ull) {
                    impl_->stats.avg_rans_ms = sum_rans_stage_ms / double(rans_stage_cnt);
                }
            }

            if (now_l - last_log_ns >= 2'000'000'000ULL) {
                last_log_ns = now_l;
#if defined(__ANDROID__)
                __android_log_print(ANDROID_LOG_INFO, "UllcLiveTx", "%s", format_summary().c_str());
#endif
            }
        }
    });

    // Wait briefly so `canonical_ctrl_port()` is immediately ready for `LVSP_ULLC_START_ACK`!
    const uint64_t wait_dl = mono_ns() + 60'000'000ULL;
    while (!impl_->tx_socket_init_done.load(std::memory_order_acquire) && mono_ns() < wait_dl) {
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }

    // 3) Main Encoder Thread (Vulkan Mali-G78/Adreno + 3T cpu5..7 + Dynamic 1080p/720p + Warm Standby + Thermal)
    impl_->enc_thread = std::thread([this]() {
        pin_to_perf_cluster(true);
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

        int W        = (impl_->desired_width.load(std::memory_order_relaxed) <= 1280u) ? 1280 : 1920;
        int VIS_H    = (W == 1280) ? 720 : 1080;
        int H        = (W == 1280) ? 720 : 1088;
        int CW       = W / 2;
        int CH       = H / 2;
        int SB_COLS  = W / 32;
        int SB_ROWS  = H / 16;
        int TOTAL_SB = SB_COLS * SB_ROWS;

        std::array<std::vector<uint8_t>, 5> slots_y, slots_cb, slots_cr;
        for (size_t s = 0; s < 5u; ++s) {
            slots_y[s].assign(size_t(W) * H, 128u);
            slots_cb[s].assign(size_t(CW) * CH, 128u);
            slots_cr[s].assign(size_t(CW) * CH, 128u);
        }
        std::vector<uint8_t> next_y(size_t(W) * H, 128u);
        std::vector<uint8_t> next_cb(size_t(CW) * CH, 128u);
        std::vector<uint8_t> next_cr(size_t(CW) * CH, 128u);
        std::vector<uint16_t> sb_blk_nz_mask(size_t(TOTAL_SB), 0x0FFFu);
        ReferenceSlotBank slot_bank(W, H);

        uint32_t fid = 1u;
        uint32_t ring_slot = 0u;
        uint32_t prev_dst_slot = 0u;
        uint64_t pending_ack_sent_ns = 0ull;
        uint16_t cur_delta_q4 = 64u;
        double smooth_dt_s = 1.0 / 60.0;
        bool   prev_slow_cadence = false;
        double smooth_thermal_scale = 1.0;
        uint64_t prev_enc_start_ns = 0ull;
        uint64_t last_freq_poll_ns = 0ull;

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
        AdpfHintGuard adpf(adpf_tids, adpf_cnt, 1'600'000);
#endif

        double sum_gpu_ms = 0.0, sum_tot_ms = 0.0;
        uint64_t last_vk_keepwarm_ns = mono_ns();
        std::mutex recon_mu;
        std::condition_variable recon_cv;
        std::condition_variable recon_idle_cv;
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
                {
                    std::lock_guard<std::mutex> rlk(recon_mu);
                    recon_busy.store(false, std::memory_order_release);
                }
                recon_idle_cv.notify_all();
            }
        });

        auto wait_bg_recon_idle = [&]() {
            if (!recon_busy.load(std::memory_order_acquire)) return;
            std::unique_lock<std::mutex> rlk(recon_mu);
            recon_idle_cv.wait(rlk, [&]() { return !recon_busy.load(std::memory_order_acquire); });
        };

        while (impl_->running.load(std::memory_order_acquire)) {
            // Gate M5.2 4.1: Warm Standby (> 1.5 s without C(t) or LVSP keepalive):
            // stops Vulkan keepwarm & frame encoding while keeping camera preview open; resumes < 100 ms on wake!
            const uint64_t now_chk = mono_ns();
            if (impl_->cfg.enable_warm_standby) {
                const uint64_t last_peer = impl_->last_peer_alive_ns.load(std::memory_order_acquire);
                if (now_chk > last_peer && (now_chk - last_peer) > 1'500'000'000ULL) {
                    if (!impl_->in_warm_standby.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> slk(impl_->stats_mu);
                        impl_->stats.warm_standby = true;
                    }
                    std::unique_lock<std::mutex> lk(impl_->in_mu);
                    impl_->in_ready_slot = -1; // Drain camera mailbox cleanly while sleeping
                    impl_->in_cv.wait_for(lk, std::chrono::milliseconds(15), [&]() {
                        return !impl_->in_warm_standby.load(std::memory_order_acquire) ||
                               !impl_->running.load(std::memory_order_acquire);
                    });
                    prev_enc_start_ns = 0ull;
                    continue;
                } else if (impl_->in_warm_standby.exchange(false, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> slk(impl_->stats_mu);
                    impl_->stats.warm_standby = false;
                }
            }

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
            int slot_w = W, slot_vis_h = VIS_H;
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
                    slot_w                 = dview.src_w;
                    slot_vis_h             = dview.src_h;
                    cap_ts                 = dview.ts_ns;
                    exp_ns                 = dview.exp_ns;
                    t_hal_ns               = dview.t_hal_ns;
                    on_avail_mono_ns       = dview.on_avail_mono_ns;
                } else if (impl_->in_ready_slot >= 0) {
                    enc_slot_idx         = impl_->in_ready_slot;
                    impl_->in_ready_slot = -1;
                    impl_->in_enc_slot   = enc_slot_idx;
                    const auto& sl       = impl_->in_slots[size_t(enc_slot_idx)];
                    slot_w               = sl.w;
                    slot_vis_h           = sl.vis_h;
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

            // Apply hot resolution / epoch transitions cleanly on frame boundary!
            const int want_w     = (slot_w <= 1280) ? 1280 : 1920;
            const int want_vis_h = (want_w == 1280) ? 720  : 1080;
            const int want_h     = (want_w == 1280) ? 720  : 1088;
            const bool did_epoch_reset = impl_->epoch_reset_req.exchange(false, std::memory_order_acq_rel);
            if (want_w != W || want_h != H || did_epoch_reset) {
                wait_bg_recon_idle();
                if (want_w != W || want_h != H) {
                    W        = want_w;
                    VIS_H    = want_vis_h;
                    H        = want_h;
                    CW       = W / 2;
                    CH       = H / 2;
                    SB_COLS  = W / 32;
                    SB_ROWS  = H / 16;
                    TOTAL_SB = SB_COLS * SB_ROWS;
                    for (size_t s = 0; s < 5u; ++s) {
                        slots_y[s].assign(size_t(W) * H, 128u);
                        slots_cb[s].assign(size_t(CW) * CH, 128u);
                        slots_cr[s].assign(size_t(CW) * CH, 128u);
                    }
                    next_y.assign(size_t(W) * H, 128u);
                    next_cb.assign(size_t(CW) * CH, 128u);
                    next_cr.assign(size_t(CW) * CH, 128u);
                    sb_blk_nz_mask.assign(size_t(TOTAL_SB), 0x0FFFu);
                    slot_bank = ReferenceSlotBank(W, H);
                } else {
                    for (size_t s = 0; s < 5u; ++s) {
                        std::fill(slots_y[s].begin(), slots_y[s].end(), uint8_t(128u));
                        std::fill(slots_cb[s].begin(), slots_cb[s].end(), uint8_t(128u));
                        std::fill(slots_cr[s].begin(), slots_cr[s].end(), uint8_t(128u));
                    }
                    slot_bank = ReferenceSlotBank(W, H);
                }
                impl_->slot0_acked.store(false, std::memory_order_release);
                impl_->last_acked_clean_slot.store(0u, std::memory_order_release);
                impl_->pending_ack_slot.store(0u, std::memory_order_release);
                for (size_t s = 0u; s < 5u; ++s) {
                    impl_->slot_owner_fid[s].store(0u, std::memory_order_release);
                    impl_->slot_clean_acked[s].store(false, std::memory_order_release);
                }
            }

            const bool is_720p    = (W == 1280);
            const uint8_t cur_ep  = impl_->active_epoch_id.load(std::memory_order_acquire);
            const int batch_h_px  = is_720p ? 96 : kDefaultBatchHeightPx;

            const uint8_t* const cur_y  = use_direct_cam ? dview.y_ptr : impl_->in_slots[size_t(enc_slot_idx)].y.data();
            const uint8_t* const cur_cb = use_direct_cam ? dview.u_ptr : impl_->in_slots[size_t(enc_slot_idx)].cb.data();
            const uint8_t* const cur_cr = use_direct_cam ? dview.v_ptr : impl_->in_slots[size_t(enc_slot_idx)].cr.data();
            const int cur_y_stride      = use_direct_cam ? dview.y_stride : W;
            const int cur_uv_row_stride = use_direct_cam ? dview.uv_row_stride : CW;
            const int cur_uv_pix_stride = use_direct_cam ? dview.uv_pixel_stride : 1;
            const int cur_src_h         = use_direct_cam ? std::min(VIS_H, dview.src_h) : std::min(H, slot_vis_h);
            const int cur_src_ch        = std::max(1, cur_src_h / 2);

            const uint64_t t0 = mono_ns();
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

            // Compute instantaneous target kbps from Tally + Thermal Safeguard (`THERMAL_STATUS_SEVERE` >= 3 -> -30%)
            const bool tally_air = (impl_->active_tally_on_air.load(std::memory_order_acquire) != 0u);
            const bool auto_br   = impl_->auto_tally_bitrate.load(std::memory_order_relaxed);
            const uint32_t base_kbps = (tally_air || !auto_br)
                                           ? impl_->target_on_air_kbps.load(std::memory_order_relaxed)
                                           : impl_->target_preview_kbps.load(std::memory_order_relaxed);
            const int32_t therm = impl_->thermal_status.load(std::memory_order_acquire);
            const bool thermal_severe = (therm >= 3);
            const double desired_therm_scale = thermal_severe ? 0.70 : 1.00;
            smooth_thermal_scale = 0.90 * smooth_thermal_scale + 0.10 * desired_therm_scale;
            const uint32_t eff_kbps = static_cast<uint32_t>(std::max(3000.0, double(base_kbps) * smooth_thermal_scale));
            // Reduced cadence (Preview 30 fps, thermal guard 30/15 fps): keep the 60 fps per-frame budget, so the wire
            // rate falls with the frame rate; on leaving it the dt estimate snaps back to one sensor period at once.
            const uint32_t therm_level = impl_->thermal_level.load(std::memory_order_acquire);
            const bool slow_cadence = (impl_->cfg.preview_half_cadence && !tally_air) || therm_level >= 1u;
            if (!slow_cadence && prev_slow_cadence) {
                smooth_dt_s = std::clamp(double(impl_->sensor_dt_us.load(std::memory_order_relaxed)) * 1e-6,
                                         1.0 / 60.0, 0.050);
            }
            prev_slow_cadence = slow_cadence;
            const double budget_dt_s = slow_cadence ? std::min(smooth_dt_s, 1.0 / 60.0) : smooth_dt_s;
            const double target_frame_bytes = (double(eff_kbps) * 1000.0 / 8.0) * budget_dt_s;

#if defined(__ANDROID__)
            if (vk.ready) vk.submit_async_tick();
#endif
            {
                std::lock_guard<std::mutex> slk(impl_->sensor_mu);
                impl_->pre_ign.observe_completed_frame(cap_ts, std::max<int64_t>(100'000, exp_ns), int64_t(t0));
                (void)impl_->whip_gate.step_and_can_lock_anchor(impl_->last_omega_deg_s);
            }

            std::shared_ptr<std::vector<QuantizedSuperblock>> sbs_ptr;
            {
                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                sbs_ptr = std::move(impl_->recycle_sbs_ptr);
            }
            if (!sbs_ptr || sbs_ptr->size() != size_t(TOTAL_SB)) {
                sbs_ptr = std::make_shared<std::vector<QuantizedSuperblock>>(size_t(TOTAL_SB));
            }
            auto& frame_sbs = *sbs_ptr;

            const bool explicit_anchor  = impl_->force_anchor_req.exchange(false, std::memory_order_acq_rel);
            const bool need_init_anchor = explicit_anchor || (fid == 1u) ||
                                          (!impl_->slot0_acked.load(std::memory_order_acquire) && (fid % 15u == 0u));
            const bool is_anchor = need_init_anchor;
            if (is_anchor) {
                wait_bg_recon_idle(); // Ensure bg_recon_worker never races with synchronous anchor slot 0 update!
            }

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
                    do {
                        ring_slot = (ring_slot % 4u) + 1u;
                    } while (ring_slot == prev_slot || ring_slot == prev_dst_slot);
                    dst_slot = ring_slot;
                    is_ref_candidate = true;
                    pending_ack_sent_ns = t0;
                    impl_->slot_owner_fid[dst_slot].store(0u, std::memory_order_release);
                    impl_->pending_ack_slot.store(static_cast<uint8_t>(dst_slot), std::memory_order_release);
                } else {
                    do {
                        ring_slot = (ring_slot % 4u) + 1u;
                    } while (ring_slot == prev_slot || ring_slot == pend || ring_slot == prev_dst_slot);
                    dst_slot = ring_slot;
                    is_ref_candidate = false;
                    impl_->slot_owner_fid[dst_slot].store(0u, std::memory_order_release);
                }
            } else {
                impl_->slot_owner_fid[0].store(0u, std::memory_order_release);
            }
            prev_dst_slot = dst_slot;

            const int eff_y_clean = is_anchor ? -1 : int(((fid * 2u) % uint32_t(SB_ROWS)) * 16u);
            // Gate M5.2 2.4: When ON AIR and recent CS0 L2 channel is clean (>= 8 frames with 0 lost L2 SBs),
            // disable `ref_excludes_l2` (`false`) so reference bank includes full L2 detail; under Preview or loss, `true`!
            const bool clean_l2_chan = (impl_->consecutive_clean_l2_frames.load(std::memory_order_relaxed) >= 8u);
            // Thermal CRITICAL forces it even ON AIR: DropL2 is only drift-free when references never hold L2.
            const bool ref_excl_l2   = !(tally_air && clean_l2_chan) || therm_level >= 2u;

#if defined(__ANDROID__)
            int32_t* vk_res_packed = vk.ready ? static_cast<int32_t*>(vk.b_res_in.mapped) : nullptr;
#else
            int32_t* vk_res_packed = nullptr;
#endif

            const int slice_r1 = SB_ROWS / 3;
            const int slice_r2 = (2 * SB_ROWS) / 3;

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
                                const size_t ro_ref = size_t(sby * 16 + r) * size_t(W) + sbx * 32;
                                for (int c = 0; c < 32; c += 4) {
                                    const int cv = int(cur_y[ro_src + c]);
                                    sad_inter += static_cast<uint32_t>(std::abs(cv - int(ref_y[ro_ref + c])));
                                    sad_intra += static_cast<uint32_t>(std::abs(cv - 128));
                                }
                            }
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
                                    const size_t ref_off = size_t(by + r) * size_t(W) + bx;
                                    const uint8x8_t vc = vld1_u8(&cur_y[src_off]);
                                    const uint8x8_t vp = use_intra ? v128 : vld1_u8(&ref_y[ref_off]);
                                    const int16x8_t vd = vreinterpretq_s16_u16(vsubl_u8(vc, vp));
                                    vst1q_s16(reinterpret_cast<int16_t*>(&dst_p[b * 32 + r * 4]), vd);
                                }
#else
                                for (int r = 0; r < 8; ++r) {
                                    const int sy = std::min(by + r, cur_src_h - 1);
                                    const size_t src_off = size_t(sy) * size_t(cur_y_stride) + bx;
                                    const size_t ref_off = size_t(by + r) * size_t(W) + bx;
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
                                        const size_t ref_off = size_t(cy + r) * size_t(CW) + cx;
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
                                        const size_t ref_off = size_t(cy + r) * size_t(CW) + cx;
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
                        } else {
                            // Host CPU fallback path (non-Android tests)
                            for (int b = 0; b < 8; ++b) {
                                const int bx = sbx * 32 + (b & 3) * 8;
                                const int by = sby * 16 + (b >> 2) * 8;
                                int16_t res8[64]{}, coeff8[64]{};
                                for (int r = 0; r < 8; ++r) {
                                    const int sy = std::min(by + r, cur_src_h - 1);
                                    const size_t src_off = size_t(sy) * size_t(cur_y_stride) + bx;
                                    const size_t ref_off = size_t(by + r) * size_t(W) + bx;
                                    for (int c = 0; c < 8; ++c) {
                                        const int p = use_intra ? 128 : int(ref_y[ref_off + c]);
                                        res8[r * 8 + c] = static_cast<int16_t>(int(cur_y[src_off + c]) - p);
                                    }
                                }
                                forward_edct8x8(res8, coeff8, 8);
                                for (int rk = 0; rk < 64; ++rk) {
                                    qsb.q[(rk >> 2) * 32 + (rk & 3) * 8 + b] = coeff8[freq_order[size_t(rk)]];
                                }
                            }
                            for (int p = 0; p < 2; ++p) {
                                const uint8_t* sc = (p == 0) ? cur_cb : cur_cr;
                                const uint8_t* rc = (p == 0) ? ref_cb : ref_cr;
                                for (int hb = 0; hb < 2; ++hb) {
                                    const int cx = sbx * 16 + hb * 8;
                                    const int cy = sby * 8;
                                    int16_t res8[64]{}, coeff8[64]{};
                                    for (int r = 0; r < 8; ++r) {
                                        const int scy = std::min(cy + r, cur_src_ch - 1);
                                        const size_t src_row = size_t(scy) * size_t(cur_uv_row_stride);
                                        const size_t ref_off = size_t(cy + r) * size_t(CW) + cx;
                                        for (int c = 0; c < 8; ++c) {
                                            const int pv = use_intra ? 128 : int(rc[ref_off + c]);
                                            res8[r * 8 + c] = static_cast<int16_t>(int(sc[src_row + (cx + c) * cur_uv_pix_stride]) - pv);
                                        }
                                    }
                                    forward_edct8x8(res8, coeff8, 8);
                                    const int buv = p * 2 + hb;
                                    for (int rk = 0; rk < 64; ++rk) {
                                        qsb.q[(16 + (rk >> 3)) * 32 + (rk & 7) * 4 + buv] = coeff8[freq_order[size_t(rk)]];
                                    }
                                }
                            }
                        }
                    }
                }
            };

            const uint64_t t_prep0 = mono_ns();
            pool.run_3way([&](int wid) {
                const int y0 = (wid == 0) ? 0 : (wid == 1 ? slice_r1 : slice_r2);
                const int y1 = (wid == 0) ? slice_r1 : (wid == 1 ? slice_r2 : SB_ROWS);
                prep_slice(y0, y1);
            });
            const double prep_ms = double(mono_ns() - t_prep0) * 1e-6;
            double flush_ms = 0.0, vk_run_ms = 0.0;
            if (use_direct_cam) {
                {
                    std::lock_guard<std::mutex> lk(impl_->in_mu);
                    impl_->in_direct_busy = false;
                }
                impl_->in_direct_done_cv.notify_all();
            }

            const uint64_t t_gpu0 = mono_ns();
            bench::ProbeParamsHost qparams{};
#if defined(__ANDROID__)
            if (vk.ready) {
                vk.flush_buf(vk.b_res_in);
                flush_ms = double(mono_ns() - t_gpu0) * 1e-6;
                if (is_anchor) cur_delta_q4 = std::max<uint16_t>(cur_delta_q4, 160u);
                auto grid = build_delta_probe_grid_q4(cur_delta_q4);
                auto* params = static_cast<bench::ProbeParamsHost*>(vk.b_params.mapped);
                const uint32_t sub_shift = thermal_severe ? 3u : 2u;
                const uint32_t probe_w   = 31u | (sub_shift << 8u) | ((fid & 7u) << 16u);
                bench::fill_probe_params(*params, grid, probe_w, uint32_t(SB_COLS), uint32_t(SB_ROWS));
                VkCommandBuffer ep_cb = is_720p ? (thermal_severe ? vk.cmd_ep_720_q8 : vk.cmd_ep_720)
                                                : (thermal_severe ? vk.cmd_ep_1080_q8 : vk.cmd_ep_1080_q4);
                const uint64_t t_vk0 = mono_ns();
                vk.run_cmd(ep_cb);
                vk_run_ms = double(mono_ns() - t_vk0) * 1e-6;
                vk.invalidate_buf(vk.b_stg_probe);
                vk.invalidate_buf(vk.b_coeff);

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
                const double rc_corr_enc = double(impl_->rc_corr_milli[tally_air ? 1 : 0].load(std::memory_order_relaxed)) * 1e-3;
                const uint32_t target_total_bits    = static_cast<uint32_t>(
                    std::max(10000.0, target_frame_bytes * rc_corr_enc * 8.0 * 0.82));
                const uint32_t target_reliable_bits = static_cast<uint32_t>(double(target_total_bits) * 0.72);
                const auto dual = solve_frame_delta_nonref_aware_q4(
                    grid, probe_all_bits, probe_u0u1_bits, target_reliable_bits, target_total_bits, ref_excl_l2);
                cur_delta_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(dual.delta_q4, 16u, 768u));

                grid[2] = cur_delta_q4;
                bench::fill_probe_params(qparams, grid, 0u, uint32_t(SB_COLS), uint32_t(SB_ROWS));
            }
#else
            {
                (void)target_frame_bytes;
                (void)last_freq_poll_ns;
                (void)last_vk_keepwarm_ns;
                if (is_anchor) cur_delta_q4 = std::max<uint16_t>(cur_delta_q4, 96u);
                auto grid = build_delta_probe_grid_q4(cur_delta_q4);
                grid[2] = cur_delta_q4;
                bench::fill_probe_params(qparams, grid, 0u, uint32_t(SB_COLS), uint32_t(SB_ROWS));
            }
#endif
            const double gpu_ms = double(mono_ns() - t_gpu0) * 1e-6;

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
            const int max_ref_g_y  = ref_excl_l2 ? 8 : 16;
            const int max_ref_g_uv = ref_excl_l2 ? 20 : 24;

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
                                    if (g < max_ref_g_y) {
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
                                    if (g < max_ref_g_uv) {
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
                        } else {
                            // Host CPU quantization path (for non-Android unit/integration tests)
                            for (int g = 0; g < 16; ++g) {
                                const uint32_t lay = (g < 2) ? 0u : ((g < 8) ? 1u : 2u);
                                const uint16_t dq_ac = dy_lay[lay];
                                for (int k = 0; k < 32; ++k) {
                                    const int rk = g * 4 + (k >> 3);
                                    const uint16_t dq = (rk == 0) ? dy_dc_q4 : dq_ac;
                                    qsb.q[g * 32 + k] = quantize_deadzone_q4(qsb.q[g * 32 + k], dq, static_cast<uint16_t>(xi_v[lay]));
                                }
                            }
                            for (int g = 16; g < 24; ++g) {
                                const uint32_t lay = (g == 16) ? 0u : ((g < 20) ? 1u : 2u);
                                const uint16_t dq = duv_lay[lay];
                                for (int k = 0; k < 32; ++k) {
                                    qsb.q[g * 32 + k] = quantize_deadzone_q4(qsb.q[g * 32 + k], dq, static_cast<uint16_t>(xi_v[lay]));
                                }
                            }
                        }
                        sb_blk_nz_mask[size_t(idx)] = blk_nz_ref_mask;
                    }
                }
            };

            const uint64_t t_q0 = mono_ns();
            pool.run_3way([&](int wid) {
                const int y0 = (wid == 0) ? 0 : (wid == 1 ? slice_r1 : slice_r2);
                const int y1 = (wid == 0) ? slice_r1 : (wid == 1 ? slice_r2 : SB_ROWS);
                quantize_slice(y0, y1);
            });
            const double quant_ms = double(mono_ns() - t_q0) * 1e-6;

            // `encode_batch_rans4_alf` takes encoder-input flags (kAlfInFlag*), not the wire byte of `pack_alf_flags`:
            // there bit 7 means ProgramOnAir, here it means PreviewOffAir (the wire tally and the FEC tag were inverted).
            const bool drop_l2 = ref_excl_l2 &&
                                 (therm_level >= 2u ||
                                  (!tally_air && impl_->preview_l2_cut.load(std::memory_order_relaxed)));
            const uint8_t pkt_flags = static_cast<uint8_t>((is_anchor ? kAlfInFlagAnchor : 0u)
                                                         | (ref_excl_l2 ? kAlfInFlagRefExcludesL2 : 0u)
                                                         | (tally_air ? 0u : kAlfInFlagPreviewOffAir)
                                                         | (drop_l2 ? kAlfInFlagDropL2 : 0u));
            {
                Impl::EncodedFrameJob out_job{};
                out_job.frame_id      = fid;
                out_job.dst_slot      = static_cast<uint8_t>(dst_slot);
                out_job.epoch_id      = cur_ep;
                out_job.is_720p       = is_720p;
                out_job.delta_q4      = cur_delta_q4;
                out_job.eff_y_clean   = static_cast<int16_t>(eff_y_clean);
                out_job.pkt_flags     = pkt_flags;
                out_job.tally_air     = tally_air ? 1u : 0u;
                out_job.target_frame_bytes = static_cast<uint32_t>(std::clamp(target_frame_bytes, 0.0, 4.0e6));
                out_job.capture_ts_ns = static_cast<uint64_t>(cap_ts);
                out_job.sbs_ptr       = sbs_ptr;

                std::lock_guard<std::mutex> lk(impl_->tx_mu);
                impl_->tx_job     = std::move(out_job);
                impl_->tx_has_job = true;
            }
            impl_->tx_cv.notify_one();

            const int max_rk = ref_excl_l2 ? 32 : 64;
            auto run_slot_recon = [&, fid_c = fid, dst_c = dst_slot, delta_c = cur_delta_q4,
                                   eff_c = eff_y_clean, bh_c = batch_h_px, max_rk_c = max_rk,
                                   w_c = W, h_c = H, cw_c = CW, sb_cols_c = SB_COLS, sb_rows_c = SB_ROWS,
                                   dy_dc = dy_dc_q4,
                                   dy0 = dy_lay[0], dy1 = dy_lay[1], dy2 = dy_lay[2],
                                   duv0 = duv_lay[0], duv1 = duv_lay[1], duv2 = duv_lay[2],
                                   sbs_hold = sbs_ptr, nz_copy = sb_blk_nz_mask]() {
                const auto& const_sbs = *sbs_hold;
                for (int sby = 0; sby < sb_rows_c; ++sby) {
                    for (int sbx = 0; sbx < sb_cols_c; ++sbx) {
                        const int idx = sby * sb_cols_c + sbx;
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
                                    const size_t off = size_t(by + r) * size_t(w_c) + bx;
                                    if (qsb.is_intra) std::memset(&next_y[off], 128, 8u);
                                    else std::memcpy(&next_y[off], &ref_y[off], 8u);
                                }
                                continue;
                            }
                            int16_t coeff[64]{};
                            for (int rk = 0; rk < max_rk_c; ++rk) {
                                const int g = rk >> 2;
                                const int16_t qv = qsb.q[g * 32 + (rk & 3) * 8 + b];
                                if (qv != 0) {
                                    const uint16_t dq4 = (rk == 0) ? dy_dc : ((rk < 8) ? dy0 : ((rk < 32) ? dy1 : dy2));
                                    coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                }
                            }
                            int16_t res[64]{};
                            inverse_edct8x8(coeff, res, 8);
                            for (int r = 0; r < 8; ++r) {
                                const size_t off = size_t(by + r) * size_t(w_c) + bx;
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
                                        const size_t off = size_t(cy + r) * size_t(cw_c) + cx;
                                        if (qsb.is_intra) std::memset(&dst_ch[off], 128, 8u);
                                        else std::memcpy(&dst_ch[off], &rc[off], 8u);
                                    }
                                    continue;
                                }
                                int16_t coeff[64]{};
                                const int buv = p * 2 + hb;
                                for (int rk = 0; rk < max_rk_c; ++rk) {
                                    const int g = 16 + (rk >> 3);
                                    const int16_t qv = qsb.q[g * 32 + (rk & 7) * 4 + buv];
                                    if (qv != 0) {
                                        const uint16_t dq4 = (rk < 8) ? duv0 : ((rk < 32) ? duv1 : duv2);
                                        coeff[freq_order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                                    }
                                }
                                int16_t res[64]{};
                                inverse_edct8x8(coeff, res, 8);
                                for (int r = 0; r < 8; ++r) {
                                    const size_t off = size_t(cy + r) * size_t(cw_c) + cx;
                                    for (int c = 0; c < 8; ++c) {
                                        const int pred = qsb.is_intra ? 128 : int(rc[off + c]);
                                        dst_ch[off + c] = static_cast<uint8_t>(std::clamp(pred + int(res[r * 8 + c]), 0, 255));
                                    }
                                }
                            }
                        }
                    }
                }
                deblock_8x8_luma_normative(next_y.data(), w_c, h_c, w_c, delta_c, bh_c, eff_c, nullptr, 0);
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
                std::lock_guard<std::mutex> alk(impl_->ack_mu);
                impl_->slot_owner_fid[dst_c].store(fid_c, std::memory_order_release);
                if (impl_->slot_early_ack_fid[dst_c] == fid_c) {
                    impl_->apply_slot_ack_locked(static_cast<uint8_t>(dst_c));
                    ++impl_->early_acks;
                }
            };

            if (is_ref_candidate) {
                if (is_anchor) {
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
            double polled_gpu_mhz = 0.0;
            if ((t_end - last_freq_poll_ns) >= 500'000'000ULL) {
                last_freq_poll_ns = t_end;
                polled_gpu_mhz = read_sysfs_gpu_freq_mhz();
            }
#else
            const double polled_gpu_mhz = 0.0;
#endif
            const double tot_ms = double(t_end - t0) * 1e-6;
            sum_gpu_ms += gpu_ms;
            sum_tot_ms += tot_ms;

            {
                std::lock_guard<std::mutex> slk(impl_->stats_mu);
                ++impl_->stats.frames_encoded;
                const double n = double(impl_->stats.frames_encoded);
                impl_->stats.last_delta_q4          = cur_delta_q4;
                impl_->stats.avg_gpu_ms             = sum_gpu_ms / n;
                impl_->stats.avg_total_enc_ms       = sum_tot_ms / n;
                // Windowed (EMA, ~20 frames) encoder stage breakdown: CPU prep (residual/E-DCT input copy into the
                // mapped Vulkan buffer), cache flush of that buffer, Vulkan submit+wait, CPU quantization.
                auto ema = [](double& a, double v) { a = (a <= 0.0) ? v : (0.95 * a + 0.05 * v); };
                ema(impl_->stats.ema_prep_ms, prep_ms);
                ema(impl_->stats.ema_flush_ms, flush_ms);
                ema(impl_->stats.ema_vk_run_ms, vk_run_ms);
                ema(impl_->stats.ema_quant_ms, quant_ms);
                ema(impl_->stats.ema_total_ms, tot_ms);
                impl_->stats.active_width           = uint32_t(W);
                impl_->stats.active_height          = uint32_t(VIS_H);
                impl_->stats.active_epoch_id        = cur_ep;
                impl_->stats.target_kbps            = eff_kbps;
                impl_->stats.thermal_status         = static_cast<uint8_t>(therm);
                impl_->stats.warm_standby           = false;
                impl_->stats.ref_excludes_l2_active = ref_excl_l2;
                if (polled_gpu_mhz > 0.0) {
                    impl_->stats.gpu_freq_mhz = polled_gpu_mhz;
                } else if (impl_->stats.gpu_freq_mhz <= 0.0 && gpu_ms > 0.1) {
                    impl_->stats.gpu_freq_mhz = std::clamp(2200.0 / gpu_ms, 250.0, 1100.0);
                }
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

    // A phone that is already hot when the session starts must not wait for the next PowerManager status change.
    set_thermal_status(impl_->thermal_status.load(std::memory_order_acquire));
    return true;
}

void UllcAndroidLiveTransmitter::stop() {
    impl_->running.store(false, std::memory_order_release);
    impl_->in_warm_standby.store(false, std::memory_order_release);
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
            if (dt_ms >= 4.0 && dt_ms <= 100.0) {
                const double ema_us = 0.9 * double(impl_->sensor_dt_us.load(std::memory_order_relaxed)) + 100.0 * dt_ms;
                impl_->sensor_dt_us.store(static_cast<uint32_t>(ema_us + 0.5), std::memory_order_relaxed);
            }
        }
        impl_->prev_sensor_sof_ns = frame_ts_ns;
    }

    // In Warm Standby, keep Camera2 sensor stream alive and cool without touching YUV buffers!
    if (impl_->in_warm_standby.load(std::memory_order_acquire)) {
        return true;
    }

    // Gate M7 reduced cadence: skip camera frames before any copy. Target 30 fps in PreviewOffAir and at thermal SEVERE,
    // 15 fps at thermal CRITICAL; the stride follows the real sensor rate, so a 30 fps sensor is never cut to 15 in
    // Preview. The phase resets at full cadence, so the first ON AIR frame is never the skipped one.
    const uint32_t therm_level = impl_->thermal_level.load(std::memory_order_acquire);
    const bool preview_slow = impl_->cfg.preview_half_cadence &&
                              impl_->active_tally_on_air.load(std::memory_order_acquire) == 0u;
    uint32_t stride = 1u;
    if (therm_level >= 1u || preview_slow) {
        const double period_us = std::max(4000.0, double(impl_->sensor_dt_us.load(std::memory_order_relaxed)));
        const double target_fps = (therm_level >= 2u) ? 15.0 : 30.0;
        stride = static_cast<uint32_t>(std::clamp(std::lround(1e6 / (period_us * target_fps)), 1L, 8L));
    }
    impl_->cadence_stride.store(stride, std::memory_order_relaxed);
    if (stride > 1u) {
        if ((impl_->cadence_phase.fetch_add(1u, std::memory_order_relaxed) % stride) != 0u) {
            std::lock_guard<std::mutex> slk(impl_->stats_mu);
            ++impl_->stats.frames_cadence_skipped;
            return true;
        }
    } else {
        impl_->cadence_phase.store(0u, std::memory_order_relaxed);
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
    const bool want_720p = (impl_->desired_width.load(std::memory_order_acquire) <= 1280u);
    const int W     = want_720p ? 1280 : 1920;
    const int VIS_H = want_720p ? 720  : 1080;
    const int H     = want_720p ? 720  : 1088;
    const int CW    = W / 2;
    const int CH    = H / 2;
    dst_sl.w        = W;
    dst_sl.h        = H;
    dst_sl.vis_h    = VIS_H;

    if (want_720p && src_w >= 1920 && src_h >= 1080) {
        // Zero-reopen 3:2 downscale (1920x1080 -> 1280x720) so OBS 1080p <-> 720p switches in 1 frame (< 16 ms)!
        for (int dy = 0; dy < 720; ++dy) {
            const int sy = (dy * 3) >> 1;
            const uint8_t* sy0 = y_src + size_t(sy) * size_t(y_stride);
            const uint8_t* sy1 = y_src + size_t(std::min(src_h - 1, sy + 1)) * size_t(y_stride);
            uint8_t* out_y = &dst_sl.y[size_t(dy) * 1280u];
            for (int dx = 0; dx < 1280; dx += 2) {
                const int sx = dx + (dx >> 1); // 0, 3, 6, ...
                out_y[dx + 0] = static_cast<uint8_t>((uint32_t(sy0[sx + 0]) + uint32_t(sy0[sx + 1]) +
                                                      uint32_t(sy1[sx + 0]) + uint32_t(sy1[sx + 1]) + 2u) >> 2u);
                out_y[dx + 1] = static_cast<uint8_t>((uint32_t(sy0[sx + 1]) + uint32_t(sy0[sx + 2]) +
                                                      uint32_t(sy1[sx + 1]) + uint32_t(sy1[sx + 2]) + 2u) >> 2u);
            }
        }
        const int src_ch = src_h / 2;
        for (int dy = 0; dy < 360; ++dy) {
            const int sy = std::min(src_ch - 1, (dy * 3) >> 1);
            const uint8_t* su = u_src + size_t(sy) * size_t(uv_row_stride);
            const uint8_t* sv = v_src + size_t(sy) * size_t(uv_row_stride);
            uint8_t* du = &dst_sl.cb[size_t(dy) * 640u];
            uint8_t* dv = &dst_sl.cr[size_t(dy) * 640u];
            for (int dx = 0; dx < 640; ++dx) {
                const int sx = (dx * 3) >> 1;
                du[dx] = su[sx * uv_pixel_stride];
                dv[dx] = sv[sx * uv_pixel_stride];
            }
        }
    } else {
        const int copy_w  = std::min(W, src_w);
        const int copy_h  = std::min(VIS_H, src_h);
        const int copy_cw = copy_w / 2;
        const int copy_ch = copy_h / 2;

        if (y_stride == W && copy_w == W) {
            std::memcpy(dst_sl.y.data(), y_src, size_t(copy_h) * size_t(W));
        } else {
            for (int y = 0; y < copy_h; ++y) {
                std::memcpy(&dst_sl.y[size_t(y) * size_t(W)], y_src + size_t(y) * size_t(y_stride), size_t(copy_w));
            }
        }
        for (int y = copy_h; y < H; ++y) {
            std::memcpy(&dst_sl.y[size_t(y) * size_t(W)], &dst_sl.y[size_t(copy_h - 1) * size_t(W)], size_t(W));
        }

        if (uv_pixel_stride == 1) {
            for (int y = 0; y < copy_ch; ++y) {
                std::memcpy(&dst_sl.cb[size_t(y) * size_t(CW)], u_src + size_t(y) * size_t(uv_row_stride), size_t(copy_cw));
                std::memcpy(&dst_sl.cr[size_t(y) * size_t(CW)], v_src + size_t(y) * size_t(uv_row_stride), size_t(copy_cw));
            }
        } else if (uv_pixel_stride == 2) {
            for (int y = 0; y < copy_ch; ++y) {
                const uint8_t* su = u_src + size_t(y) * size_t(uv_row_stride);
                const uint8_t* sv = v_src + size_t(y) * size_t(uv_row_stride);
                uint8_t* du = &dst_sl.cb[size_t(y) * size_t(CW)];
                uint8_t* dv = &dst_sl.cr[size_t(y) * size_t(CW)];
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
                const uint8_t* su = u_src + size_t(y) * size_t(uv_row_stride);
                const uint8_t* sv = v_src + size_t(y) * size_t(uv_row_stride);
                uint8_t* du = &dst_sl.cb[size_t(y) * size_t(CW)];
                uint8_t* dv = &dst_sl.cr[size_t(y) * size_t(CW)];
                for (int x = 0; x < copy_cw; ++x) {
                    du[x] = su[x * uv_pixel_stride];
                    dv[x] = sv[x * uv_pixel_stride];
                }
            }
        }
        for (int y = copy_ch; y < CH; ++y) {
            std::memcpy(&dst_sl.cb[size_t(y) * size_t(CW)], &dst_sl.cb[size_t(copy_ch - 1) * size_t(CW)], size_t(CW));
            std::memcpy(&dst_sl.cr[size_t(y) * size_t(CW)], &dst_sl.cr[size_t(copy_ch - 1) * size_t(CW)], size_t(CW));
        }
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
        impl_->in_ready_slot   = write_slot;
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
        s.rtt_p95_ms = r[std::min(r.size() - 1u, r.size() * 95u / 100u)];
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
    // Wire breakdown window: Mbit/s per layer, repair share, intra superblock share, Preview frame share.
    double bd_mbps[4] = {0.0, 0.0, 0.0, 0.0};
    double bd_intra_pct = 0.0, bd_pvw_pct = 0.0;
    {
        std::lock_guard<std::mutex> slk(impl_->stats_mu);
        const uint64_t now = mono_ns();
        const double dt = (impl_->bd_start_ns != 0ull && now > impl_->bd_start_ns)
                              ? double(now - impl_->bd_start_ns) * 1e-9 : 0.0;
        if (dt > 0.05) {
            for (int l = 0; l < 3; ++l) bd_mbps[l] = double(impl_->bd_layer_bytes[l]) * 8.0 / (dt * 1e6);
            bd_mbps[3] = double(impl_->bd_fec_bytes) * 8.0 / (dt * 1e6);
        }
        if (impl_->bd_total_sbs) bd_intra_pct = 100.0 * double(impl_->bd_intra_sbs) / double(impl_->bd_total_sbs);
        if (impl_->bd_frames) bd_pvw_pct = 100.0 * double(impl_->bd_frames_preview) / double(impl_->bd_frames);
        for (auto& v : impl_->bd_layer_bytes) v = 0ull;
        impl_->bd_fec_bytes = impl_->bd_frames = impl_->bd_frames_preview = 0ull;
        impl_->bd_intra_sbs = impl_->bd_total_sbs = 0ull;
        impl_->bd_start_ns = now;
    }
    char buf[1280];
    std::snprintf(buf, sizeof(buf),
                  "GPU=%s(%s,%.0fMHz) %ux%u ep=%u fps=%.2f exp=%.2fms cap=%llu enc=%llu drop=%llu | "
                  "t_hal=%.2f/%.2f/%.2fms t_queue=%.2f/%.2f/%.2fms | "
                  "%.1f/%.1f Mbps(tgt=%uk) delta=%u gpu=%.2fms rans=%.2fms tot=%.2fms | "
                  "pkts=%llu fec_tx=%llu rx_healed=%u slots=%u/5 early_ack=%llu exclL2=%u therm=%u stby=%u | "
                  "C(t)=%llu(CS6:%llu) rttP50=%.2fms rttP95=%.2fms tally=%u hold=%uus | hash=%llu/%llu(drift=%llu) | "
                  "rc=%.2f/%.2f l2cut=%u | U0/U1/U2/FEC=%.1f/%.1f/%.1f/%.1f Mbps intra=%.1f%% pvw=%.0f%% cad_skip=%llu | "
                  "stage prep/flush/vk/quant/tot=%.1f/%.1f/%.1f/%.1f/%.1fms grid=%ux%u cad=1/%u thermal=L%u(sw=%llu)",
                  s.gpu_name.c_str(), s.vulkan_active ? "VK" : "CPU", s.gpu_freq_mhz,
                  unsigned(s.active_width), unsigned(s.active_height), unsigned(s.active_epoch_id),
                  s.sensor_fps, s.last_exposure_ms,
                  static_cast<unsigned long long>(s.frames_captured),
                  static_cast<unsigned long long>(s.frames_encoded),
                  static_cast<unsigned long long>(s.frames_dropped_busy),
                  s.t_hal_p50_ms, s.t_hal_p95_ms, s.t_hal_max_ms,
                  s.t_queue_p50_ms, s.t_queue_p95_ms, s.t_queue_max_ms,
                  s.inst_bitrate_mbps, s.avg_bitrate_mbps, unsigned(s.target_kbps / 1000u),
                  unsigned(s.last_delta_q4),
                  s.avg_gpu_ms, s.avg_rans_ms, s.avg_total_enc_ms,
                  static_cast<unsigned long long>(s.pkts_sent),
                  static_cast<unsigned long long>(s.fec_repair_sent),
                  unsigned(s.last_rx_fec_healed),
                  unsigned(s.clean_slot_count),
                  static_cast<unsigned long long>(impl_->early_acks.load(std::memory_order_relaxed)),
                  unsigned(s.ref_excludes_l2_active ? 1u : 0u),
                  unsigned(s.thermal_status), unsigned(s.warm_standby ? 1u : 0u),
                  static_cast<unsigned long long>(s.ctrl_cs6_rx),
                  static_cast<unsigned long long>(s.ctrl_dscp48_rx),
                  s.rtt_p50_ms, s.rtt_p95_ms, unsigned(s.last_tally_on_air), unsigned(s.last_hold_delay_us),
                  static_cast<unsigned long long>(s.hash_matches),
                  static_cast<unsigned long long>(s.hash_checks),
                  static_cast<unsigned long long>(s.hash_mismatches),
                  double(impl_->rc_corr_milli[0].load(std::memory_order_relaxed)) * 1e-3,
                  double(impl_->rc_corr_milli[1].load(std::memory_order_relaxed)) * 1e-3,
                  unsigned(impl_->preview_l2_cut.load(std::memory_order_relaxed) ? 1u : 0u),
                  bd_mbps[0], bd_mbps[1], bd_mbps[2], bd_mbps[3], bd_intra_pct, bd_pvw_pct,
                  static_cast<unsigned long long>(s.frames_cadence_skipped),
                  s.ema_prep_ms, s.ema_flush_ms, s.ema_vk_run_ms, s.ema_quant_ms, s.ema_total_ms,
                  unsigned(s.active_width / 32u), unsigned((s.active_height + 15u) / 16u),
                  unsigned(impl_->cadence_stride.load(std::memory_order_relaxed)),
                  unsigned(impl_->thermal_level.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(impl_->thermal_switches.load(std::memory_order_relaxed)));
    return buf;
}

} // namespace ullc
