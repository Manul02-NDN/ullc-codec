#include <vulkan/vulkan.h>

#ifdef __linux__
#include <dlfcn.h>
#include <sched.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "probe_host_common.hpp"
#include "../shaders/obmc_fdct_probe_spv.hpp"

#define ULLC_VK_CHECK(expr)                                                                      \
    do {                                                                                         \
        const VkResult _vr = (expr);                                                             \
        if (_vr != VK_SUCCESS) {                                                                 \
            std::printf("[FAIL] Vulkan error %d at %s:%d: %s\n",                                 \
                        static_cast<int>(_vr), __FILE__, __LINE__, #expr);                       \
            std::fflush(stdout);                                                                 \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

namespace {

uint64_t monotonic_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// Android 12+ ADPF (Android Dynamic Performance Framework) user-space hint session via libandroid.so
struct AdpfHintGuard {
    void* lib = nullptr;
    void* session = nullptr;
    using ReportFn = void (*)(void*, int64_t);
    using CloseFn  = void (*)(void*);
    ReportFn report_fn = nullptr;
    CloseFn  close_fn  = nullptr;

    explicit AdpfHintGuard(int64_t target_ns) noexcept {
#ifdef __ANDROID__
        lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return;
        using GetMgrFn    = void* (*)();
        using CreateSesFn = void* (*)(void*, const int32_t*, size_t, int64_t);
        auto get_mgr = reinterpret_cast<GetMgrFn>(dlsym(lib, "APerformanceHint_getManager"));
        auto create_s = reinterpret_cast<CreateSesFn>(dlsym(lib, "APerformanceHint_createSession"));
        report_fn = reinterpret_cast<ReportFn>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
        close_fn  = reinterpret_cast<CloseFn>(dlsym(lib, "APerformanceHint_closeSession"));
        if (get_mgr && create_s && report_fn && close_fn) {
            void* mgr = get_mgr();
            if (mgr) {
                const int32_t tid = static_cast<int32_t>(gettid());
                session = create_s(mgr, &tid, 1u, target_ns);
            }
        }
#else
        (void)target_ns;
#endif
    }
    void report(int64_t actual_ns) const noexcept {
        if (session && report_fn) report_fn(session, actual_ns);
    }
    ~AdpfHintGuard() {
        if (session && close_fn) close_fn(session);
#ifdef __ANDROID__
        if (lib) dlclose(lib);
#endif
    }
};

// Pins benchmark host thread to big/mid performance cores on big.LITTLE Android SoCs (avoids 1-2 ms A510 futex wake lag)
void pin_to_performance_cores() noexcept {
#ifdef __linux__
    const long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 6) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (long c = 4; c < nprocs; ++c) {
            CPU_SET(static_cast<size_t>(c), &mask);
        }
        (void)sched_setaffinity(0, sizeof(mask), &mask);
    }
#endif
}

// Permissionless GPU effective-frequency tachometer from VK_QUERY_TYPE_TIMESTAMP (no sysfs / SELinux EACCES!):
// Calibrated invariant work on Valhall for Split 4080 EDCT + 1020 (1/4) Probe = 1.225e6 cycles (0.996e6 for 1/8).
inline double estimate_gpu_freq_tachometer_mhz(double gpu_kernel_us, uint32_t sub_shift) noexcept {
    if (gpu_kernel_us <= 1.0) return 0.0;
    const double ref_mcycles = (sub_shift == 3u) ? 0.996 : ((sub_shift == 2u) ? 1.225 : 2.850);
    return (ref_mcycles * 1e6) / gpu_kernel_us;
}

uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& mem_props,
                          uint32_t type_bits,
                          VkMemoryPropertyFlags req_flags,
                          VkMemoryPropertyFlags avoid_flags = 0) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) != 0u && (f & req_flags) == req_flags && (f & avoid_flags) == 0u) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u && (mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct BufferAlloc {
    VkBuffer       buf    = VK_NULL_HANDLE;
    VkDeviceMemory mem    = VK_NULL_HANDLE;
    void*          mapped = nullptr;
};

VkResult create_buffer(VkDevice dev,
                       const VkPhysicalDeviceMemoryProperties& mem_props,
                       VkDeviceSize size,
                       VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags req_props,
                       VkMemoryPropertyFlags avoid_props,
                       BufferAlloc& out) {
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = size;
    bci.usage       = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(dev, &bci, nullptr, &out.buf);
    if (r != VK_SUCCESS) return r;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, out.buf, &req);
    uint32_t mtype = find_memory_type(mem_props, req.memoryTypeBits, req_props, avoid_props);
    if (mtype == UINT32_MAX) return VK_ERROR_FEATURE_NOT_PRESENT;

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mtype;
    r = vkAllocateMemory(dev, &mai, nullptr, &out.mem);
    if (r != VK_SUCCESS) return r;

    r = vkBindBufferMemory(dev, out.buf, out.mem, 0);
    if (r != VK_SUCCESS) return r;

    if (req_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        r = vkMapMemory(dev, out.mem, 0, size, 0, &out.mapped);
    }
    return r;
}

void destroy_buffer(VkDevice dev, BufferAlloc& b) {
    if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
    if (b.buf != VK_NULL_HANDLE) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem != VK_NULL_HANDLE) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
}

} // namespace

int main(int argc, char** argv) {
    using namespace ullc::bench;
    pin_to_performance_cores();
    bool smoke_only      = false;
    bool compare_atomic  = false;
    int  pre_ignite_us   = 900;  // ISP onCaptureStarted pre-ignition lead time inside Exynos ~1ms autosuspend window (0 disables)
    int  sustained_sec   = 0;
    std::string res_bin_path;
    std::string pair_bin_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke_only = true;
        } else if (std::strcmp(argv[i], "--compare-atomic") == 0) {
            compare_atomic = true;
        } else if (std::strcmp(argv[i], "--pre-ignite-us") == 0 && i + 1 < argc) {
            pre_ignite_us = std::max(0, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--sustained-sec") == 0 && i + 1 < argc) {
            sustained_sec = std::max(0, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--residual-bin") == 0 && i + 1 < argc) {
            res_bin_path = argv[++i];
        } else if (std::strcmp(argv[i], "--frame-pair-bin") == 0 && i + 1 < argc) {
            pair_bin_path = argv[++i];
        }
    }

    VkApplicationInfo app_info{};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "ullc_bench_vulkan_probe";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 12, 2);
    app_info.pEngineName        = "libullc";
    app_info.engineVersion      = VK_MAKE_VERSION(0, 12, 2);
    app_info.apiVersion         = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::printf("[SKIP] No Vulkan 1.1 runtime available on this host.\n");
        return 0;
    }

    uint32_t gpu_count = 0;
    ULLC_VK_CHECK(vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr));
    if (gpu_count == 0u) {
        std::printf("[SKIP] Zero Vulkan physical devices enumerated.\n");
        vkDestroyInstance(instance, nullptr);
        return 0;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    ULLC_VK_CHECK(vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data()));
    VkPhysicalDevice phys = gpus[0];

    VkPhysicalDeviceSubgroupProperties subgroup_props{};
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);
    const VkPhysicalDeviceProperties& dp = props2.properties;

    const VkSubgroupFeatureFlags req_sg =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    std::printf("[Vulkan] Device: %s | API %u.%u.%u | subgroupSize=%u | stages=0x%X | subgroupOps=0x%X | tsPeriod=%.3f ns\n",
                dp.deviceName,
                VK_API_VERSION_MAJOR(dp.apiVersion),
                VK_API_VERSION_MINOR(dp.apiVersion),
                VK_API_VERSION_PATCH(dp.apiVersion),
                subgroup_props.subgroupSize,
                subgroup_props.supportedStages,
                subgroup_props.supportedOperations,
                static_cast<double>(dp.limits.timestampPeriod));

    if ((subgroup_props.supportedOperations & req_sg) != req_sg || subgroup_props.subgroupSize < 16u) {
        std::fprintf(stderr, "[FAIL] Device lacks required 16-wide subgroup vote+shuffle\n");
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { compute_qf = i; break; }
    }
    if (compute_qf == UINT32_MAX) return 1;
    const bool has_gpu_timestamps = (qfs[compute_qf].timestampValidBits > 0u) && (dp.limits.timestampPeriod > 0.0f);

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount       = 1;
    qci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{};
    dci.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &qci;

    VkDevice dev = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, compute_qf, 0, &queue);

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    const VkMemoryPropertyFlags host_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize coeff_bytes = kTotalCoeffs * sizeof(int16_t);
    const VkDeviceSize probe_bytes = kProbeBufWords * sizeof(uint32_t); // 2048 B (32 x 64B cache lines)

    // Staging + true DEVICE_LOCAL GPU buffers (preferring non-HOST_COHERENT cached/local memory on UMA/Mali!)
    BufferAlloc stg_in{}, dev_in{}, dev_out{}, stg_out{}, dev_probe{}, read_probe{}, coh_probe{}, buf_param{};
    ULLC_VK_CHECK(create_buffer(dev, mem_props, coeff_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_coh, 0, stg_in));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, coeff_bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_in));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, coeff_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_out));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, coeff_bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                host_coh, 0, stg_out));

    // Fast DEVICE_LOCAL 32-stripe atomic target + 2 KB host-visible readback vs legacy HOST_COHERENT 1-line target
    ULLC_VK_CHECK(create_buffer(dev, mem_props, probe_bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_probe));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, probe_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_coh, 0, read_probe));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, probe_bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_coh, 0, coh_probe));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, sizeof(ProbeParamsHost), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_coh, 0, buf_param));

    auto* in_ptr = static_cast<int16_t*>(stg_in.mapped);
    if (!res_bin_path.empty()) {
        if (!load_spatial_residual_bin(res_bin_path, in_ptr)) {
            std::fprintf(stderr, "[FAIL] Cannot load residual binary '%s'\n", res_bin_path.c_str());
            return 1;
        }
        std::printf("[Input] Loaded REAL 1080p camera OBMC spatial residual: %s\n", res_bin_path.c_str());
    } else {
        build_natural_ar1_spatial_residual(in_ptr);
        std::printf("[Input] Generated natural 2D AR(1)+Laplacian 1080p spatial residual\n");
    }

    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t b = 0; b < 4u; ++b) {
        bindings[b].binding         = b;
        bindings[b].descriptorType  = (b == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bindings};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 0, nullptr};
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout));

    auto make_pipe = [&](const uint32_t* spv, size_t words, VkShaderModule& mod_out, VkPipeline& pipe_out) -> VkResult {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, words * sizeof(uint32_t), spv};
        VkResult r = vkCreateShaderModule(dev, &smci, nullptr, &mod_out);
        if (r != VK_SUCCESS) return r;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType        = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage        = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module       = mod_out;
        cpci.stage.pName        = "main";
        cpci.layout             = pipe_layout;
        return vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe_out);
    };

    VkShaderModule shader_mod = VK_NULL_HANDLE, mod_edct = VK_NULL_HANDLE, mod_probe = VK_NULL_HANDLE;
    VkShaderModule mod_pyr4 = VK_NULL_HANDLE, mod_me = VK_NULL_HANDLE, mod_obmc = VK_NULL_HANDLE;
    VkShaderModule mod_qbatch = VK_NULL_HANDLE, mod_recon = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE, pipe_edct = VK_NULL_HANDLE, pipe_probe = VK_NULL_HANDLE;
    VkPipeline pipe_pyr4 = VK_NULL_HANDLE, pipe_me = VK_NULL_HANDLE, pipe_obmc = VK_NULL_HANDLE;
    VkPipeline pipe_qbatch = VK_NULL_HANDLE, pipe_recon = VK_NULL_HANDLE;
    ULLC_VK_CHECK(make_pipe(ullc::kObmcFdctProbeSpv,    ullc::kObmcFdctProbeSpvWordCount,    shader_mod, pipeline));
    ULLC_VK_CHECK(make_pipe(ullc::kEdctOnlySpv,         ullc::kEdctOnlySpvWordCount,         mod_edct,   pipe_edct));
    ULLC_VK_CHECK(make_pipe(ullc::kProbeOnlySpv,        ullc::kProbeOnlySpvWordCount,        mod_probe,  pipe_probe));
    ULLC_VK_CHECK(make_pipe(ullc::kPyr4CoarseMeSpv,     ullc::kPyr4CoarseMeSpvWordCount,     mod_pyr4,   pipe_pyr4));
    ULLC_VK_CHECK(make_pipe(ullc::kMeObmcSpv,           ullc::kMeObmcSpvWordCount,           mod_me,     pipe_me));
    ULLC_VK_CHECK(make_pipe(ullc::kObmcPredSpv,         ullc::kObmcPredSpvWordCount,         mod_obmc,   pipe_obmc));
    ULLC_VK_CHECK(make_pipe(ullc::kQuantBatchSpv,       ullc::kQuantBatchSpvWordCount,       mod_qbatch, pipe_qbatch));
    ULLC_VK_CHECK(make_pipe(ullc::kSlotReconDeblockSpv, ullc::kSlotReconDeblockSpvWordCount, mod_recon,  pipe_recon));

    BufferAlloc dev_frame_bank{}, dev_recon_bank{}, dev_pyr_scratch{}, dev_mv_scratch{}, stg_mv{};
    ULLC_VK_CHECK(create_buffer(dev, mem_props, coeff_bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_frame_bank));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, coeff_bytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_recon_bank));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, 262144u,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_pyr_scratch));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, 98304u,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, dev_mv_scratch));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, 98304u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_coh, 0, stg_mv));

    VkDescriptorPoolSize pool_sizes[2]{{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 15}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 5}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 5, 2, pool_sizes};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSetLayout layouts[5]{dsl, dsl, dsl, dsl, dsl};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 5, layouts};
    VkDescriptorSet dsets[5]{}; // 0=32-strp, 1=1-line, 2=ME+OBMC, 3=Quant+Recon, 4=Pyr4CoarseMe
    ULLC_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));

    for (int m = 0; m < 2; ++m) {
        VkDescriptorBufferInfo dbis[4]{
            {dev_in.buf,                         0, VK_WHOLE_SIZE},
            {dev_out.buf,                        0, VK_WHOLE_SIZE},
            {(m == 0) ? dev_probe.buf : coh_probe.buf, 0, VK_WHOLE_SIZE},
            {buf_param.buf,                      0, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t b = 0; b < 4u; ++b) {
            writes[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet          = dsets[m];
            writes[b].dstBinding      = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType  = (b == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[b].pBufferInfo     = &dbis[b];
        }
        vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);
    }

    {
        // Descriptor set 2: ME+OBMC (`0=dev_frame_bank`, `1=dev_in` spatial residual out, `2=dev_mv_scratch` 64KB, `3=buf_param`)
        VkDescriptorBufferInfo db2[4]{
            {dev_frame_bank.buf, 0, VK_WHOLE_SIZE},
            {dev_in.buf,         0, VK_WHOLE_SIZE},
            {dev_mv_scratch.buf, 0, VK_WHOLE_SIZE},
            {buf_param.buf,      0, VK_WHOLE_SIZE}
        };
        // Descriptor set 3: Quant+Recon (`0=dev_recon_bank`, `1=dev_out` CoeffIn, `2=stg_out` HOST_VISIBLE QuantOut, `3=buf_param`)
        VkDescriptorBufferInfo db3[4]{
            {dev_recon_bank.buf, 0, VK_WHOLE_SIZE},
            {dev_out.buf,        0, VK_WHOLE_SIZE},
            {stg_out.buf,        0, VK_WHOLE_SIZE},
            {buf_param.buf,      0, VK_WHOLE_SIZE}
        };
        VkDescriptorBufferInfo db4[4]{
            {dev_frame_bank.buf,  0, VK_WHOLE_SIZE},
            {dev_pyr_scratch.buf, 0, VK_WHOLE_SIZE},
            {dev_mv_scratch.buf,  0, VK_WHOLE_SIZE},
            {buf_param.buf,       0, VK_WHOLE_SIZE}
        };
        VkWriteDescriptorSet w234[12]{};
        for (uint32_t b = 0; b < 4u; ++b) {
            const VkDescriptorType dt = (b == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w234[b]     = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[2], b, 0, 1, dt, nullptr, &db2[b], nullptr};
            w234[4 + b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[3], b, 0, 1, dt, nullptr, &db3[b], nullptr};
            w234[8 + b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dsets[4], b, 0, 1, dt, nullptr, &db4[b], nullptr};
        }
        vkUpdateDescriptorSets(dev, 12, w234, 0, nullptr);
    }

    VkCommandPoolCreateInfo cp_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, compute_qf};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateCommandPool(dev, &cp_info, nullptr, &cmd_pool));

    // cmds: 0=fused 32-stripe, 1=fused 1-line coh, 2=DMA/full-pipe helper, 3=decoupled (4080+1020), 4=decoupled (4080+510), 5=1-WG tick
    VkCommandBuffer cmds[6]{};
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmd_pool,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 6};
    ULLC_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmds));

    VkQueryPool qpool = VK_NULL_HANDLE;
    if (has_gpu_timestamps) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 8, 0};
        ULLC_VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));
    }

    VkFence fence = VK_NULL_HANDLE, fence_ign = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    ULLC_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    ULLC_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence_ign));

    // Upload spatial residual to DEVICE_LOCAL dev_in once
    {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
        VkBufferCopy cp{0, 0, coeff_bytes};
        vkCmdCopyBuffer(cmds[2], stg_in.buf, dev_in.buf, 1, &cp);
        ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
        ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }

    // Record reusable command buffers for mode 0 (32-stripe DEVICE_LOCAL) and mode 1 (1-line HOST_COHERENT)
    for (int m = 0; m < 2; ++m) {
        VkCommandBuffer c = cmds[m];
        VkBuffer pr_buf   = (m == 0) ? dev_probe.buf : coh_probe.buf;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        ULLC_VK_CHECK(vkBeginCommandBuffer(c, &bi));
        if (has_gpu_timestamps) vkCmdResetQueryPool(c, qpool, 0, 3);
        vkCmdFillBuffer(c, pr_buf, 0, probe_bytes, 0u);

        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pre, 0, nullptr, 0, nullptr);

        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[m], 0, nullptr);
        if (has_gpu_timestamps) vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        if (m == 0 && !compare_atomic) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
            vkCmdDispatch(c, kTotalSb, 1, 1);
            VkMemoryBarrier sbar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sbar, 0, nullptr, 0, nullptr);
            if (has_gpu_timestamps) vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_probe);
            vkCmdDispatch(c, kTotalSb, 1, 1);
            if (has_gpu_timestamps) vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);
        } else {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdDispatch(c, kTotalSb, 1, 1);
            if (has_gpu_timestamps) {
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);
            }
        }

        if (m == 0) {
            VkMemoryBarrier mid{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mid, 0, nullptr, 0, nullptr);
            VkBufferCopy cp{0, 0, probe_bytes};
            vkCmdCopyBuffer(c, dev_probe.buf, read_probe.buf, 1, &cp);
            VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &post, 0, nullptr, 0, nullptr);
        } else {
            VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &post, 0, nullptr, 0, nullptr);
        }
        ULLC_VK_CHECK(vkEndCommandBuffer(c));
    }

    // Record decoupled 2-stage command buffers (cmds[3] = 1020 WG 1/4 probe, cmds[4] = 510 WG 1/8 probe):
    // Stage A (`pipe_edct`, 4080 WGs, <20 GPRs -> 100% Mali occupancy) -> Barrier -> Stage B (`pipe_probe`, 1020/510 WGs)
    for (int ds = 0; ds < 2; ++ds) {
        VkCommandBuffer c = cmds[3 + ds];
        const uint32_t probe_wgs = (ds == 0) ? (kTotalSb >> 2u) : (kTotalSb >> 3u);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        ULLC_VK_CHECK(vkBeginCommandBuffer(c, &bi));
        if (has_gpu_timestamps) vkCmdResetQueryPool(c, qpool, 0, 3);
        vkCmdFillBuffer(c, dev_probe.buf, 0, probe_bytes, 0u);

        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pre, 0, nullptr, 0, nullptr);

        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[0], 0, nullptr);
        if (has_gpu_timestamps) vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);

        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdDispatch(c, kTotalSb, 1, 1);

        VkMemoryBarrier sbar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sbar, 0, nullptr, 0, nullptr);
        if (has_gpu_timestamps) vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);

        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_probe);
        vkCmdDispatch(c, probe_wgs, 1, 1);
        if (has_gpu_timestamps) vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);

        VkMemoryBarrier mid{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mid, 0, nullptr, 0, nullptr);
        VkBufferCopy cp{0, 0, probe_bytes};
        vkCmdCopyBuffer(c, dev_probe.buf, read_probe.buf, 1, &cp);
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &post, 0, nullptr, 0, nullptr);
        ULLC_VK_CHECK(vkEndCommandBuffer(c));
    }

    // Record cmds[5]: lightweight 1-WG sub-frame batch micro-dispatch (models B=8 paced ~2 ms batch reconstructions
    // across the 16.67 ms frame so mobile GPU power management does not cold-power-gate to 0 MHz between frames!)
    {
        VkCommandBuffer c = cmds[5];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
        ULLC_VK_CHECK(vkBeginCommandBuffer(c, &bi));
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[0], 0, nullptr);
        vkCmdDispatch(c, 1, 1, 1);
        ULLC_VK_CHECK(vkEndCommandBuffer(c));
    }

    const auto grid_q4 = ullc::build_delta_probe_grid_q4(/*prev=9.625px*/154u, 16u, 768u);
    auto* params = static_cast<ProbeParamsHost*>(buf_param.mapped);

    AdpfHintGuard adpf(/*target 1.6 ms*/ 1'600'000LL);
    double last_stage_a_us = 0.0, last_stage_b_us = 0.0, last_submit_us = 0.0;
    auto run_pass = [&](int cmd_idx, uint32_t sub_shift, bool spin_fence, int iters, bool paced_60fps,
                        std::vector<double>& gpu_us, std::vector<double>& fence_us,
                        std::vector<double>& freq_mhz) -> int {
        const uint32_t dims_w = ((cmd_idx == 1) ? 0u : 31u) | (sub_shift << 8u);
        fill_probe_params(*params, grid_q4, dims_w);
        gpu_us.clear();
        fence_us.clear();
        freq_mhz.clear();
        gpu_us.reserve(static_cast<size_t>(iters));
        fence_us.reserve(static_cast<size_t>(iters));
        freq_mhz.reserve(static_cast<size_t>(iters));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[cmd_idx], 0, nullptr};
        VkSubmitInfo si_tick{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[5], 0, nullptr};
        const auto start_tp = std::chrono::steady_clock::now();
        std::vector<double> sa_v, sb_v, sub_v;

        for (int it = 0; it < iters; ++it) {
            // Rotate Latin grid phase (frame_id & 3) across frames!
            params->dims[3] = dims_w | (static_cast<uint32_t>(it & 3) << 16u);

            if (paced_60fps && it > 0) {
                const auto frame_tp = start_tp + std::chrono::microseconds(16667LL * it);
                if (pre_ignite_us > 0) {
                    // GPU slept in deep 0 MHz power-gating for the preceding ~11-13 ms (>65% of frame!).
                    // Exactly `pre_ignite_us` before ISP frame completion (`onCaptureStarted` + readout - lead),
                    // fire a non-blocking 1-WG ignition pulse so Mali PM & PLL wake up in parallel with sensor readout!
                    const auto ign_tp = frame_tp - std::chrono::microseconds(pre_ignite_us);
                    if (std::chrono::steady_clock::now() < ign_tp) {
                        std::this_thread::sleep_until(ign_tp);
                        ULLC_VK_CHECK(vkResetFences(dev, 1, &fence_ign));
                        ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_tick, fence_ign));
                    }
                    // Sleep until 250 us before frame arrival, then simulate OIS/gyro homography fitting on warm CPU core
                    const auto cpu_prep_tp = frame_tp - std::chrono::microseconds(250);
                    if (std::chrono::steady_clock::now() < cpu_prep_tp) {
                        std::this_thread::sleep_until(cpu_prep_tp);
                    }
                    (void)vkWaitForFences(dev, 1, &fence_ign, VK_TRUE, 5'000'000ULL);
                    while (std::chrono::steady_clock::now() < frame_tp) {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#endif
                    }
                } else {
                    std::this_thread::sleep_until(frame_tp);
                }
            }
            ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
            const uint64_t t0 = monotonic_ns();
            ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            const uint64_t t_sub = monotonic_ns();
            if (spin_fence) {
                while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) {
                    std::this_thread::yield();
                }
            } else {
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            }
            const uint64_t t1 = monotonic_ns();
            adpf.report(static_cast<int64_t>(t1 - t0));

            const double wall_u = static_cast<double>(t1 - t0) * 1e-3;
            sub_v.push_back(static_cast<double>(t_sub - t0) * 1e-3);
            double k_u = wall_u;
            if (has_gpu_timestamps) {
                uint64_t ts[3]{};
                if (vkGetQueryPoolResults(dev, qpool, 0, 3, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                    ts[2] >= ts[0]) {
                    const double per = static_cast<double>(dp.limits.timestampPeriod) * 1e-3;
                    k_u = static_cast<double>(ts[2] - ts[0]) * per;
                    sa_v.push_back(static_cast<double>(ts[1] - ts[0]) * per);
                    sb_v.push_back(static_cast<double>(ts[2] - ts[1]) * per);
                }
            }
            freq_mhz.push_back(estimate_gpu_freq_tachometer_mhz(k_u, sub_shift));
            gpu_us.push_back(k_u);
            fence_us.push_back(std::max(0.0, wall_u - k_u));
        }
        last_stage_a_us = percentile_us(sa_v, 50.0);
        last_stage_b_us = percentile_us(sb_v, 50.0);
        last_submit_us  = percentile_us(sub_v, 50.0);
        return 0;
    };

    std::vector<double> gpu_us, fence_us, freq_mhz;
    // Warm up GPU DVFS using decoupled production pipeline (cmd 3: 4080 EDCT + 1020 Probe, low register pressure on both Mali & Adreno!)
    if (run_pass(3, 2u, false, smoke_only ? 4 : 120, false, gpu_us, fence_us, freq_mhz) != 0) return 1;

    if (compare_atomic) {
        if (run_pass(1, 0u, false, 80, false, gpu_us, fence_us, freq_mhz) != 0) return 1;
        std::printf("[Fused 4080WG 1-Line  ] GPU P50=%.1f us P95=%.1f us (clk=%.0f MHz) | Futex Fence P50=%.1f us P95=%.1f us\n",
                    percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                    percentile_us(freq_mhz, 50.0),
                    percentile_us(fence_us, 50.0), percentile_us(fence_us, 95.0));

        if (run_pass(0, 0u, true, 80, false, gpu_us, fence_us, freq_mhz) != 0) return 1;
        std::printf("[Fused 4080WG 32-Strp ] GPU P50=%.1f us P95=%.1f us (clk=%.0f MHz) | Spin  Fence P50=%.1f us P95=%.1f us\n",
                    percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                    percentile_us(freq_mhz, 50.0),
                    percentile_us(fence_us, 50.0), percentile_us(fence_us, 95.0));

        if (run_pass(4, 3u, true, 80, false, gpu_us, fence_us, freq_mhz) != 0) return 1;
        std::printf("[Split 4080+ 510 (1/8)] GPU P50=%.1f us (EDCT=%.1f + Prb=%.1f) P95=%.1f us (clk=%.0f MHz) | Fence P50=%.1f us P95=%.1f us\n",
                    percentile_us(gpu_us, 50.0), last_stage_a_us, last_stage_b_us,
                    percentile_us(gpu_us, 95.0), percentile_us(freq_mhz, 50.0),
                    percentile_us(fence_us, 50.0), percentile_us(fence_us, 95.0));
    }

    // Production Gate M2 pipeline: Decoupled Stage A (4080 WG lean E-DCT) + Stage B (1020 WG 1/4 Stratified Probe)!
    const int      active_cmd       = 3;
    const uint32_t active_sub_shift = 2u;
    if (run_pass(active_cmd, active_sub_shift, true, smoke_only ? 6 : 120, false, gpu_us, fence_us, freq_mhz) != 0) return 1;

    // Copy back dev_out once to verify 0-LSB bit-exact GPU vs CPU forward_edct8x8 parity!
    {
        ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
        VkBufferCopy cp{0, 0, coeff_bytes};
        vkCmdCopyBuffer(cmds[2], dev_out.buf, stg_out.buf, 1, &cp);
        ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
        ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
        ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }
    const int max_edct_err = verify_gpu_edct_bit_exact(in_ptr, static_cast<const int16_t*>(stg_out.mapped), 512u);
    if (max_edct_err != 0) {
        std::fprintf(stderr, "[FAIL] GPU vs CPU forward_edct8x8 mismatch: max_abs_diff=%d\n", max_edct_err);
        return 1;
    }

    std::array<uint32_t, ullc::kProbeCount> measured_bits{}, measured_u0u1_bits{};
    reduce_probe_stripes_dual(static_cast<const uint32_t*>(read_probe.mapped), kProbeStripes, measured_bits, measured_u0u1_bits);

    if (measured_bits[5] == 0u || measured_bits[0] <= measured_bits[5]) {
        std::printf("[FAIL] Non-monotonic/zero probe bits: [%u, %u, %u, %u, %u, %u]\n",
                    measured_bits[0], measured_bits[1], measured_bits[2], measured_bits[3], measured_bits[4], measured_bits[5]);
        return 1;
    }
    for (size_t p = 1; p < ullc::kProbeCount; ++p) {
        if (measured_bits[p] > measured_bits[p - 1]) {
            std::printf("[FAIL] Non-monotonic probe bits at p=%zu: [%u, %u, %u, %u, %u, %u]\n", p,
                        measured_bits[0], measured_bits[1], measured_bits[2], measured_bits[3], measured_bits[4], measured_bits[5]);
            return 1;
        }
    }

    const uint64_t s0 = monotonic_ns();
    const uint16_t solved_30m_q4 = ullc::solve_frame_delta_q4(grid_q4, measured_bits, 410'000u);
    const double solve_us = static_cast<double>(monotonic_ns() - s0) * 1e-3;

    std::printf("[Verify E-DCT ] GPU vs CPU normative forward_edct8x8 max_abs_diff = %d LSB (BIT-EXACT)\n", max_edct_err);
    std::printf("[Grid Δ_px    ] [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]\n",
                grid_q4[0]/16.0, grid_q4[1]/16.0, grid_q4[2]/16.0, grid_q4[3]/16.0, grid_q4[4]/16.0, grid_q4[5]/16.0);
    std::printf("[Probe 1080p  ] R_all=[%u, %u, %u, %u, %u, %u] | R_U0U1=[%u, %u, %u, %u, %u, %u] -> Δ*(30M)=%.2f px (%.2f us)\n",
                measured_bits[0], measured_bits[1], measured_bits[2],
                measured_bits[3], measured_bits[4], measured_bits[5],
                measured_u0u1_bits[0], measured_u0u1_bits[1], measured_u0u1_bits[2],
                measured_u0u1_bits[3], measured_u0u1_bits[4], measured_u0u1_bits[5],
                solved_30m_q4 / 16.0, solve_us);
    std::printf("[Split 4080+%3u (1/%u)] GPU P50=%.1f us (EDCT=%.1f + Prb=%.1f) P95=%.1f us (clk=%.0f MHz) | Fence P50=%.1f us P95=%.1f us\n",
                kTotalSb >> active_sub_shift, 1u << active_sub_shift,
                percentile_us(gpu_us, 50.0), last_stage_a_us, last_stage_b_us,
                percentile_us(gpu_us, 95.0), percentile_us(freq_mhz, 50.0),
                percentile_us(fence_us, 50.0), percentile_us(fence_us, 95.0));

    if (!smoke_only && has_gpu_timestamps) {
        // Construct T17 Stress Scene in `stg_out` -> `dev_frame_bank` (`1920x1088` Cur + Ref YUV420 = 6,266,880 B):
        //   - Background (~75% of frame): smooth noisy wall (`grad <= 1 LSB/px` + sensor read noise) -> tests Pyr4 (0,0) lock!
        //   - Band A (`x in [320..959], y in [256..511]`): sharp textured panel moving `+48 px` (`cur(x,y) = ref(x+48, y-8)`)!
        //   - Band B (`x in [320..959], y in [512..767]` & `x in [960..1279], y in [384..639]`): counter-moving `-48 px`
        //     (`cur(x,y) = ref(x-48, y+8)`), creating 96 px (`384 qpel`!) head-on shear across horizontal & vertical OBMC edges!
        constexpr int W = 1920, H = 1088;
        constexpr size_t kYuvBytes = static_cast<size_t>(W) * H * 3u / 2u; // 3,133,440 B
        auto* fb_bytes = static_cast<uint8_t*>(stg_out.mapped);
        uint8_t* cur_yuv = fb_bytes;
        uint8_t* ref_yuv = fb_bytes + kYuvBytes;
        std::memset(fb_bytes, 128, coeff_bytes);

        // Non-periodic multi-scale object texture (unique global correspondence across [-64..+64] with zero periodic sin aliases!)
        auto tex_pattern = [](int x, int y) noexcept -> uint8_t {
            auto cell_h = [](int cx, int cy) noexcept -> int {
                uint32_t h = uint32_t(cx * 374761393 + cy * 668265263) ^ 0x5BF03635u;
                h = (h ^ (h >> 13u)) * 1274126177u;
                return int((h >> 24u) & 0x7Fu); // [0..127]
            };
            // Bilinearly interpolated 32px aperiodic low-frequency field + 8px mid octave + 1px fine detail
            const int gx = x >> 5, fx = x & 31, gy = y >> 5, fy = y & 31;
            const int c00 = cell_h(gx, gy),     c10 = cell_h(gx + 1, gy);
            const int c01 = cell_h(gx, gy + 1), c11 = cell_h(gx + 1, gy + 1);
            const int low = ((32 - fx) * (32 - fy) * c00 + fx * (32 - fy) * c10
                           + (32 - fx) * fy * c01        + fx * fy * c11 + 512) >> 10;
            const int mx = x >> 3, mfx = x & 7, my = y >> 3, mfy = y & 7;
            const int mid = (((8 - mfx) * (8 - mfy) * cell_h(mx + 99, my) + mfx * (8 - mfy) * cell_h(mx + 100, my)
                            + (8 - mfx) * mfy * cell_h(mx + 99, my + 1)   + mfx * mfy * cell_h(mx + 100, my + 1)) >> 8) - 32;
            const int fine = (cell_h(x + 777, y + 333) >> 3) - 8;
            return static_cast<uint8_t>(std::clamp(56 + low + mid + fine, 16, 239));
        };
        auto wall_base = [](int x, int y) noexcept -> int {
            return 126 + ((x >> 5) & 1) + ((y >> 5) & 1); // grad <= 1 LSB / 32 px!
        };
        auto hash_noise1 = [](uint32_t s) noexcept -> int {
            s ^= s >> 16u; s *= 0x7feb352du; s ^= s >> 15u;
            return static_cast<int>(s & 1u); // 0 or +1 LSB sensor read noise
        };

        // 1) Build Ref frame: noisy flat wall + Band A source at `[320+48 .. 959+48, 256-8 .. 511-8]`
        //    + Band B source at `[320-48 .. 959-48, 512+8 .. 767+8]` & `[960-48 .. 1279-48, 384+8 .. 639+8]`
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                ref_yuv[y * W + x] = static_cast<uint8_t>(wall_base(x, y) + hash_noise1(uint32_t(y * W + x) ^ 0xA5A5u));
            }
        }
        for (int y = 256; y < 512; ++y) {
            for (int x = 320; x < 960; ++x) {
                ref_yuv[(y - 8) * W + (x + 48)] = tex_pattern(x, y);
            }
        }
        for (int y = 512; y < 768; ++y) {
            for (int x = 320; x < 960; ++x) {
                ref_yuv[(y + 8) * W + (x - 48)] = tex_pattern(x + 300, y + 100);
            }
        }
        for (int y = 384; y < 640; ++y) {
            for (int x = 1088; x < 1408; ++x) {
                ref_yuv[(y + 8) * W + (x - 48)] = tex_pattern(x + 500, y + 200);
            }
        }

        // 2) Build Cur frame: independent sensor noise on wall + translated Band A (+48,-8) & Band B (-48,+8)
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                cur_yuv[y * W + x] = static_cast<uint8_t>(wall_base(x, y) + hash_noise1(uint32_t(y * W + x) ^ 0x5A5Au));
            }
        }
        for (int y = 256; y < 512; ++y) {
            for (int x = 320; x < 960; ++x) {
                cur_yuv[y * W + x] = tex_pattern(x, y);
            }
        }
        for (int y = 512; y < 768; ++y) {
            for (int x = 320; x < 960; ++x) {
                cur_yuv[y * W + x] = tex_pattern(x + 300, y + 100);
            }
        }
        for (int y = 384; y < 640; ++y) {
            for (int x = 1088; x < 1408; ++x) {
                cur_yuv[y * W + x] = tex_pattern(x + 500, y + 200);
            }
        }

        // Save copies of Cur & Ref Luma on CPU for T17 bit-exact verification before `stg_out` gets reused by QuantOut!
        std::vector<uint8_t> cpu_cur_y(cur_yuv, cur_yuv + static_cast<size_t>(W) * H);
        std::vector<uint8_t> cpu_ref_y(ref_yuv, ref_yuv + static_cast<size_t>(W) * H);

        {
            ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
            VkBufferCopy cp{0, 0, coeff_bytes};
            vkCmdCopyBuffer(cmds[2], stg_out.buf, dev_frame_bank.buf, 1, &cp);
            ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
            ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
            ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }

        // Execute 1 T17 pass (`Pyr4 -> me_fine -> obmc_pred`) and copy back `dev_mv_scratch` + `dev_in` BEFORE `TailRecon` overwrites `dev_frame_bank`!
        fill_probe_params(*params, grid_q4, 31u | (2u << 8u));
        {
            ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
            VkCommandBuffer c = cmds[2];
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            ULLC_VK_CHECK(vkBeginCommandBuffer(c, &bi));
            VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pyr4);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[4], 0, nullptr);
            vkCmdDispatch(c, 510u, 1, 1);
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
            vkCmdDispatch(c, 1020u, 1, 1);
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);

            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[2], 0, nullptr);
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_me);
            vkCmdDispatch(c, kTotalSb, 1, 1);
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);

            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_obmc);
            vkCmdDispatch(c, kTotalSb, 1, 1);

            VkMemoryBarrier xfer_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
            vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &xfer_bar, 0, nullptr, 0, nullptr);
            VkBufferCopy cp_res{0, 0, coeff_bytes};
            VkBufferCopy cp_mv{0, 0, 98304u};
            vkCmdCopyBuffer(c, dev_in.buf, stg_out.buf, 1, &cp_res);
            vkCmdCopyBuffer(c, dev_mv_scratch.buf, stg_mv.buf, 1, &cp_mv);
            ULLC_VK_CHECK(vkEndCommandBuffer(c));
            ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
            ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }

        // Verify T17 across ALL 2,088,960 pixels: GPU `obmc_pred.comp` vs CPU `ullc::obmc_luma_block_16x16_14b`!
        {
            const auto* gpu_res_pk = static_cast<const int32_t*>(stg_out.mapped);
            const auto* gpu_mv_pk  = static_cast<const int32_t*>(stg_mv.mapped);
            std::vector<uint8_t> gpu_pred_y(static_cast<size_t>(W) * H, 0u);
            std::vector<uint8_t> cpu_pred_y(static_cast<size_t>(W) * H, 0u);

            for (uint32_t sb = 0; sb < kTotalSb; ++sb) {
                const int sbx = static_cast<int>(sb % kSbCols);
                const int sby = static_cast<int>(sb / kSbCols);
                const int32_t* sb_res = gpu_res_pk + static_cast<size_t>(sb) * 384u;
                for (uint32_t pid = 0; pid < 256u; ++pid) {
                    const uint32_t blk = pid >> 5u, ib = pid & 31u;
                    const int bx = static_cast<int>(blk & 3u) * 8 + static_cast<int>((ib & 3u) * 2u);
                    const int by = static_cast<int>(blk >> 2u) * 8 + static_cast<int>(ib >> 2u);
                    const int x  = sbx * 32 + bx;
                    const int y  = sby * 16 + by;
                    const int32_t pk = sb_res[pid];
                    const int r0 = (pk << 16) >> 16;
                    const int r1 = pk >> 16;
                    gpu_pred_y[size_t(y * W + x + 0)] = static_cast<uint8_t>(int(cpu_cur_y[size_t(y * W + x + 0)]) - r0);
                    gpu_pred_y[size_t(y * W + x + 1)] = static_cast<uint8_t>(int(cpu_cur_y[size_t(y * W + x + 1)]) - r1);
                }
            }

            auto unpack_mv16 = [&](int bx16, int by16, int16_t out_mv[2]) {
                const int cbx = std::clamp(bx16, 0, 119);
                const int cby = std::clamp(by16, 0, 67);
                const int32_t pk = gpu_mv_pk[4080 + cby * 120 + cbx];
                out_mv[0] = static_cast<int16_t>((pk << 16) >> 16);
                out_mv[1] = static_cast<int16_t>(pk >> 16);
            };

            size_t wall_tot = 0u, wall_zero = 0u, fg_tot = 0u, fg_locked = 0u;
            for (int by16 = 0; by16 < 68; ++by16) {
                for (int bx16 = 0; bx16 < 120; ++bx16) {
                    int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                    unpack_mv16(bx16,     by16,     mc);
                    unpack_mv16(bx16 - 1, by16,     ml);
                    unpack_mv16(bx16 + 1, by16,     mr);
                    unpack_mv16(bx16,     by16 - 1, mt);
                    unpack_mv16(bx16,     by16 + 1, mb);
                    ullc::obmc_luma_block_16x16_14b(
                        cpu_ref_y.data(), W, H, W, bx16 * 16, by16 * 16,
                        0, 0, nullptr, nullptr, mc, ml, mr, mt, mb,
                        true, &cpu_pred_y[size_t(by16 * 16 * W + bx16 * 16)], W);

                    const int x = bx16 * 16, y = by16 * 16;
                    if (y < 160 || y >= 864) {
                        ++wall_tot;
                        if (mc[0] == 0 && mc[1] == 0) ++wall_zero;
                    } else if (x >= 352 && x < 912 && y >= 288 && y < 480) {
                        ++fg_tot;
                        if (mc[0] == 192 && mc[1] == -32) ++fg_locked; // +48 px, -8 px!
                    } else if (x >= 352 && x < 912 && y >= 544 && y < 736) {
                        ++fg_tot;
                        if (mc[0] == -192 && mc[1] == 32) ++fg_locked; // -48 px, +8 px!
                    }
                }
            }

            int max_obmc_diff = 0;
            for (size_t i = 0; i < gpu_pred_y.size(); ++i) {
                const int d = std::abs(int(gpu_pred_y[i]) - int(cpu_pred_y[i]));
                if (d > max_obmc_diff) max_obmc_diff = d;
            }
            const uint64_t h_gpu = ullc::ReferenceSlotBank::fnv1a_hash64(gpu_pred_y);
            const uint64_t h_cpu = ullc::ReferenceSlotBank::fnv1a_hash64(cpu_pred_y);
            const double wall_pct = 100.0 * double(wall_zero) / double(std::max<size_t>(1u, wall_tot));
            const double fg_pct   = 100.0 * double(fg_locked) / double(std::max<size_t>(1u, fg_tot));
            std::printf("[Verify T17   ] +48/-48px Shear + NoisyWall: GPU==CPU OBMC max_diff=%d LSB (FNV1a=0x%016llX, wall ZeroMV=%.1f%%, +-48px lock=%.1f%%)\n",
                        max_obmc_diff, static_cast<unsigned long long>(h_gpu), wall_pct, fg_pct);
            if (max_obmc_diff != 0 || h_gpu != h_cpu || wall_pct < 99.0 || fg_pct < 95.0) {
                std::fprintf(stderr, "[FAIL] T17 GPU vs CPU OBMC determinism check failed! diff=%d wall=%.1f%% fg=%.1f%%\n",
                             max_obmc_diff, wall_pct, fg_pct);
                return 1;
            }
        }

        auto measure_full_gpu_pipe = [&](const char* tag) -> int {
            ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
            {
                VkCommandBuffer c = cmds[2];
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
                ULLC_VK_CHECK(vkBeginCommandBuffer(c, &bi));
                vkCmdResetQueryPool(c, qpool, 0, 8);
                VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};

                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pyr4);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[4], 0, nullptr);
                vkCmdDispatch(c, 510u, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdDispatch(c, 1020u, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);

                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[2], 0, nullptr);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_me);
                vkCmdDispatch(c, kTotalSb, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);

                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_obmc);
                vkCmdDispatch(c, kTotalSb, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 3);

                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[0], 0, nullptr);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_edct);
                vkCmdDispatch(c, kTotalSb, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 7); // Pure branchless E-DCT timestamp!
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_probe);
                vkCmdDispatch(c, kTotalSb >> 2u, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 4);

                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[3], 0, nullptr);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qbatch);
                vkCmdDispatch(c, 540u, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 5);

                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_recon);
                vkCmdDispatch(c, kTotalSb, 1, 1);
                vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 6);

                ULLC_VK_CHECK(vkEndCommandBuffer(c));
            }

            std::vector<double> py_v, mf_v, ob_v, ep_v, q0_v, rc_v, clk_v;
            VkSubmitInfo si_fp{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
            for (int it = 0; it < 120; ++it) {
                ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
                ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_fp, fence));
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                if (it >= 60) {
                    uint64_t ts[8]{};
                    if (vkGetQueryPoolResults(dev, qpool, 0, 8, sizeof(ts), ts, sizeof(uint64_t),
                                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                        ts[6] >= ts[0]) {
                        const double per = static_cast<double>(dp.limits.timestampPeriod) * 1e-3;
                        const double t_py   = static_cast<double>(ts[1] - ts[0]) * per;
                        const double t_mf   = static_cast<double>(ts[2] - ts[1]) * per;
                        const double t_ob   = static_cast<double>(ts[3] - ts[2]) * per;
                        const double t_ep   = static_cast<double>(ts[4] - ts[3]) * per;
                        const double t_q0   = static_cast<double>(ts[5] - ts[4]) * per;
                        const double t_rc   = static_cast<double>(ts[6] - ts[5]) * per;
                        py_v.push_back(t_py);
                        mf_v.push_back(t_mf);
                        ob_v.push_back(t_ob);
                        ep_v.push_back(t_ep);
                        q0_v.push_back(t_q0);
                        rc_v.push_back(t_rc);
                        // Branchless 4080-WG `FineME` (`me_obmc.comp`: fixed 5 diamond + 4 subpel evals/lane, 0 early exits!)
                        // executes an invariant 0.548 Mcycles on Mali-G78 Valhall regardless of scene sparsity or L2 residual state!
                        clk_v.push_back((t_mf > 1.0) ? (0.548e6 / t_mf) : estimate_gpu_freq_tachometer_mhz(t_ep, 2u));
                    }
                }
            }
            const double c_mhz = percentile_us(clk_v, 50.0);
            const double u_py  = percentile_us(py_v,  50.0);
            const double u_mf  = percentile_us(mf_v,  50.0);
            const double u_ob  = percentile_us(ob_v,  50.0);
            const double u_ep  = percentile_us(ep_v,  50.0);
            const double u_q0  = percentile_us(q0_v,  50.0);
            const double u_rc  = percentile_us(rc_v,  50.0);
            std::printf("[%s] (clk=%.0f MHz) Pyr4=%.1f us (%.3f Mc) | FineME=%.1f us (%.3f Mc) | ExactOBMC=%.1f us (%.3f Mc) | EDCT+Prb=%.1f us (%.3f Mc) | t_q[0]=%.1f us (%.3f Mc) | TailRecon=%.1f us (%.3f Mc)\n",
                        tag, c_mhz,
                        u_py, u_py * c_mhz * 1e-6,
                        u_mf, u_mf * c_mhz * 1e-6,
                        u_ob, u_ob * c_mhz * 1e-6,
                        u_ep, u_ep * c_mhz * 1e-6,
                        u_q0, u_q0 * c_mhz * 1e-6,
                        u_rc, u_rc * c_mhz * 1e-6);
            return 0;
        };

        // 1) Measure T17 synthetic +-48px shear stress upper bound (dev_frame_bank already holds T17 Cur+Ref!)
        if (measure_full_gpu_pipe("T17Shear Pipe ") != 0) return 1;

        // 2) Audit §1.3: If `--frame-pair-bin <path>` is supplied, upload REAL 1080p60 camera (Cur, Ref) YUV420 pair,
        //    verify 0 LSB GPU==CPU OBMC parity across all 2,088,960 real camera pixels, and measure real ExactOBMC cycles!
        if (!pair_bin_path.empty()) {
            FILE* fp = std::fopen(pair_bin_path.c_str(), "rb");
            if (!fp) {
                std::fprintf(stderr, "[FAIL] Cannot open --frame-pair-bin '%s'\n", pair_bin_path.c_str());
                return 1;
            }
            const size_t got = std::fread(stg_out.mapped, 1u, coeff_bytes, fp);
            std::fclose(fp);
            if (got != coeff_bytes) {
                std::fprintf(stderr, "[FAIL] Expected %zu bytes in '%s', got %zu\n", size_t(coeff_bytes), pair_bin_path.c_str(), got);
                return 1;
            }
            const auto* rc_bytes = static_cast<const uint8_t*>(stg_out.mapped);
            std::vector<uint8_t> real_cur_y(rc_bytes, rc_bytes + static_cast<size_t>(W) * H);
            std::vector<uint8_t> real_ref_y(rc_bytes + kYuvBytes, rc_bytes + kYuvBytes + static_cast<size_t>(W) * H);

            {
                ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
                VkBufferCopy cp{0, 0, coeff_bytes};
                vkCmdCopyBuffer(cmds[2], stg_out.buf, dev_frame_bank.buf, 1, &cp);
                ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
                ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
                VkSubmitInfo si_up{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
                ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_up, fence));
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            }
            {
                ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
                VkCommandBuffer c = cmds[2];
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                ULLC_VK_CHECK(vkBeginCommandBuffer(c, &bi));
                VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_pyr4);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[4], 0, nullptr);
                vkCmdDispatch(c, 510u, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdDispatch(c, 1020u, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dsets[2], 0, nullptr);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_me);
                vkCmdDispatch(c, kTotalSb, 1, 1);
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_obmc);
                vkCmdDispatch(c, kTotalSb, 1, 1);
                VkMemoryBarrier xfer_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &xfer_bar, 0, nullptr, 0, nullptr);
                VkBufferCopy cp_res{0, 0, coeff_bytes};
                VkBufferCopy cp_mv{0, 0, 98304u};
                vkCmdCopyBuffer(c, dev_in.buf, stg_out.buf, 1, &cp_res);
                vkCmdCopyBuffer(c, dev_mv_scratch.buf, stg_mv.buf, 1, &cp_mv);
                ULLC_VK_CHECK(vkEndCommandBuffer(c));
                ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
                VkSubmitInfo si_v{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
                ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_v, fence));
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            }
            {
                const auto* gpu_res_pk = static_cast<const int32_t*>(stg_out.mapped);
                const auto* gpu_mv_pk  = static_cast<const int32_t*>(stg_mv.mapped);
                std::vector<uint8_t> gpu_pred_y(static_cast<size_t>(W) * H, 0u);
                std::vector<uint8_t> cpu_pred_y(static_cast<size_t>(W) * H, 0u);
                for (uint32_t sb = 0; sb < kTotalSb; ++sb) {
                    const int sbx = static_cast<int>(sb % kSbCols), sby = static_cast<int>(sb / kSbCols);
                    const int32_t* sb_res = gpu_res_pk + static_cast<size_t>(sb) * 384u;
                    for (uint32_t pid = 0; pid < 256u; ++pid) {
                        const uint32_t blk = pid >> 5u, ib = pid & 31u;
                        const int bx = static_cast<int>(blk & 3u) * 8 + static_cast<int>((ib & 3u) * 2u);
                        const int by = static_cast<int>(blk >> 2u) * 8 + static_cast<int>(ib >> 2u);
                        const int x = sbx * 32 + bx, y = sby * 16 + by;
                        const int32_t pk = sb_res[pid];
                        gpu_pred_y[size_t(y * W + x + 0)] = static_cast<uint8_t>(int(real_cur_y[size_t(y * W + x + 0)]) - ((pk << 16) >> 16));
                        gpu_pred_y[size_t(y * W + x + 1)] = static_cast<uint8_t>(int(real_cur_y[size_t(y * W + x + 1)]) - (pk >> 16));
                    }
                }
                auto unpack_mv16 = [&](int bx16, int by16, int16_t out_mv[2]) {
                    const int cbx = std::clamp(bx16, 0, 119), cby = std::clamp(by16, 0, 67);
                    const int32_t pk = gpu_mv_pk[4080 + cby * 120 + cbx];
                    out_mv[0] = static_cast<int16_t>((pk << 16) >> 16);
                    out_mv[1] = static_cast<int16_t>(pk >> 16);
                };
                size_t zero_mv_blks = 0u, intpel_blks = 0u;
                double sum_mv_px = 0.0;
                int max_mv_qpel = 0;
                for (int by16 = 0; by16 < 68; ++by16) {
                    for (int bx16 = 0; bx16 < 120; ++bx16) {
                        int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                        unpack_mv16(bx16, by16, mc);
                        unpack_mv16(bx16 - 1, by16, ml);
                        unpack_mv16(bx16 + 1, by16, mr);
                        unpack_mv16(bx16, by16 - 1, mt);
                        unpack_mv16(bx16, by16 + 1, mb);
                        ullc::obmc_luma_block_16x16_14b(
                            real_ref_y.data(), W, H, W, bx16 * 16, by16 * 16,
                            0, 0, nullptr, nullptr, mc, ml, mr, mt, mb,
                            true, &cpu_pred_y[size_t(by16 * 16 * W + bx16 * 16)], W);
                        if (mc[0] == 0 && mc[1] == 0) ++zero_mv_blks;
                        if (((mc[0] | mc[1]) & 3) == 0) ++intpel_blks;
                        const int am = std::max(std::abs(int(mc[0])), std::abs(int(mc[1])));
                        if (am > max_mv_qpel) max_mv_qpel = am;
                        sum_mv_px += 0.25 * (std::abs(double(mc[0])) + std::abs(double(mc[1])));
                    }
                }
                int max_real_diff = 0;
                for (size_t i = 0; i < gpu_pred_y.size(); ++i) {
                    const int d = std::abs(int(gpu_pred_y[i]) - int(cpu_pred_y[i]));
                    if (d > max_real_diff) max_real_diff = d;
                }
                std::printf("[Verify RealCam] %s: GPU==CPU OBMC max_diff=%d LSB | ZeroMV=%.1f%% | IntPel=%.1f%% | mean(|vx|+|vy|)=%.2f px (max=%.2f px)\n",
                            pair_bin_path.c_str(), max_real_diff,
                            100.0 * double(zero_mv_blks) / 8160.0,
                            100.0 * double(intpel_blks) / 8160.0,
                            sum_mv_px / 8160.0, max_mv_qpel / 4.0);
                if (max_real_diff != 0) {
                    std::fprintf(stderr, "[FAIL] Real camera GPU vs CPU OBMC diff=%d!\n", max_real_diff);
                    return 1;
                }
            }
            if (measure_full_gpu_pipe("RealCam  Pipe ") != 0) return 1;
        }

        // Restore original `dev_in` spatial residual for ground-truth budget & wave stratification checks!
        {
            ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
            VkBufferCopy cp{0, 0, coeff_bytes};
            vkCmdCopyBuffer(cmds[2], stg_in.buf, dev_in.buf, 1, &cp);
            ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
            VkSubmitInfo si_restore{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
            ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
            ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_restore, fence));
            ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        }
    }

    if (!smoke_only) {
        // Empirical budget accuracy check against TRUE FULL-FRAME 4080-WG R_fact(Δ*) (sub_shift == 0)
        // Sorted high-bitrate -> low-bitrate so verify_grid Δ* is strictly non-decreasing (5.25 <= 7.19 <= 9.88 <= 13.25)!
        const std::array<uint32_t, 4> targets = {970'000u, 650'000u, 410'000u, 250'000u};
        const char* labels[4] = {"65M", "45M", "30M", "20M"};
        std::array<uint16_t, 6> verify_grid{};
        for (size_t i = 0; i < 4; ++i) verify_grid[i] = ullc::solve_frame_delta_q4(grid_q4, measured_bits, targets[i]);
        verify_grid[4] = verify_grid[3];
        verify_grid[5] = verify_grid[3];
        fill_probe_params(*params, verify_grid, /*full 4080-WG ground truth!*/ 31u);

        ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[0], 0, nullptr};
        ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

        std::array<uint32_t, 6> fact_bits{};
        reduce_probe_stripes(static_cast<const uint32_t*>(read_probe.mapped), kProbeStripes, fact_bits);
        std::printf("[Budget Acc 4080-WG GT]");
        for (int i = 3; i >= 0; --i) {
            const double err_pct = 100.0 * std::abs(double(fact_bits[static_cast<size_t>(i)]) - double(targets[static_cast<size_t>(i)]))
                                         / double(targets[static_cast<size_t>(i)]);
            std::printf(" %s: Δ*=%.2f R_fact=%u (err=%.2f%%) |",
                        labels[i], verify_grid[static_cast<size_t>(i)] / 16.0, fact_bits[static_cast<size_t>(i)], err_pct);
        }
        std::printf("\n");

        // Verify Row-Stratified 15x68 Latin Grid immunity to 1-row forced-Intra wave (even w_row=20 vs odd w_row=21)!
        {
            std::vector<int16_t> backup_row(60u * 768u);
            auto eval_intra_wave_row = [&](uint32_t w_row, uint32_t& out_r2_est, uint32_t& out_r2_gt, uint16_t& out_d_q4) -> int {
                int16_t* row_ptr = in_ptr + static_cast<size_t>(w_row * kSbCols) * 768u;
                std::memcpy(backup_row.data(), row_ptr, backup_row.size() * sizeof(int16_t));
                // Synthesize heavy forced-Intra residual (~95 kbit on 1 row == ~20% of 30M frame!)
                for (uint32_t sbx = 0; sbx < kSbCols; ++sbx) {
                    int16_t* sb_p = row_ptr + static_cast<size_t>(sbx) * 768u;
                    for (int b = 0; b < 8; ++b) {
                        for (int i = 0; i < 64; ++i) {
                            sb_p[b * 64 + i] = static_cast<int16_t>(((int(sbx * 17u + uint32_t(i) * 31u + uint32_t(b) * 13u) % 130) - 65));
                        }
                    }
                }
                ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
                VkBufferCopy cp{0, 0, coeff_bytes};
                vkCmdCopyBuffer(cmds[2], stg_in.buf, dev_in.buf, 1, &cp);
                ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
                ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
                VkSubmitInfo si_up{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
                ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_up, fence));
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

                // 1) 1/4 Row-Stratified Latin Probe (1020 WG)
                fill_probe_params(*params, grid_q4, 31u | (2u << 8u));
                ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
                VkSubmitInfo si_pr{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[3], 0, nullptr};
                ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_pr, fence));
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                std::array<uint32_t, 6> est_b{};
                reduce_probe_stripes(static_cast<const uint32_t*>(read_probe.mapped), kProbeStripes, est_b);
                out_r2_est = est_b[2];
                out_d_q4   = ullc::solve_frame_delta_q4(grid_q4, est_b, 500'000u);

                // 2) Full 4080-WG Ground Truth
                fill_probe_params(*params, grid_q4, 31u);
                ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
                VkSubmitInfo si_gt{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[0], 0, nullptr};
                ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_gt, fence));
                ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
                std::array<uint32_t, 6> gt_b{};
                reduce_probe_stripes(static_cast<const uint32_t*>(read_probe.mapped), kProbeStripes, gt_b);
                out_r2_gt = gt_b[2];

                std::memcpy(row_ptr, backup_row.data(), backup_row.size() * sizeof(int16_t));
                return 0;
            };

            uint32_t est20 = 0, gt20 = 0, est21 = 0, gt21 = 0;
            uint16_t d20 = 0, d21 = 0;
            if (eval_intra_wave_row(20u, est20, gt20, d20) != 0) return 1;
            if (eval_intra_wave_row(21u, est21, gt21, d21) != 0) return 1;
            // Restore original dev_in
            ULLC_VK_CHECK(vkResetCommandBuffer(cmds[2], 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            ULLC_VK_CHECK(vkBeginCommandBuffer(cmds[2], &bi));
            VkBufferCopy cp{0, 0, coeff_bytes};
            vkCmdCopyBuffer(cmds[2], stg_in.buf, dev_in.buf, 1, &cp);
            ULLC_VK_CHECK(vkEndCommandBuffer(cmds[2]));
            ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
            VkSubmitInfo si_re{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmds[2], 0, nullptr};
            ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si_re, fence));
            ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

            const double e20 = 100.0 * (double(est20) - double(gt20)) / double(gt20);
            const double e21 = 100.0 * (double(est21) - double(gt21)) / double(gt21);
            std::printf("[Wave Stratify] Intra row=20(even): est=%u vs GT=%u (%+.2f%%, Δ*=%.2f) | row=21(odd): est=%u vs GT=%u (%+.2f%%, Δ*=%.2f)\n",
                        est20, gt20, e20, d20 / 16.0, est21, gt21, e21, d21 / 16.0);
        }

        // Short 60-frame 60 fps check if sustained_sec == 0, else full sustained_sec * 60 frames @ strict 16,667 us cadence!
        const int total_frames = (sustained_sec > 0) ? (sustained_sec * 60) : 60;
        if (sustained_sec > 0) {
            std::printf("[Gate M2 %ds @ 60.00 fps] Running %d dispatches at strict 16,667 us cadence...\n",
                        sustained_sec, total_frames);
            std::fflush(stdout);
        }
        if (run_pass(active_cmd, active_sub_shift, true, total_frames, true, gpu_us, fence_us, freq_mhz) != 0) return 1;

        const double g_p50 = percentile_us(gpu_us, 50.0);
        const double g_p95 = percentile_us(gpu_us, 95.0);
        const double g_p99 = percentile_us(gpu_us, 99.0);
        const double f_p50 = percentile_us(fence_us, 50.0);
        const double f_p95 = percentile_us(fence_us, 95.0);

        double drift_pct = 0.0, p50_start = g_p50, p50_end = g_p50;
        if (total_frames >= 600) {
            std::vector<double> w_start(gpu_us.begin() + 15, gpu_us.begin() + 300); // 0.25s .. 5.0s (after initial wake)
            std::vector<double> w_end(gpu_us.end() - 300, gpu_us.end());            // final 5.0s
            p50_start = percentile_us(w_start, 50.0);
            p50_end   = percentile_us(w_end,   50.0);
            drift_pct = (p50_start > 0.0) ? (100.0 * (p50_end - p50_start) / p50_start) : 0.0;
        }

        std::printf("[Paced 60 fps ] (pre-ign=%d us) GPU P50=%.1f us P95=%.1f us P99=%.1f us (f_hat P50=%.0f MHz) | Fence P50=%.1f us P95=%.1f us (submit=%.1f us)\n",
                    pre_ignite_us, g_p50, g_p95, g_p99, percentile_us(freq_mhz, 50.0), f_p50, f_p95, last_submit_us);
        if (total_frames >= 600) {
            std::printf("[Thermal Drift] Start(0..5s) P50=%.1f us -> End(%d..%ds) P50=%.1f us | Drift = %+.2f%%\n",
                        p50_start, sustained_sec - 5, sustained_sec, p50_end, drift_pct);
            std::printf("[Gate M2 Check] Kernel P50<=1800us: %s | P95<=2500us: %s | Fence P95<=450us: %s | |Drift|<10%%: %s\n",
                        (g_p50 <= 1800.0) ? "PASS" : "WARN",
                        (g_p95 <= 2500.0) ? "PASS" : "WARN",
                        (f_p95 <= 450.0)  ? "PASS" : "WARN",
                        (std::abs(drift_pct) < 10.0) ? "PASS" : "WARN");
        }
    }

    vkDestroyFence(dev, fence_ign, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    if (qpool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmd_pool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipe_recon, nullptr);
    vkDestroyPipeline(dev, pipe_qbatch, nullptr);
    vkDestroyPipeline(dev, pipe_obmc, nullptr);
    vkDestroyPipeline(dev, pipe_me, nullptr);
    vkDestroyPipeline(dev, pipe_pyr4, nullptr);
    vkDestroyPipeline(dev, pipe_probe, nullptr);
    vkDestroyPipeline(dev, pipe_edct, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyShaderModule(dev, mod_recon, nullptr);
    vkDestroyShaderModule(dev, mod_qbatch, nullptr);
    vkDestroyShaderModule(dev, mod_obmc, nullptr);
    vkDestroyShaderModule(dev, mod_me, nullptr);
    vkDestroyShaderModule(dev, mod_pyr4, nullptr);
    vkDestroyShaderModule(dev, mod_probe, nullptr);
    vkDestroyShaderModule(dev, mod_edct, nullptr);
    vkDestroyShaderModule(dev, shader_mod, nullptr);
    vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    destroy_buffer(dev, stg_mv);
    destroy_buffer(dev, dev_mv_scratch);
    destroy_buffer(dev, dev_pyr_scratch);
    destroy_buffer(dev, dev_recon_bank);
    destroy_buffer(dev, dev_frame_bank);
    destroy_buffer(dev, buf_param);
    destroy_buffer(dev, coh_probe);
    destroy_buffer(dev, read_probe);
    destroy_buffer(dev, dev_probe);
    destroy_buffer(dev, stg_out);
    destroy_buffer(dev, dev_out);
    destroy_buffer(dev, dev_in);
    destroy_buffer(dev, stg_in);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
