#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ullc/delta_solver.hpp"
#include "ullc/types.hpp"
#include "../shaders/obmc_fdct_probe_spv.hpp"

#define ULLC_VK_CHECK(expr)                                                                      \
    do {                                                                                         \
        const VkResult _vr = (expr);                                                             \
        if (_vr != VK_SUCCESS) {                                                                 \
            std::fprintf(stderr, "[FAIL] Vulkan error %d at %s:%d: %s\n",                        \
                         static_cast<int>(_vr), __FILE__, __LINE__, #expr);                      \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

namespace {

// Matches std140 layout of `uniform ProbeParams` in bench_gpu/shaders/obmc_fdct_probe.comp 1-to-1
struct alignas(16) ProbeParamsVulkanHost {
    uint32_t dims[4];                // sb_cols, sb_rows, bit_depth, 0
    uint32_t inv_delta_y_q16[6][4];  // [p][lay], .w = DC 0.75 * d_Y
    uint32_t delta_y_q4[6][4];       // [p][lay], .w = DC 0.75 * d_Y
    uint32_t inv_delta_uv_q16[6][4]; // [p][lay] {1.35, 1.55, 1.80} * d_Y
    uint32_t delta_uv_q4[6][4];      // [p][lay]
    uint32_t xi_theta_q16[4];        // xi_L0, xi_L1, xi_L2, theta_q16 (2621u == 0.04)
    float    lambda_fdct_y[8];       // vec4[2]: [0..5] active
    float    lambda_fdct_uv[8];      // vec4[2]: [0..5] active
    uint32_t scale_hdr_q8[64];       // uvec4[16]: 64 entries >= 512u
};

uint64_t monotonic_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

double percentile_us(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(
        v.size() - 1u,
        static_cast<size_t>(std::llround((p / 100.0) * static_cast<double>(v.size() - 1u))));
    return v[idx];
}

uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& mem_props,
                          uint32_t type_bits,
                          VkMemoryPropertyFlags req_flags) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mem_props.memoryTypes[i].propertyFlags & req_flags) == req_flags) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct BufferAlloc {
    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void*          mapped = nullptr;
};

VkResult create_buffer(VkDevice dev,
                       const VkPhysicalDeviceMemoryProperties& mem_props,
                       VkDeviceSize size,
                       VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags props,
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
    uint32_t mtype = find_memory_type(mem_props, req.memoryTypeBits, props);
    if (mtype == UINT32_MAX && (props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        mtype = find_memory_type(mem_props, req.memoryTypeBits,
                                 props & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (mtype == UINT32_MAX) return VK_ERROR_FEATURE_NOT_PRESENT;

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mtype;
    r = vkAllocateMemory(dev, &mai, nullptr, &out.mem);
    if (r != VK_SUCCESS) return r;

    r = vkBindBufferMemory(dev, out.buf, out.mem, 0);
    if (r != VK_SUCCESS) return r;

    if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        r = vkMapMemory(dev, out.mem, 0, size, 0, &out.mapped);
    }
    return r;
}

void destroy_buffer(VkDevice dev, BufferAlloc& b) {
    if (b.mapped) {
        vkUnmapMemory(dev, b.mem);
        b.mapped = nullptr;
    }
    if (b.buf != VK_NULL_HANDLE) {
        vkDestroyBuffer(dev, b.buf, nullptr);
        b.buf = VK_NULL_HANDLE;
    }
    if (b.mem != VK_NULL_HANDLE) {
        vkFreeMemory(dev, b.mem, nullptr);
        b.mem = VK_NULL_HANDLE;
    }
}

} // namespace

int main(int argc, char** argv) {
    bool smoke_only = false;
    int sustained_sec = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke_only = true;
        } else if (std::strcmp(argv[i], "--sustained-sec") == 0 && i + 1 < argc) {
            sustained_sec = std::max(0, std::atoi(argv[++i]));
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
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    std::printf("[Vulkan] Device: %s | API %u.%u.%u | subgroupSize=%u | subgroupOps=0x%X | tsPeriod=%.3f ns\n",
                dp.deviceName,
                VK_API_VERSION_MAJOR(dp.apiVersion),
                VK_API_VERSION_MINOR(dp.apiVersion),
                VK_API_VERSION_PATCH(dp.apiVersion),
                subgroup_props.subgroupSize,
                subgroup_props.supportedOperations,
                static_cast<double>(dp.limits.timestampPeriod));

    if ((subgroup_props.supportedOperations & req_sg) != req_sg || subgroup_props.subgroupSize < 16u) {
        std::fprintf(stderr, "[FAIL] Device lacks required 16-wide subgroup vote+shuffle (size=%u, ops=0x%X)\n",
                     subgroup_props.subgroupSize, subgroup_props.supportedOperations);
        vkDestroyInstance(instance, nullptr);
        return 1;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_qf = i;
            break;
        }
    }
    if (compute_qf == UINT32_MAX) {
        std::fprintf(stderr, "[FAIL] No Vulkan compute queue family found.\n");
        vkDestroyInstance(instance, nullptr);
        return 1;
    }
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

    constexpr uint32_t kSbCols      = 1920u / 32u; // 60
    constexpr uint32_t kSbRows      = 1088u / 16u; // 68
    constexpr uint32_t kTotalSb     = kSbCols * kSbRows; // 4080 workgroups @ 1080p
    constexpr size_t   kTotalCoeffs = static_cast<size_t>(kTotalSb) * 768u; // 3,133,440 int16 (6.27 MB)

    const VkMemoryPropertyFlags host_coh =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    BufferAlloc buf_in{}, buf_out{}, buf_probe{}, buf_param{};
    ULLC_VK_CHECK(create_buffer(dev, mem_props, kTotalCoeffs * sizeof(int16_t),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_coh, buf_in));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, kTotalCoeffs * sizeof(int16_t),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf_out));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, 6u * sizeof(uint32_t),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                host_coh, buf_probe));
    ULLC_VK_CHECK(create_buffer(dev, mem_props, sizeof(ProbeParamsVulkanHost),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_coh, buf_param));

    // Populate identical deterministic synthetic 1080p E-DCT spectrum as bench_metal_probe.mm!
    auto* in_ptr = static_cast<int16_t*>(buf_in.mapped);
    for (size_t i = 0; i < kTotalCoeffs; ++i) {
        const uint32_t grp = static_cast<uint32_t>((i % 768u) >> 5u);
        const int32_t amp = (grp < 3u) ? 950 : ((grp < 12u) ? 260 : 85);
        const int32_t raw = static_cast<int32_t>((i * 1103515245u + 12345u) >> 16u) % (2 * amp + 1) - amp;
        in_ptr[i] = static_cast<int16_t>(raw);
    }

    const auto grid_q4 = ullc::build_delta_probe_grid_q4(192u, 16u, 768u);
    auto* params = static_cast<ProbeParamsVulkanHost*>(buf_param.mapped);
    std::memset(params, 0, sizeof(ProbeParamsVulkanHost));
    params->dims[0] = kSbCols;
    params->dims[1] = kSbRows;
    params->dims[2] = 8u;
    params->xi_theta_q16[0] = 17039u; // 0.26 in Q16
    params->xi_theta_q16[1] = 14418u; // 0.22 in Q16
    params->xi_theta_q16[2] = 12452u; // 0.19 in Q16
    params->xi_theta_q16[3] = ullc::kDefaultCentroidThetaQ16; // 2621u == 0.04

    static constexpr double kYMul[3]  = {0.85, 1.00, 1.20};
    static constexpr double kUvMul[3] = {1.35, 1.55, 1.80};
    for (size_t p = 0; p < ullc::kProbeCount; ++p) {
        const double d_real = static_cast<double>(grid_q4[p]) / 16.0;
        for (size_t lay = 0; lay < 3u; ++lay) {
            const uint32_t dy_q4  = static_cast<uint32_t>(std::max(16.0, std::round(d_real * kYMul[lay]  * 16.0)));
            const uint32_t duv_q4 = static_cast<uint32_t>(std::max(16.0, std::round(d_real * kUvMul[lay] * 16.0)));
            params->delta_y_q4[p][lay]       = dy_q4;
            params->inv_delta_y_q16[p][lay]  = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(dy_q4))));
            params->delta_uv_q4[p][lay]      = duv_q4;
            params->inv_delta_uv_q16[p][lay] = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(duv_q4))));
        }
        const uint32_t dc_q4 = static_cast<uint32_t>(std::max(16.0, std::round(d_real * 0.75 * 16.0)));
        params->delta_y_q4[p][3]      = dc_q4;
        params->inv_delta_y_q16[p][3] = static_cast<uint32_t>(std::max(1.0, std::round((65536.0 * 16.0) / static_cast<double>(dc_q4))));
        params->lambda_fdct_y[p]  = static_cast<float>(0.085 * 1024.0 * d_real * d_real);
        params->lambda_fdct_uv[p] = static_cast<float>(0.085 * 1024.0 * (1.55 * d_real) * (1.55 * d_real));
    }
    for (uint32_t s = 0; s < 64u; ++s) {
        params->scale_hdr_q8[s] = (7u << 8u);
    }

    // Descriptor set layout & pipeline
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t b = 0; b < 4u; ++b) {
        bindings[b].binding         = b;
        bindings[b].descriptorType  = (b == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 4;
    dslci.pBindings    = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPipelineLayoutCreateInfo plci{};
    plci.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts    = &dsl;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout));

    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = ullc::kObmcFdctProbeSpvWordCount * sizeof(uint32_t);
    smci.pCode    = ullc::kObmcFdctProbeSpv;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &shader_mod));

    VkComputePipelineCreateInfo cpci{};
    cpci.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType        = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage        = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module       = shader_mod;
    cpci.stage.pName        = "main";
    cpci.layout             = pipe_layout;
    VkPipeline pipeline     = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline));

    VkDescriptorPoolSize pool_sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes    = pool_sizes;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts        = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbis[4]{
        {buf_in.buf,    0, VK_WHOLE_SIZE},
        {buf_out.buf,   0, VK_WHOLE_SIZE},
        {buf_probe.buf, 0, VK_WHOLE_SIZE},
        {buf_param.buf, 0, VK_WHOLE_SIZE}
    };
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t b = 0; b < 4u; ++b) {
        writes[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet          = dset;
        writes[b].dstBinding      = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType  = (b == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo     = &dbis[b];
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

    VkCommandPoolCreateInfo cp_info{};
    cp_info.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_info.queueFamilyIndex = compute_qf;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateCommandPool(dev, &cp_info, nullptr, &cmd_pool));

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = cmd_pool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkQueryPool qpool = VK_NULL_HANDLE;
    if (has_gpu_timestamps) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        ULLC_VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    ULLC_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

    // Pre-record reusable command buffer: zero probe[6] -> barrier -> ts0 -> dispatch(4080,1,1) -> ts1 -> host barrier
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    ULLC_VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
    if (has_gpu_timestamps) {
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
    }
    vkCmdFillBuffer(cmd, buf_probe.buf, 0, 6u * sizeof(uint32_t), 0u);

    VkMemoryBarrier pre_bar{};
    pre_bar.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    pre_bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    pre_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &pre_bar, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &dset, 0, nullptr);
    if (has_gpu_timestamps) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    }
    vkCmdDispatch(cmd, kTotalSb, 1, 1);
    if (has_gpu_timestamps) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
    }

    VkMemoryBarrier post_bar{};
    post_bar.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    post_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &post_bar, 0, nullptr, 0, nullptr);
    ULLC_VK_CHECK(vkEndCommandBuffer(cmd));

    auto run_pass = [&](int iters, bool paced_60fps, std::vector<double>& gpu_us, std::vector<double>& cpu_us) -> int {
        gpu_us.clear();
        cpu_us.clear();
        gpu_us.reserve(static_cast<size_t>(iters));
        cpu_us.reserve(static_cast<size_t>(iters));

        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd;

        for (int it = 0; it < iters; ++it) {
            if (paced_60fps) {
                std::this_thread::sleep_for(std::chrono::microseconds(16667));
            }
            ULLC_VK_CHECK(vkResetFences(dev, 1, &fence));
            const uint64_t t0 = monotonic_ns();
            ULLC_VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            ULLC_VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            const uint64_t t1 = monotonic_ns();

            const double wall_us = static_cast<double>(t1 - t0) * 1e-3;
            double k_us = wall_us;
            if (has_gpu_timestamps) {
                uint64_t ts[2]{};
                if (vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                    ts[1] >= ts[0]) {
                    k_us = (static_cast<double>(ts[1] - ts[0]) * static_cast<double>(dp.limits.timestampPeriod)) * 1e-3;
                }
            }
            gpu_us.push_back(k_us);
            cpu_us.push_back(wall_us);
        }
        return 0;
    };

    std::vector<double> gpu_us, cpu_us;
    if (run_pass(smoke_only ? 2 : 30, false, gpu_us, cpu_us) != 0) return 1;
    if (run_pass(smoke_only ? 6 : 90, false, gpu_us, cpu_us) != 0) return 1;

    const auto* probe_ptr = static_cast<const uint32_t*>(buf_probe.mapped);
    std::array<uint32_t, ullc::kProbeCount> measured_bits{};
    for (size_t p = 0; p < ullc::kProbeCount; ++p) {
        measured_bits[p] = probe_ptr[p];
    }

    if (measured_bits[5] == 0u || measured_bits[0] <= measured_bits[5]) {
        std::fprintf(stderr, "[FAIL] Non-monotone or zero Vulkan probe curve: [%u, %u, %u, %u, %u, %u]\n",
                     measured_bits[0], measured_bits[1], measured_bits[2],
                     measured_bits[3], measured_bits[4], measured_bits[5]);
        return 1;
    }
    for (size_t p = 1; p < ullc::kProbeCount; ++p) {
        if (measured_bits[p] > measured_bits[p - 1]) {
            std::fprintf(stderr, "[FAIL] Vulkan probe curve increased at p=%zu (%u > %u)\n",
                         p, measured_bits[p], measured_bits[p - 1]);
            return 1;
        }
    }

    const uint64_t s0 = monotonic_ns();
    const uint16_t solved_q4 = ullc::solve_frame_delta_q4(grid_q4, measured_bits, 500'000u);
    const double solve_ns = static_cast<double>(monotonic_ns() - s0);

    std::printf("[Probe 1080p] R(Δ) bits = [%u, %u, %u, %u, %u, %u] -> Δ*=%.2f (CPU solve %.2f us)\n",
                measured_bits[0], measured_bits[1], measured_bits[2],
                measured_bits[3], measured_bits[4], measured_bits[5],
                static_cast<double>(solved_q4) / 16.0,
                solve_ns * 1e-3);
    std::printf("[Peak  4080 WG] GPU kernel P50=%.1f us P95=%.1f us | CPU submit+fence P50=%.1f us P95=%.1f us\n",
                percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                percentile_us(cpu_us, 50.0), percentile_us(cpu_us, 95.0));

    if (!smoke_only) {
        if (run_pass(60, true, gpu_us, cpu_us) != 0) return 1;
        std::printf("[Paced 60 fps ] GPU kernel P50=%.1f us P95=%.1f us | CPU submit+fence P50=%.1f us P95=%.1f us\n",
                    percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0),
                    percentile_us(cpu_us, 50.0), percentile_us(cpu_us, 95.0));
    }

    if (sustained_sec > 0) {
        const int total_frames = sustained_sec * 60;
        std::printf("[Thermal %ds @ 60 fps] Running %d paced dispatches...\n", sustained_sec, total_frames);
        if (run_pass(total_frames, true, gpu_us, cpu_us) != 0) return 1;
        std::printf("[Thermal %ds @ 60 fps] GPU kernel P50=%.1f us P95=%.1f us P99=%.1f us | CPU submit+fence P95=%.1f us\n",
                    sustained_sec,
                    percentile_us(gpu_us, 50.0), percentile_us(gpu_us, 95.0), percentile_us(gpu_us, 99.0),
                    percentile_us(cpu_us, 95.0));
    }

    vkDestroyFence(dev, fence, nullptr);
    if (qpool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmd_pool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyShaderModule(dev, shader_mod, nullptr);
    vkDestroyPipelineLayout(dev, pipe_layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    destroy_buffer(dev, buf_param);
    destroy_buffer(dev, buf_probe);
    destroy_buffer(dev, buf_out);
    destroy_buffer(dev, buf_in);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
