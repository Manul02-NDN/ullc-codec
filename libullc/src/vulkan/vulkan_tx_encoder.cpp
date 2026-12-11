#include "vulkan_tx_encoder.hpp"

#include "vulkan_tx_spv.hpp"

#include "../../../bench_gpu/host/probe_host_common.hpp"
#include "../../../bench_gpu/shaders/obmc_fdct_probe_spv.hpp"

#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan_core.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstring>

namespace ullc::vktx {

namespace {

constexpr uint32_t     kSlots         = 5u;
constexpr uint32_t     kMaxW          = 1920u;
constexpr uint32_t     kMaxH          = 1088u;
constexpr uint32_t     kMaxSb         = (kMaxW / 32u) * (kMaxH / 16u);
constexpr VkDeviceSize kMaxFrameBytes = VkDeviceSize(kMaxW) * kMaxH * 3u / 2u;
constexpr uint32_t     kLutMin        = 16u;
constexpr uint32_t     kLutMax        = 768u;
constexpr uint32_t     kStateWords    = 64u;
#if defined(__ANDROID__)
constexpr uint64_t     kFenceTimeout  = 1'000'000'000ull;  // a frame that takes 1 s means a lost device
#else
constexpr uint64_t     kFenceTimeout  = 20'000'000'000ull; // desktop test: software rasterizers are slow
#endif
constexpr uint32_t     kStorageCount  = 8u;               // storage buffers in the descriptor set

struct PushConstants {
    uint32_t width, height, sb_cols, sb_rows;
    uint32_t ref_slot, dst_slot, sb_offset, sb_count;
    int32_t  eff_y_clean, batch_height;
    uint32_t flags, target_bits, fixed_delta_q4;
    uint32_t probe_q4[6];
};
static_assert(sizeof(PushConstants) <= 128u);

PFN_vkGetInstanceProcAddr load_gipa() noexcept {
    static const PFN_vkGetInstanceProcAddr fn = []() -> PFN_vkGetInstanceProcAddr {
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("vulkan-1.dll");
        if (!h) return nullptr;
        return reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            reinterpret_cast<void*>(GetProcAddress(h, "vkGetInstanceProcAddr")));
#else
        void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) return nullptr;
        return reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vkGetInstanceProcAddr"));
#endif
    }();
    return fn;
}

#define ULLC_VK_INSTANCE_FUNCS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)

#define ULLC_VK_DEVICE_FUNCS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkQueueSubmit) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkFreeMemory) \
    X(vkBindBufferMemory) X(vkMapMemory) X(vkFlushMappedMemoryRanges) X(vkInvalidateMappedMemoryRanges) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) \
    X(vkUpdateDescriptorSets) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCmdFillBuffer) X(vkCmdCopyBuffer) \
    X(vkCreateFence) X(vkDestroyFence) X(vkResetFences) X(vkWaitForFences) X(vkGetFenceStatus) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) \
    X(vkGetQueryPoolResults)

struct InstanceApi {
    VkInstance inst = VK_NULL_HANDLE;
#define X(n) PFN_##n n = nullptr;
    ULLC_VK_INSTANCE_FUNCS(X)
#undef X
    bool create() {
        const auto gipa = load_gipa();
        if (!gipa) return false;
        const auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        if (!create_inst) return false;
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "UllcTx";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) { inst = VK_NULL_HANDLE; return false; }
#define X(n) n = reinterpret_cast<PFN_##n>(gipa(inst, #n)); if (!n) return false;
        ULLC_VK_INSTANCE_FUNCS(X)
#undef X
        return true;
    }
    std::vector<VkPhysicalDevice> devices() const {
        uint32_t n = 0u;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> all(n);
        if (n != 0u) vkEnumeratePhysicalDevices(inst, &n, all.data());
        std::vector<VkPhysicalDevice> out;
        for (VkPhysicalDevice d : all) {
            VkPhysicalDeviceProperties dp{};
            vkGetPhysicalDeviceProperties(d, &dp);
            if (dp.apiVersion >= VK_API_VERSION_1_1) out.push_back(d);
        }
        return out;
    }
    ~InstanceApi() { if (inst && vkDestroyInstance) vkDestroyInstance(inst, nullptr); }
};

struct Buf {
    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t*       mapped = nullptr;
    VkDeviceSize   size = 0;
    VkDeviceSize   alloc = 0;
    bool           coherent = true;
};

} // namespace

struct VulkanTxEncoder::Impl {
    InstanceApi api;
#define X(n) PFN_##n n = nullptr;
    ULLC_VK_DEVICE_FUNCS(X)
#undef X

    VkDevice dev = VK_NULL_HANDLE;
    VkQueue  queue = VK_NULL_HANDLE;
    uint32_t qfam = 0u;
    VkPhysicalDeviceMemoryProperties mp{};
    VkDeviceSize atom = 1u;
    double   ts_ns = 0.0;
    uint32_t sg_size = 0u;
    std::string name;
    std::atomic<bool> ok{false};

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkDescriptorPool      dpool = VK_NULL_HANDLE;
    VkCommandPool         cpool = VK_NULL_HANDLE;
    enum Pipe : size_t { kResidual, kEdct, kProbe, kSolve, kQuant, kRecon, kDeblockV, kDeblockH, kPipeCount };
    std::array<VkShaderModule, kPipeCount> mods{};
    std::array<VkPipeline, kPipeCount>     pipes{};

    Buf b_res, b_coeff, b_probe, b_slots, b_lut, b_staging;

    struct Ring {
        Buf cur, qsb, state, params, luma;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        std::array<VkCommandBuffer, 3> cb{};
        std::array<VkFence, 3> fence{};
        VkQueryPool qp = VK_NULL_HANDLE;
        std::atomic<bool> held{false};
        bool submitted = false;
        bool has_recon = false;
        uint32_t total_sb = 0u;
        uint32_t b0_sb = 0u;
        uint32_t luma_bytes = 0u;
        std::mutex inv_mu;
        bool inv_b0 = false, inv_rest = false, inv_luma = false;
    };
    std::array<Ring, kFrameRing> rings;
    int next_ring = 0;

    // One-shot helpers
    VkCommandBuffer cb_tick = VK_NULL_HANDLE, cb_util = VK_NULL_HANDLE;
    VkFence f_tick = VK_NULL_HANDLE, f_util = VK_NULL_HANDLE;
    bool tick_pending = false;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags avoid) const noexcept {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) != 0u && (f & req) == req && (f & avoid) == 0u) return i;
        }
        return UINT32_MAX;
    }

    enum class Mem { DeviceLocal, Upload, Readback };
    bool make_buf(Buf& b, VkDeviceSize size, VkBufferUsageFlags usage, Mem kind) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        if (vkCreateBuffer(dev, &bci, nullptr, &b.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        constexpr VkMemoryPropertyFlags L = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        constexpr VkMemoryPropertyFlags V = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        constexpr VkMemoryPropertyFlags C = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        constexpr VkMemoryPropertyFlags H = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        struct Try { VkMemoryPropertyFlags req, avoid; };
        std::array<Try, 3> tries{};
        if (kind == Mem::DeviceLocal)  tries = {Try{L, V}, Try{L, 0u}, Try{L, 0u}};
        else if (kind == Mem::Upload)  tries = {Try{V | C, H}, Try{V | C, 0u}, Try{V | C, 0u}};
        else                           tries = {Try{V | C | H, 0u}, Try{V | H, 0u}, Try{V | C, 0u}};
        uint32_t mt = UINT32_MAX;
        for (const auto& t : tries) {
            mt = find_mem(mr.memoryTypeBits, t.req, t.avoid);
            if (mt != UINT32_MAX) break;
        }
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &b.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS) return false;
        b.size = size;
        b.alloc = mr.size;
        b.coherent = (mp.memoryTypes[mt].propertyFlags & C) != 0u;
        if (kind != Mem::DeviceLocal) {
            void* p = nullptr;
            if (vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
            b.mapped = static_cast<uint8_t*>(p);
        }
        return true;
    }

    void free_buf(Buf& b) noexcept {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = Buf{};
    }

    void sync_range(const Buf& b, VkDeviceSize off, VkDeviceSize len, bool invalidate) noexcept {
        if (b.coherent || len == 0u) return;
        const VkDeviceSize o0 = (off / atom) * atom;
        const VkDeviceSize o1 = std::min(b.alloc, ((off + len + atom - 1u) / atom) * atom);
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = b.mem;
        r.offset = o0;
        r.size = o1 - o0;
        if (invalidate) (void)vkInvalidateMappedMemoryRanges(dev, 1, &r);
        else (void)vkFlushMappedMemoryRanges(dev, 1, &r);
    }

    bool make_pipe(Pipe id, const uint32_t* spv, size_t words) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = words * sizeof(uint32_t);
        smci.pCode = spv;
        if (vkCreateShaderModule(dev, &smci, nullptr, &mods[id]) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mods[id];
        ci.stage.pName = "main";
        ci.layout = layout;
        return vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipes[id]) == VK_SUCCESS;
    }

    bool make_fence(VkFence& f) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        return vkCreateFence(dev, &fci, nullptr, &f) == VK_SUCCESS;
    }

    bool init(uint32_t device_index) {
        if (!api.create()) return false;
        const auto devs = api.devices();
        if (device_index >= devs.size()) return false;
        const VkPhysicalDevice phys = devs[device_index];

        VkPhysicalDeviceSubgroupProperties sgp{};
        sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 dp2{};
        dp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        dp2.pNext = &sgp;
        api.vkGetPhysicalDeviceProperties2(phys, &dp2);
        const auto& lim = dp2.properties.limits;
        name    = dp2.properties.deviceName;
        sg_size = sgp.subgroupSize;
        atom    = std::max<VkDeviceSize>(1u, lim.nonCoherentAtomSize);
        if (lim.maxPerStageDescriptorStorageBuffers < kStorageCount ||
            lim.maxStorageBufferRange < kMaxFrameBytes * kSlots) return false;

        uint32_t qn = 0u;
        api.vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qn);
        api.vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qps.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < qn; ++i) {
            if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) { qfam = i; break; }
        }
        if (qfam == UINT32_MAX) return false;
        if (qps[qfam].timestampValidBits >= 32u) ts_ns = double(lim.timestampPeriod);

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (api.vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) { dev = VK_NULL_HANDLE; return false; }
#define X(n) n = reinterpret_cast<PFN_##n>(api.vkGetDeviceProcAddr(dev, #n)); if (!n) return false;
        ULLC_VK_DEVICE_FUNCS(X)
#undef X
        vkGetDeviceQueue(dev, qfam, 0, &queue);
        api.vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        constexpr VkBufferUsageFlags S   = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        constexpr VkBufferUsageFlags XFR = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const VkDeviceSize coeff_bytes = VkDeviceSize(kMaxSb) * 768u * sizeof(int16_t);
        const VkDeviceSize lut_bytes   = VkDeviceSize(kLutMax - kLutMin + 1u) * 16u * sizeof(uint32_t);
        if (!make_buf(b_res, coeff_bytes, S, Mem::DeviceLocal) ||
            !make_buf(b_coeff, coeff_bytes, S, Mem::DeviceLocal) ||
            !make_buf(b_probe, bench::kProbeBufWords * sizeof(uint32_t), S | XFR, Mem::DeviceLocal) ||
            !make_buf(b_slots, kMaxFrameBytes * kSlots, S | XFR, Mem::DeviceLocal) ||
            !make_buf(b_lut, lut_bytes, S, Mem::Upload)) return false;
        for (uint32_t d = kLutMin; d <= kLutMax; ++d) {
            const auto row = VulkanTxEncoder::lut_row(static_cast<uint16_t>(d));
            std::memcpy(b_lut.mapped + size_t(d - kLutMin) * sizeof(row), row.data(), sizeof(row));
        }

        std::array<VkDescriptorSetLayoutBinding, 9> binds{};
        for (uint32_t i = 0; i < 9u; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = (i == 3u) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = 9;
        lci.pBindings = binds.data();
        if (vkCreateDescriptorSetLayout(dev, &lci, nullptr, &dsl) != VK_SUCCESS) return false;
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout) != VK_SUCCESS) return false;
        if (!make_pipe(kResidual, kK1ResidualSpv, kK1ResidualSpvWords) ||
            !make_pipe(kEdct, kEdctOnlySpv, kEdctOnlySpvWordCount) ||
            !make_pipe(kProbe, kProbeOnlySpv, kProbeOnlySpvWordCount) ||
            !make_pipe(kSolve, kK5bSolveDeltaSpv, kK5bSolveDeltaSpvWords) ||
            !make_pipe(kQuant, kK6QuantSpv, kK6QuantSpvWords) ||
            !make_pipe(kRecon, kK7aReconSpv, kK7aReconSpvWords) ||
            !make_pipe(kDeblockV, kK7bDeblockVSpv, kK7bDeblockVSpvWords) ||
            !make_pipe(kDeblockH, kK7cDeblockHSpv, kK7cDeblockHSpvWords)) return false;

        std::array<VkDescriptorPoolSize, 2> psz{{{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kStorageCount * kFrameRing},
                                                {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFrameRing}}};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kFrameRing;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = psz.data();
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) != VK_SUCCESS) return false;
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam;
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) return false;
        auto alloc_cbs = [&](VkCommandBuffer* out, uint32_t n) {
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = cpool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = n;
            return vkAllocateCommandBuffers(dev, &ai, out) == VK_SUCCESS;
        };
        if (!alloc_cbs(&cb_tick, 1u) || !alloc_cbs(&cb_util, 1u) || !make_fence(f_tick) || !make_fence(f_util)) return false;

        for (auto& r : rings) {
            if (!make_buf(r.cur, kMaxFrameBytes, S, Mem::Upload) ||
                !make_buf(r.qsb, VkDeviceSize(kMaxSb) * sizeof(QuantizedSuperblock), S, Mem::Readback) ||
                !make_buf(r.state, kStateWords * sizeof(uint32_t), S, Mem::Upload) ||
                !make_buf(r.params, sizeof(bench::ProbeParamsHost), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Mem::Upload) ||
                !alloc_cbs(r.cb.data(), 3u)) return false;
            std::memset(r.cur.mapped, 128, size_t(r.cur.size));
            std::memset(r.qsb.mapped, 0, size_t(r.qsb.size));
            std::memset(r.state.mapped, 0, size_t(r.state.size));
            for (auto& f : r.fence) if (!make_fence(f)) return false;
            if (ts_ns > 0.0) {
                VkQueryPoolCreateInfo qpci{};
                qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qpci.queryCount = 4;
                if (vkCreateQueryPool(dev, &qpci, nullptr, &r.qp) != VK_SUCCESS) return false;
            }
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = dpool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &dsl;
            if (vkAllocateDescriptorSets(dev, &dsai, &r.ds) != VK_SUCCESS) return false;
            const std::array<VkBuffer, 9> bufs{b_res.buf, b_coeff.buf, b_probe.buf, r.params.buf, r.cur.buf,
                                               b_slots.buf, r.qsb.buf, r.state.buf, b_lut.buf};
            std::array<VkDescriptorBufferInfo, 9> dbi{};
            std::array<VkWriteDescriptorSet, 9> ws{};
            for (uint32_t i = 0; i < 9u; ++i) {
                dbi[i] = {bufs[i], 0, VK_WHOLE_SIZE};
                ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[i].dstSet = r.ds;
                ws[i].dstBinding = i;
                ws[i].descriptorCount = 1;
                ws[i].descriptorType = binds[i].descriptorType;
                ws[i].pBufferInfo = &dbi[i];
            }
            vkUpdateDescriptorSets(dev, 9, ws.data(), 0, nullptr);
        }

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cb_tick, &bi);
        PushConstants pc{};
        bind(cb_tick, rings[0], pc);
        barrier_compute(cb_tick);
        dispatch(cb_tick, kEdct, 1u, 1u);
        vkEndCommandBuffer(cb_tick);

        ok.store(true, std::memory_order_release);
        return clear_all(true);
    }

    void shutdown() noexcept {
        ok.store(false, std::memory_order_release);
        if (!dev) return;
        if (vkDeviceWaitIdle) {
            vkDeviceWaitIdle(dev);
            for (auto* b : {&b_res, &b_coeff, &b_probe, &b_slots, &b_lut, &b_staging}) free_buf(*b);
            for (auto& r : rings) {
                for (auto* b : {&r.cur, &r.qsb, &r.state, &r.params, &r.luma}) free_buf(*b);
                for (auto f : r.fence) if (f) vkDestroyFence(dev, f, nullptr);
                if (r.qp) vkDestroyQueryPool(dev, r.qp, nullptr);
            }
            if (f_tick) vkDestroyFence(dev, f_tick, nullptr);
            if (f_util) vkDestroyFence(dev, f_util, nullptr);
            if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
            if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
            for (auto p : pipes) if (p) vkDestroyPipeline(dev, p, nullptr);
            for (auto m : mods) if (m) vkDestroyShaderModule(dev, m, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        dev = VK_NULL_HANDLE;
    }

    // ---- recording helpers
    void push(VkCommandBuffer cb, const PushConstants& pc) {
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    }
    void bind(VkCommandBuffer cb, const Ring& r, const PushConstants& pc) {
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &r.ds, 0, nullptr);
        push(cb, pc);
    }
    void dispatch(VkCommandBuffer cb, Pipe p, uint32_t x, uint32_t y) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[p]);
        vkCmdDispatch(cb, x, y, 1u);
    }
    void barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst, VkAccessFlags da) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da};
        vkCmdPipelineBarrier(cb, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
    }
    static constexpr VkAccessFlags kRW = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    void barrier_compute(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kRW);
    }
    void barrier_host_and_compute(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, kRW | VK_ACCESS_HOST_READ_BIT);
    }
    void begin(VkCommandBuffer cb) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
    }
    void stamp(VkCommandBuffer cb, const Ring& r, uint32_t i) {
        if (r.qp) vkCmdWriteTimestamp(cb, (i == 0u) ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                                    : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, r.qp, i);
    }
    bool queue_submit(VkCommandBuffer cb, VkFence f) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if (vkQueueSubmit(queue, 1, &si, f) == VK_SUCCESS) return true;
        ok.store(false, std::memory_order_release);
        return false;
    }
    bool wait_fence(VkFence f) noexcept {
        if (vkWaitForFences(dev, 1, &f, VK_TRUE, kFenceTimeout) == VK_SUCCESS) return true;
        ok.store(false, std::memory_order_release);
        return false;
    }
    template <typename Fn> bool run_util(Fn&& record) {
        if (!ok.load(std::memory_order_acquire)) return false;
        begin(cb_util);
        barrier(cb_util, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        record(cb_util);
        barrier(cb_util, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, kRW | VK_ACCESS_HOST_READ_BIT);
        vkEndCommandBuffer(cb_util);
        vkResetFences(dev, 1, &f_util);
        return queue_submit(cb_util, f_util) && wait_fence(f_util);
    }
    bool clear_all(bool probe) {
        return run_util([&](VkCommandBuffer cb) {
            vkCmdFillBuffer(cb, b_slots.buf, 0, VK_WHOLE_SIZE, 0x80808080u);
            if (probe) vkCmdFillBuffer(cb, b_probe.buf, 0, VK_WHOLE_SIZE, 0u);
        });
    }
};

VulkanTxEncoder::VulkanTxEncoder() : impl_(std::make_unique<Impl>()) {}
VulkanTxEncoder::~VulkanTxEncoder() { impl_->shutdown(); }

uint32_t VulkanTxEncoder::device_count() {
    InstanceApi api;
    return api.create() ? static_cast<uint32_t>(api.devices().size()) : 0u;
}

bool VulkanTxEncoder::init(uint32_t device_index) {
    if (impl_->init(device_index)) return true;
    impl_->shutdown();
    return false;
}

bool VulkanTxEncoder::ready() const noexcept { return impl_->ok.load(std::memory_order_acquire); }
const std::string& VulkanTxEncoder::gpu_name() const noexcept { return impl_->name; }
uint32_t VulkanTxEncoder::subgroup_size() const noexcept { return impl_->sg_size; }

int VulkanTxEncoder::acquire() noexcept {
    for (int k = 0; k < kFrameRing; ++k) {
        const int i = (impl_->next_ring + k) % kFrameRing;
        auto& r = impl_->rings[size_t(i)];
        if (r.held.load(std::memory_order_acquire)) continue;
        if (r.submitted) {
            if (!impl_->wait_fence(r.fence[r.has_recon ? 2u : 1u])) return -1;
        }
        r.held.store(true, std::memory_order_release);
        impl_->next_ring = (i + 1) % kFrameRing;
        return i;
    }
    return -1;
}

void VulkanTxEncoder::release(int ring) noexcept {
    impl_->rings[size_t(ring)].held.store(false, std::memory_order_release);
}

uint8_t* VulkanTxEncoder::input_planes(int ring) noexcept { return impl_->rings[size_t(ring)].cur.mapped; }

QuantizedSuperblock* VulkanTxEncoder::host_superblocks(int ring) noexcept {
    return reinterpret_cast<QuantizedSuperblock*>(impl_->rings[size_t(ring)].qsb.mapped);
}

std::array<uint32_t, 16> VulkanTxEncoder::lut_row(uint16_t delta_q4) {
    // The rANS / rank tables of fill_probe_params do not depend on delta; only the step words are used here.
    thread_local bench::ProbeParamsHost pp{};
    std::array<uint16_t, kProbeCount> grid{};
    grid.fill(delta_q4);
    bench::fill_probe_params(pp, grid, 0u);
    const uint16_t base = static_cast<uint16_t>(std::clamp<uint32_t>(uint32_t(delta_q4) * 32u, 1u, 65535u));
    return {pp.inv_delta_y_q16[2][0], pp.inv_delta_y_q16[2][1], pp.inv_delta_y_q16[2][2], pp.inv_delta_y_q16[2][3],
            pp.inv_delta_uv_q16[2][0], pp.inv_delta_uv_q16[2][1], pp.inv_delta_uv_q16[2][2], delta_q4,
            scale_step_q4(base, kDcStepScaleQ8),
            scale_step_q4(base, kLumaLayerScaleQ8[0]), scale_step_q4(base, kLumaLayerScaleQ8[1]),
            scale_step_q4(base, kLumaLayerScaleQ8[2]),
            scale_step_q4(base, kChromaLayerScaleQ8[0]), scale_step_q4(base, kChromaLayerScaleQ8[1]),
            scale_step_q4(base, kChromaLayerScaleQ8[2]), 0u};
}

bool VulkanTxEncoder::submit(int ring, const FrameParams& p) {
    Impl& m = *impl_;
    if (!ready()) return false;
    const uint32_t cols = p.width / 32u, rows = p.height / 16u, total = cols * rows;
    if (p.width == 0u || p.height == 0u || p.width > kMaxW || p.height > kMaxH || (p.width & 31u) != 0u ||
        (p.height & 15u) != 0u || p.ref_slot >= kSlots || p.dst_slot >= kSlots) return false;
    auto& r = m.rings[size_t(ring)];

    auto* params = reinterpret_cast<bench::ProbeParamsHost*>(r.params.mapped);
    bench::ProbeParamsHost pp{};
    bench::fill_probe_params(pp, p.probe_grid_q4, 31u | (p.probe_sub_shift << 8u) | ((p.frame_phase & 7u) << 16u), cols, rows);
    std::memcpy(params, &pp, sizeof(pp));

    PushConstants pc{};
    pc.width = p.width;
    pc.height = p.height;
    pc.sb_cols = cols;
    pc.sb_rows = rows;
    pc.ref_slot = p.ref_slot;
    pc.dst_slot = p.dst_slot;
    pc.eff_y_clean = p.eff_y_clean;
    pc.batch_height = p.batch_height_px;
    pc.flags = (p.is_anchor ? 1u : 0u) | (p.ref_excludes_l2 ? 2u : 0u);
    pc.target_bits = (p.ref_excludes_l2 && p.target_reliable_bits > 0u) ? p.target_reliable_bits : p.target_total_bits;
    pc.fixed_delta_q4 = p.fixed_delta_q4;
    for (size_t i = 0; i < kProbeCount; ++i) pc.probe_q4[i] = p.probe_grid_q4[i];

    const uint32_t b0 = std::min(total, cols * uint32_t(std::max(16, p.batch_height_px) / 16));
    const bool recon = p.reconstruct || p.recon_only;
    if (p.read_back_slot_y && recon && !r.luma.buf &&
        !m.make_buf(r.luma, VkDeviceSize(kMaxW) * kMaxH, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Impl::Mem::Readback)) return false;
    r.luma_bytes = (p.read_back_slot_y && recon) ? p.width * p.height : 0u;
    r.total_sb = total;
    r.b0_sb = b0;
    r.has_recon = recon;
    r.inv_b0 = r.inv_rest = r.inv_luma = false;
    if (p.recon_only) m.sync_range(r.qsb, 0, VkDeviceSize(total) * sizeof(QuantizedSuperblock), false);

    // CB_A
    VkCommandBuffer a = r.cb[0];
    m.begin(a);
    if (r.qp) m.vkCmdResetQueryPool(a, r.qp, 0, 4);
    m.barrier_compute(a); // previous frame (slots, probe, coefficient scratch) and the keep-warm tick
    m.stamp(a, r, 0u);
    m.bind(a, r, pc);
    if (!p.recon_only) {
        m.dispatch(a, Impl::kResidual, total, 1u);
        m.barrier_compute(a);
        m.dispatch(a, Impl::kEdct, total, 1u);
        m.barrier_compute(a);
        m.dispatch(a, Impl::kProbe, total >> p.probe_sub_shift, 1u);
        m.barrier_compute(a);
    }
    m.dispatch(a, Impl::kSolve, 1u, 1u);
    if (!p.recon_only) {
        m.barrier_compute(a);
        pc.sb_offset = 0u;
        pc.sb_count = b0;
        m.push(a, pc);
        m.dispatch(a, Impl::kQuant, b0, 1u);
    }
    m.barrier_host_and_compute(a);
    m.stamp(a, r, 1u);
    m.vkEndCommandBuffer(a);

    // CB_B
    VkCommandBuffer b = r.cb[1];
    m.begin(b);
    if (!p.recon_only && b0 < total) {
        pc.sb_offset = b0;
        pc.sb_count = total - b0;
        m.bind(b, r, pc);
        m.dispatch(b, Impl::kQuant, total - b0, 1u);
        m.barrier_host_and_compute(b);
    }
    m.stamp(b, r, 2u);
    m.vkEndCommandBuffer(b);

    // CB_C
    VkCommandBuffer c = r.cb[2];
    if (recon) {
        m.begin(c);
        m.bind(c, r, pc);
        m.dispatch(c, Impl::kRecon, total, 1u);
        m.barrier_compute(c);
        m.dispatch(c, Impl::kDeblockV, (p.width / 8u + 7u) / 8u, p.height / 8u);
        m.barrier_compute(c);
        m.dispatch(c, Impl::kDeblockH, p.width / 32u, (p.height / 8u + 7u) / 8u);
        if (r.luma_bytes != 0u) {
            m.barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy cp{VkDeviceSize(p.dst_slot) * p.width * p.height * 3u / 2u, 0, r.luma_bytes};
            m.vkCmdCopyBuffer(c, m.b_slots.buf, r.luma.buf, 1, &cp);
            m.barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        }
        m.stamp(c, r, 3u);
        m.vkEndCommandBuffer(c);
    }

    m.vkResetFences(m.dev, 3, r.fence.data());
    r.submitted = false;
    if (!m.queue_submit(a, r.fence[0]) || !m.queue_submit(b, r.fence[1])) return false;
    if (recon && !m.queue_submit(c, r.fence[2])) return false;
    r.submitted = true;
    return true;
}

bool VulkanTxEncoder::wait_batch0(int ring) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!r.submitted || !impl_->wait_fence(r.fence[0])) return false;
    std::lock_guard<std::mutex> lk(r.inv_mu);
    if (!r.inv_b0) {
        impl_->sync_range(r.qsb, 0, VkDeviceSize(r.b0_sb) * sizeof(QuantizedSuperblock), true);
        r.inv_b0 = true;
    }
    return true;
}

int VulkanTxEncoder::poll_batch0(int ring, uint64_t timeout_ns) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!r.submitted) return -1;
    const VkResult vr = impl_->vkWaitForFences(impl_->dev, 1, &r.fence[0], VK_TRUE, timeout_ns);
    if (vr == VK_TIMEOUT) return 0;
    return (vr == VK_SUCCESS && wait_batch0(ring)) ? 1 : -1;
}

bool VulkanTxEncoder::wait_rest(int ring) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!wait_batch0(ring) || !impl_->wait_fence(r.fence[1])) return false;
    std::lock_guard<std::mutex> lk(r.inv_mu);
    if (!r.inv_rest) {
        // The atom shared with batch 0 is clean: the CPU never writes this buffer during a live frame.
        impl_->sync_range(r.qsb, VkDeviceSize(r.b0_sb) * sizeof(QuantizedSuperblock),
                          VkDeviceSize(r.total_sb - r.b0_sb) * sizeof(QuantizedSuperblock), true);
        r.inv_rest = true;
    }
    return true;
}

bool VulkanTxEncoder::wait_recon(int ring) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!wait_rest(ring)) return false;
    return !r.has_recon || impl_->wait_fence(r.fence[2]);
}

std::span<const QuantizedSuperblock> VulkanTxEncoder::superblocks(int ring) const noexcept {
    const auto& r = impl_->rings[size_t(ring)];
    return {reinterpret_cast<const QuantizedSuperblock*>(r.qsb.mapped), r.total_sb};
}

uint16_t VulkanTxEncoder::delta_q4(int ring) const noexcept {
    uint32_t d = 0u;
    std::memcpy(&d, impl_->rings[size_t(ring)].state.mapped, sizeof(d));
    return static_cast<uint16_t>(std::clamp<uint32_t>(d, kLutMin, kLutMax));
}

void VulkanTxEncoder::probe_bits(int ring, std::array<uint32_t, kProbeCount>& all,
                                 std::array<uint32_t, kProbeCount>& u0u1) const noexcept {
    uint32_t w[13]{};
    std::memcpy(w, impl_->rings[size_t(ring)].state.mapped, sizeof(w));
    for (size_t i = 0; i < kProbeCount; ++i) {
        all[i]  = w[1u + i];
        u0u1[i] = w[7u + i];
    }
}

bool VulkanTxEncoder::frame_times(int ring, FrameTimes& out) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!r.qp || !r.submitted) return false;
    uint64_t t[4]{};
    const uint32_t n = r.has_recon ? 4u : 3u;
    if (impl_->vkGetQueryPoolResults(impl_->dev, r.qp, 0, n, sizeof(t), t, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return false;
    const double k = impl_->ts_ns * 1e-6;
    out.crit_ms  = double(t[1] - t[0]) * k;
    out.rest_ms  = double(t[2] - t[1]) * k;
    out.recon_ms = r.has_recon ? double(t[3] - t[2]) * k : 0.0;
    return true;
}

std::span<const uint8_t> VulkanTxEncoder::recon_luma(int ring) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (r.luma_bytes == 0u) return {};
    std::lock_guard<std::mutex> lk(r.inv_mu);
    if (!r.inv_luma) {
        impl_->sync_range(r.luma, 0, r.luma_bytes, true);
        r.inv_luma = true;
    }
    return {r.luma.mapped, r.luma_bytes};
}

void VulkanTxEncoder::keep_warm() noexcept {
    Impl& m = *impl_;
    if (!ready()) return;
    if (m.tick_pending && m.vkGetFenceStatus(m.dev, m.f_tick) != VK_SUCCESS) return;
    m.vkResetFences(m.dev, 1, &m.f_tick);
    m.tick_pending = m.queue_submit(m.cb_tick, m.f_tick);
}

bool VulkanTxEncoder::clear_slots() { return impl_->clear_all(false); }

bool VulkanTxEncoder::write_slot(uint32_t slot, uint32_t width, uint32_t height, std::span<const uint8_t> i420) {
    Impl& m = *impl_;
    const VkDeviceSize n = VkDeviceSize(width) * height * 3u / 2u;
    if (slot >= kSlots || i420.size() != n || n > kMaxFrameBytes) return false;
    if (!m.b_staging.buf && !m.make_buf(m.b_staging, kMaxFrameBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, Impl::Mem::Readback)) return false;
    std::memcpy(m.b_staging.mapped, i420.data(), size_t(n));
    m.sync_range(m.b_staging, 0, n, false);
    return m.run_util([&](VkCommandBuffer cb) {
        VkBufferCopy cp{0, slot * n, n};
        m.vkCmdCopyBuffer(cb, m.b_staging.buf, m.b_slots.buf, 1, &cp);
    });
}

bool VulkanTxEncoder::read_slot(uint32_t slot, uint32_t width, uint32_t height, std::vector<uint8_t>& i420) {
    Impl& m = *impl_;
    const VkDeviceSize n = VkDeviceSize(width) * height * 3u / 2u;
    if (slot >= kSlots || n > kMaxFrameBytes) return false;
    if (!m.b_staging.buf && !m.make_buf(m.b_staging, kMaxFrameBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, Impl::Mem::Readback)) return false;
    const bool ok = m.run_util([&](VkCommandBuffer cb) {
        VkBufferCopy cp{slot * n, 0, n};
        m.vkCmdCopyBuffer(cb, m.b_slots.buf, m.b_staging.buf, 1, &cp);
    });
    if (!ok) return false;
    m.sync_range(m.b_staging, 0, n, true);
    i420.assign(m.b_staging.mapped, m.b_staging.mapped + n);
    return true;
}

} // namespace ullc::vktx
