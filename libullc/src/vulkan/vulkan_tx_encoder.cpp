#include "vulkan_tx_encoder.hpp"

#include "vulkan_tx_spv.hpp"

#include "../../../bench_gpu/host/probe_host_common.hpp"
#include "../../../bench_gpu/shaders/obmc_fdct_probe_spv.hpp"

#define VK_NO_PROTOTYPES 1
#if defined(__ANDROID__)
#define VK_USE_PLATFORM_ANDROID_KHR 1
#include <android/hardware_buffer.h>
#include <vulkan/vulkan.h>
#else
#include <vulkan/vulkan_core.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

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

#if defined(_WIN32)
// Fast (< 0.2 ms) DXGI hardware adapter pre-check: on headless Hyper-V / Windows Server CI VMs
// where only Microsoft Basic Render Driver (0x1414 / DXGI_ADAPTER_FLAG_SOFTWARE) is present,
// loading vulkan-1.dll / probing WDDM Vulkan ICDs can hang in kernel mode. Skip Vulkan loader
// completely when allow_software == false and no physical DXGI GPU exists.
bool win32_has_hardware_dxgi_adapter() noexcept {
    static const bool has_hw = []() noexcept -> bool {
        HMODULE h_dxgi = ::LoadLibraryA("dxgi.dll");
        if (!h_dxgi) return false;
        using PFN_CreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);
        auto fn = reinterpret_cast<PFN_CreateDXGIFactory1>(
            reinterpret_cast<void*>(::GetProcAddress(h_dxgi, "CreateDXGIFactory1")));
        if (!fn) return false;
        IDXGIFactory1* fac = nullptr;
        if (FAILED(fn(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fac))) || !fac) {
            return false;
        }
        bool found = false;
        IDXGIAdapter1* ad = nullptr;
        for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
            if (!ad) continue;
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(ad->GetDesc1(&desc))) {
                const bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 ||
                                   (desc.VendorId == 0x1414u); // Microsoft Basic Render Driver
                if (!is_sw && desc.DedicatedVideoMemory >= (128ull * 1024ull * 1024ull)) {
                    found = true;
                }
            }
            ad->Release();
            ad = nullptr;
            if (found) break;
        }
        fac->Release();
        return found;
    }();
    return has_hw;
}
#endif

std::mutex& vk_loader_lifecycle_mutex() noexcept {
    static std::mutex s_mu;
    return s_mu;
}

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
    X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) \
    X(vkEnumerateDeviceExtensionProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) \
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
        std::lock_guard<std::mutex> lk(vk_loader_lifecycle_mutex());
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
    std::vector<VkPhysicalDevice> devices(bool allow_software = true) const {
        uint32_t n = 0u;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> all(n);
        if (n != 0u) vkEnumeratePhysicalDevices(inst, &n, all.data());
        std::vector<VkPhysicalDevice> out;
        std::vector<std::array<uint8_t, VK_LUID_SIZE>> seen_luids;
        for (VkPhysicalDevice d : all) {
            VkPhysicalDeviceProperties dp{};
            vkGetPhysicalDeviceProperties(d, &dp);
            if (dp.apiVersion < VK_API_VERSION_1_1) continue;
            if (!allow_software) {
                if (dp.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                    dp.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                    continue;
                }
                if (std::strstr(dp.deviceName, "Microsoft Basic Render") != nullptr ||
                    std::strstr(dp.deviceName, "Microsoft Direct3D12") != nullptr ||
                    std::strstr(dp.deviceName, "llvmpipe") != nullptr ||
                    std::strstr(dp.deviceName, "lavapipe") != nullptr ||
                    std::strstr(dp.deviceName, "SwiftShader") != nullptr) {
                    continue;
                }
                if (vkGetPhysicalDeviceProperties2) {
                    VkPhysicalDeviceIDProperties idp{};
                    idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
                    VkPhysicalDeviceProperties2 dp2{};
                    dp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                    dp2.pNext = &idp;
                    vkGetPhysicalDeviceProperties2(d, &dp2);
                    if (idp.deviceLUIDValid == VK_TRUE) {
                        std::array<uint8_t, VK_LUID_SIZE> luid{};
                        std::memcpy(luid.data(), idp.deviceLUID, VK_LUID_SIZE);
                        bool dup = false;
                        for (const auto& prev : seen_luids) {
                            if (prev == luid) { dup = true; break; }
                        }
                        if (dup) continue;
                        seen_luids.push_back(luid);
                    }
                }
            }
            out.push_back(d);
        }
        return out;
    }
    ~InstanceApi() {
        if (inst && vkDestroyInstance) {
            std::lock_guard<std::mutex> lk(vk_loader_lifecycle_mutex());
            vkDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
        }
    }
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
    bool ahb_ok = false;

#if defined(__ANDROID__)
    // Optional Android AHB + YCbCr conversion device functions (loaded when ahb_ok == true)
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID vkGetAndroidHardwareBufferPropertiesANDROID = nullptr;
    PFN_vkCreateImage                               vkCreateImage = nullptr;
    PFN_vkDestroyImage                              vkDestroyImage = nullptr;
    PFN_vkBindImageMemory                           vkBindImageMemory = nullptr;
    PFN_vkCreateImageView                           vkCreateImageView = nullptr;
    PFN_vkDestroyImageView                          vkDestroyImageView = nullptr;
    PFN_vkCreateSampler                             vkCreateSampler = nullptr;
    PFN_vkDestroySampler                            vkDestroySampler = nullptr;
    PFN_vkCreateSamplerYcbcrConversion              vkCreateSamplerYcbcrConversion = nullptr;
    PFN_vkDestroySamplerYcbcrConversion             vkDestroySamplerYcbcrConversion = nullptr;
    PFN_vkResetDescriptorPool                       vkResetDescriptorPool = nullptr;

    struct K0Push { uint32_t width, height, src_w, src_h; };
    struct K0FormatKey {
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint64_t external_format = 0u;
        VkSamplerYcbcrModelConversion model = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
        VkSamplerYcbcrRange range = VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
        VkChromaLocation x_off = VK_CHROMA_LOCATION_COSITED_EVEN;
        VkChromaLocation y_off = VK_CHROMA_LOCATION_COSITED_EVEN;
        VkComponentMapping comps{};
        bool operator==(const K0FormatKey& o) const noexcept {
            return format == o.format && external_format == o.external_format &&
                   model == o.model && range == o.range && x_off == o.x_off && y_off == o.y_off &&
                   comps.r == o.comps.r && comps.g == o.comps.g && comps.b == o.comps.b && comps.a == o.comps.a;
        }
    };
    static constexpr size_t kAhbCacheSlots = 12u;
    struct AhbCacheEntry {
        AHardwareBuffer* key = nullptr; // Retained via AHardwareBuffer_acquire while cached (prevents ABA pointer reuse!)
        uint32_t         w = 0u, h = 0u;
        VkImage          img = VK_NULL_HANDLE;
        VkDeviceMemory   mem = VK_NULL_HANDLE;
        VkImageView      view = VK_NULL_HANDLE;
        std::array<VkDescriptorSet, kFrameRing> ds{};
        uint64_t         last_use = 0u;
    };
    std::mutex               ahb_mu;
    VkShaderModule           k0_mod = VK_NULL_HANDLE;
    K0FormatKey              k0_fmt_key{};
    bool                     k0_fmt_valid = false;
    bool                     ahb_foreign_q = false;
    VkSamplerYcbcrConversion k0_ycbcr = VK_NULL_HANDLE;
    VkSampler                k0_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout    k0_dsl = VK_NULL_HANDLE;
    VkPipelineLayout         k0_layout = VK_NULL_HANDLE;
    VkPipeline               k0_pipe = VK_NULL_HANDLE;
    VkDescriptorPool         k0_dpool = VK_NULL_HANDLE;
    std::array<AhbCacheEntry, kAhbCacheSlots> ahb_cache{};
    uint64_t                 ahb_use_seq = 0u;
#endif

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkPipelineCache       pipe_cache = VK_NULL_HANDLE;
    PFN_vkCreatePipelineCache  vkCreatePipelineCache  = nullptr;
    PFN_vkDestroyPipelineCache vkDestroyPipelineCache = nullptr;
    PFN_vkGetPipelineCacheData vkGetPipelineCacheData = nullptr;
    VkDescriptorPool      dpool = VK_NULL_HANDLE;
    VkCommandPool         cpool = VK_NULL_HANDLE;
    enum Pipe : size_t { kMe, kResidual, kEdct, kProbe, kSolve, kQuant, kRecon, kDeblockV, kDeblockH, kPipeCount };
    std::array<VkShaderModule, kPipeCount> mods{};
    std::array<VkPipeline, kPipeCount>     pipes{};

    struct K0bPush { uint32_t luma_words, total_words, seed_only, strength; };
    VkDescriptorSetLayout k0b_dsl = VK_NULL_HANDLE;
    VkPipelineLayout      k0b_layout = VK_NULL_HANDLE;
    VkShaderModule        k0b_mod = VK_NULL_HANDLE;
    VkPipeline            k0b_pipe = VK_NULL_HANDLE;
    VkDescriptorPool      k0b_dpool = VK_NULL_HANDLE;
    Buf                   b_prev_raw;
    bool                  prev_raw_valid = false;
    uint32_t              prev_raw_w = 0u, prev_raw_h = 0u;

    Buf b_res, b_coeff, b_probe, b_slots, b_lut, b_staging;

    struct Ring {
        Buf cur, qsb, state, params, luma;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSet k0b_ds = VK_NULL_HANDLE;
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
        void (*ahb_rel_cb)(void*) = nullptr;
        void* ahb_rel_ctx = nullptr;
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
        return vkCreateComputePipelines(dev, pipe_cache, 1, &ci, nullptr, &pipes[id]) == VK_SUCCESS;
    }

    bool make_fence(VkFence& f) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        return vkCreateFence(dev, &fci, nullptr, &f) == VK_SUCCESS;
    }

    bool init(uint32_t device_index, bool allow_software) {
#if defined(_WIN32)
        if (!allow_software && !win32_has_hardware_dxgi_adapter()) return false;
#endif
        if (!api.create()) return false;
        const auto devs = api.devices(allow_software);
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

        std::vector<const char*> dev_exts;
#if defined(__ANDROID__)
        VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcr_feat{};
        ycbcr_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = &ycbcr_feat;
        api.vkGetPhysicalDeviceFeatures2(phys, &feat2);

        uint32_t ext_cnt = 0u;
        api.vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> exts(ext_cnt);
        if (ext_cnt > 0u) api.vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data());
        auto has_ext = [&](const char* e) {
            for (const auto& ep : exts) if (std::strcmp(ep.extensionName, e) == 0) return true;
            return false;
        };
        const bool want_ahb = ycbcr_feat.samplerYcbcrConversion == VK_TRUE &&
                              has_ext(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
        if (want_ahb) {
            dev_exts.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
            if (has_ext(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME)) {
                dev_exts.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
                ahb_foreign_q = true;
            }
        }
        VkPhysicalDeviceSamplerYcbcrConversionFeatures enable_ycbcr{};
        enable_ycbcr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
        enable_ycbcr.samplerYcbcrConversion = want_ahb ? VK_TRUE : VK_FALSE;
#endif
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
#if defined(__ANDROID__)
        if (want_ahb) dci.pNext = &enable_ycbcr;
#endif
        {
            std::lock_guard<std::mutex> lk(vk_loader_lifecycle_mutex());
            if (api.vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) { dev = VK_NULL_HANDLE; return false; }
        }
#define X(n) n = reinterpret_cast<PFN_##n>(api.vkGetDeviceProcAddr(dev, #n)); if (!n) return false;
        ULLC_VK_DEVICE_FUNCS(X)
#undef X
        vkCreatePipelineCache  = reinterpret_cast<PFN_vkCreatePipelineCache>(api.vkGetDeviceProcAddr(dev, "vkCreatePipelineCache"));
        vkDestroyPipelineCache = reinterpret_cast<PFN_vkDestroyPipelineCache>(api.vkGetDeviceProcAddr(dev, "vkDestroyPipelineCache"));
        vkGetPipelineCacheData = reinterpret_cast<PFN_vkGetPipelineCacheData>(api.vkGetDeviceProcAddr(dev, "vkGetPipelineCacheData"));
        std::vector<uint8_t> disk_cache_bytes;
#if defined(__ANDROID__)
        static constexpr const char* kDiskPipeCachePath = "/data/data/com.lanvid.app/cache/ullc_vk_pipe_v130.bin";
        if (vkCreatePipelineCache) {
            if (FILE* cf = std::fopen(kDiskPipeCachePath, "rb")) {
                std::fseek(cf, 0, SEEK_END);
                const long sz = std::ftell(cf);
                std::fseek(cf, 0, SEEK_SET);
                if (sz >= 32L && sz <= 16L * 1024L * 1024L) {
                    disk_cache_bytes.resize(static_cast<size_t>(sz));
                    if (std::fread(disk_cache_bytes.data(), 1, disk_cache_bytes.size(), cf) != disk_cache_bytes.size()) {
                        disk_cache_bytes.clear();
                    } else {
                        // Validate Vulkan 1.0+ VkPipelineCacheHeaderVersionOne (32 bytes) against active physical device
                        uint32_t hdr_len = 0, hdr_ver = 0, vnd = 0, did = 0;
                        std::memcpy(&hdr_len, disk_cache_bytes.data() + 0, 4);
                        std::memcpy(&hdr_ver, disk_cache_bytes.data() + 4, 4);
                        std::memcpy(&vnd,     disk_cache_bytes.data() + 8, 4);
                        std::memcpy(&did,     disk_cache_bytes.data() + 12, 4);
                        if (hdr_len < 32u || hdr_ver != uint32_t(VK_PIPELINE_CACHE_HEADER_VERSION_ONE) ||
                            vnd != dp2.properties.vendorID || did != dp2.properties.deviceID ||
                            std::memcmp(disk_cache_bytes.data() + 16, dp2.properties.pipelineCacheUUID, VK_UUID_SIZE) != 0) {
                            disk_cache_bytes.clear();
                        }
                    }
                }
                std::fclose(cf);
            }
        }
#endif
        if (vkCreatePipelineCache) {
            VkPipelineCacheCreateInfo pcci{};
            pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
            pcci.initialDataSize = disk_cache_bytes.size();
            pcci.pInitialData = disk_cache_bytes.empty() ? nullptr : disk_cache_bytes.data();
            if (vkCreatePipelineCache(dev, &pcci, nullptr, &pipe_cache) != VK_SUCCESS) {
                pipe_cache = VK_NULL_HANDLE;
            }
        }
#if defined(__ANDROID__)
        if (want_ahb) {
#define LOAD_AHB(n) n = reinterpret_cast<PFN_##n>(api.vkGetDeviceProcAddr(dev, #n));
            LOAD_AHB(vkGetAndroidHardwareBufferPropertiesANDROID)
            LOAD_AHB(vkCreateImage) LOAD_AHB(vkDestroyImage) LOAD_AHB(vkBindImageMemory)
            LOAD_AHB(vkCreateImageView) LOAD_AHB(vkDestroyImageView)
            LOAD_AHB(vkCreateSampler) LOAD_AHB(vkDestroySampler)
            LOAD_AHB(vkCreateSamplerYcbcrConversion) LOAD_AHB(vkDestroySamplerYcbcrConversion)
            LOAD_AHB(vkResetDescriptorPool)
#undef LOAD_AHB
            ahb_ok = (vkGetAndroidHardwareBufferPropertiesANDROID && vkCreateImage && vkDestroyImage &&
                      vkBindImageMemory && vkCreateImageView && vkDestroyImageView &&
                      vkCreateSampler && vkDestroySampler &&
                      vkCreateSamplerYcbcrConversion && vkDestroySamplerYcbcrConversion && vkResetDescriptorPool);
            if (ahb_ok) {
                VkShaderModuleCreateInfo smci{};
                smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                smci.codeSize = kK0AhbToPlanarSpvWords * sizeof(uint32_t);
                smci.pCode = kK0AhbToPlanarSpv;
                if (vkCreateShaderModule(dev, &smci, nullptr, &k0_mod) != VK_SUCCESS) {
                    k0_mod = VK_NULL_HANDLE;
                    ahb_ok = false;
                }
            }
        }
#endif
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
            !make_buf(b_prev_raw, kMaxFrameBytes, S | XFR, Mem::DeviceLocal) ||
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
        if (!make_pipe(kMe, kK1aMeSpv, kK1aMeSpvWords) ||
            !make_pipe(kResidual, kK1ResidualSpv, kK1ResidualSpvWords) ||
            !make_pipe(kEdct, kEdctOnlySpv, kEdctOnlySpvWordCount) ||
            !make_pipe(kProbe, kProbeOnlySpv, kProbeOnlySpvWordCount) ||
            !make_pipe(kSolve, kK5bSolveDeltaSpv, kK5bSolveDeltaSpvWords) ||
            !make_pipe(kQuant, kK6QuantSpv, kK6QuantSpvWords) ||
            !make_pipe(kRecon, kK7aReconSpv, kK7aReconSpvWords) ||
            !make_pipe(kDeblockV, kK7bDeblockVSpv, kK7bDeblockVSpvWords) ||
            !make_pipe(kDeblockH, kK7cDeblockHSpv, kK7cDeblockHSpvWords)) return false;

        // Build k0b Edge-Preserving Motion-Adaptive Temporal Sensor Denoiser pipeline (2 storage buffers)
        {
            std::array<VkDescriptorSetLayoutBinding, 2> k0b_binds{};
            for (uint32_t i = 0; i < 2u; ++i) {
                k0b_binds[i].binding = i;
                k0b_binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                k0b_binds[i].descriptorCount = 1;
                k0b_binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo k0b_lci{};
            k0b_lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            k0b_lci.bindingCount = 2;
            k0b_lci.pBindings = k0b_binds.data();
            if (vkCreateDescriptorSetLayout(dev, &k0b_lci, nullptr, &k0b_dsl) != VK_SUCCESS) return false;
            VkPushConstantRange k0b_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(K0bPush)};
            VkPipelineLayoutCreateInfo k0b_plci{};
            k0b_plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            k0b_plci.setLayoutCount = 1;
            k0b_plci.pSetLayouts = &k0b_dsl;
            k0b_plci.pushConstantRangeCount = 1;
            k0b_plci.pPushConstantRanges = &k0b_pcr;
            if (vkCreatePipelineLayout(dev, &k0b_plci, nullptr, &k0b_layout) != VK_SUCCESS) return false;
            VkShaderModuleCreateInfo k0b_smci{};
            k0b_smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            k0b_smci.codeSize = kK0bTemporalCleanSpvWords * sizeof(uint32_t);
            k0b_smci.pCode = kK0bTemporalCleanSpv;
            if (vkCreateShaderModule(dev, &k0b_smci, nullptr, &k0b_mod) != VK_SUCCESS) return false;
            VkComputePipelineCreateInfo k0b_cpci{};
            k0b_cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            k0b_cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            k0b_cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            k0b_cpci.stage.module = k0b_mod;
            k0b_cpci.stage.pName = "main";
            k0b_cpci.layout = k0b_layout;
            if (vkCreateComputePipelines(dev, pipe_cache, 1, &k0b_cpci, nullptr, &k0b_pipe) != VK_SUCCESS) return false;
            VkDescriptorPoolSize k0b_psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * kFrameRing};
            VkDescriptorPoolCreateInfo k0b_dpci{};
            k0b_dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            k0b_dpci.maxSets = kFrameRing;
            k0b_dpci.poolSizeCount = 1;
            k0b_dpci.pPoolSizes = &k0b_psz;
            if (vkCreateDescriptorPool(dev, &k0b_dpci, nullptr, &k0b_dpool) != VK_SUCCESS) return false;
        }
#if defined(__ANDROID__)
        if (pipe_cache && vkGetPipelineCacheData) {
            size_t out_sz = 0u;
            if (vkGetPipelineCacheData(dev, pipe_cache, &out_sz, nullptr) == VK_SUCCESS &&
                out_sz >= 32u && out_sz <= 16u * 1024u * 1024u && out_sz != disk_cache_bytes.size()) {
                std::vector<uint8_t> out_bytes(out_sz);
                if (vkGetPipelineCacheData(dev, pipe_cache, &out_sz, out_bytes.data()) == VK_SUCCESS) {
                    if (FILE* wf = std::fopen(kDiskPipeCachePath, "wb")) {
                        (void)std::fwrite(out_bytes.data(), 1, out_sz, wf);
                        std::fclose(wf);
                    }
                }
            }
        }
#endif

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

            VkDescriptorSetAllocateInfo k0b_dsai{};
            k0b_dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            k0b_dsai.descriptorPool = k0b_dpool;
            k0b_dsai.descriptorSetCount = 1;
            k0b_dsai.pSetLayouts = &k0b_dsl;
            if (vkAllocateDescriptorSets(dev, &k0b_dsai, &r.k0b_ds) != VK_SUCCESS) return false;
            std::array<VkDescriptorBufferInfo, 2> k0b_dbi{{{r.cur.buf, 0, VK_WHOLE_SIZE}, {b_prev_raw.buf, 0, VK_WHOLE_SIZE}}};
            std::array<VkWriteDescriptorSet, 2> k0b_ws{};
            for (uint32_t i = 0; i < 2u; ++i) {
                k0b_ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                k0b_ws[i].dstSet = r.k0b_ds;
                k0b_ws[i].dstBinding = i;
                k0b_ws[i].descriptorCount = 1;
                k0b_ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                k0b_ws[i].pBufferInfo = &k0b_dbi[i];
            }
            vkUpdateDescriptorSets(dev, 2, k0b_ws.data(), 0, nullptr);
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

    void release_ring_ahb(Ring& r) noexcept {
        void (*cb)(void*) = nullptr;
        void* ctx = nullptr;
        {
            std::lock_guard<std::mutex> lk(r.inv_mu);
            cb = r.ahb_rel_cb;
            ctx = r.ahb_rel_ctx;
            r.ahb_rel_cb = nullptr;
            r.ahb_rel_ctx = nullptr;
        }
        if (cb) cb(ctx);
    }

#if defined(__ANDROID__)
    void destroy_ahb_entries_locked() noexcept {
        if (!dev) return;
        for (auto& e : ahb_cache) {
            if (e.view) vkDestroyImageView(dev, e.view, nullptr);
            if (e.img)  vkDestroyImage(dev, e.img, nullptr);
            if (e.mem)  vkFreeMemory(dev, e.mem, nullptr);
            if (e.key)  AHardwareBuffer_release(e.key);
            e = AhbCacheEntry{};
        }
        if (k0_dpool) vkResetDescriptorPool(dev, k0_dpool, 0);
    }

    void destroy_k0_format_locked() noexcept {
        if (!dev) return;
        destroy_ahb_entries_locked();
        if (k0_dpool)   { vkDestroyDescriptorPool(dev, k0_dpool, nullptr); k0_dpool = VK_NULL_HANDLE; }
        if (k0_pipe)    { vkDestroyPipeline(dev, k0_pipe, nullptr); k0_pipe = VK_NULL_HANDLE; }
        if (k0_layout)  { vkDestroyPipelineLayout(dev, k0_layout, nullptr); k0_layout = VK_NULL_HANDLE; }
        if (k0_dsl)     { vkDestroyDescriptorSetLayout(dev, k0_dsl, nullptr); k0_dsl = VK_NULL_HANDLE; }
        if (k0_sampler) { vkDestroySampler(dev, k0_sampler, nullptr); k0_sampler = VK_NULL_HANDLE; }
        if (k0_ycbcr)   { vkDestroySamplerYcbcrConversion(dev, k0_ycbcr, nullptr); k0_ycbcr = VK_NULL_HANDLE; }
        k0_fmt_valid = false;
    }

    void wait_all_cb0_locked() noexcept {
        for (auto& r : rings) {
            if (r.submitted && r.fence[0]) (void)vkWaitForFences(dev, 1, &r.fence[0], VK_TRUE, kFenceTimeout);
            release_ring_ahb(r);
        }
    }

    bool ensure_k0_format_locked(const VkAndroidHardwareBufferFormatPropertiesANDROID& fp) {
        K0FormatKey want{};
        want.format          = fp.format;
        want.external_format = (fp.format == VK_FORMAT_UNDEFINED) ? fp.externalFormat : 0u;
        want.model           = fp.suggestedYcbcrModel;
        want.range           = fp.suggestedYcbcrRange;
        want.x_off           = fp.suggestedXChromaOffset;
        want.y_off           = fp.suggestedYChromaOffset;
        want.comps           = fp.samplerYcbcrConversionComponents;
        if (k0_fmt_valid && k0_fmt_key == want) return true;

        wait_all_cb0_locked();
        destroy_k0_format_locked();

        const bool use_ycbcr = (want.format == VK_FORMAT_UNDEFINED && want.external_format != 0u) ||
                               (want.model != VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY);
        const VkFilter flt = (fp.formatFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT)
                                 ? VK_FILTER_LINEAR
                                 : VK_FILTER_NEAREST;

        VkExternalFormatANDROID ext_fmt{};
        ext_fmt.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        ext_fmt.externalFormat = want.external_format;

        VkSamplerYcbcrConversionInfo ycbcr_info{};
        ycbcr_info.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;

        if (use_ycbcr) {
            VkSamplerYcbcrConversionCreateInfo yci{};
            yci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
            yci.pNext = (want.format == VK_FORMAT_UNDEFINED) ? &ext_fmt : nullptr;
            yci.format = want.format;
            yci.ycbcrModel = want.model;
            yci.ycbcrRange = want.range;
            yci.components = want.comps;
            yci.xChromaOffset = want.x_off;
            yci.yChromaOffset = want.y_off;
            yci.chromaFilter = flt;
            yci.forceExplicitReconstruction = VK_FALSE;
            if (vkCreateSamplerYcbcrConversion(dev, &yci, nullptr, &k0_ycbcr) != VK_SUCCESS) {
                destroy_k0_format_locked();
                return false;
            }
            ycbcr_info.conversion = k0_ycbcr;
        }

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.pNext = use_ycbcr ? &ycbcr_info : nullptr;
        sci.magFilter = flt;
        sci.minFilter = flt;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.unnormalizedCoordinates = VK_FALSE;
        if (vkCreateSampler(dev, &sci, nullptr, &k0_sampler) != VK_SUCCESS) {
            destroy_k0_format_locked();
            return false;
        }

        std::array<VkDescriptorSetLayoutBinding, 2> binds{};
        binds[0].binding = 0;
        binds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binds[0].descriptorCount = 1;
        binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        binds[0].pImmutableSamplers = &k0_sampler;
        binds[1].binding = 1;
        binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[1].descriptorCount = 1;
        binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = 2;
        lci.pBindings = binds.data();
        if (vkCreateDescriptorSetLayout(dev, &lci, nullptr, &k0_dsl) != VK_SUCCESS) {
            destroy_k0_format_locked();
            return false;
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(K0Push)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &k0_dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &k0_layout) != VK_SUCCESS) {
            destroy_k0_format_locked();
            return false;
        }

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = k0_mod;
        cpci.stage.pName = "main";
        cpci.layout = k0_layout;
        if (vkCreateComputePipelines(dev, pipe_cache, 1, &cpci, nullptr, &k0_pipe) != VK_SUCCESS) {
            destroy_k0_format_locked();
            return false;
        }

        constexpr uint32_t kTotalSets = uint32_t(kAhbCacheSlots * kFrameRing);
        std::array<VkDescriptorPoolSize, 2> psz{{{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kTotalSets},
                                                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kTotalSets}}};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kTotalSets;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = psz.data();
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &k0_dpool) != VK_SUCCESS) {
            destroy_k0_format_locked();
            return false;
        }

        k0_fmt_key = want;
        k0_fmt_valid = true;
        return true;
    }

    AhbCacheEntry* import_or_get_ahb_locked(AHardwareBuffer* ahb, uint32_t w, uint32_t h) {
        if (!ahb_ok || !ahb) return nullptr;
        for (auto& e : ahb_cache) {
            if (e.key == ahb && e.w == w && e.h == h && e.img != VK_NULL_HANDLE) {
                e.last_use = ++ahb_use_seq;
                return &e;
            }
        }

        VkAndroidHardwareBufferFormatPropertiesANDROID fp{};
        fp.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID;
        VkAndroidHardwareBufferPropertiesANDROID ap{};
        ap.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        ap.pNext = &fp;
        if (vkGetAndroidHardwareBufferPropertiesANDROID(dev, ahb, &ap) != VK_SUCCESS) return nullptr;
        if (!ensure_k0_format_locked(fp)) return nullptr;

        // Pick an empty slot or evict the least-recently-used slot (waiting for CB_A fences first on eviction).
        AhbCacheEntry* slot = nullptr;
        for (auto& e : ahb_cache) {
            if (e.img == VK_NULL_HANDLE) { slot = &e; break; }
        }
        bool need_alloc_ds = false;
        if (!slot) {
            wait_all_cb0_locked();
            slot = &ahb_cache[0];
            for (auto& e : ahb_cache) if (e.last_use < slot->last_use) slot = &e;
            if (slot->view) { vkDestroyImageView(dev, slot->view, nullptr); slot->view = VK_NULL_HANDLE; }
            if (slot->img)  { vkDestroyImage(dev, slot->img, nullptr); slot->img = VK_NULL_HANDLE; }
            if (slot->mem)  { vkFreeMemory(dev, slot->mem, nullptr); slot->mem = VK_NULL_HANDLE; }
            if (slot->key)  { AHardwareBuffer_release(slot->key); slot->key = nullptr; }
        } else {
            need_alloc_ds = (slot->ds[0] == VK_NULL_HANDLE);
        }

        VkExternalFormatANDROID ext_fmt{};
        ext_fmt.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        ext_fmt.externalFormat = (fp.format == VK_FORMAT_UNDEFINED) ? fp.externalFormat : 0u;

        VkExternalMemoryImageCreateInfo emici{};
        emici.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        emici.pNext = (fp.format == VK_FORMAT_UNDEFINED) ? &ext_fmt : nullptr;
        emici.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.pNext = &emici;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fp.format;
        ici.extent = {w, h, 1u};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage img = VK_NULL_HANDLE;
        if (vkCreateImage(dev, &ici, nullptr, &img) != VK_SUCCESS) return nullptr;

        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((ap.memoryTypeBits & (1u << i)) != 0u) { mt = i; break; }
        }
        if (mt == UINT32_MAX) { vkDestroyImage(dev, img, nullptr); return nullptr; }

        VkMemoryDedicatedAllocateInfo mdai{};
        mdai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        mdai.image = img;

        VkImportAndroidHardwareBufferInfoANDROID iahbi{};
        iahbi.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
        iahbi.pNext = &mdai;
        iahbi.buffer = ahb;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &iahbi;
        mai.allocationSize = ap.allocationSize;
        mai.memoryTypeIndex = mt;

        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyImage(dev, img, nullptr);
            return nullptr;
        }
        if (vkBindImageMemory(dev, img, mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyImage(dev, img, nullptr);
            return nullptr;
        }

        VkSamplerYcbcrConversionInfo ycbcr_info{};
        ycbcr_info.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        ycbcr_info.conversion = k0_ycbcr;

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.pNext = k0_ycbcr ? &ycbcr_info : nullptr;
        ivci.image = img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = fp.format;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.layerCount = 1;

        VkImageView view = VK_NULL_HANDLE;
        if (vkCreateImageView(dev, &ivci, nullptr, &view) != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyImage(dev, img, nullptr);
            return nullptr;
        }

        if (need_alloc_ds) {
            std::array<VkDescriptorSetLayout, kFrameRing> layouts{};
            layouts.fill(k0_dsl);
            VkDescriptorSetAllocateInfo dsai{};
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = k0_dpool;
            dsai.descriptorSetCount = kFrameRing;
            dsai.pSetLayouts = layouts.data();
            if (vkAllocateDescriptorSets(dev, &dsai, slot->ds.data()) != VK_SUCCESS) {
                vkDestroyImageView(dev, view, nullptr);
                vkFreeMemory(dev, mem, nullptr);
                vkDestroyImage(dev, img, nullptr);
                return nullptr;
            }
        }

        for (int ri = 0; ri < kFrameRing; ++ri) {
            VkDescriptorImageInfo dii{};
            dii.imageView = view;
            dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDescriptorBufferInfo dbi{rings[size_t(ri)].cur.buf, 0, VK_WHOLE_SIZE};
            std::array<VkWriteDescriptorSet, 2> ws{};
            ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[0].dstSet = slot->ds[size_t(ri)];
            ws[0].dstBinding = 0;
            ws[0].descriptorCount = 1;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            ws[0].pImageInfo = &dii;
            ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[1].dstSet = slot->ds[size_t(ri)];
            ws[1].dstBinding = 1;
            ws[1].descriptorCount = 1;
            ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[1].pBufferInfo = &dbi;
            vkUpdateDescriptorSets(dev, 2, ws.data(), 0, nullptr);
        }

        AHardwareBuffer_acquire(ahb);
        slot->key = ahb;
        slot->w = w;
        slot->h = h;
        slot->img = img;
        slot->mem = mem;
        slot->view = view;
        slot->last_use = ++ahb_use_seq;
        return slot;
    }
#endif

    void shutdown() noexcept {
        ok.store(false, std::memory_order_release);
        for (auto& r : rings) release_ring_ahb(r);
        if (!dev) return;
        if (vkDeviceWaitIdle) {
            vkDeviceWaitIdle(dev);
#if defined(__ANDROID__)
            {
                std::lock_guard<std::mutex> lk(ahb_mu);
                destroy_k0_format_locked();
                if (k0_mod) { vkDestroyShaderModule(dev, k0_mod, nullptr); k0_mod = VK_NULL_HANDLE; }
            }
#endif
            for (auto* b : {&b_res, &b_coeff, &b_probe, &b_slots, &b_prev_raw, &b_lut, &b_staging}) free_buf(*b);
            for (auto& r : rings) {
                for (auto* b : {&r.cur, &r.qsb, &r.state, &r.params, &r.luma}) free_buf(*b);
                for (auto& f : r.fence) { if (f) { vkDestroyFence(dev, f, nullptr); f = VK_NULL_HANDLE; } }
                if (r.qp) { vkDestroyQueryPool(dev, r.qp, nullptr); r.qp = VK_NULL_HANDLE; }
            }
            if (f_tick) { vkDestroyFence(dev, f_tick, nullptr); f_tick = VK_NULL_HANDLE; }
            if (f_util) { vkDestroyFence(dev, f_util, nullptr); f_util = VK_NULL_HANDLE; }
            if (cpool) { vkDestroyCommandPool(dev, cpool, nullptr); cpool = VK_NULL_HANDLE; }
            if (dpool) { vkDestroyDescriptorPool(dev, dpool, nullptr); dpool = VK_NULL_HANDLE; }
            if (k0b_dpool) { vkDestroyDescriptorPool(dev, k0b_dpool, nullptr); k0b_dpool = VK_NULL_HANDLE; }
            if (k0b_pipe) { vkDestroyPipeline(dev, k0b_pipe, nullptr); k0b_pipe = VK_NULL_HANDLE; }
            if (k0b_mod) { vkDestroyShaderModule(dev, k0b_mod, nullptr); k0b_mod = VK_NULL_HANDLE; }
            if (k0b_layout) { vkDestroyPipelineLayout(dev, k0b_layout, nullptr); k0b_layout = VK_NULL_HANDLE; }
            if (k0b_dsl) { vkDestroyDescriptorSetLayout(dev, k0b_dsl, nullptr); k0b_dsl = VK_NULL_HANDLE; }
            for (auto& p : pipes) { if (p) { vkDestroyPipeline(dev, p, nullptr); p = VK_NULL_HANDLE; } }
            for (auto& m : mods) { if (m) { vkDestroyShaderModule(dev, m, nullptr); m = VK_NULL_HANDLE; } }
            if (layout) { vkDestroyPipelineLayout(dev, layout, nullptr); layout = VK_NULL_HANDLE; }
            if (dsl) { vkDestroyDescriptorSetLayout(dev, dsl, nullptr); dsl = VK_NULL_HANDLE; }
            if (pipe_cache && vkDestroyPipelineCache) { vkDestroyPipelineCache(dev, pipe_cache, nullptr); pipe_cache = VK_NULL_HANDLE; }
            {
                std::lock_guard<std::mutex> lk(vk_loader_lifecycle_mutex());
                vkDestroyDevice(dev, nullptr);
            }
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
        prev_raw_valid = false;
        prev_raw_w = 0u;
        prev_raw_h = 0u;
        return run_util([&](VkCommandBuffer cb) {
            vkCmdFillBuffer(cb, b_slots.buf, 0, VK_WHOLE_SIZE, 0x80808080u);
            vkCmdFillBuffer(cb, b_prev_raw.buf, 0, VK_WHOLE_SIZE, 0x80808080u);
            if (probe) vkCmdFillBuffer(cb, b_probe.buf, 0, VK_WHOLE_SIZE, 0u);
        });
    }
};

VulkanTxEncoder::VulkanTxEncoder() : impl_(std::make_unique<Impl>()) {}
VulkanTxEncoder::~VulkanTxEncoder() { impl_->shutdown(); }

namespace {

const std::vector<std::string>& cached_vulkan_device_names(bool allow_software) {
    auto enumerate_once = [](bool allow_sw) -> std::vector<std::string> {
        std::vector<std::string> names;
#if defined(_WIN32)
        if (!allow_sw && !win32_has_hardware_dxgi_adapter()) return names;
#endif
        InstanceApi api;
        if (!api.create()) return names;
        const auto devs = api.devices(allow_sw);
        names.reserve(devs.size());
        for (VkPhysicalDevice d : devs) {
            VkPhysicalDeviceProperties dp{};
            api.vkGetPhysicalDeviceProperties(d, &dp);
            names.emplace_back(dp.deviceName);
        }
        return names;
    };

    if (allow_software) {
        static const std::vector<std::string> s_all = enumerate_once(true);
        return s_all;
    }
    static const std::vector<std::string> s_hw = enumerate_once(false);
    return s_hw;
}

} // namespace

uint32_t VulkanTxEncoder::device_count(bool allow_software) {
    return static_cast<uint32_t>(cached_vulkan_device_names(allow_software).size());
}

std::string VulkanTxEncoder::device_name(uint32_t device_index, bool allow_software) {
    const auto& names = cached_vulkan_device_names(allow_software);
    return (device_index < names.size()) ? names[device_index] : std::string{};
}

bool VulkanTxEncoder::probe_ahb_extension_fast() noexcept {
#if defined(__ANDROID__)
    InstanceApi api;
    if (!api.create()) return false;
    const auto devs = api.devices();
    if (devs.empty()) return false;
    const VkPhysicalDevice phys = devs[0];
    VkPhysicalDeviceProperties dp{};
    api.vkGetPhysicalDeviceProperties(phys, &dp);
    if (dp.limits.maxPerStageDescriptorStorageBuffers < kStorageCount ||
        dp.limits.maxStorageBufferRange < kMaxFrameBytes * kSlots) return false;
    VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcr_feat{};
    ycbcr_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &ycbcr_feat;
    api.vkGetPhysicalDeviceFeatures2(phys, &feat2);
    if (ycbcr_feat.samplerYcbcrConversion != VK_TRUE) return false;
    uint32_t ext_cnt = 0u;
    api.vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr);
    if (ext_cnt == 0u) return false;
    std::vector<VkExtensionProperties> exts(ext_cnt);
    api.vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data());
    for (const auto& ep : exts) {
        if (std::strcmp(ep.extensionName, VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME) == 0) {
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

bool VulkanTxEncoder::init(uint32_t device_index, bool allow_software) {
    if (impl_->init(device_index, allow_software)) return true;
    impl_->shutdown();
    return false;
}

bool VulkanTxEncoder::ready() const noexcept { return impl_->ok.load(std::memory_order_acquire); }
bool VulkanTxEncoder::ahb_supported() const noexcept { return ready() && impl_->ahb_ok; }
const std::string& VulkanTxEncoder::gpu_name() const noexcept { return impl_->name; }
uint32_t VulkanTxEncoder::subgroup_size() const noexcept { return impl_->sg_size; }

void VulkanTxEncoder::clear_ahb_cache() noexcept {
#if defined(__ANDROID__)
    Impl& m = *impl_;
    if (!m.dev || !m.ahb_ok) return;
    std::lock_guard<std::mutex> lk(m.ahb_mu);
    m.wait_all_cb0_locked();
    m.destroy_ahb_entries_locked();
#endif
}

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
    auto& r = impl_->rings[size_t(ring)];
    impl_->release_ring_ahb(r);
    r.held.store(false, std::memory_order_release);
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
    return submit_ahb(ring, p, nullptr, 0u, 0u, nullptr, nullptr);
}

bool VulkanTxEncoder::submit_ahb(int ring, const FrameParams& p, void* ahb, uint32_t src_w, uint32_t src_h,
                                 void (*release_cb)(void*), void* release_ctx) {
    auto fail_rel = [&]() -> bool {
        if (release_cb) release_cb(release_ctx);
        return false;
    };
    Impl& m = *impl_;
    if (!ready()) return fail_rel();
    const uint32_t cols = p.width / 32u, rows = p.height / 16u, total = cols * rows;
    if (p.width == 0u || p.height == 0u || p.width > kMaxW || p.height > kMaxH || (p.width & 31u) != 0u ||
        (p.height & 15u) != 0u || p.ref_slot >= kSlots || p.dst_slot >= kSlots) return fail_rel();
    auto& r = m.rings[size_t(ring)];
    m.release_ring_ahb(r);

#if defined(__ANDROID__)
    Impl::AhbCacheEntry* ahb_entry = nullptr;
    if (ahb != nullptr) {
        if (!m.ahb_ok || src_w == 0u || src_h == 0u) return fail_rel();
        std::lock_guard<std::mutex> lk(m.ahb_mu);
        ahb_entry = m.import_or_get_ahb_locked(static_cast<AHardwareBuffer*>(ahb), src_w, src_h);
        if (!ahb_entry) return fail_rel();
    }
#else
    if (ahb != nullptr) return fail_rel();
    (void)src_w; (void)src_h;
#endif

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
    pc.flags = (p.is_anchor ? 1u : 0u)
             | (p.ref_excludes_l2 ? 2u : 0u)
             | (p.high_efficiency ? 4u : 0u)
             | (p.thermal_eco_me ? 8u : 0u);
    pc.target_bits = (p.ref_excludes_l2 && p.target_reliable_bits > 0u) ? p.target_reliable_bits : p.target_total_bits;
    pc.fixed_delta_q4 = p.fixed_delta_q4;
    for (size_t i = 0; i < kProbeCount; ++i) pc.probe_q4[i] = p.probe_grid_q4[i];

    const uint32_t b0 = std::min(total, cols * uint32_t(std::max(16, p.batch_height_px) / 16));
    const bool recon = p.reconstruct || p.recon_only;
    if (p.read_back_slot_y && recon && !r.luma.buf &&
        !m.make_buf(r.luma, VkDeviceSize(kMaxW) * kMaxH, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Impl::Mem::Readback)) return fail_rel();
    r.luma_bytes = (p.read_back_slot_y && recon) ? p.width * p.height : 0u;
    r.total_sb = total;
    r.b0_sb = b0;
    r.has_recon = recon;
    r.inv_b0 = r.inv_rest = r.inv_luma = false;
    if (p.recon_only) {
        if (p.high_efficiency) {
            auto* hsbs = reinterpret_cast<QuantizedSuperblock*>(r.qsb.mapped);
            for (uint32_t i = 0; i < total; ++i) {
                hsbs[i].reserved[1] = compute_sb_luma_cbf_mask8(hsbs[i], p.ref_excludes_l2);
            }
        }
        m.sync_range(r.qsb, 0, VkDeviceSize(total) * sizeof(QuantizedSuperblock), false);
    }

    // CB_A
    VkCommandBuffer a = r.cb[0];
    m.begin(a);
    if (r.qp) m.vkCmdResetQueryPool(a, r.qp, 0, 4);
    m.barrier_compute(a); // previous frame (slots, probe, coefficient scratch) and the keep-warm tick
    m.stamp(a, r, 0u);
#if defined(__ANDROID__)
    if (ahb_entry != nullptr && !p.recon_only) {
        // Gate M9.7: Acquire AHB image ownership from VK_QUEUE_FAMILY_FOREIGN_EXT (Camera2 ISP)
        // using oldLayout = GENERAL so Mali L2/AFBC/SBWC tile caches are invalidated without discarding ISP contents!
        VkImageMemoryBarrier imb{};
        imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        imb.srcAccessMask = 0;
        imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        imb.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        imb.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imb.srcQueueFamilyIndex = m.ahb_foreign_q ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
        imb.dstQueueFamilyIndex = m.ahb_foreign_q ? m.qfam : VK_QUEUE_FAMILY_IGNORED;
        imb.image = ahb_entry->img;
        imb.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        imb.subresourceRange.levelCount = 1;
        imb.subresourceRange.layerCount = 1;
        m.vkCmdPipelineBarrier(a, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &imb);
        const uint32_t vis_h = (p.height == 1088u) ? 1080u : p.height;
        const Impl::K0Push k0p{p.width, p.height, p.width, vis_h};
        m.vkCmdBindPipeline(a, VK_PIPELINE_BIND_POINT_COMPUTE, m.k0_pipe);
        m.vkCmdBindDescriptorSets(a, VK_PIPELINE_BIND_POINT_COMPUTE, m.k0_layout, 0, 1, &ahb_entry->ds[size_t(ring)], 0, nullptr);
        m.vkCmdPushConstants(a, m.k0_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(k0p), &k0p);
        const uint32_t gx = ((p.width / 8u) + 15u) / 16u;
        const uint32_t gy = ((p.height / 2u) + 7u) / 8u;
        m.vkCmdDispatch(a, gx, gy, 1u);
        // Release AHB image ownership back to VK_QUEUE_FAMILY_FOREIGN_EXT before AImage is returned to Camera2 ISP
        VkImageMemoryBarrier rmb{};
        rmb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        rmb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        rmb.dstAccessMask = 0;
        rmb.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        rmb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        rmb.srcQueueFamilyIndex = m.ahb_foreign_q ? m.qfam : VK_QUEUE_FAMILY_IGNORED;
        rmb.dstQueueFamilyIndex = m.ahb_foreign_q ? VK_QUEUE_FAMILY_FOREIGN_EXT : VK_QUEUE_FAMILY_IGNORED;
        rmb.image = ahb_entry->img;
        rmb.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        rmb.subresourceRange.levelCount = 1;
        rmb.subresourceRange.layerCount = 1;
        m.vkCmdPipelineBarrier(a, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &rmb);
        m.barrier_compute(a);
    }
#endif
    if (!p.recon_only && p.temporal_denoise) {
        if (ahb == nullptr) {
            m.sync_range(r.cur, 0, VkDeviceSize(p.width) * p.height * 3u / 2u, false);
        }
        const bool seed_only = p.is_anchor || !m.prev_raw_valid || m.prev_raw_w != p.width || m.prev_raw_h != p.height;
        m.prev_raw_valid = true;
        m.prev_raw_w     = p.width;
        m.prev_raw_h     = p.height;
        const uint32_t luma_words  = (p.width * p.height) >> 2u;
        const uint32_t total_words = ((p.width * p.height * 3u) >> 1u) >> 2u;
        const Impl::K0bPush k0bp{luma_words, total_words, seed_only ? 1u : 0u, 1u};
        m.vkCmdBindPipeline(a, VK_PIPELINE_BIND_POINT_COMPUTE, m.k0b_pipe);
        m.vkCmdBindDescriptorSets(a, VK_PIPELINE_BIND_POINT_COMPUTE, m.k0b_layout, 0, 1, &r.k0b_ds, 0, nullptr);
        m.vkCmdPushConstants(a, m.k0b_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(k0bp), &k0bp);
        m.vkCmdDispatch(a, (total_words + 63u) / 64u, 1u, 1u);
        m.barrier_compute(a);
    } else if (!p.recon_only && p.is_anchor) {
        m.prev_raw_valid = false;
    }
    m.bind(a, r, pc);
    if (!p.recon_only) {
        m.dispatch(a, Impl::kMe, total, 1u);
        m.barrier_compute(a);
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
        m.barrier_compute(b); // explicit compute barrier before kQuant(b1..b7) on ARM Mali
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
        m.barrier_compute(c); // explicit compute barrier before kRecon reads qsb/slots on ARM Mali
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
    if (release_cb) {
        std::lock_guard<std::mutex> lk(r.inv_mu);
        r.ahb_rel_cb = release_cb;
        r.ahb_rel_ctx = release_ctx;
    }
    if (!m.queue_submit(a, r.fence[0]) || !m.queue_submit(b, r.fence[1])) {
        m.release_ring_ahb(r);
        return false;
    }
    if (recon && !m.queue_submit(c, r.fence[2])) {
        // CB_A is already in flight on the GPU: wait for fence[0] before releasing AImage!
        (void)m.wait_fence(r.fence[0]);
        m.release_ring_ahb(r);
        return false;
    }
    r.submitted = true;
    return true;
}

bool VulkanTxEncoder::wait_batch0(int ring) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!r.submitted) return false;
    {
        std::lock_guard<std::mutex> lk(r.inv_mu);
        if (r.inv_b0) return true;
        if (!impl_->wait_fence(r.fence[0])) return false;
        impl_->sync_range(r.state, 0, kStateWords * sizeof(uint32_t), true);
        impl_->sync_range(r.qsb, 0, VkDeviceSize(r.b0_sb) * sizeof(QuantizedSuperblock), true);
        r.inv_b0 = true;
    }
    impl_->release_ring_ahb(r);
    return true;
}

int VulkanTxEncoder::poll_batch0(int ring, uint64_t timeout_ns) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!r.submitted) return -1;
    {
        std::lock_guard<std::mutex> lk(r.inv_mu);
        if (r.inv_b0) return 1;
        const VkResult vr = impl_->vkWaitForFences(impl_->dev, 1, &r.fence[0], VK_TRUE, timeout_ns);
        if (vr == VK_TIMEOUT) return 0;
        if (vr != VK_SUCCESS) return -1;
        impl_->sync_range(r.state, 0, kStateWords * sizeof(uint32_t), true);
        impl_->sync_range(r.qsb, 0, VkDeviceSize(r.b0_sb) * sizeof(QuantizedSuperblock), true);
        r.inv_b0 = true;
    }
    impl_->release_ring_ahb(r);
    return 1;
}

bool VulkanTxEncoder::wait_rest(int ring) noexcept {
    auto& r = impl_->rings[size_t(ring)];
    if (!r.submitted) return false;
    if (!wait_batch0(ring)) return false;
    std::lock_guard<std::mutex> lk(r.inv_mu);
    if (!r.inv_rest) {
        if (!impl_->wait_fence(r.fence[1])) return false;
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

uint32_t VulkanTxEncoder::b0_sb_count(int ring) const noexcept {
    return impl_->rings[size_t(ring)].b0_sb;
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
