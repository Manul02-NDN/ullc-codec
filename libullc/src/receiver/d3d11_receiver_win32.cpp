#if defined(_WIN32)

#include "ullc/d3d11_receiver.hpp"
#include "ullc/detail/ullc_recon_cs50_hlsl.hpp"
#include "ullc/udp_transport.hpp"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <winsvc.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ullc {

namespace {

using Microsoft::WRL::ComPtr;

inline uint64_t mono_qpc_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline uint64_t pack_luid(LUID l) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(l.HighPart)) << 32u) |
           static_cast<uint64_t>(l.LowPart);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8u));
}

inline std::array<uint8_t, 64> build_pos_of_rank_lut() noexcept {
    std::array<int, 64> order{};
    for (int i = 0; i < 64; ++i) order[size_t(i)] = i;
    std::sort(order.begin(), order.end(), [](int a, int b) {
        const int ua = a / 8, va = a % 8, ub = b / 8, vb = b % 8;
        const int da = ua * ua + va * va, db = ub * ub + vb * vb;
        return (da != db) ? (da < db) : (a < b);
    });
    std::array<uint8_t, 64> out{};
    for (size_t rk = 0; rk < 64u; ++rk) {
        out[rk] = static_cast<uint8_t>(order[rk]);
    }
    return out;
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(16) ReconCBufferCpu {
    uint32_t width;
    uint32_t height;
    uint32_t visible_height;
    uint32_t sb_cols;

    uint32_t sb_rows;
    uint32_t cur_slot;
    uint32_t fallback_slot;
    uint32_t theta_q16;

    uint32_t dy_dc_q4;
    uint32_t dy_l0_q4;
    uint32_t dy_l1_q4;
    uint32_t dy_l2_q4;

    uint32_t duv_l0_q4;
    uint32_t duv_l1_q4;
    uint32_t duv_l2_q4;
    uint32_t frame_delta_q4;

    int32_t  batch_height_px;
    int32_t  eff_y_clean;
    uint32_t ref_excludes_l2;
    uint32_t use_single_step;

    uint32_t pos_of_rank_words[16];
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

struct SbMetaGpu {
    int32_t mv0_packed;
    int32_t mv1_packed;
    int32_t flags_and_slot;
    int32_t reserved;
};

// Partial-frame deadline from a frame's first datagram (see the quiet-gap / next-frame finalize paths in the RX loop)
constexpr uint64_t kPartialFrameDeadlineNs = 40'000'000ULL;
// Minimum silence before the quiet-gap finalize gives up on a frame whose L0 is complete (see the RX loop).
constexpr uint64_t kQuietGapUpperLayersNs = 8'000'000ULL;
constexpr uint32_t kUllcHelloMagic = 0x49484C55u; // "ULHI" optional sender ctrl-port + applied_hold_us beacon
// "ULWK": 8-byte loopback datagram a Secondary process (e.g. `obs64.exe` next to a `LanVidMonitor.exe` Primary) sends
// to the Primary's bound UDP port after an OBS tally change. It only wakes the Primary's IOCP wait so the urgent
// `C(t)` leaves within the 1 ms budget instead of after the next camera packet / IOCP timeout; its payload is ignored.
constexpr uint32_t kUllcWakeMagic  = 0x4B574C55u;

// Sends the "ULWK" wake datagram to 127.0.0.1:`port` (best effort, never blocks).
void send_loopback_wake(uint16_t port, uint16_t stream_id) noexcept {
    if (port == 0u) return;
    ensure_winsock_initialized();
    const SOCKET s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) return;
    sockaddr_in dst{};
    dst.sin_family      = AF_INET;
    dst.sin_port        = htons(port);
    dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    uint8_t wire[8]{};
    std::memcpy(wire, &kUllcWakeMagic, 4u);
    wire[4] = static_cast<uint8_t>(stream_id & 0xFFu);
    wire[5] = static_cast<uint8_t>(stream_id >> 8u);
    (void)::sendto(s, reinterpret_cast<const char*>(wire), int(sizeof(wire)), 0,
                   reinterpret_cast<const sockaddr*>(&dst), int(sizeof(dst)));
    (void)::closesocket(s);
}

// Process-wide book of the engines bound to each stream in THIS process. Several OBS sources may show the same
// camera (a second "LanVid" source created for a camera that already has one). They share one PID, so:
//  - their OBS tally is combined (the highest level wins: one source on Program keeps the camera ON AIR) and
//    published as one value. Before, every engine rewrote its own level into the shared TDMA entry on each loop
//    pass, the effective tally flapped thousands of times per second and the Primary sent a C(t) storm (field
//    exam 2026-12-09: 746 logged flips, ~1000 urgent C(t)/s, camera bitrate thrashing 35M <-> 12M);
//  - `consumer_pids[]` counts processes, so only the last local engine may unregister the PID, clear the bound
//    port and report "last consumer" (LVSP_ULLC_STOP); the others hand over inside the process.
class LocalStreamBook {
public:
    struct Change {
        bool     attached = false;
        uint8_t  before   = 0u;  // combined level of the stream before the call
        uint8_t  after    = 0u;  // combined level after the call
        size_t   left     = 0u;  // engines of this process still bound to the stream
    };

    void attach(const void* who, uint16_t sid, const std::string& sfx, uint8_t lvl) {
        std::lock_guard<std::mutex> lk(mu_);
        m_[who] = Entry{sid, sfx, lvl};
    }

    Change detach(const void* who) {
        std::lock_guard<std::mutex> lk(mu_);
        Change c{};
        auto it = m_.find(who);
        if (it == m_.end()) return c;
        const Entry e = it->second;
        c.attached = true;
        c.before   = combined_locked(e.sid, e.sfx);
        m_.erase(it);
        c.after = combined_locked(e.sid, e.sfx);
        c.left  = count_locked(e.sid, e.sfx);
        return c;
    }

    Change set_level(const void* who, uint8_t lvl) {
        std::lock_guard<std::mutex> lk(mu_);
        Change c{};
        auto it = m_.find(who);
        if (it == m_.end()) return c;
        c.attached        = true;
        c.before          = combined_locked(it->second.sid, it->second.sfx);
        it->second.level  = lvl;
        c.after           = combined_locked(it->second.sid, it->second.sfx);
        c.left            = count_locked(it->second.sid, it->second.sfx);
        return c;
    }

    uint8_t combined_for(const void* who, uint8_t fallback) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = m_.find(who);
        return (it == m_.end()) ? fallback : combined_locked(it->second.sid, it->second.sfx);
    }

private:
    struct Entry {
        uint16_t    sid   = 0u;
        std::string sfx;
        uint8_t     level = 0u;
    };

    uint8_t combined_locked(uint16_t sid, const std::string& sfx) const {
        uint8_t mx = 0u;
        for (const auto& kv : m_) {
            if (kv.second.sid == sid && kv.second.sfx == sfx) mx = std::max(mx, kv.second.level);
        }
        return mx;
    }

    size_t count_locked(uint16_t sid, const std::string& sfx) const {
        size_t n = 0u;
        for (const auto& kv : m_) {
            if (kv.second.sid == sid && kv.second.sfx == sfx) ++n;
        }
        return n;
    }

    mutable std::mutex                  mu_;
    std::map<const void*, Entry>        m_;
};

LocalStreamBook& local_stream_book() {
    static LocalStreamBook book;
    return book;
}

} // namespace

struct UllcD3d11ReceiverEngine::Impl {
    uint32_t    width_          = 0u;
    uint32_t    aligned_height_ = 0u;
    uint32_t    visible_height_ = 0u;
    uint32_t    sb_cols_        = 0u;
    uint32_t    sb_rows_        = 0u;
    uint64_t    adapter_luid_   = 0ull;
    bool        software_adapter_ = false; // WARP / Microsoft Basic Render Driver (VendorId 0x1414, e.g. CI runners)
    std::string adapter_desc_{};

    static constexpr size_t kInFlightBufs = 3u; // Strictly isolated per-frame upload buffers for 3-frame GPU pool
    std::mutex                        d3d_ctx_mu_;
    ComPtr<ID3D11Device>              dev_;
    ComPtr<ID3D11DeviceContext>       ctx_;
    ComPtr<ID3D11ComputeShader>       cs_recon_;
    ComPtr<ID3D11ComputeShader>       cs_deblock_v_;
    ComPtr<ID3D11ComputeShader>       cs_deblock_h_;
    std::array<ComPtr<ID3D11Buffer>, kInFlightBufs>             cb_params_{};

    std::array<ComPtr<ID3D11Buffer>, kInFlightBufs>             buf_q_packed_{};
    std::array<ComPtr<ID3D11ShaderResourceView>, kInFlightBufs> srv_q_packed_{};
    std::array<ComPtr<ID3D11Buffer>, kInFlightBufs>             buf_sb_meta_{};
    std::array<ComPtr<ID3D11ShaderResourceView>, kInFlightBufs> srv_sb_meta_{};
    uint32_t                                                    in_flight_cursor_ = 0u;

    ComPtr<ID3D11Buffer>              buf_slot_y_;
    ComPtr<ID3D11UnorderedAccessView> uav_slot_y_;
    ComPtr<ID3D11Buffer>              buf_slot_cb_;
    ComPtr<ID3D11UnorderedAccessView> uav_slot_cb_;
    ComPtr<ID3D11Buffer>              buf_slot_cr_;
    ComPtr<ID3D11UnorderedAccessView> uav_slot_cr_;
    ComPtr<ID3D11Buffer>              buf_disp_y_;
    ComPtr<ID3D11UnorderedAccessView> uav_disp_y_;
    ComPtr<ID3D11Buffer>              buf_scratch_y_;
    ComPtr<ID3D11UnorderedAccessView> uav_scratch_y_;
    ComPtr<ID3D11Buffer>              buf_scratch_cb_;
    ComPtr<ID3D11UnorderedAccessView> uav_scratch_cb_;
    ComPtr<ID3D11Buffer>              buf_scratch_cr_;
    ComPtr<ID3D11UnorderedAccessView> uav_scratch_cr_;

    // Staging readback buffers (created lazily for `T25` silicon test / hash audit)
    ComPtr<ID3D11Buffer>              stg_y_;
    ComPtr<ID3D11Buffer>              stg_uv_;

    bool                                               direct_shared_uav_ = false;
    ComPtr<ID3D11Texture2D>                            internal_uav_tex_;
    ComPtr<ID3D11UnorderedAccessView>                  internal_uav_view_;
    static constexpr size_t kRing = UllcShmRingLayout::kSlotCount; // 8 KMT textures (multicam sync-delay window)
    std::array<ComPtr<ID3D11Texture2D>, kRing>             shared_tex_{};
    std::array<ComPtr<ID3D11UnorderedAccessView>, kRing>   shared_uav_{};
    std::array<uint64_t, kRing>                        shared_kmt_handles_{};
    uint32_t                                           ring_cursor_ = 0u;

    ComPtr<ID3D11Query> query_event_;
    ComPtr<ID3D11Query> query_disjoint_;
    ComPtr<ID3D11Query> query_ts_start_;
    ComPtr<ID3D11Query> query_ts_end_;
    // One event + timestamp set per shared ring slot: the RX thread submits a frame and polls its completion later,
    // so several frames may be in flight on the GPU without the network thread ever waiting on D3D11.
    std::array<ComPtr<ID3D11Query>, kRing> ring_q_event_{};
    std::array<ComPtr<ID3D11Query>, kRing> ring_q_disjoint_{};
    std::array<ComPtr<ID3D11Query>, kRing> ring_q_t0_{};
    std::array<ComPtr<ID3D11Query>, kRing> ring_q_t1_{};

    std::vector<int32_t>   cpu_q_upload_;
    std::vector<SbMetaGpu> cpu_meta_upload_;
    std::array<uint32_t, 16> packed_pos_lut_{};

    // Live session coordination state
    UllcD3d11ReceiverConfig  cfg_{};
    UllcStreamOwnerMutex     owner_mutex_{};
    UllcSharedFrameRing      shm_ring_{};
    UllcSharedTdmaRegistry   tdma_reg_{};
    HANDLE                   frame_event_      = nullptr;
    Win32UdpIocpRxPool*      active_rx_pool_   = nullptr;
    std::mutex               pool_wake_mu_;
    std::atomic<bool>        running_{false};
    // Owned by Impl (NOT a stack local of start()): rx_thread_ keeps publishing election state every
    // Secondary poll (1 ms) long after start() returns, so a by-reference stack capture would scribble
    // 0x01 into whatever caller frame later reuses that stack slot (Gate M6.1 0xc0000409 post-mortem).
    std::atomic<bool>        initial_election_done_{false};
    std::atomic<bool>        consumer_registered_{false};
    std::atomic<uint16_t>    bound_port_atomic_{0u};
    std::atomic<uint8_t>     local_obs_tally_{0u};
    std::atomic<uint8_t>     pending_ext_epoch_{0u};
    std::atomic<uint32_t>    pending_ext_width_{0u};
    std::atomic<uint32_t>    pending_ext_height_{0u};
    std::atomic<bool>        has_pending_ext_epoch_{false};
    std::atomic<uint8_t>     cam_thermal_level_{0u};
    std::atomic<uint8_t>     cam_battery_pct_{255u};
    std::atomic<uint8_t>     cam_battery_charging_{0u};
    std::atomic<int16_t>     audio_peak_dbfs_x10_{-1200};
    std::atomic<int16_t>     audio_rms_dbfs_x10_{-1200};
    std::atomic<bool>        lvsp_connected_{false};
    std::atomic<uint64_t>    lvsp_connected_since_ns_{0ull};
    std::atomic<bool>        gpu_is_igpu_with_dgpu_{false};
    std::atomic<bool>        qwave_stopped_{false};
    std::atomic<uint32_t>    cam_t_hal_p50_us_{42860u};
    std::atomic<uint16_t>    camera_ctrl_port_{0u};
    std::thread              rx_thread_;

    mutable std::mutex       stats_mu_;
    UllcD3d11ReceiverStats   stats_{};

    // ---- HLSL bytecode cache (%LOCALAPPDATA%\LanVid\hlsl_cache) ----
    // D3DCompile of the three CS 5.0 kernels costs ~1 s per engine start (OBS starts one engine per source, Monitor
    // another). The DXBC depends only on source + entry + profile + flags, so it is cached on disk, keyed by a 64-bit
    // FNV-1a over exactly those; a file is used only if its header, key and payload checksum match, else recompiled.
    static constexpr uint32_t kHlslCacheMagic   = 0x43484C55u; // "ULHC"
    static constexpr uint32_t kHlslCacheVersion = 1u;
    static constexpr UINT     kHlslCompileFlags = D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_ENABLE_STRICTNESS;
    uint32_t shader_cache_hits_ = 0u;

    static uint64_t fnv1a64(const void* data, size_t len, uint64_t h = 0xCBF29CE484222325ull) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 0x100000001B3ull; }
        return h;
    }

    static std::wstring hlsl_cache_dir() {
        wchar_t buf[MAX_PATH]{};
        const DWORD n = ::GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
        if (n == 0u || n >= MAX_PATH) return {};
        std::wstring dir = std::wstring(buf) + L"\\LanVid";
        (void)::CreateDirectoryW(dir.c_str(), nullptr);
        dir += L"\\hlsl_cache";
        (void)::CreateDirectoryW(dir.c_str(), nullptr);
        return dir;
    }

    static std::wstring hlsl_cache_path(const char* entry, uint64_t key) {
        const std::wstring dir = hlsl_cache_dir();
        if (dir.empty()) return {};
        wchar_t name[160]{};
        std::swprintf(name, 160, L"\\ullc_%hs_%016llx.dxbc", entry, static_cast<unsigned long long>(key));
        return dir + name;
    }

    static bool read_hlsl_cache(const std::wstring& path, uint64_t key, std::vector<uint8_t>& out) {
        if (path.empty()) return false;
        FILE* f = nullptr;
        if (::_wfopen_s(&f, path.c_str(), L"rb") != 0 || !f) return false;
        uint32_t hdr[2]{};
        uint64_t k = 0ull, h = 0ull;
        uint32_t sz = 0u;
        bool ok = std::fread(hdr, sizeof(hdr), 1, f) == 1 && hdr[0] == kHlslCacheMagic && hdr[1] == kHlslCacheVersion &&
                  std::fread(&k, sizeof(k), 1, f) == 1 && k == key && std::fread(&sz, sizeof(sz), 1, f) == 1 &&
                  sz > 0u && sz < (4u << 20u);
        if (ok) {
            out.resize(sz);
            ok = std::fread(out.data(), 1, sz, f) == sz && std::fread(&h, sizeof(h), 1, f) == 1 &&
                 h == fnv1a64(out.data(), out.size());
        }
        std::fclose(f);
        return ok;
    }

    static void write_hlsl_cache(const std::wstring& path, uint64_t key, const void* code, size_t size) {
        if (path.empty() || size == 0u) return;
        // Write a private temp file, then rename over the final name: a concurrent reader (OBS and Monitor start
        // together) sees either no file or a complete one.
        wchar_t tmp_suffix[32]{};
        std::swprintf(tmp_suffix, 32, L".%lu.tmp", static_cast<unsigned long>(::GetCurrentProcessId()));
        const std::wstring tmp = path + tmp_suffix;
        FILE* f = nullptr;
        if (::_wfopen_s(&f, tmp.c_str(), L"wb") != 0 || !f) return;
        const uint32_t hdr[2] = {kHlslCacheMagic, kHlslCacheVersion};
        const uint32_t sz = static_cast<uint32_t>(size);
        const uint64_t h = fnv1a64(code, size);
        const bool ok = std::fwrite(hdr, sizeof(hdr), 1, f) == 1 && std::fwrite(&key, sizeof(key), 1, f) == 1 &&
                        std::fwrite(&sz, sizeof(sz), 1, f) == 1 && std::fwrite(code, 1, size, f) == size &&
                        std::fwrite(&h, sizeof(h), 1, f) == 1;
        std::fclose(f);
        if (!ok || !::MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            (void)::DeleteFileW(tmp.c_str());
        }
    }

    bool compile_cs(const char* entry, ComPtr<ID3D11ComputeShader>& out_cs) {
        // Two-level DXBC cache. `D3DCompile` (FXC, O3) of `cs_recon_idct_obmc` costs ~1..2 s of CPU per call.
        //  1) Process-wide: DXBC is device-independent, so each entry point is compiled once per process and only
        //     `CreateComputeShader` runs per device (2 OBS sources, Dual-GPU Yield re-init). The mutex also serialises
        //     concurrent first compiles.
        //  2) On disk (%LOCALAPPDATA%\LanVid\hlsl_cache), keyed by FNV-1a of source / entry / profile / flags, so a
        //     fresh OBS or Monitor process starts in milliseconds instead of a second.
        static std::mutex cache_mu;
        static std::map<std::string, ComPtr<ID3DBlob>> cache;
        std::lock_guard<std::mutex> cache_lk(cache_mu);
        ComPtr<ID3DBlob>& code = cache[entry];
        if (code) {
            ++shader_cache_hits_;
            return SUCCEEDED(dev_->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &out_cs));
        }
        const char* src = detail::kUllcReconCs50Hlsl;
        uint64_t key = fnv1a64(src, std::strlen(src));
        key = fnv1a64(entry, std::strlen(entry) + 1u, key);
        key = fnv1a64("cs_5_0", 7u, key);
        const UINT flags = kHlslCompileFlags;
        key = fnv1a64(&flags, sizeof(flags), key);
        const std::wstring cache_path = hlsl_cache_path(entry, key);
        std::vector<uint8_t> cached;
        if (read_hlsl_cache(cache_path, key, cached) &&
            SUCCEEDED(dev_->CreateComputeShader(cached.data(), cached.size(), nullptr, &out_cs))) {
            ComPtr<ID3DBlob> blob;
            if (SUCCEEDED(::D3DCreateBlob(cached.size(), &blob))) {
                std::memcpy(blob->GetBufferPointer(), cached.data(), cached.size());
                code = blob;
            }
            ++shader_cache_hits_;
            return true;
        }

        ComPtr<ID3DBlob> errs;
        const HRESULT hr = ::D3DCompile(
            detail::kUllcReconCs50Hlsl,
            std::strlen(detail::kUllcReconCs50Hlsl),
            "ullc_recon_cs50.hlsl",
            nullptr,
            nullptr,
            entry,
            "cs_5_0",
            kHlslCompileFlags,
            0,
            &code,
            &errs);
        if (FAILED(hr) || !code) {
            if (errs) {
                std::fprintf(stderr, "[ullc_d3d11] HLSL compile failed (%s): %s\n",
                             entry, static_cast<const char*>(errs->GetBufferPointer()));
            }
            code.Reset();
            return false;
        }
        if (FAILED(dev_->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &out_cs))) {
            return false;
        }
        write_hlsl_cache(cache_path, key, code->GetBufferPointer(), code->GetBufferSize());
        return true;
    }

    bool create_structured_srv(uint32_t elem_bytes, uint32_t elem_count,
                               ComPtr<ID3D11Buffer>& out_buf,
                               ComPtr<ID3D11ShaderResourceView>& out_srv) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth           = elem_bytes * elem_count;
        bd.Usage               = D3D11_USAGE_DEFAULT;
        bd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
        bd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = elem_bytes;
        if (FAILED(dev_->CreateBuffer(&bd, nullptr, &out_buf))) return false;

        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format              = DXGI_FORMAT_UNKNOWN;
        sd.ViewDimension       = D3D11_SRV_DIMENSION_BUFFER;
        sd.Buffer.FirstElement = 0;
        sd.Buffer.NumElements  = elem_count;
        return SUCCEEDED(dev_->CreateShaderResourceView(out_buf.Get(), &sd, &out_srv));
    }

    bool create_structured_uav(uint32_t elem_count,
                               ComPtr<ID3D11Buffer>& out_buf,
                               ComPtr<ID3D11UnorderedAccessView>& out_uav) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth           = 4u * elem_count;
        bd.Usage               = D3D11_USAGE_DEFAULT;
        bd.BindFlags           = D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        bd.StructureByteStride = 4u;
        std::vector<uint32_t> init_mid(elem_count, 128u);
        D3D11_SUBRESOURCE_DATA init_data{init_mid.data(), 0, 0};
        if (FAILED(dev_->CreateBuffer(&bd, &init_data, &out_buf))) return false;

        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format              = DXGI_FORMAT_UNKNOWN;
        ud.ViewDimension       = D3D11_UAV_DIMENSION_BUFFER;
        ud.Buffer.FirstElement = 0;
        ud.Buffer.NumElements  = elem_count;
        return SUCCEEDED(dev_->CreateUnorderedAccessView(out_buf.Get(), &ud, &out_uav));
    }

    void clear_gpu_reference_slots() noexcept {
        if (!ctx_) return;
        const UINT mid[4] = {128u, 128u, 128u, 128u};
        if (uav_slot_y_)  ctx_->ClearUnorderedAccessViewUint(uav_slot_y_.Get(), mid);
        if (uav_slot_cb_) ctx_->ClearUnorderedAccessViewUint(uav_slot_cb_.Get(), mid);
        if (uav_slot_cr_) ctx_->ClearUnorderedAccessViewUint(uav_slot_cr_.Get(), mid);
    }

    bool allocate_frame_resources(uint32_t width, uint32_t visible_height) {
        if (!dev_) return false;
        stg_y_.Reset();
        stg_uv_.Reset();
        for (size_t i = 0; i < kInFlightBufs; ++i) {
            buf_q_packed_[i].Reset();  srv_q_packed_[i].Reset();
            buf_sb_meta_[i].Reset();   srv_sb_meta_[i].Reset();
        }
        buf_slot_y_.Reset();    uav_slot_y_.Reset();
        buf_slot_cb_.Reset();   uav_slot_cb_.Reset();
        buf_slot_cr_.Reset();   uav_slot_cr_.Reset();
        buf_disp_y_.Reset();    uav_disp_y_.Reset();
        buf_scratch_y_.Reset(); uav_scratch_y_.Reset();
        buf_scratch_cb_.Reset();uav_scratch_cb_.Reset();
        buf_scratch_cr_.Reset();uav_scratch_cr_.Reset();
        internal_uav_tex_.Reset();
        internal_uav_view_.Reset();
        for (size_t i = 0; i < kRing; ++i) {
            shared_uav_[i].Reset();
            shared_tex_[i].Reset();
            shared_kmt_handles_[i] = 0ull;
        }

        width_          = (width + 31u) & ~31u;
        visible_height_ = visible_height;
        aligned_height_ = (visible_height + 15u) & ~15u;
        sb_cols_        = width_ / 32u;
        sb_rows_        = aligned_height_ / 16u;

        const uint32_t total_sb   = sb_cols_ * sb_rows_;
        const uint32_t luma_px    = width_ * aligned_height_;
        const uint32_t chroma_px  = (width_ / 2u) * (aligned_height_ / 2u);

        for (size_t i = 0; i < kInFlightBufs; ++i) {
            if (!create_structured_srv(4u, total_sb * 384u, buf_q_packed_[i], srv_q_packed_[i])) return false;
            if (!create_structured_srv(sizeof(SbMetaGpu), total_sb, buf_sb_meta_[i], srv_sb_meta_[i])) return false;
        }
        in_flight_cursor_ = 0u;

        if (!create_structured_uav(kReferenceSlotCount * luma_px, buf_slot_y_, uav_slot_y_)) return false;
        if (!create_structured_uav(kReferenceSlotCount * chroma_px, buf_slot_cb_, uav_slot_cb_)) return false;
        if (!create_structured_uav(kReferenceSlotCount * chroma_px, buf_slot_cr_, uav_slot_cr_)) return false;
        if (!create_structured_uav(luma_px, buf_disp_y_, uav_disp_y_)) return false;
        if (!create_structured_uav(luma_px, buf_scratch_y_, uav_scratch_y_)) return false;
        if (!create_structured_uav(chroma_px, buf_scratch_cb_, uav_scratch_cb_)) return false;
        if (!create_structured_uav(chroma_px, buf_scratch_cr_, uav_scratch_cr_)) return false;

        cpu_q_upload_.assign(size_t(total_sb) * 384u, 0);
        cpu_meta_upload_.assign(total_sb, SbMetaGpu{});

        // Create 8-slot `D3D11_RESOURCE_MISC_SHARED` (`DXGI_FORMAT_B8G8R8A8_TYPELESS`) texture ring (32-bit KMT handles!).
        // CRITICAL FOR OBS STUDIO (`libobs-d3d11`):
        //   - `DXGI_FORMAT_B8G8R8A8_UNORM` (87) is mapped by OBS 33+ to `GS_BGRA_UNORM` (linear!), which prevents
        //     `_SRGB` SRV creation (`E_INVALIDARG`) and causes 5x-8x double-gamma shadow washout under `OBS_SOURCE_SRGB`!
        //   - `DXGI_FORMAT_B8G8R8A8_TYPELESS` (90) is mapped by OBS to `GS_BGRA`, allowing hardware `B8G8R8A8_UNORM_SRGB`
        //     in OBS (`1:1` sRGB round-trip), explicit `B8G8R8A8_UNORM` SRV in LanVid Monitor, and `B8G8R8A8_UNORM` UAV here!
        D3D11_TEXTURE2D_DESC td{};
        td.Width            = width_;
        td.Height           = visible_height_;
        td.MipLevels        = 1u;
        td.ArraySize        = 1u;
        td.Format           = DXGI_FORMAT_B8G8R8A8_TYPELESS;
        td.SampleDesc.Count = 1u;
        td.Usage            = D3D11_USAGE_DEFAULT;
        td.BindFlags        = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
        td.MiscFlags        = D3D11_RESOURCE_MISC_SHARED;

        D3D11_UNORDERED_ACCESS_VIEW_DESC uav_desc{};
        uav_desc.Format             = DXGI_FORMAT_B8G8R8A8_UNORM;
        uav_desc.ViewDimension      = D3D11_UAV_DIMENSION_TEXTURE2D;
        uav_desc.Texture2D.MipSlice = 0u;

        direct_shared_uav_ = true;
        for (size_t i = 0; i < kRing; ++i) {
            if (FAILED(dev_->CreateTexture2D(&td, nullptr, &shared_tex_[i])) ||
                FAILED(dev_->CreateUnorderedAccessView(shared_tex_[i].Get(), &uav_desc, &shared_uav_[i]))) {
                direct_shared_uav_ = false;
                break;
            }
        }

        if (!direct_shared_uav_) {
            for (size_t i = 0; i < kRing; ++i) {
                shared_uav_[i].Reset();
                shared_tex_[i].Reset();
            }
            D3D11_TEXTURE2D_DESC utd = td;
            utd.Format    = DXGI_FORMAT_B8G8R8A8_UNORM;
            utd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            utd.MiscFlags = 0u;
            if (FAILED(dev_->CreateTexture2D(&utd, nullptr, &internal_uav_tex_)) ||
                FAILED(dev_->CreateUnorderedAccessView(internal_uav_tex_.Get(), &uav_desc, &internal_uav_view_))) {
                return false;
            }

            td.Format    = DXGI_FORMAT_B8G8R8A8_TYPELESS;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            td.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
            for (size_t i = 0; i < kRing; ++i) {
                if (FAILED(dev_->CreateTexture2D(&td, nullptr, &shared_tex_[i]))) return false;
            }
        }

        for (size_t i = 0; i < kRing; ++i) {
            ComPtr<IDXGIResource> dxgi_res;
            HANDLE h_shared = nullptr;
            if (FAILED(shared_tex_[i].As(&dxgi_res)) || FAILED(dxgi_res->GetSharedHandle(&h_shared)) || !h_shared) {
                return false;
            }
            shared_kmt_handles_[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_shared));
        }
        ring_cursor_ = 0u;
        return true;
    }

    bool init_d3d11_resources(uint32_t width, uint32_t visible_height, uint64_t required_luid) {
        dev_.Reset();
        ctx_.Reset();
        stg_y_.Reset();
        stg_uv_.Reset();

        const auto pos_lut = build_pos_of_rank_lut();
        for (size_t w = 0; w < 16u; ++w) {
            packed_pos_lut_[w] = uint32_t(pos_lut[w * 4u + 0u])
                               | (uint32_t(pos_lut[w * 4u + 1u]) << 8u)
                               | (uint32_t(pos_lut[w * 4u + 2u]) << 16u)
                               | (uint32_t(pos_lut[w * 4u + 3u]) << 24u);
        }

        ComPtr<IDXGIFactory1> fac1;
        if (FAILED(::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(fac1.GetAddressOf())))) {
            return false;
        }

        ComPtr<IDXGIAdapter1> chosen_adapter;
        if (required_luid != 0ull) {
            for (UINT i = 0;; ++i) {
                ComPtr<IDXGIAdapter1> cand;
                if (fac1->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(cand->GetDesc1(&desc)) && pack_luid(desc.AdapterLuid) == required_luid) {
                    chosen_adapter = cand;
                    break;
                }
            }
        }

        // Developer / test override: `ULLC_D3D11_ADAPTER=<DXGI EnumAdapters1 index>` pins the receiver to one hardware
        // adapter when no LUID is required (two identical GPUs, e.g. 2x GTX 1070 Ti, are otherwise indistinguishable by
        // VRAM and the first one always wins). An OBS-required LUID (Dual-GPU Yield Rule) still takes precedence.
        // Environment-based, so child processes spawned by tests inherit it.
        if (!chosen_adapter) {
            char env_idx[16]{};
            const DWORD n = ::GetEnvironmentVariableA("ULLC_D3D11_ADAPTER", env_idx, sizeof(env_idx));
            if (n > 0u && n < sizeof(env_idx)) {
                char* end = nullptr;
                const unsigned long idx = std::strtoul(env_idx, &end, 10);
                ComPtr<IDXGIAdapter1> cand;
                DXGI_ADAPTER_DESC1 desc{};
                if (end != env_idx && SUCCEEDED(fac1->EnumAdapters1(static_cast<UINT>(idx), &cand)) &&
                    SUCCEEDED(cand->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                    chosen_adapter = cand;
                }
            }
        }

        if (!chosen_adapter) {
            ComPtr<IDXGIAdapter1> hp_pref;
            ComPtr<IDXGIFactory6> fac6;
            if (SUCCEEDED(fac1.As(&fac6))) {
                (void)fac6->EnumAdapterByGpuPreference(
                    0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                    __uuidof(IDXGIAdapter1),
                    reinterpret_cast<void**>(hp_pref.GetAddressOf()));
            }
            SIZE_T best_vram = 0;
            for (UINT i = 0;; ++i) {
                ComPtr<IDXGIAdapter1> cand;
                if (fac1->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(cand->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                    if (!chosen_adapter || desc.DedicatedVideoMemory > best_vram) {
                        best_vram      = desc.DedicatedVideoMemory;
                        chosen_adapter = cand;
                    }
                }
            }
            if (!chosen_adapter) chosen_adapter = hp_pref;
        }
        if (!chosen_adapter) return false;

        DXGI_ADAPTER_DESC1 adesc{};
        (void)chosen_adapter->GetDesc1(&adesc);
        adapter_luid_ = pack_luid(adesc.AdapterLuid);
        software_adapter_ = (adesc.VendorId == 0x1414u) || ((adesc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u);
        char utf8_name[256]{};
        ::WideCharToMultiByte(CP_UTF8, 0, adesc.Description, -1, utf8_name, sizeof(utf8_name), nullptr, nullptr);
        adapter_desc_ = utf8_name;
        gpu_is_igpu_with_dgpu_.store(
            UllcD3d11ReceiverEngine::check_gpu_is_integrated_with_discrete(adapter_luid_),
            std::memory_order_relaxed);
        qwave_stopped_.store(
            UllcD3d11ReceiverEngine::check_qwave_service_stopped(),
            std::memory_order_relaxed);

        const D3D_FEATURE_LEVEL fls[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        D3D_FEATURE_LEVEL got_fl = D3D_FEATURE_LEVEL_11_0;
        const HRESULT hr_dev = ::D3D11CreateDevice(
            chosen_adapter.Get(),
            D3D_DRIVER_TYPE_UNKNOWN,
            nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            fls,
            2u,
            D3D11_SDK_VERSION,
            &dev_,
            &got_fl,
            &ctx_);
        if (FAILED(hr_dev) || !dev_ || !ctx_) return false;

        const auto sh_t0 = std::chrono::steady_clock::now();
        shader_cache_hits_ = 0u;
        if (!compile_cs("cs_recon_idct_obmc", cs_recon_) ||
            !compile_cs("cs_deblock_pass_v", cs_deblock_v_) ||
            !compile_cs("cs_deblock_pass_h_to_bgra", cs_deblock_h_)) {
            return false;
        }
        {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sh_t0).count();
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.shader_init_ms    = ms;
            stats_.shader_cache_hits = shader_cache_hits_;
        }

        D3D11_BUFFER_DESC cbd{};
        cbd.ByteWidth = sizeof(ReconCBufferCpu);
        cbd.Usage     = D3D11_USAGE_DEFAULT;
        cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        for (size_t i = 0; i < kInFlightBufs; ++i) {
            cb_params_[i].Reset();
            if (FAILED(dev_->CreateBuffer(&cbd, nullptr, &cb_params_[i]))) return false;
        }

        if (!allocate_frame_resources(width, visible_height)) return false;

        D3D11_QUERY_DESC qev{D3D11_QUERY_EVENT, 0u};
        D3D11_QUERY_DESC qdj{D3D11_QUERY_TIMESTAMP_DISJOINT, 0u};
        D3D11_QUERY_DESC qts{D3D11_QUERY_TIMESTAMP, 0u};
        if (FAILED(dev_->CreateQuery(&qev, &query_event_)) ||
            FAILED(dev_->CreateQuery(&qdj, &query_disjoint_)) ||
            FAILED(dev_->CreateQuery(&qts, &query_ts_start_)) ||
            FAILED(dev_->CreateQuery(&qts, &query_ts_end_))) {
            return false;
        }
        for (size_t i = 0; i < kRing; ++i) {
            if (FAILED(dev_->CreateQuery(&qev, &ring_q_event_[i])) ||
                FAILED(dev_->CreateQuery(&qdj, &ring_q_disjoint_[i])) ||
                FAILED(dev_->CreateQuery(&qts, &ring_q_t0_[i])) ||
                FAILED(dev_->CreateQuery(&qts, &ring_q_t1_[i]))) {
                return false;
            }
        }
        return true;
    }
};

UllcD3d11ReceiverEngine::UllcD3d11ReceiverEngine() : impl_(std::make_unique<Impl>()) {}

UllcD3d11ReceiverEngine::~UllcD3d11ReceiverEngine() {
    stop();
}

uint64_t UllcD3d11ReceiverEngine::query_device_luid(void* id3d11_device_ptr) noexcept {
    if (!id3d11_device_ptr) return 0ull;
    auto* dev = static_cast<ID3D11Device*>(id3d11_device_ptr);
    ComPtr<IDXGIDevice> dxgi_dev;
    if (FAILED(dev->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(dxgi_dev.GetAddressOf())))) {
        return 0ull;
    }
    ComPtr<IDXGIAdapter> adapter;
    if (FAILED(dxgi_dev->GetAdapter(&adapter)) || !adapter) return 0ull;
    DXGI_ADAPTER_DESC desc{};
    if (FAILED(adapter->GetDesc(&desc))) return 0ull;
    return pack_luid(desc.AdapterLuid);
}

bool UllcD3d11ReceiverEngine::check_gpu_is_integrated_with_discrete(uint64_t adapter_luid) noexcept {
    if (adapter_luid == 0ull) return false;
    ComPtr<IDXGIFactory1> fac1;
    if (FAILED(::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(fac1.GetAddressOf())))) {
        return false;
    }
    bool selected_is_igpu = false;
    bool has_discrete_gpu = false;
    constexpr SIZE_T kIgpuVramMax = SIZE_T(1024ull) * 1024ull * 1024ull;  // <= 1 GB dedicated VRAM
    constexpr SIZE_T kDgpuVramMin = SIZE_T(2048ull) * 1024ull * 1024ull;  // >= 2 GB dedicated VRAM
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> cand;
        if (fac1->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(cand->GetDesc1(&desc))) continue;
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u || desc.VendorId == 0x1414u) continue;
        const uint64_t luid = pack_luid(desc.AdapterLuid);
        const bool is_igpu = (desc.DedicatedVideoMemory <= kIgpuVramMax);
        const bool is_dgpu = (desc.DedicatedVideoMemory >= kDgpuVramMin);
        if (luid == adapter_luid) {
            selected_is_igpu = is_igpu;
        } else if (is_dgpu) {
            has_discrete_gpu = true;
        }
    }
    return selected_is_igpu && has_discrete_gpu;
}

bool UllcD3d11ReceiverEngine::check_qwave_service_stopped() noexcept {
    SC_HANDLE scm = ::OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!scm) return false;
    SC_HANDLE svc = ::OpenServiceW(scm, L"QWAVE", SERVICE_QUERY_STATUS);
    if (!svc) {
        ::CloseServiceHandle(scm);
        return true;
    }
    SERVICE_STATUS st{};
    const BOOL ok = ::QueryServiceStatus(svc, &st);
    ::CloseServiceHandle(svc);
    ::CloseServiceHandle(scm);
    if (!ok) return false;
    return (st.dwCurrentState != SERVICE_RUNNING);
}

bool UllcD3d11ReceiverEngine::init_gpu_only(uint32_t width, uint32_t visible_height, uint64_t required_luid) {
    return impl_->init_d3d11_resources(width, visible_height, required_luid);
}

bool UllcD3d11ReceiverEngine::upload_seed_slot_yuv(uint32_t slot,
                                                   const uint8_t* y_plane,
                                                   const uint8_t* cb_plane,
                                                   const uint8_t* cr_plane) {
    if (!impl_->dev_ || slot >= uint32_t(kReferenceSlotCount) || !y_plane) return false;
    const uint32_t luma_px   = impl_->width_ * impl_->aligned_height_;
    const uint32_t chroma_px = (impl_->width_ / 2u) * (impl_->aligned_height_ / 2u);

    std::vector<uint32_t> tmp_y(luma_px, 128u);
    for (uint32_t i = 0; i < luma_px; ++i) tmp_y[i] = y_plane[i];
    D3D11_BOX box_y{slot * luma_px * 4u, 0u, 0u, (slot + 1u) * luma_px * 4u, 1u, 1u};
    impl_->ctx_->UpdateSubresource(impl_->buf_slot_y_.Get(), 0u, &box_y, tmp_y.data(), 0u, 0u);

    if (cb_plane && cr_plane) {
        std::vector<uint32_t> tmp_cb(chroma_px, 128u), tmp_cr(chroma_px, 128u);
        for (uint32_t i = 0; i < chroma_px; ++i) {
            tmp_cb[i] = cb_plane[i];
            tmp_cr[i] = cr_plane[i];
        }
        D3D11_BOX box_uv{slot * chroma_px * 4u, 0u, 0u, (slot + 1u) * chroma_px * 4u, 1u, 1u};
        impl_->ctx_->UpdateSubresource(impl_->buf_slot_cb_.Get(), 0u, &box_uv, tmp_cb.data(), 0u, 0u);
        impl_->ctx_->UpdateSubresource(impl_->buf_slot_cr_.Get(), 0u, &box_uv, tmp_cr.data(), 0u, 0u);
    }
    return true;
}

bool UllcD3d11ReceiverEngine::reconstruct_frame_gpu(
    std::span<const QuantizedSuperblock> frame_sbs,
    const ReferenceSlotBank* slot_bank,
    uint32_t cur_slot,
    uint32_t fallback_slot,
    uint16_t frame_delta_q4,
    int32_t  batch_height_px,
    int32_t  eff_y_clean,
    bool     ref_excludes_l2,
    bool     gmc_identity,
    bool     use_single_step,
    double&  out_gpu_us,
    uint64_t& out_shared_handle,
    bool     high_efficiency)
{
    // Synchronous form (offline tests / readback paths). The live RX thread uses submit + poll instead.
    uint32_t ring = 0u;
    if (!submit_frame_gpu(frame_sbs, slot_bank, cur_slot, fallback_slot, frame_delta_q4, batch_height_px, eff_y_clean,
                          ref_excludes_l2, gmc_identity, use_single_step, ring, false, nullptr, high_efficiency)) {
        return false;
    }
    (void)poll_frame_gpu(ring, true, out_gpu_us);
    out_shared_handle = impl_->shared_kmt_handles_[ring];
    return true;
}

bool UllcD3d11ReceiverEngine::poll_frame_gpu(uint32_t ring, bool block, double& out_gpu_us) noexcept {
    out_gpu_us = 0.0;
    if (!impl_->ctx_ || ring >= uint32_t(Impl::kRing) || !impl_->ring_q_event_[ring]) return true;
    BOOL ev_done = FALSE;
    for (;;) {
        HRESULT hr = S_FALSE;
        {
            std::lock_guard<std::mutex> dlk(impl_->d3d_ctx_mu_);
            hr = impl_->ctx_->GetData(impl_->ring_q_event_[ring].Get(), &ev_done, sizeof(ev_done),
                                      block ? 0u : UINT(D3D11_ASYNC_GETDATA_DONOTFLUSH));
        }
        if (hr == S_OK && ev_done != FALSE) break;
        if (hr != S_OK && hr != S_FALSE) return true; // device lost: never wedge the caller on a dead query
        if (!block) return false;
        ::SwitchToThread();
    }
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
    {
        std::lock_guard<std::mutex> dlk(impl_->d3d_ctx_mu_);
        for (int spin = 0; spin < 4096; ++spin) {
            if (impl_->ctx_->GetData(impl_->ring_q_disjoint_[ring].Get(), &dj, sizeof(dj), 0u) != S_FALSE) break;
        }
        if (!dj.Disjoint && dj.Frequency > 0ull) {
            UINT64 t0 = 0ull, t1 = 0ull;
            if (impl_->ctx_->GetData(impl_->ring_q_t0_[ring].Get(), &t0, sizeof(t0), 0u) == S_OK &&
                impl_->ctx_->GetData(impl_->ring_q_t1_[ring].Get(), &t1, sizeof(t1), 0u) == S_OK && t1 >= t0) {
                out_gpu_us = (static_cast<double>(t1 - t0) * 1e6) / static_cast<double>(dj.Frequency);
            }
        }
    }
    return true;
}

bool UllcD3d11ReceiverEngine::submit_frame_gpu(
    std::span<const QuantizedSuperblock> frame_sbs,
    const ReferenceSlotBank* slot_bank,
    uint32_t cur_slot,
    uint32_t fallback_slot,
    uint16_t frame_delta_q4,
    int32_t  batch_height_px,
    int32_t  eff_y_clean,
    bool     ref_excludes_l2,
    bool     gmc_identity,
    bool     use_single_step,
    uint32_t& out_ring,
    bool     skip_slot_writeback,
    const bool* clean_slot_mask,
    bool     high_efficiency)
{
    const uint32_t total_sb = impl_->sb_cols_ * impl_->sb_rows_;
    if (!impl_->dev_ || frame_sbs.size() < total_sb || cur_slot >= 5u || fallback_slot >= 5u) return false;

    // 1) Pack quantized coefficients & superblock metadata into contiguous upload arrays.
    //    Gate M9.5: explicitly zero dirty SB coefficients AND guard Inter ref_slot against dirty/uninitialized slots
    //    so lost packets NEVER produce neon green/magenta Intra-0-chroma squares or error propagation!
    for (uint32_t sb = 0u; sb < total_sb; ++sb) {
        const QuantizedSuperblock& qsb = frame_sbs[sb];
        bool is_dirty = slot_bank && (slot_bank->state(int(cur_slot), int(sb)) == SuperblockCleanState::Dirty);
        uint32_t ref_slot = uint32_t(qsb.ref_slot) & 7u;
        if (ref_slot >= 5u) ref_slot = fallback_slot;
        if (!is_dirty && !qsb.is_intra && clean_slot_mask != nullptr && !clean_slot_mask[ref_slot]) {
            // Reference slot is not clean on RX (desync after loss): conceal cleanly from fallback_slot!
            is_dirty = true;
        }

        int32_t* dst_q = &impl_->cpu_q_upload_[size_t(sb) * 384u];
        if (!is_dirty) {
            for (uint32_t p = 0u; p < 384u; ++p) {
                const uint32_t lo = static_cast<uint16_t>(qsb.q[p * 2u + 0u]);
                const uint32_t hi = static_cast<uint16_t>(qsb.q[p * 2u + 1u]);
                dst_q[p] = static_cast<int32_t>(lo | (hi << 16u));
            }
        } else {
            std::memset(dst_q, 0, 384u * sizeof(int32_t));
        }

        const uint32_t mv0 = is_dirty ? 0u : (uint32_t(uint16_t(qsb.mv_diff_qpel[0])) | (uint32_t(uint16_t(qsb.mv_diff_qpel[1])) << 16u));
        const uint32_t mv1 = is_dirty ? 0u : (uint32_t(uint16_t(qsb.mv_diff_qpel[2])) | (uint32_t(uint16_t(qsb.mv_diff_qpel[3])) << 16u));
        const uint32_t he_meta = (high_efficiency && !is_dirty) ? (uint32_t(qsb.reserved[0] & 0x07u) << 16u) : 0u;
        const uint32_t flg = (qsb.is_intra && !is_dirty ? 1u : 0u)
                           | (is_dirty ? 2u : 0u)
                           | (gmc_identity ? 4u : 0u)
                           | (ref_slot << 8u)
                           | he_meta;
        int32_t cbf_packed = 0;
        if (high_efficiency && !is_dirty) {
            const uint8_t cbf_ref = compute_sb_luma_cbf_mask8(qsb, ref_excludes_l2);
            const uint8_t cbf_dsp = ref_excludes_l2 ? compute_sb_luma_cbf_mask8(qsb, false) : cbf_ref;
            cbf_packed = static_cast<int32_t>(uint32_t(cbf_ref) | (uint32_t(cbf_dsp) << 8u));
        }
        impl_->cpu_meta_upload_[sb] = SbMetaGpu{int32_t(mv0), int32_t(mv1), int32_t(flg), cbf_packed};
    }

    const uint32_t ibuf = impl_->in_flight_cursor_ % uint32_t(Impl::kInFlightBufs);
    impl_->in_flight_cursor_ = (impl_->in_flight_cursor_ + 1u) % uint32_t(Impl::kInFlightBufs);

    const uint16_t base_freq_q4 = static_cast<uint16_t>(
        std::clamp<uint32_t>(uint32_t(frame_delta_q4) * 32u, 1u, 65535u));

    ReconCBufferCpu cb{};
    cb.width           = impl_->width_;
    cb.height          = impl_->aligned_height_;
    cb.visible_height  = impl_->visible_height_;
    cb.sb_cols         = impl_->sb_cols_;
    cb.sb_rows         = impl_->sb_rows_;
    cb.cur_slot        = cur_slot;
    cb.fallback_slot   = fallback_slot;
    cb.theta_q16       = kDefaultCentroidThetaQ16;
    cb.dy_dc_q4        = scale_step_q4(base_freq_q4, kDcStepScaleQ8);
    cb.dy_l0_q4        = scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[0]);
    cb.dy_l1_q4        = use_single_step ? base_freq_q4 : scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[1]);
    cb.dy_l2_q4        = scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[2]);
    cb.duv_l0_q4       = scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[0]);
    cb.duv_l1_q4       = scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[1]);
    cb.duv_l2_q4       = scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[2]);
    cb.frame_delta_q4  = frame_delta_q4;
    cb.batch_height_px = batch_height_px;
    cb.eff_y_clean     = eff_y_clean;
    cb.ref_excludes_l2 = (ref_excludes_l2 ? 1u : 0u) | (skip_slot_writeback ? 2u : 0u) | (high_efficiency ? 4u : 0u);
    cb.use_single_step = use_single_step ? 1u : 0u;
    for (size_t i = 0; i < 16u; ++i) cb.pos_of_rank_words[i] = impl_->packed_pos_lut_[i];

    std::lock_guard<std::mutex> dlk(impl_->d3d_ctx_mu_);
    impl_->ctx_->UpdateSubresource(impl_->buf_q_packed_[ibuf].Get(), 0u, nullptr, impl_->cpu_q_upload_.data(), 0u, 0u);
    impl_->ctx_->UpdateSubresource(impl_->buf_sb_meta_[ibuf].Get(), 0u, nullptr, impl_->cpu_meta_upload_.data(), 0u, 0u);
    impl_->ctx_->UpdateSubresource(impl_->cb_params_[ibuf].Get(), 0u, nullptr, &cb, 0u, 0u);

    out_ring            = impl_->ring_cursor_ % uint32_t(Impl::kRing);
    impl_->ring_cursor_ = (impl_->ring_cursor_ + 1u) % uint32_t(Impl::kRing);

    ID3D11Buffer* cbs[1] = {impl_->cb_params_[ibuf].Get()};
    ID3D11ShaderResourceView* srvs[2] = {impl_->srv_q_packed_[ibuf].Get(), impl_->srv_sb_meta_[ibuf].Get()};
    ID3D11UnorderedAccessView* bgra_uav = impl_->direct_shared_uav_
                                              ? impl_->shared_uav_[out_ring].Get()
                                              : impl_->internal_uav_view_.Get();
    ID3D11UnorderedAccessView* uavs[8] = {
        impl_->uav_slot_y_.Get(),
        impl_->uav_slot_cb_.Get(),
        impl_->uav_slot_cr_.Get(),
        impl_->uav_disp_y_.Get(),
        bgra_uav,
        impl_->uav_scratch_y_.Get(),
        impl_->uav_scratch_cb_.Get(),
        impl_->uav_scratch_cr_.Get()
    };

    impl_->ctx_->Begin(impl_->ring_q_disjoint_[out_ring].Get());
    impl_->ctx_->End(impl_->ring_q_t0_[out_ring].Get());

    impl_->ctx_->CSSetConstantBuffers(0u, 1u, cbs);
    impl_->ctx_->CSSetShaderResources(0u, 2u, srvs);
    impl_->ctx_->CSSetUnorderedAccessViews(0u, 8u, uavs, nullptr);

    // Dispatch 1: Dequant + Col->Row E-IDCT + 14-bit ExactOBMC
    impl_->ctx_->CSSetShader(impl_->cs_recon_.Get(), nullptr, 0u);
    impl_->ctx_->Dispatch(impl_->sb_cols_, impl_->sb_rows_, 1u);

    // Dispatch 2 (Global UAV barrier automatically enforced by D3D11 runtime): Pass V Vertical 8x8 Deblock
    impl_->ctx_->CSSetShader(impl_->cs_deblock_v_.Get(), nullptr, 0u);
    impl_->ctx_->Dispatch((impl_->aligned_height_ + 63u) / 64u, (impl_->width_ / 8u) - 1u, 1u);

    // Dispatch 3 (Global UAV barrier automatically enforced by D3D11 runtime): Pass H Horizontal Deblock + BT.709 BGRA8
    impl_->ctx_->CSSetShader(impl_->cs_deblock_h_.Get(), nullptr, 0u);
    impl_->ctx_->Dispatch((impl_->width_ + 63u) / 64u, (impl_->aligned_height_ / 8u) - 1u, 1u);

    // Unbind UAVs before optional in-VRAM CopyResource / cross-process consumption
    ID3D11UnorderedAccessView* null_uavs[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    impl_->ctx_->CSSetUnorderedAccessViews(0u, 8u, null_uavs, nullptr);

    if (!impl_->direct_shared_uav_) {
        impl_->ctx_->CopyResource(impl_->shared_tex_[out_ring].Get(), impl_->internal_uav_tex_.Get());
    }

    impl_->ctx_->End(impl_->ring_q_t1_[out_ring].Get());
    impl_->ctx_->End(impl_->ring_q_disjoint_[out_ring].Get());
    impl_->ctx_->End(impl_->ring_q_event_[out_ring].Get());
    impl_->ctx_->Flush();
    // `shared_tex_[out_ring]` becomes immutable once `ring_q_event_[out_ring]` signals (`poll_frame_gpu`): it is
    // published only then, so no KeyedMutex is needed.
    return true;
}

bool UllcD3d11ReceiverEngine::readback_slot_yuv(uint32_t slot,
                                                std::vector<uint8_t>& out_y,
                                                std::vector<uint8_t>& out_cb,
                                                std::vector<uint8_t>& out_cr) {
    if (!impl_->dev_ || slot >= 5u) return false;
    const uint32_t luma_px   = impl_->width_ * impl_->aligned_height_;
    const uint32_t chroma_px = (impl_->width_ / 2u) * (impl_->aligned_height_ / 2u);

    if (!impl_->stg_y_) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth      = luma_px * 4u;
        bd.Usage          = D3D11_USAGE_STAGING;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(impl_->dev_->CreateBuffer(&bd, nullptr, &impl_->stg_y_))) return false;
    }
    if (!impl_->stg_uv_) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth      = chroma_px * 4u;
        bd.Usage          = D3D11_USAGE_STAGING;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(impl_->dev_->CreateBuffer(&bd, nullptr, &impl_->stg_uv_))) return false;
    }

    auto read_plane = [&](ID3D11Buffer* src_buf, ID3D11Buffer* stg, uint32_t count, std::vector<uint8_t>& dst) -> bool {
        D3D11_BOX box{slot * count * 4u, 0u, 0u, (slot + 1u) * count * 4u, 1u, 1u};
        impl_->ctx_->CopySubresourceRegion(stg, 0u, 0u, 0u, 0u, src_buf, 0u, &box);
        D3D11_MAPPED_SUBRESOURCE map{};
        if (FAILED(impl_->ctx_->Map(stg, 0u, D3D11_MAP_READ, 0u, &map))) return false;
        const auto* words = static_cast<const uint32_t*>(map.pData);
        dst.resize(count);
        for (uint32_t i = 0u; i < count; ++i) dst[i] = static_cast<uint8_t>(words[i] & 0xFFu);
        impl_->ctx_->Unmap(stg, 0u);
        return true;
    };

    return read_plane(impl_->buf_slot_y_.Get(), impl_->stg_y_.Get(), luma_px, out_y) &&
           read_plane(impl_->buf_slot_cb_.Get(), impl_->stg_uv_.Get(), chroma_px, out_cb) &&
           read_plane(impl_->buf_slot_cr_.Get(), impl_->stg_uv_.Get(), chroma_px, out_cr);
}

bool UllcD3d11ReceiverEngine::start(const UllcD3d11ReceiverConfig& cfg) {
    stop();
    impl_->cfg_ = cfg;

    if (!impl_->tdma_reg_.open()) return false;
    const uint64_t now0 = mono_qpc_ns();
    uint64_t target_luid = cfg.obs_required_luid;
    if (cfg.is_obs_host && target_luid != 0ull) {
        impl_->tdma_reg_.publish_obs_required_luid(target_luid, now0);
    } else if (target_luid == 0ull) {
        target_luid = impl_->tdma_reg_.query_obs_required_luid(now0);
    }

    if (!impl_->init_d3d11_resources(cfg.width, cfg.visible_height, target_luid)) {
        return false;
    }
    // Hot-standby GPU warm-up: one throw-away pass of the whole recon chain (q/meta upload -> recon CS -> deblock V/H
    // -> BGRA ring) so the driver JIT-compiles the compute ISA and commits every buffer BEFORE this engine can be elected
    // Primary. Cold, the first post-takeover reconstruct_frame_gpu took 13..20 ms on RX 570 (4 ms steady) - half of the
    // T28 40 ms first-frame budget. Reference slots are then reset to mid-grey (the same state an epoch change leaves)
    // and the ring cursor is rewound, so nothing observable changes. Runs on this thread, before rx_thread_ owns ctx_.
    // Skipped on software rasterizers (WARP 0x1414): a 1080p CPU-emulated pass would cost 100s of ms of start() there.
    auto warm_up_gpu = [this]() {
        if (impl_->software_adapter_) return;
        std::vector<QuantizedSuperblock> zero_sbs(size_t(impl_->sb_cols_) * impl_->sb_rows_);
        double warm_us = 0.0;
        uint64_t warm_h = 0ull;
        (void)reconstruct_frame_gpu(zero_sbs, nullptr, 0u, 0u, 160u,
                                    (impl_->visible_height_ <= 720u) ? 96 : kDefaultBatchHeightPx,
                                    -1, false, true, false, warm_us, warm_h);
        impl_->clear_gpu_reference_slots();
        impl_->ring_cursor_ = 0u;
    };
    warm_up_gpu();
    if (!impl_->owner_mutex_.open(cfg.stream_id, cfg.shm_tag_suffix.c_str())) return false;
    if (!impl_->shm_ring_.open(cfg.stream_id, cfg.shm_tag_suffix.c_str())) return false;

    const uint32_t init_consumers = impl_->shm_ring_.register_consumer();
    impl_->consumer_registered_.store(true, std::memory_order_release);
    local_stream_book().attach(impl_.get(), cfg.stream_id, cfg.shm_tag_suffix,
                               impl_->local_obs_tally_.load(std::memory_order_acquire));
    if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
        uint64_t expected_t0 = 0ull;
        (void)rh->lvsp_session_start_ns.compare_exchange_strong(expected_t0, now0, std::memory_order_acq_rel);
    }

    wchar_t ev_name[128]{};
    if (cfg.shm_tag_suffix.empty()) {
        std::swprintf(ev_name, 128, L"Local\\LanVidUllcFrameEvent_%u", unsigned(cfg.stream_id));
    } else {
        std::swprintf(ev_name, 128, L"Local\\LanVidUllcFrameEvent_%u_%hs",
                      unsigned(cfg.stream_id), cfg.shm_tag_suffix.c_str());
    }
    impl_->frame_event_ = ::CreateEventW(nullptr, FALSE, FALSE, ev_name);
    impl_->has_pending_ext_epoch_.store(false, std::memory_order_relaxed);
    impl_->bound_port_atomic_.store(impl_->shm_ring_.bound_udp_port(), std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu_);
        const double   sh_ms   = impl_->stats_.shader_init_ms;    // measured by init_d3d11_resources above
        const uint32_t sh_hits = impl_->stats_.shader_cache_hits;
        impl_->stats_                  = UllcD3d11ReceiverStats{};
        impl_->stats_.shader_init_ms    = sh_ms;
        impl_->stats_.shader_cache_hits = sh_hits;
        impl_->stats_.adapter_luid     = impl_->adapter_luid_;
        impl_->stats_.active_consumers = init_consumers;
        impl_->stats_.frame_width      = impl_->width_;
        impl_->stats_.frame_height     = impl_->visible_height_;
        impl_->stats_.total_sbs        = impl_->sb_cols_ * impl_->sb_rows_;
    }

    impl_->initial_election_done_.store(false, std::memory_order_relaxed);
    impl_->running_.store(true, std::memory_order_release);
    impl_->rx_thread_ = std::thread([this, warm_up_gpu]() {
        configure_realtime_pacer_thread();
        HighResSubMsSleeper sleeper{};

        Win32UdpIocpRxPool rx_pool{};
        {
            std::lock_guard<std::mutex> plk(impl_->pool_wake_mu_);
            impl_->active_rx_pool_ = &rx_pool;
        }
        bool     sock_open  = false;
        uint16_t bound_port = 0u;

        ReferenceSlotBank slot_bank(int(impl_->width_), int(impl_->aligned_height_));
        EwRlcDecoder fec_dec{};
        AlfFrameRxTracker rx_trk{};
        uint32_t total_sb = impl_->sb_cols_ * impl_->sb_rows_;
        std::vector<QuantizedSuperblock> cur_sbs(total_sb);
        std::vector<AlfPacket> recovered_pkts;
        recovered_pkts.reserve(16u);

        struct HelloMeta {
            bool     valid        = false;
            uint8_t  fid_lsb      = 0u;
            uint8_t  dst_slot     = 0u;
            uint16_t applied_hold = 0u;
            uint64_t echo_tx_ns   = 0ull;
            uint64_t echo_rx_ns   = 0ull; // local arrival of the first beacon carrying `echo_tx_ns`
        };
        std::array<HelloMeta, 16> hello_ring{};

        bool     has_cur_frame         = false;
        uint32_t cur_frame_id          = 0u;
        uint32_t last_finalized_fid    = 0u;
        uint8_t  cur_epoch_id          = 0u;
        bool     epoch_initialized     = false;
        uint32_t cur_ring_gen          = std::max(1u, impl_->shm_ring_.ring_generation());
        uint16_t cur_delta_q4          = 160u;
        int16_t  cur_eff_y_clean       = -1;
        bool     cur_is_anchor         = false;
        bool     cur_ref_excl_l2       = false;
        bool     cur_is_he             = false;
        bool     cur_has_alf_dst_slot  = false;
        uint8_t  cur_alf_dst_slot      = 0u;
        bool     epoch_has_clean_kmt_frame = false;
        uint8_t  cur_active_layers     = 7u;
        uint8_t  cur_b7_expect_mask    = 0u; // active layers of the final batch (7) of the current frame
        uint8_t  cur_b7_done_mask      = 0u; // layers whose LAST batch-7 source packet arrived
        uint64_t sockless_since_ns     = 0ull;
        uint64_t cur_b0_rx_ns          = 0ull;
        uint64_t cur_first_rx_ns       = 0ull;
        uint64_t cur_echo_tx_ns        = 0ull;
        uint64_t cur_echo_rx_ns        = 0ull;
        uint16_t cur_applied_hold      = 0u;
        uint32_t prev_clean_slot       = 0u;
        std::array<bool, 5>     slot_is_clean{false, false, false, false, false};
        std::array<int64_t, 5>  slot_fid{-1, -1, -1, -1, -1};
        std::array<uint16_t, 5> slot_hash16{0u, 0u, 0u, 0u, 0u};

        auto reset_all_slot_states = [&]() noexcept {
            slot_is_clean   = {false, false, false, false, false};
            slot_fid        = {-1, -1, -1, -1, -1};
            slot_hash16     = {0u, 0u, 0u, 0u, 0u};
            prev_clean_slot = 0u;
        };
        auto compute_ack_slot_mask = [&]() noexcept -> uint8_t {
            uint8_t m = 0u;
            for (uint32_t s = 0u; s < 5u; ++s) {
                if (slot_is_clean[s]) m = static_cast<uint8_t>(m | (1u << s));
            }
            return m;
        };
        auto refresh_prev_clean_slot = [&]() noexcept {
            int64_t  best_fid = -1;
            uint32_t best_sl  = 0u;
            for (uint32_t s = 0u; s < 5u; ++s) {
                if (slot_is_clean[s] && slot_fid[s] >= best_fid) {
                    best_fid = slot_fid[s];
                    best_sl  = s;
                }
            }
            prev_clean_slot = best_sl;
        };
        auto invalidate_rx_slot = [&](uint32_t s) noexcept -> bool {
            if (s >= 5u) return false;
            const bool was_clean = slot_is_clean[s];
            slot_is_clean[s] = false;
            slot_fid[s]      = -1;
            slot_hash16[s]   = 0u;
            slot_bank.invalidate_slot(int(s));
            refresh_prev_clean_slot();
            return was_clean;
        };
        uint32_t rolling_inter_slot    = 1u;
        size_t   cur_l2_rx_cnt         = 0u;
        uint64_t last_dgram_ns         = 0ull; // arrival of the latest datagram batch of any kind
        bool     have_peer             = false;
        sockaddr_in ctrl_peer{};

        uint32_t last_urgent_tally_seq = impl_->shm_ring_.urgent_tally_seq();
        uint8_t  last_sent_tally_air   = 0xFFu;
        uint64_t last_shm_stats_ns     = mono_qpc_ns();
        uint64_t prev_rate_ns          = last_shm_stats_ns;
        uint64_t prev_rate_frames      = 0ull;
        uint64_t accum_wire_bytes      = 0ull;
        std::vector<uint32_t> qdel_samples_us;
        qdel_samples_us.reserve(128u);

        // Wi-Fi Overlap Assembly Window (< 100 ms budget): buffers up to 8.5 ms of early Frame N+1 packets
        // while delayed tail / EW-RLC repair packets of Frame N finish arriving over 802.11ac/ax!
        static constexpr uint64_t kNextFrameOverlapGraceNs = 8'500'000ULL;
        static constexpr size_t   kMaxNextFrameStash       = 112u;
        struct StashedDatagram {
            bool     is_fec = false;
            uint32_t fid    = 0u;
            uint16_t len    = 0u;
            uint64_t rx_ns  = 0ull;
            std::array<uint8_t, kEwRlcMaxWireBytes> bytes{};
        };
        std::vector<StashedDatagram> next_stash;
        next_stash.reserve(64u);
        uint64_t next_stash_first_ns = 0ull;
        bool     replaying_stash     = false;
        std::function<void(uint64_t)> flush_next_stash_fn;

        std::function<void(bool)> drain_gpu_pending_fwd; // bound to `drain_gpu_pending` once it is defined below
        auto apply_resolution_or_epoch_change = [&](uint8_t new_epoch, uint32_t new_w, uint32_t new_h, bool from_lvsp_ctrl) {
            const uint32_t aligned_w = (new_w + 31u) & ~31u;
            const bool res_changed = (aligned_w != impl_->width_ || new_h != impl_->visible_height_);
            if (!from_lvsp_ctrl && epoch_initialized && new_epoch != 0u && cur_epoch_id != 0u) {
                const uint8_t behind = static_cast<uint8_t>(cur_epoch_id - new_epoch);
                if (behind >= 1u && behind <= 64u) {
                    return; // Ignore stale UDP packet from an already-superseded epoch (authoritative TCP LVSP always applies!)
                }
            }
            const bool ep_changed = (epoch_initialized && new_epoch != cur_epoch_id) ||
                                    (from_lvsp_ctrl && !epoch_initialized && new_epoch != 0u);
            if (!res_changed && !ep_changed) {
                if (!epoch_initialized) {
                    cur_epoch_id      = new_epoch;
                    epoch_initialized = true;
                    // Publish the camera's first epoch too, not only later switches (Secondary diagnostics).
                    if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                        rh->active_epoch_id.store(cur_epoch_id, std::memory_order_release);
                    }
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    impl_->stats_.epoch_id = cur_epoch_id;
                }
                return;
            }
            if (has_cur_frame) {
                has_cur_frame = false;
            }
            if (drain_gpu_pending_fwd) drain_gpu_pending_fwd(true); // in-flight frames publish with the old geometry
            if (res_changed) {
                if (impl_->allocate_frame_resources(aligned_w, new_h)) {
                    total_sb = impl_->sb_cols_ * impl_->sb_rows_;
                    slot_bank = ReferenceSlotBank(int(impl_->width_), int(impl_->aligned_height_));
                    cur_sbs.assign(total_sb, QuantizedSuperblock{});
                    cur_ring_gen = impl_->shm_ring_.bump_ring_generation(impl_->width_, impl_->visible_height_);
                }
            } else if (ep_changed) {
                slot_bank = ReferenceSlotBank(int(impl_->width_), int(impl_->aligned_height_));
                impl_->clear_gpu_reference_slots();
            }
            cur_epoch_id       = new_epoch;
            epoch_initialized  = true;
            last_finalized_fid = 0u;
            epoch_has_clean_kmt_frame = false;
            reset_all_slot_states();
            hello_ring = {};
            next_stash.clear();
            next_stash_first_ns = 0ull;
            if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                rh->active_epoch_id.store(cur_epoch_id, std::memory_order_release);
            }
            {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                impl_->stats_.frame_width     = impl_->width_;
                impl_->stats_.frame_height    = impl_->visible_height_;
                impl_->stats_.total_sbs       = total_sb;
                impl_->stats_.ring_generation = cur_ring_gen;
                impl_->stats_.epoch_id        = cur_epoch_id;
            }
        };

        auto publish_10hz_live_stats = [&](uint64_t now_ns) {
            if ((now_ns - last_shm_stats_ns) < 100'000'000ULL) return;
            const double dt_s = double(now_ns - prev_rate_ns) * 1e-9;
            prev_rate_ns      = now_ns;
            last_shm_stats_ns = now_ns;

            uint32_t qdel_p99 = 0u;
            if (!qdel_samples_us.empty()) {
                std::sort(qdel_samples_us.begin(), qdel_samples_us.end());
                const size_t idx99 = std::min(qdel_samples_us.size() - 1u, (qdel_samples_us.size() * 99u) / 100u);
                qdel_p99 = qdel_samples_us[idx99];
                qdel_samples_us.clear();
            }

            const uint32_t live_cons = impl_->shm_ring_.active_consumer_count();
            bool fw_blocked = false;
            if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                const uint64_t cam_tx = rh->lvsp_confirmed_tx_frames.load(std::memory_order_acquire);
                const uint64_t t_sess = rh->lvsp_session_start_ns.load(std::memory_order_acquire);
                uint64_t cur_rx_pkts = 0ull;
                {
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    cur_rx_pkts = impl_->stats_.rx_packets;
                }
                if (cur_rx_pkts == 0ull) {
                    if (cam_tx >= 60ull && t_sess > 0ull && now_ns > t_sess &&
                        (now_ns - t_sess) >= 1'500'000'000ULL) {
                        fw_blocked = true;
                    } else if (impl_->lvsp_connected_.load(std::memory_order_acquire)) {
                        const uint64_t t_conn = impl_->lvsp_connected_since_ns_.load(std::memory_order_acquire);
                        if (t_conn > 0ull && now_ns > t_conn && (now_ns - t_conn) >= 1'500'000'000ULL) {
                            fw_blocked = true;
                        }
                    }
                }
            }

            UllcLiveStats ls{};
            const auto live_assign = impl_->tdma_reg_.compute_assignment(impl_->cfg_.stream_id, now_ns);
            {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                impl_->stats_.effective_tally     = (live_assign.effective_tally == TallyState::ProgramOnAir) ? 1u : 0u;
                impl_->stats_.active_tdma_hold_us = live_assign.tx_hold_delay_us;
                const uint64_t df = impl_->stats_.frames_reconstructed - prev_rate_frames;
                prev_rate_frames  = impl_->stats_.frames_reconstructed;
                if (dt_s > 0.02) {
                    impl_->stats_.measured_fps = double(df) / dt_s;
                    impl_->stats_.wire_mbps    = (double(accum_wire_bytes) * 8.0) / (dt_s * 1e6);
                }
                accum_wire_bytes = 0ull;
                if (qdel_p99 > 0u) {
                    impl_->stats_.qdel_p99_ms = double(qdel_p99) * 1e-3;
                }
                impl_->stats_.active_consumers              = live_cons;
                impl_->stats_.bound_udp_port                = bound_port;
                impl_->stats_.ring_generation               = cur_ring_gen;
                impl_->stats_.epoch_id                      = cur_epoch_id;
                impl_->stats_.thermal_level                 = impl_->cam_thermal_level_.load(std::memory_order_relaxed);
                impl_->stats_.battery_pct                   = impl_->cam_battery_pct_.load(std::memory_order_relaxed);
                impl_->stats_.battery_charging              = (impl_->cam_battery_charging_.load(std::memory_order_relaxed) != 0u);
                impl_->stats_.obs_tally_state               = impl_->local_obs_tally_.load(std::memory_order_relaxed);
                const int16_t peak_x10                      = impl_->audio_peak_dbfs_x10_.load(std::memory_order_relaxed);
                const int16_t rms_x10                       = impl_->audio_rms_dbfs_x10_.load(std::memory_order_relaxed);
                impl_->stats_.audio_peak_dbfs               = float(peak_x10) * 0.1f;
                impl_->stats_.audio_rms_dbfs                = float(rms_x10) * 0.1f;
                impl_->stats_.gpu_is_integrated_with_discrete = impl_->gpu_is_igpu_with_dgpu_.load(std::memory_order_relaxed);
                impl_->stats_.qwave_service_stopped         = impl_->qwave_stopped_.load(std::memory_order_relaxed);
                impl_->stats_.cam_t_hal_p50_ms              = double(impl_->cam_t_hal_p50_us_.load(std::memory_order_relaxed)) * 1e-3;
                impl_->stats_.estimated_photon_to_obs_ms    = impl_->stats_.cam_t_hal_p50_ms + 10.0 +
                                                              std::max(4.5, impl_->stats_.qdel_p99_ms) +
                                                              (impl_->stats_.last_gpu_recon_us * 1e-3) + 3.40;
                impl_->stats_.firewall_or_isolation_blocked = fw_blocked;

                ls.updated_qpc_ns                = now_ns;
                ls.rx_packets                    = impl_->stats_.rx_packets;
                ls.frames_reconstructed          = impl_->stats_.frames_reconstructed;
                ls.fec_recovered_pkts            = impl_->stats_.fec_recovered_pkts;
                ls.fps_x100                      = static_cast<uint32_t>(impl_->stats_.measured_fps * 100.0 + 0.5);
                ls.wire_kbps                     = static_cast<uint32_t>(impl_->stats_.wire_mbps * 1000.0 + 0.5);
                ls.qdel_p99_us                   = static_cast<uint32_t>(impl_->stats_.qdel_p99_ms * 1000.0 + 0.5);
                ls.gpu_recon_us                  = static_cast<uint32_t>(impl_->stats_.last_gpu_recon_us + 0.5);
                ls.rans_dec_us                   = static_cast<uint32_t>(impl_->stats_.last_rans_dec_us + 0.5);
                ls.cam_t_hal_p50_us              = impl_->cam_t_hal_p50_us_.load(std::memory_order_relaxed);
                ls.active_tdma_hold_us           = impl_->stats_.active_tdma_hold_us;
                ls.primary_pid                   = detail::current_process_id();
                ls.clean_sbs                     = static_cast<uint16_t>(impl_->stats_.last_clean_sbs);
                ls.total_sbs                     = static_cast<uint16_t>(total_sb);
                ls.bound_udp_port                = bound_port;
                ls.effective_tally               = impl_->stats_.effective_tally;
                ls.epoch_id                      = cur_epoch_id;
                ls.thermal_level                 = impl_->stats_.thermal_level;
                ls.firewall_or_isolation_blocked = fw_blocked ? 1u : 0u;
                ls.qos2_cs6_active               = impl_->stats_.qos2_cs6_active ? 1u : 0u;
                ls.battery_pct                   = impl_->stats_.battery_pct;
                ls.battery_charging              = impl_->stats_.battery_charging ? 1u : 0u;
                ls.obs_tally_state               = impl_->stats_.obs_tally_state;
                ls.diag_flags                    = (impl_->stats_.gpu_is_integrated_with_discrete ? 1u : 0u) |
                                                   (impl_->stats_.qwave_service_stopped ? 2u : 0u);
                ls.wifi_rate_scale_pct           = impl_->stats_.wifi_rate_scale_pct;
                ls.wifi_link_grade               = impl_->stats_.wifi_link_grade;
                ls.audio_peak_dbfs_x10           = peak_x10;
                ls.audio_rms_dbfs_x10            = rms_x10;
            }
            impl_->shm_ring_.publish_live_stats(ls);
        };

        auto resolve_pinned_ctrl_port = [&]() noexcept -> uint16_t {
            uint16_t p = impl_->camera_ctrl_port_.load(std::memory_order_relaxed);
            if (p == 0u) {
                if (const UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                    p = rh->camera_ctrl_port.load(std::memory_order_acquire);
                }
            }
            return p;
        };

        auto apply_pinned_ctrl_port = [&](sockaddr_in& peer) noexcept {
            const uint16_t pinned = resolve_pinned_ctrl_port();
            if (pinned != 0u) {
                peer.sin_port = htons(pinned);
            }
        };

        auto send_feedback_ct_v2 = [&](uint32_t report_fid,
                                       uint8_t  report_slot,
                                       uint16_t report_clean_sbs,
                                       uint16_t missing_l2,
                                       uint64_t echo_ns,
                                       uint64_t echo_rx_ns,
                                       uint64_t slot_fnv64,
                                       uint8_t  epoch_for_fb,
                                       bool     is_urgent_tally,
                                       uint64_t now_for_assign_ns) -> bool {
            if (!have_peer || !sock_open) return false;
            apply_pinned_ctrl_port(ctrl_peer);
            const auto assign = impl_->tdma_reg_.compute_assignment(impl_->cfg_.stream_id, now_for_assign_ns);
            const uint8_t cur_air = (assign.effective_tally == TallyState::ProgramOnAir) ? 1u : 0u;
            const uint8_t mask = compute_ack_slot_mask();

            UllcCtrlFeedbackWire fb{};
            fb.stream_id        = impl_->cfg_.stream_id;
            fb.tally_on_air     = cur_air;
            fb.lost_l2_pkts     = missing_l2;
            fb.tx_hold_delay_us = assign.tx_hold_delay_us;
            // DLSR-style echo: add the receiver's own hold (beacon arrival -> this send) to the camera's timestamp.
            fb.echo_tx_ns       = echo_ns;
            if (echo_ns != 0ull && echo_rx_ns != 0ull) {
                const uint64_t send_ns = mono_qpc_ns();
                if (send_ns > echo_rx_ns && (send_ns - echo_rx_ns) < 1'000'000'000ULL) {
                    fb.echo_tx_ns = echo_ns + (send_ns - echo_rx_ns);
                }
            }
            fb.rx_slot_fnv1a64       = slot_fnv64;
            fb.reserved              = static_cast<uint32_t>(epoch_for_fb) | (static_cast<uint32_t>(total_sb) << 8u);
            fb.ack_slot_mask         = mask;
            fb.has_v2_slot_hashes    = true;
            fb.is_tally_or_idle_ping = is_urgent_tally;
            for (uint32_t s = 0u; s < 5u; ++s) {
                fb.rx_slot_hash16[s] = slot_is_clean[s] ? slot_hash16[s] : 0u;
            }
            if (report_clean_sbs >= total_sb && report_slot < 5u &&
                slot_is_clean[report_slot] && slot_fid[report_slot] == static_cast<int64_t>(report_fid)) {
                fb.acked_frame_id = report_fid;
                fb.acked_slot     = report_slot;
                fb.clean_sb_count = report_clean_sbs;
            } else {
                // Gate M9.9: NEVER send clean_sb_count == total_sb on an urgent/invalidation/partial C(t)!
                // Report the highest processed frame ID (`max(report_fid, last_finalized_fid)`) so V2/ack_slot_mask
                // transmitters know RX has ALREADY evaluated up through `report_fid` and invalidated its slot!
                fb.clean_sb_count = 0u;
                fb.acked_frame_id = std::max(report_fid, last_finalized_fid);
                fb.acked_slot     = (mask != 0u && slot_is_clean[prev_clean_slot])
                                        ? static_cast<uint8_t>(prev_clean_slot)
                                        : 0xFFu;
            }
            {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                fb.rx_frames_total = static_cast<uint32_t>(impl_->stats_.frames_reconstructed + (report_clean_sbs >= total_sb ? 1ull : 0ull));
                fb.fec_recovered   = static_cast<uint32_t>(impl_->stats_.fec_recovered_pkts);
                const uint32_t qdel_ms_u8 = std::min<uint32_t>(255u, static_cast<uint32_t>(impl_->stats_.qdel_p99_ms + 0.5));
                fb.reserved |= (qdel_ms_u8 << 24u);
            }
            uint8_t wire_c[UllcCtrlFeedbackWire::kBytesV2]{};
            serialize_ctrl_feedback_v2(fb, wire_c);
            const bool ok = rx_pool.send_ctrl_cs6(ctrl_peer, wire_c, sizeof(wire_c));
            if (ok) {
                last_sent_tally_air = cur_air;
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                ++impl_->stats_.ctrl_cs6_sent;
                if (is_urgent_tally) ++impl_->stats_.urgent_tally_c_sent;
                impl_->stats_.effective_tally     = cur_air;
                impl_->stats_.active_tdma_hold_us = assign.tx_hold_delay_us;
            }
            return ok;
        };

        auto check_and_send_urgent_tally_c = [&](uint64_t now_ns) {
            const uint32_t cur_useq = impl_->shm_ring_.urgent_tally_seq();
            const auto assign = impl_->tdma_reg_.compute_assignment(impl_->cfg_.stream_id, now_ns);
            const uint8_t cur_air = (assign.effective_tally == TallyState::ProgramOnAir) ? 1u : 0u;
            if (cur_useq == last_urgent_tally_seq && (last_sent_tally_air == 0xFFu || cur_air == last_sent_tally_air)) {
                return;
            }
            last_urgent_tally_seq = cur_useq;
            if (have_peer && sock_open && (cur_air == 1u || cur_air != last_sent_tally_air)) {
                (void)send_feedback_ct_v2(last_finalized_fid, 0xFFu, 0u, 0u, 0ull, 0ull, 0ull, cur_epoch_id, true, now_ns);
            }
        };

        auto all_sbs_have = [&](uint8_t layers) noexcept -> bool {
            for (uint32_t sb = 0u; sb < total_sb; ++sb) {
                if ((rx_trk.sb_layer_rx_mask[sb] & layers) != layers) return false;
            }
            return true;
        };
        auto all_sbs_complete = [&]() noexcept -> bool {
            // The active-layer mask in an ALF header describes its own batch only, and ingest_alf() already marks that
            // batch's inactive layers as received. Testing every SB against the LAST packet's mask closed the frame
            // without its L2 whenever batch 7 carried none and Wi-Fi (L2 = CS1 / AC_BK) delivered L2 behind it.
            return all_sbs_have(7u);
        };

        // ---- Async GPU completion: publish + C(t) once the GPU finished a submitted frame ----
        struct PendingGpuFrame {
            uint32_t ring = 0u, frame_id = 0u, dst_slot = 0u, ack_slot = 0u, total_sb = 0u, width = 0u, vis_h = 0u, ring_gen = 0u;
            uint16_t clean_cnt = 0u, missing_l2 = 0u, hold = 0u;
            uint64_t echo_ns = 0ull, echo_rx_ns = 0ull, b0_rx_ns = 0ull;
            bool     anchor = false, ref_excl_l2 = false, committed = false;
            uint8_t  epoch = 0u;
        };
        static constexpr size_t kMaxGpuInFlight = 3u; // << kRing: a slot being written is never the one a consumer reads
        // A software rasterizer (WARP) runs every queued frame on the same CPU cores as this thread, the camera socket
        // and a Secondary waiting to take over: queueing more than one frame only adds CPU backlog that outlives stop().
        const size_t max_gpu_in_flight = impl_->software_adapter_ ? 1u : kMaxGpuInFlight;
        std::deque<PendingGpuFrame> gpu_pending;

        auto complete_gpu_frame = [&](const PendingGpuFrame& pf, double gpu_us) {
            const uint64_t done_ns = mono_qpc_ns();
            UllcShmRingLayout* rhdr = impl_->shm_ring_.raw_header();
            if (rhdr) {
                rhdr->listen_port       = bound_port;
                rhdr->adapter_luid_low  = static_cast<uint32_t>(impl_->adapter_luid_ & 0xFFFFFFFFull);
                rhdr->adapter_luid_high = static_cast<int32_t>(impl_->adapter_luid_ >> 32u);
            }

            UllcSharedGpuSlot pub{};
            pub.dxgi_shared_handle = impl_->shared_kmt_handles_[pf.ring];
            pub.capture_ts_ns      = pf.echo_ns;
            pub.width              = pf.width;
            pub.height             = pf.vis_h;
            pub.dxgi_format        = 90u; // DXGI_FORMAT_B8G8R8A8_TYPELESS (OBS GS_BGRA _SRGB + Monitor _UNORM)
            pub.protocol_frame_id  = pf.frame_id;
            pub.clean_sbs          = pf.clean_cnt;
            pub.total_sbs          = static_cast<uint16_t>(pf.total_sb);
            pub.flags              = (pf.anchor ? 1u : 0u)
                                   | (pf.ref_excl_l2 ? 2u : 0u)
                                   | (static_cast<uint32_t>(pf.epoch) << 8u)
                                   | (static_cast<uint32_t>(pf.ring_gen & 0xFFFFu) << 16u);
            impl_->shm_ring_.publish_gpu_frame(pub, done_ns);
            if (impl_->frame_event_ != nullptr) {
                ::SetEvent(impl_->frame_event_);
            }

            const bool still_valid_commit = pf.committed && pf.dst_slot < 5u &&
                                            slot_is_clean[pf.dst_slot] &&
                                            slot_fid[pf.dst_slot] == static_cast<int64_t>(pf.frame_id);
            uint64_t slot_hash = 0ull;
            if (impl_->cfg_.compute_slot_hash && still_valid_commit && pf.clean_cnt == pf.total_sb) {
                std::vector<uint8_t> ry, rcb, rcr;
                if (readback_slot_yuv(pf.dst_slot, ry, rcb, rcr)) {
                    slot_hash = ReferenceSlotBank::fnv1a_hash64(ry);
                }
            }

            // Update SHM Quasi-TDMA & OBS Tally and send duplex `QoS2 CS6 C(t)` feedback!
            impl_->tdma_reg_.heartbeat_stream_owner(impl_->cfg_.stream_id, done_ns);
            if (pf.b0_rx_ns != 0ull) {
                impl_->tdma_reg_.observe_batch0_arrival(impl_->cfg_.stream_id, pf.b0_rx_ns, pf.hold, done_ns);
            }
            const auto assign = impl_->tdma_reg_.compute_assignment(impl_->cfg_.stream_id, done_ns);
            (void)send_feedback_ct_v2(pf.frame_id,
                                      still_valid_commit ? static_cast<uint8_t>(pf.dst_slot) : 0xFFu,
                                      still_valid_commit ? pf.clean_cnt : 0u,
                                      pf.missing_l2,
                                      pf.echo_ns,
                                      pf.echo_rx_ns,
                                      slot_hash,
                                      pf.epoch,
                                      false,
                                      done_ns);

            {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                ++impl_->stats_.frames_reconstructed;
                if (!pf.committed || pf.clean_cnt < pf.total_sb) ++impl_->stats_.frames_partial;
                if (pf.anchor) ++impl_->stats_.anchors_received;
                if (impl_->frame_event_ != nullptr) ++impl_->stats_.frame_event_signals;
                impl_->stats_.qos2_cs6_active     = rx_pool.qos2_active();
                impl_->stats_.last_gpu_recon_us   = gpu_us;
                impl_->stats_.last_clean_sbs      = pf.clean_cnt;
                impl_->stats_.active_tdma_hold_us = assign.tx_hold_delay_us;
                impl_->stats_.effective_tally     = (assign.effective_tally == TallyState::ProgramOnAir) ? 1u : 0u;
                if (slot_hash != 0ull) impl_->stats_.last_slot_fnv1a64 = slot_hash;
            }
        };

        // Publish every finished frame in submit order; `block` waits for all of them (resolution change / exit).
        auto drain_gpu_pending = [&](bool block) {
            while (!gpu_pending.empty()) {
                double gus = 0.0;
                if (!poll_frame_gpu(gpu_pending.front().ring, block, gus)) break;
                const PendingGpuFrame pf = gpu_pending.front();
                gpu_pending.pop_front();
                complete_gpu_frame(pf, gus);
            }
        };
        drain_gpu_pending_fwd = drain_gpu_pending;

        auto finalize_current_frame = [&](uint64_t now_ns, int fin_reason = -1) {
            if (!has_cur_frame) return;
            uint32_t dst_slot = cur_is_anchor ? 0u : (((cur_frame_id - 1u) % 4u) + 1u);
            uint16_t eff_hold = cur_applied_hold;
            uint64_t eff_echo = cur_echo_tx_ns;
            uint64_t eff_echo_rx = cur_echo_rx_ns;
            const auto& hm = hello_ring[cur_frame_id & 15u];
            if (hm.valid && hm.fid_lsb == static_cast<uint8_t>(cur_frame_id & 0xFFu)) {
                dst_slot = static_cast<uint32_t>(hm.dst_slot % 5u);
                eff_hold = hm.applied_hold;
                eff_echo = hm.echo_tx_ns;
                eff_echo_rx = hm.echo_rx_ns;
            }
            if (cur_has_alf_dst_slot) {
                dst_slot = static_cast<uint32_t>(cur_alf_dst_slot % 5u);
            }
            (void)rolling_inter_slot;
            last_finalized_fid = std::max(last_finalized_fid, cur_frame_id);

            // Update slot_bank states from `rx_trk` (`Pending/CleanConfirmed` vs `Dirty`)
            uint16_t clean_cnt = 0u;
            uint16_t missing_l2_cnt = 0u;
            uint32_t dirty_l0 = 0u, dirty_l1 = 0u, dirty_l2 = 0u;
            uint32_t u0_present_cnt = 0u, non_intra_u0_cnt = 0u;
            // Gate M9.9: Strict U0-gate + Uncompromising Slot Invalidation + OBS KMT Poison Gate:
            // 1) Missing U0 -> zero is_intra/mv/q and mark Dirty so HLSL copies fallback clean slot (0 colored squares).
            // 2) Non-All-Intra frame referencing ANY invalid/unclean ref_slot -> NEVER commit to VRAM, IMMEDIATELY
            //    invalidate dst_slot (since TX already overwrote TX.slot[dst_slot]), NEVER publish to OBS KMT ring,
            //    and immediately fire urgent C(t) with updated ack_slot_mask + rx_slot_hash16[5].
            // 3) Any !can_commit_slot (partial frame or 3-in-flight overload) -> immediately invalidate dst_slot & send C(t).
            bool ref_chain_valid = true;
            for (uint32_t sb = 0u; sb < total_sb; ++sb) {
                const bool u0_ok  = rx_trk.has_layer(sb, SubbandLayer::L0_Base);
                const bool u1_ok  = rx_trk.has_layer(sb, SubbandLayer::L1_Mid);
                const bool has_l2 = rx_trk.has_layer(sb, SubbandLayer::L2_Detail);
                if (!has_l2) ++missing_l2_cnt; // batches without L2 are already marked by ingest_alf()
                const bool u2_ok  = cur_ref_excl_l2 || has_l2;
                if (!u1_ok) ++dirty_l1;
                if (!u2_ok) ++dirty_l2;
                if (!u0_ok) {
                    ++dirty_l0;
                    cur_sbs[sb].is_intra = 0u;
                    cur_sbs[sb].ref_slot = static_cast<uint8_t>(prev_clean_slot);
                    std::memset(cur_sbs[sb].mv_diff_qpel, 0, sizeof(cur_sbs[sb].mv_diff_qpel));
                    std::memset(cur_sbs[sb].q, 0, sizeof(cur_sbs[sb].q));
                    slot_bank.set_state_direct(int(dst_slot), int(sb), SuperblockCleanState::Dirty);
                } else {
                    ++u0_present_cnt;
                    if (!cur_sbs[sb].is_intra) {
                        ++non_intra_u0_cnt;
                        const uint8_t rsl = cur_sbs[sb].ref_slot;
                        if (!cur_is_anchor && (rsl >= 5u || !slot_is_clean[rsl])) {
                            ref_chain_valid = false;
                        }
                    }
                    if (!u1_ok) {
                        // Zero L1+L2 luma (g=2..15 -> q[64..511]) and L1+L2 chroma (g=17..23 -> q[544..767])
                        std::memset(&cur_sbs[sb].q[64],  0, (512u - 64u)  * sizeof(int16_t));
                        std::memset(&cur_sbs[sb].q[544], 0, (768u - 544u) * sizeof(int16_t));
                    } else if (!u2_ok) {
                        // Zero L2 luma (g=8..15 -> q[256..511]) and L2 chroma (g=20..23 -> q[640..767])
                        std::memset(&cur_sbs[sb].q[256], 0, (512u - 256u) * sizeof(int16_t));
                        std::memset(&cur_sbs[sb].q[640], 0, (768u - 640u) * sizeof(int16_t));
                    }
                    if (u1_ok && u2_ok) {
                        slot_bank.set_state_direct(int(dst_slot), int(sb), SuperblockCleanState::CleanConfirmed);
                        ++clean_cnt;
                    } else {
                        slot_bank.set_state_direct(int(dst_slot), int(sb), SuperblockCleanState::Pending);
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                impl_->stats_.dirty_sb_no_l0 += dirty_l0;
                impl_->stats_.dirty_sb_no_l1 += dirty_l1;
                impl_->stats_.dirty_sb_no_l2 += dirty_l2;
                switch (fin_reason) {
                    case 0: ++impl_->stats_.fin_complete; break;
                    case 1: ++impl_->stats_.fin_next_frame; break;
                    case 2: ++impl_->stats_.fin_quiet_gap; break;
                    case 3: ++impl_->stats_.fin_deadline; break;
                    default: break;
                }
            }
            drain_gpu_pending(false);

            const bool frame_fully_clean  = (clean_cnt == total_sb);
            const bool frame_is_all_intra = cur_is_anchor || (u0_present_cnt == total_sb && non_intra_u0_cnt == 0u);

            // Gate M9.9 Requirement 2.3 + All-Intra Strip Guard: NEVER publish a poisoned Inter frame (`!ref_chain_valid`)
            // or ANY U0/U1-torn frame (`dirty_l0 > 0 || dirty_l1 > 0` once an epoch already has a clean KMT frame) into
            // the OBS/Monitor KMT texture ring! Hold the previous clean KMT frame, invalidate `dst_slot`, and fire urgent `C(t)`.
            const bool torn_u0_or_u1 = (dirty_l0 > 0u || dirty_l1 > 0u);
            if ((!cur_is_anchor && !ref_chain_valid) ||
                (torn_u0_or_u1 && (non_intra_u0_cnt > 0u || epoch_has_clean_kmt_frame))) {
                (void)invalidate_rx_slot(dst_slot);
                impl_->tdma_reg_.heartbeat_stream_owner(impl_->cfg_.stream_id, now_ns);
                (void)send_feedback_ct_v2(cur_frame_id, 0xFFu, 0u, missing_l2_cnt, eff_echo, eff_echo_rx, 0ull, cur_epoch_id, false, now_ns);
                {
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    ++impl_->stats_.frames_partial;
                    if (!cur_is_anchor && !ref_chain_valid) ++impl_->stats_.frames_poison_rejected;
                }
                has_cur_frame = false;
                return;
            }

            if (gpu_pending.size() >= max_gpu_in_flight) {
                // GPU overloaded: drop reconstruction, unconditionally invalidate dst_slot, and send urgent C(t)!
                (void)invalidate_rx_slot(dst_slot);
                impl_->tdma_reg_.heartbeat_stream_owner(impl_->cfg_.stream_id, now_ns);
                (void)send_feedback_ct_v2(cur_frame_id, 0xFFu, 0u, missing_l2_cnt, eff_echo, eff_echo_rx, 0ull, cur_epoch_id, false, now_ns);
                {
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    ++impl_->stats_.gpu_overload_drops;
                }
                has_cur_frame = false;
                return;
            }

            const bool can_commit_slot = frame_fully_clean && (frame_is_all_intra || ref_chain_valid);
            const uint32_t conceal_slot = prev_clean_slot;
            const auto clean_mask_snap  = slot_is_clean;
            const int32_t batch_h_px = (impl_->visible_height_ <= 720u) ? 96 : kDefaultBatchHeightPx;
            const uint64_t recon_t0 = mono_qpc_ns();
            uint32_t out_ring = 0u;
            const bool sub_ok = submit_frame_gpu(cur_sbs, &slot_bank, dst_slot, conceal_slot,
                                                 cur_delta_q4, batch_h_px, cur_eff_y_clean,
                                                 cur_ref_excl_l2, true, false, out_ring,
                                                 !can_commit_slot, clean_mask_snap.data(),
                                                 cur_is_he);
            {
                const double wall_us = static_cast<double>(mono_qpc_ns() - recon_t0) * 1e-3;
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                impl_->stats_.max_recon_wall_us = std::max(impl_->stats_.max_recon_wall_us, wall_us);
            }
            if (sub_ok) {
                if (can_commit_slot) {
                    const uint16_t tag16 = compute_causal_slot_tag16(
                        cur_frame_id, static_cast<uint8_t>(dst_slot), cur_delta_q4, cur_epoch_id);
                    if (cur_is_anchor && dst_slot == 0u) {
                        slot_is_clean = {true, false, false, false, false};
                        slot_fid      = {static_cast<int64_t>(cur_frame_id), -1, -1, -1, -1};
                        slot_hash16   = {tag16, 0u, 0u, 0u, 0u};
                    } else {
                        slot_is_clean[dst_slot] = true;
                        slot_fid[dst_slot]      = static_cast<int64_t>(cur_frame_id);
                        slot_hash16[dst_slot]   = tag16;
                    }
                    prev_clean_slot = dst_slot;
                    epoch_has_clean_kmt_frame = true;
                } else {
                    // Gate M9.9 Requirement 2.1: TX already overwrote TX.slot[dst_slot], so RX.slot[dst_slot] is NOW STALE!
                    // Unconditionally invalidate dst_slot and immediately push out-of-band C(t) with bit dst_slot = 0!
                    (void)invalidate_rx_slot(dst_slot);
                    (void)send_feedback_ct_v2(cur_frame_id, 0xFFu, 0u, missing_l2_cnt, eff_echo, eff_echo_rx, 0ull, cur_epoch_id, false, now_ns);
                }
                if (cur_b0_rx_ns != 0ull && now_ns >= cur_b0_rx_ns && qdel_samples_us.size() < 256u) {
                    qdel_samples_us.push_back(static_cast<uint32_t>((now_ns - cur_b0_rx_ns) / 1000ULL));
                }
                PendingGpuFrame pf{};
                pf.ring = out_ring; pf.frame_id = cur_frame_id; pf.dst_slot = dst_slot;
                pf.ack_slot = can_commit_slot ? dst_slot : prev_clean_slot;
                pf.total_sb = total_sb;
                pf.width = impl_->width_; pf.vis_h = impl_->visible_height_; pf.ring_gen = cur_ring_gen;
                pf.clean_cnt = clean_cnt; pf.missing_l2 = missing_l2_cnt; pf.hold = eff_hold;
                pf.echo_ns = eff_echo; pf.echo_rx_ns = eff_echo_rx; pf.b0_rx_ns = cur_b0_rx_ns;
                pf.anchor = cur_is_anchor; pf.ref_excl_l2 = cur_ref_excl_l2; pf.committed = can_commit_slot;
                pf.epoch = cur_epoch_id;
                gpu_pending.push_back(pf);
                {
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    impl_->stats_.gpu_inflight_max =
                        std::max<uint32_t>(impl_->stats_.gpu_inflight_max, static_cast<uint32_t>(gpu_pending.size()));
                }
                drain_gpu_pending(false);
            } else {
                (void)invalidate_rx_slot(dst_slot);
                (void)send_feedback_ct_v2(cur_frame_id, 0xFFu, 0u, missing_l2_cnt, eff_echo, eff_echo_rx, 0ull, cur_epoch_id, false, now_ns);
            }
            has_cur_frame = false;
        };

        auto begin_new_frame = [&](uint32_t fid, uint64_t rx_ns) {
            if (last_finalized_fid > 0u && fid > last_finalized_fid + 1u) {
                // 100%-lost frame(s) detected via sequence gap: invalidate any dst_slot announced by ULHI beacons!
                bool inv_gap = false;
                for (uint32_t sf = last_finalized_fid + 1u; sf < fid && (sf - last_finalized_fid) <= 16u; ++sf) {
                    const auto& shm = hello_ring[sf & 15u];
                    if (shm.valid && shm.fid_lsb == static_cast<uint8_t>(sf & 0xFFu)) {
                        (void)invalidate_rx_slot(static_cast<uint32_t>(shm.dst_slot % 5u));
                        inv_gap = true;
                    }
                }
                if (inv_gap) {
                    (void)send_feedback_ct_v2(last_finalized_fid, 0xFFu, 0u, 0u, cur_echo_tx_ns, cur_echo_rx_ns, 0ull, cur_epoch_id, false, rx_ns);
                }
            }
            has_cur_frame   = true;
            cur_frame_id    = fid;
            cur_b0_rx_ns    = 0ull;
            cur_first_rx_ns = rx_ns;
            cur_l2_rx_cnt   = 0u;
            cur_is_he       = false;
            cur_has_alf_dst_slot = false;
            cur_alf_dst_slot     = 0u;
            cur_b7_expect_mask = 0u;
            cur_b7_done_mask   = 0u;
            std::fill(cur_sbs.begin(), cur_sbs.end(), QuantizedSuperblock{});
            rx_trk.reset();
            fec_dec.reset_frame(fid);
        };

        auto ingest_alf = [&](std::span<const uint8_t> dgram, uint64_t rx_ns) {
            if (dgram.size() < kAlfHeaderBytes) return;
            const uint8_t  pkt_epoch = unpack_alf_epoch_id(dgram);
            const uint32_t fid       = read_u32_le(dgram.data() + 4u);
            const uint8_t  flg       = dgram[19];
            const bool     is_anc    = (flg & 1u) != 0u;

            // Detect sender stream restart reliably even if fid==1 was reordered/lost or epoch reset back to 1
            const bool sender_restarted =
                (fid == 1u && is_anc && last_finalized_fid > 1u) ||
                (is_anc && fid <= 32u && last_finalized_fid > 32u) ||
                (last_finalized_fid > 180u && (fid + 120u) < last_finalized_fid);
            if (sender_restarted) {
                has_cur_frame       = false;
                if (drain_gpu_pending_fwd) drain_gpu_pending_fwd(true);
                slot_bank           = ReferenceSlotBank(int(impl_->width_), int(impl_->aligned_height_));
                impl_->clear_gpu_reference_slots();
                last_finalized_fid  = 0u;
                cur_epoch_id        = 0u;
                epoch_initialized   = false;
                epoch_has_clean_kmt_frame = false;
                reset_all_slot_states();
                hello_ring          = {};
                next_stash.clear();
                next_stash_first_ns = 0ull;
            }

            if (!sender_restarted && epoch_initialized && pkt_epoch != 0u && cur_epoch_id != 0u) {
                const uint8_t behind = static_cast<uint8_t>(cur_epoch_id - pkt_epoch);
                if (behind >= 1u && behind <= 64u) {
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    ++impl_->stats_.alf_epoch_drops;
                    return; // Drop late tail packet belonging to an older lens/resolution epoch
                }
            }
            const bool     pkt_720p  = unpack_alf_is_720p(dgram);
            const uint32_t pkt_w     = pkt_720p ? 1280u : 1920u;
            const uint32_t pkt_h     = pkt_720p ? 720u  : 1080u;
            apply_resolution_or_epoch_change(pkt_epoch, pkt_w, pkt_h, false);

            if (fid <= last_finalized_fid) {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                ++impl_->stats_.alf_late_drops;
                return; // stale late packet from already-finalized frame
            }
            if (!has_cur_frame) {
                begin_new_frame(fid, rx_ns);
            } else if (fid > cur_frame_id) {
                finalize_current_frame(rx_ns, 1);
                begin_new_frame(fid, rx_ns);
            } else if (fid < cur_frame_id) {
                return;
            }

            cur_delta_q4      = read_u16_le(dgram.data() + 12u);
            {
                const int16_t raw_eff_y = static_cast<int16_t>(read_u16_le(dgram.data() + 14u));
                uint8_t pkt_ds = 0u;
                bool    has_ds = false;
                cur_eff_y_clean = unpack_alf_eff_y_clean(raw_eff_y, &pkt_ds, &has_ds);
                if (has_ds) {
                    cur_has_alf_dst_slot = true;
                    cur_alf_dst_slot     = pkt_ds;
                }
            }
            cur_is_anchor     = is_anc;
            cur_ref_excl_l2   = unpack_alf_ref_excludes_l2(flg);
            cur_is_he         = (read_u32_le(dgram.data()) == kAlfMagicVerHe);
            cur_active_layers = unpack_alf_active_layers(flg);
            if ((dgram[16] & 0x0Fu) == 0u && cur_b0_rx_ns == 0ull) {
                cur_b0_rx_ns = rx_ns;
            }
            if (unpack_alf_layer(flg) == SubbandLayer::L2_Detail) {
                ++cur_l2_rx_cnt;
            }
            const uint16_t sb_start_hdr  = read_u16_le(dgram.data() + 8u);
            const uint16_t sb_count_hdr  = read_u16_le(dgram.data() + 10u);
            if ((dgram[16] & 0x0Fu) == 7u || (uint32_t(sb_start_hdr) + uint32_t(sb_count_hdr) >= total_sb)) {
                // Final-batch bookkeeping for the quiet-gap partial finalize & coalesced slices.
                cur_b7_expect_mask = unpack_alf_active_layers(flg);
                if (dgram[18] != 0u && static_cast<uint8_t>(dgram[17] + 1u) == dgram[18]) {
                    cur_b7_done_mask = static_cast<uint8_t>(cur_b7_done_mask | (1u << static_cast<uint32_t>(unpack_alf_layer(flg))));
                }
            }

            const uint8_t  inactive_bits = static_cast<uint8_t>((~cur_active_layers) & 0x7u);
            const uint64_t d0 = mono_qpc_ns();
            const bool dec_ok = decode_alf_packet_rans4(dgram, 8u, cur_sbs, nullptr, 0, &rx_trk);
            const double dec_us = static_cast<double>(mono_qpc_ns() - d0) * 1e-3;
            if (!dec_ok) {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                ++impl_->stats_.alf_decode_fail;
            }
            if (dec_ok && inactive_bits != 0u) {
                const uint32_t sb_end = std::min<uint32_t>(total_sb, uint32_t(sb_start_hdr) + uint32_t(sb_count_hdr));
                for (uint32_t sb = sb_start_hdr; sb < sb_end; ++sb) {
                    rx_trk.sb_layer_rx_mask[sb] = static_cast<uint8_t>(rx_trk.sb_layer_rx_mask[sb] | inactive_bits);
                }
            }
            {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                impl_->stats_.last_rans_dec_us = dec_us;
            }
        };

        auto process_alf_dgram = [&](const uint8_t* ptr, size_t len, uint64_t rx_ns) {
            AlfPacket src_pkt{};
            src_pkt.size = static_cast<uint16_t>(len);
            std::memcpy(src_pkt.bytes.data(), ptr, len);

            ingest_alf({ptr, len}, rx_ns);

            recovered_pkts.clear();
            fec_dec.observe_source_packet(src_pkt, recovered_pkts);
            for (const auto& rp : recovered_pkts) {
                ingest_alf({rp.bytes.data(), rp.size}, rx_ns);
            }
            if (!recovered_pkts.empty()) {
                std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                impl_->stats_.fec_recovered_pkts += recovered_pkts.size();
            }
            // Zero-wait immediate completion: reconstruct & publish the instant all 4080 SBs arrive!
            if (has_cur_frame && cur_b7_expect_mask != 0u && all_sbs_complete()) {
                const uint64_t fin_ns = mono_qpc_ns();
                finalize_current_frame(fin_ns, 0);
                if (!replaying_stash && !next_stash.empty() && flush_next_stash_fn) {
                    flush_next_stash_fn(fin_ns);
                }
            }
        };

        auto process_fec_dgram = [&](const uint8_t* ptr, size_t len, uint64_t rx_ns) {
            const uint32_t rfid = read_u32_le(ptr + 4u);
            if (rfid <= last_finalized_fid) return;
            if (has_cur_frame && rfid > cur_frame_id) {
                finalize_current_frame(rx_ns, 1);
                begin_new_frame(rfid, rx_ns);
            } else if (!has_cur_frame) {
                begin_new_frame(rfid, rx_ns);
            }
            if (rfid == cur_frame_id) {
                recovered_pkts.clear();
                if (fec_dec.ingest_repair_packet({ptr, len}, recovered_pkts)) {
                    for (const auto& rp : recovered_pkts) {
                        ingest_alf({rp.bytes.data(), rp.size}, rx_ns);
                    }
                    if (!recovered_pkts.empty()) {
                        std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                        impl_->stats_.fec_recovered_pkts += recovered_pkts.size();
                    }
                    if (has_cur_frame && all_sbs_complete()) {
                        const uint64_t fin_ns = mono_qpc_ns();
                        finalize_current_frame(fin_ns, 0);
                        if (!replaying_stash && !next_stash.empty() && flush_next_stash_fn) {
                            flush_next_stash_fn(fin_ns);
                        }
                    }
                }
            }
        };

        flush_next_stash_fn = [&](uint64_t now_ns) {
            if (replaying_stash || next_stash.empty()) return;
            replaying_stash = true;
            std::vector<StashedDatagram> replay;
            replay.swap(next_stash);
            next_stash_first_ns = 0ull;
            for (const auto& sd : replay) {
                if (sd.fid <= last_finalized_fid) continue;
                if (sd.is_fec) process_fec_dgram(sd.bytes.data(), sd.len, sd.rx_ns);
                else process_alf_dgram(sd.bytes.data(), sd.len, sd.rx_ns);
            }
            replaying_stash = false;
            if (has_cur_frame && cur_b7_expect_mask != 0u && all_sbs_complete()) {
                finalize_current_frame(now_ns, 0);
            }
        };

        auto try_stash_early_next_frame = [&](bool is_fec, uint32_t pkt_fid, const uint8_t* ptr, size_t len, uint64_t rx_ns) -> bool {
            if (!has_cur_frame || pkt_fid <= cur_frame_id) return false;
            const uint8_t pkt_ep = is_fec ? cur_epoch_id : unpack_alf_epoch_id({ptr, len});
            const bool same_ep = (!epoch_initialized || pkt_ep == 0u || pkt_ep == cur_epoch_id);
            const bool is_restart = (!is_fec && pkt_fid == 1u && ((ptr[19] & 1u) != 0u));
            if (same_ep && !is_restart && pkt_fid == cur_frame_id + 1u &&
                !all_sbs_complete() &&
                (rx_ns >= cur_first_rx_ns) && ((rx_ns - cur_first_rx_ns) < 26'000'000ULL) &&
                next_stash.size() < kMaxNextFrameStash &&
                (next_stash_first_ns == 0ull || (rx_ns >= next_stash_first_ns && (rx_ns - next_stash_first_ns) < kNextFrameOverlapGraceNs))) {
                if (next_stash_first_ns == 0ull) next_stash_first_ns = rx_ns;
                StashedDatagram sd{};
                sd.is_fec = is_fec;
                sd.fid    = pkt_fid;
                sd.len    = static_cast<uint16_t>(len);
                sd.rx_ns  = rx_ns;
                std::memcpy(sd.bytes.data(), ptr, len);
                next_stash.push_back(sd);
                return true;
            }
            // Grace expired or >= 2 frames ahead: finalize current frame and replay stashed Frame N+1 packets first!
            finalize_current_frame(rx_ns, 1);
            flush_next_stash_fn(rx_ns);
            return false;
        };

        std::array<Win32UdpIocpRxPool::ReceivedDatagram, Win32UdpIocpRxPool::kMaxBatch> batch{};
        bool was_secondary = true;

        while (impl_->running_.load(std::memory_order_acquire)) {
            const uint64_t now_ns = mono_qpc_ns();

            if (impl_->has_pending_ext_epoch_.exchange(false, std::memory_order_acq_rel)) {
                const uint8_t  ext_ep = impl_->pending_ext_epoch_.load(std::memory_order_relaxed);
                const uint32_t ext_w  = impl_->pending_ext_width_.load(std::memory_order_relaxed);
                const uint32_t ext_h  = impl_->pending_ext_height_.load(std::memory_order_relaxed);
                apply_resolution_or_epoch_change(ext_ep, (ext_w > 0u) ? ext_w : impl_->width_,
                                                 (ext_h > 0u) ? ext_h : impl_->visible_height_, true);
            }

            if (impl_->cfg_.is_obs_host && impl_->cfg_.obs_required_luid != 0ull) {
                impl_->tdma_reg_.publish_obs_required_luid(impl_->cfg_.obs_required_luid, now_ns);
            } else if (!impl_->cfg_.is_obs_host) {
                // Dual-GPU Yield Rule (`Audit §1`): if `obs64.exe` launched on discrete GPU with a different LUID,
                // yield Primary ownership immediately and re-init D3D11 on OBS's physical GPU!
                const uint64_t req_luid = impl_->tdma_reg_.query_obs_required_luid(now_ns);
                if (req_luid != 0ull && req_luid != impl_->adapter_luid_) {
                    if (sock_open) { rx_pool.close(); sock_open = false; }
                    gpu_pending.clear(); // their device is being replaced: never publish handles of the old adapter
                    impl_->owner_mutex_.release();
                    (void)impl_->owner_mutex_.open(impl_->cfg_.stream_id, impl_->cfg_.shm_tag_suffix.c_str());
                    if (impl_->init_d3d11_resources(impl_->width_, impl_->visible_height_, req_luid)) warm_up_gpu();
                    total_sb  = impl_->sb_cols_ * impl_->sb_rows_;
                    slot_bank = ReferenceSlotBank(int(impl_->width_), int(impl_->aligned_height_));
                    cur_sbs.assign(total_sb, QuantizedSuperblock{});
                    epoch_has_clean_kmt_frame = false;
                    reset_all_slot_states();
                    hello_ring = {};
                    next_stash.clear();
                    next_stash_first_ns = 0ull;
                    {
                        std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                        impl_->stats_.adapter_luid = impl_->adapter_luid_;
                        impl_->stats_.is_primary   = false;
                    }
                    was_secondary = true;
                    sleeper.sleep_ns(3'000'000ULL);
                    continue;
                }
            }

            const uint8_t obs_lvl = local_stream_book().combined_for(
                impl_.get(), impl_->local_obs_tally_.load(std::memory_order_relaxed));
            if (impl_->cfg_.is_obs_host) {
                impl_->tdma_reg_.update_obs_tally(impl_->cfg_.stream_id, obs_lvl, now_ns);
            } else {
                impl_->tdma_reg_.update_monitor_tally(impl_->cfg_.stream_id, obs_lvl);
            }

            if (!impl_->owner_mutex_.is_primary()) {
                const uint64_t t_try = mono_qpc_ns();
                const auto el = impl_->owner_mutex_.try_acquire_primary();
                if (el == OwnerElectionResult::SecondaryConsumer) {
                    was_secondary = true;
                    const uint16_t shm_p = impl_->shm_ring_.bound_udp_port();
                    if (shm_p != 0u) impl_->bound_port_atomic_.store(shm_p, std::memory_order_release);
                    impl_->initial_election_done_.store(true, std::memory_order_release);
                    sleeper.sleep_ns(1'000'000ULL); // 1.0 ms Secondary poll -> < 5 ms takeover on Primary crash!
                    continue;
                }

                // Elected Primary (or took over via `WAIT_ABANDONED`!):
                //   1) If `shm_ring_.bound_udp_port()` is already set (e.g. `WAIT_ABANDONED` takeover!), strictly inherit
                //      that exact UDP port so the camera NEVER needs reconfiguration (`T28`)!
                //   2) Else if `cfg_.listen_port != 0`, bind `cfg_.listen_port`.
                //   3) Else (`listen_port == 0` Auto), allocate the first free exclusive port in `51220..51235`!
                const uint16_t inherited_port = impl_->shm_ring_.bound_udp_port();
                if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                    const uint32_t sw = rh->frame_width.load(std::memory_order_acquire);
                    const uint32_t sh = rh->frame_height.load(std::memory_order_acquire);
                    if (sw >= 320u && sh >= 240u && (sw != impl_->width_ || sh != impl_->visible_height_)) {
                        (void)impl_->allocate_frame_resources(sw, sh);
                        total_sb  = impl_->sb_cols_ * impl_->sb_rows_;
                        slot_bank = ReferenceSlotBank(int(impl_->width_), int(impl_->aligned_height_));
                        cur_sbs.assign(total_sb, QuantizedSuperblock{});
                    }
                    cur_ring_gen = impl_->shm_ring_.bump_ring_generation(impl_->width_, impl_->visible_height_);
                }

                if (inherited_port != 0u) {
                    for (int retry = 0; retry < 12 && !sock_open; ++retry) {
                        if (rx_pool.open(inherited_port, 4 * 1024 * 1024, false)) {
                            sock_open  = true;
                            bound_port = inherited_port;
                            break;
                        }
                        sleeper.sleep_ns(800'000ULL);
                    }
                } else if (impl_->cfg_.listen_port != 0u) {
                    for (int retry = 0; retry < 10 && !sock_open; ++retry) {
                        if (rx_pool.open(impl_->cfg_.listen_port, 4 * 1024 * 1024, false)) {
                            sock_open  = true;
                            bound_port = impl_->cfg_.listen_port;
                            break;
                        }
                        sleeper.sleep_ns(1'000'000ULL);
                    }
                } else {
                    const uint16_t span = static_cast<uint16_t>(kUllcFirewallPortMax - kUllcFirewallPortMin + 1u);
                    const uint16_t base_off = static_cast<uint16_t>(impl_->cfg_.stream_id % span);
                    for (uint16_t step = 0u; step < span && !sock_open; ++step) {
                        const uint16_t cand = static_cast<uint16_t>(kUllcFirewallPortMin + ((base_off + step) % span));
                        if (rx_pool.open(cand, 4 * 1024 * 1024, true)) {
                            sock_open  = true;
                            bound_port = cand;
                            break;
                        }
                    }
                }

                if (sock_open && bound_port != 0u) {
                    impl_->shm_ring_.set_bound_udp_port(bound_port);
                    impl_->bound_port_atomic_.store(bound_port, std::memory_order_release);
                    impl_->tdma_reg_.heartbeat_stream_owner(impl_->cfg_.stream_id, mono_qpc_ns());
                }
                const double to_ms = static_cast<double>(mono_qpc_ns() - t_try) * 1e-6;
                {
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    impl_->stats_.is_primary      = sock_open;
                    impl_->stats_.bound_udp_port  = bound_port;
                    impl_->stats_.ring_generation = cur_ring_gen;
                    if (el == OwnerElectionResult::PrimaryTakenOverAbandoned || was_secondary) {
                        if (el == OwnerElectionResult::PrimaryTakenOverAbandoned || inherited_port != 0u) {
                            ++impl_->stats_.takeover_events;
                        }
                        impl_->stats_.last_takeover_ms = to_ms;
                    }
                }
                impl_->initial_election_done_.store(true, std::memory_order_release);
                was_secondary = false;
            }

            if (!sock_open) {
                // Elected Primary (owner mutex held) but the UDP bind failed: after `TerminateProcess` of the old
                // Primary its threads die first (mutex -> WAIT_ABANDONED immediately) while its socket handle is
                // closed later during handle-table rundown. Keep retrying the inherited / configured port every
                // 2 ms instead of staying a socket-less Primary until the next restart (Gate M6.1 T32 finding).
                const uint16_t want = impl_->shm_ring_.bound_udp_port() != 0u ? impl_->shm_ring_.bound_udp_port()
                                                                               : impl_->cfg_.listen_port;
                if (want != 0u && rx_pool.open(want, 4 * 1024 * 1024, false)) {
                    sockless_since_ns = 0ull;
                    sock_open  = true;
                    bound_port = want;
                    impl_->shm_ring_.set_bound_udp_port(bound_port);
                    impl_->bound_port_atomic_.store(bound_port, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                    impl_->stats_.is_primary     = true;
                    impl_->stats_.bound_udp_port = bound_port;
                } else {
                    impl_->initial_election_done_.store(true, std::memory_order_release);
                    // The old socket usually vanishes within ~5..20 ms of the crash: poll at 0.5 ms for the first
                    // 50 ms of a socket-less Primary (bind attempts fail in microseconds), then back off to 2 ms.
                    const uint64_t sl_now = mono_qpc_ns();
                    if (sockless_since_ns == 0ull) sockless_since_ns = sl_now;
                    sleeper.sleep_ns((sl_now - sockless_since_ns) < 50'000'000ULL ? 500'000ULL : 2'000'000ULL);
                    continue;
                }
            }

            check_and_send_urgent_tally_c(now_ns);
            publish_10hz_live_stats(now_ns);

            drain_gpu_pending(false);
            // While frames are on the GPU, poll their completion every ~0.25 ms instead of parking up to 1 ms in IOCP.
            size_t got = rx_pool.reap_batch(batch, gpu_pending.empty() ? 1u : 0u);
            if (got == 0u && !gpu_pending.empty()) {
                sleeper.sleep_ns(250'000ULL);
                drain_gpu_pending(false);
                got = rx_pool.reap_batch(batch, 0u);
            }
            const uint64_t rx_ns = mono_qpc_ns();
            check_and_send_urgent_tally_c(rx_ns);
            if (got == 0u) {
                // Quiet-gap partial finalize: every active layer of the final batch (7) delivered its LAST source
                // packet and a full reap period passed without any datagram. Every sender emits a batch's EW-RLC
                // repairs right behind its source packets, so nothing can complete this frame any more -> publish it
                // now instead of waiting for the next frame's first packet / the 6.5 ms deadline. Complete frames
                // never get here (they finalize on their last packet): this only cuts the latency of lossy or
                // mid-frame-joined frames, e.g. the first frame after a WAIT_ABANDONED takeover (T28).
                // L0 and FEC travel in AC_VI, but L2 (ON AIR: CS0) and L1 + L2 (Preview: CS1 / CS0) use lower Wi-Fi access
                // categories and may still be queued in the radio after batch 7. So when L0 is complete, wait for
                // kQuietGapUpperLayersNs of silence; a frame without its L0 (takeover mid-frame, real loss) goes at once.
                if (has_cur_frame && !next_stash.empty() && next_stash_first_ns != 0ull &&
                    (rx_ns >= next_stash_first_ns) && ((rx_ns - next_stash_first_ns) >= kNextFrameOverlapGraceNs)) {
                    finalize_current_frame(rx_ns, 1);
                    flush_next_stash_fn(rx_ns);
                }
                if (has_cur_frame && next_stash.empty() && cur_b7_expect_mask != 0u &&
                    (cur_b7_done_mask & cur_b7_expect_mask) == cur_b7_expect_mask &&
                    ((rx_ns - last_dgram_ns) >= kQuietGapUpperLayersNs || !all_sbs_have(1u))) {
                    finalize_current_frame(rx_ns, 2);
                }
                if (has_cur_frame && (rx_ns - cur_first_rx_ns) >= kPartialFrameDeadlineNs) {
                    finalize_current_frame(rx_ns, 3);
                    flush_next_stash_fn(rx_ns);
                }
                impl_->tdma_reg_.heartbeat_stream_owner(impl_->cfg_.stream_id, rx_ns);
                publish_10hz_live_stats(rx_ns);
                continue;
            }

            last_dgram_ns = rx_ns;
            for (size_t i = 0u; i < got; ++i) {
                const uint8_t* ptr = batch[i].data;
                const size_t   len = batch[i].len;
                accum_wire_bytes += len;
                if (len >= 4u) {
                    const uint32_t magic = read_u32_le(ptr);
                    if (magic == kUllcHelloMagic && len >= 20u) {
                        const uint16_t cport = read_u16_le(ptr + 6u);
                        cur_applied_hold     = read_u16_le(ptr + 8u);
                        const uint64_t echo_now = static_cast<uint64_t>(read_u32_le(ptr + 12u)) |
                                                  (static_cast<uint64_t>(read_u32_le(ptr + 16u)) << 32u);
                        if (echo_now != cur_echo_tx_ns) cur_echo_rx_ns = rx_ns;
                        cur_echo_tx_ns = echo_now;
                        if ((ptr[10] & 0x80u) != 0u) {
                            auto& hm = hello_ring[ptr[11] & 15u];
                            // Each frame beacon is sent twice (batch 0 and 4) with the same stamp: keep the first arrival.
                            const bool repeat = hm.valid && hm.fid_lsb == ptr[11] && hm.echo_tx_ns == echo_now;
                            hm.valid        = true;
                            hm.fid_lsb      = ptr[11];
                            hm.dst_slot     = static_cast<uint8_t>(ptr[10] & 0x07u);
                            hm.applied_hold = cur_applied_hold;
                            hm.echo_tx_ns   = echo_now;
                            if (!repeat) hm.echo_rx_ns = rx_ns;
                        }
                        ctrl_peer = batch[i].peer;
                        if (cport != 0u) ctrl_peer.sin_port = htons(cport);
                        apply_pinned_ctrl_port(ctrl_peer);
                        have_peer = true;
                        const bool is_idle_probe = ((ptr[10] & 0x80u) == 0u);
                        bool sent_ulhi_ct = false;
                        // Gate M9.9 Requirement 2.2: 30-byte V2 ULHI carries tx_slot_hash16[0..4] at bytes 20..29.
                        // Catch 100%-lost frames immediately by checking non-in-flight slots for hash divergence!
                        if (len >= 30u) {
                            uint8_t inflight_mask = 0u;
                            if (!is_idle_probe) {
                                inflight_mask |= static_cast<uint8_t>(1u << ((ptr[10] & 0x07u) % 5u));
                            }
                            if (has_cur_frame) {
                                const auto& chm = hello_ring[cur_frame_id & 15u];
                                const uint32_t c_dst = cur_has_alf_dst_slot
                                    ? static_cast<uint32_t>(cur_alf_dst_slot % 5u)
                                    : ((chm.valid && chm.fid_lsb == static_cast<uint8_t>(cur_frame_id & 0xFFu))
                                           ? static_cast<uint32_t>(chm.dst_slot % 5u)
                                           : (cur_is_anchor ? 0u : (((cur_frame_id - 1u) % 4u) + 1u)));
                                inflight_mask |= static_cast<uint8_t>(1u << c_dst);
                            }
                            for (const auto& pf : gpu_pending) {
                                if (pf.committed && pf.dst_slot < 5u) {
                                    inflight_mask |= static_cast<uint8_t>(1u << pf.dst_slot);
                                }
                            }
                            bool inv_ulhi = false;
                            for (uint32_t s = 0u; s < 5u; ++s) {
                                if ((inflight_mask & (1u << s)) != 0u) continue;
                                const uint16_t tx_h16 = read_u16_le(ptr + 20u + s * 2u);
                                if (slot_is_clean[s] && tx_h16 != 0u && tx_h16 != slot_hash16[s]) {
                                    (void)invalidate_rx_slot(s);
                                    inv_ulhi = true;
                                }
                            }
                            if (inv_ulhi) {
                                (void)send_feedback_ct_v2(last_finalized_fid, 0xFFu, 0u, 0u, cur_echo_tx_ns, cur_echo_rx_ns, 0ull, cur_epoch_id, false, rx_ns);
                                sent_ulhi_ct = true;
                            }
                        }
                        if (len >= 32u && ptr[30] >= 1u && ptr[30] <= 100u) {
                            std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                            impl_->stats_.wifi_rate_scale_pct = ptr[30];
                            impl_->stats_.wifi_link_grade     = static_cast<uint8_t>(std::min<uint8_t>(2u, ptr[31]));
                        }
                        // Immediately answer idle / Warm-Standby / startup ULHI probes so transmitters wake in < 5 ms
                        // and learn exact Tally + RTT before Frame 1 (eliminating Warm-Standby mutual deadlock!).
                        if (is_idle_probe && !sent_ulhi_ct) {
                            (void)send_feedback_ct_v2(last_finalized_fid, 0xFFu, 0u, 0u, cur_echo_tx_ns, cur_echo_rx_ns, 0ull, cur_epoch_id, true, rx_ns);
                        }
                    } else if (magic == kUllcWakeMagic) {
                        accum_wire_bytes -= len; // Cross-process tally wake: `check_and_send_urgent_tally_c` above did the work
                    } else if ((magic == kAlfMagicVer || magic == kAlfMagicVerHe) && len <= kAlfMaxDatagramBytes) {
                        // Gate M6 §2.3: Never allow U2 (CS0) or U1 (CS1) source ports on 4-socket Darwin TX
                        // to hijack `ctrl_peer`! If LVSP supplied `camera_ctrl_port`, force `sin_port` to it;
                        // in signalless mode, only seed `ctrl_peer` from `SubbandLayer::L0_Base` (`fd_cs4`).
                        if (!have_peer && len >= kAlfHeaderBytes) {
                            const uint16_t pinned = resolve_pinned_ctrl_port();
                            if (pinned != 0u) {
                                ctrl_peer          = batch[i].peer;
                                ctrl_peer.sin_port = htons(pinned);
                                have_peer          = true;
                            } else if (unpack_alf_layer(ptr[19]) == SubbandLayer::L0_Base) {
                                ctrl_peer = batch[i].peer;
                                have_peer = true;
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                            ++impl_->stats_.rx_packets;
                            ++impl_->stats_.alf_rx_pkts;
                        }
                        if (len >= kAlfHeaderBytes) {
                            const uint32_t afid = read_u32_le(ptr + 4u);
                            if (!try_stash_early_next_frame(false, afid, ptr, len, rx_ns)) {
                                process_alf_dgram(ptr, len, rx_ns);
                            }
                        }
                    } else if (magic == kEwRlcMagicVer && len <= kEwRlcMaxWireBytes) {
                        if (!have_peer) {
                            ctrl_peer = batch[i].peer;
                            apply_pinned_ctrl_port(ctrl_peer);
                            have_peer = true;
                        }
                        {
                            std::lock_guard<std::mutex> lk(impl_->stats_mu_);
                            ++impl_->stats_.rx_packets;
                        }
                        if (len >= 8u) {
                            const uint32_t rfid = read_u32_le(ptr + 4u);
                            if (!try_stash_early_next_frame(true, rfid, ptr, len, rx_ns)) {
                                process_fec_dgram(ptr, len, rx_ns);
                            }
                        }
                    }
                }
                rx_pool.repost_slot(batch[i].slot_id);
            }
        }

        // Graceful hand-over (`stop()`): free the UDP port and the owner mutex FIRST so a Secondary can re-elect and
        // re-bind within its 1 ms poll. The in-flight partial frame is dropped rather than finalized: finalizing costs
        // a GPU reconstruct on the way out and would publish into a ring whose next owner may already be writing.
        {
            std::lock_guard<std::mutex> plk(impl_->pool_wake_mu_);
            impl_->active_rx_pool_ = nullptr;
        }
        if (sock_open) rx_pool.close();
        // Frames still on the GPU are discarded unpublished (no C(t), no ring index): the next owner bumps the ring
        // generation and publishes its own textures, so these only finish writing this engine's own shared textures,
        // which the D3D11 runtime keeps alive until the GPU is done. Waiting for them here would delay the hand-over.
        gpu_pending.clear();
        // Unregister BEFORE the mutex release: an in-process successor (same PID, T38) re-registers right after it.
        impl_->tdma_reg_.unregister_stream_owner(impl_->cfg_.stream_id);
        impl_->owner_mutex_.release();
    });

    // Wait up to 30 ms for initial Primary/Secondary election + UDP port binding so `is_primary()` and
    // `bound_udp_port()` are immediately valid when `start()` returns!
    const uint64_t wait_t0 = mono_qpc_ns();
    while (!impl_->initial_election_done_.load(std::memory_order_acquire) &&
           (mono_qpc_ns() - wait_t0) < 30'000'000ULL) {
        ::Sleep(0);
    }
    return true;
}

bool UllcD3d11ReceiverEngine::stop_and_check_last_consumer() {
    if (!impl_) return true;
    impl_->running_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> plk(impl_->pool_wake_mu_);
        if (impl_->active_rx_pool_ != nullptr) impl_->active_rx_pool_->wake();
    }
    if (impl_->frame_event_ != nullptr) {
        ::SetEvent(impl_->frame_event_);
    }
    if (impl_->rx_thread_.joinable()) {
        impl_->rx_thread_.join();
    }
    if (impl_->frame_event_ != nullptr) {
        ::CloseHandle(impl_->frame_event_);
        impl_->frame_event_ = nullptr;
    }
    bool was_last = true;
    const LocalStreamBook::Change local = local_stream_book().detach(impl_.get());
    if (impl_->consumer_registered_.exchange(false, std::memory_order_acq_rel)) {
        if (local.left > 0u) {
            // Another source of this process still shows the camera: keep the PID, the port and the session; its
            // engine takes the Primary role over in-process on the same port.
            was_last = false;
            if (local.after != local.before) {
                if (impl_->cfg_.is_obs_host) {
                    impl_->tdma_reg_.update_obs_tally(impl_->cfg_.stream_id, local.after, mono_qpc_ns());
                } else {
                    impl_->tdma_reg_.update_monitor_tally(impl_->cfg_.stream_id, local.after);
                }
                impl_->shm_ring_.request_urgent_tally_push();
                send_loopback_wake(impl_->shm_ring_.bound_udp_port(), impl_->cfg_.stream_id);
            }
        } else {
            was_last = impl_->shm_ring_.unregister_consumer_and_check_last();
        }
        if (was_last) {
            impl_->shm_ring_.set_bound_udp_port(0u);
            if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                rh->lvsp_confirmed_tx_frames.store(0ull, std::memory_order_relaxed);
                rh->lvsp_session_start_ns.store(0ull, std::memory_order_relaxed);
                rh->camera_ctrl_port.store(0u, std::memory_order_relaxed);
            }
        }
    }
    impl_->bound_port_atomic_.store(0u, std::memory_order_relaxed);
    impl_->camera_ctrl_port_.store(0u, std::memory_order_relaxed);
    return was_last;
}

void UllcD3d11ReceiverEngine::stop() {
    (void)stop_and_check_last_consumer();
}

void UllcD3d11ReceiverEngine::set_obs_tally_state(uint8_t obs_level) noexcept {
    const uint8_t prev_lvl = impl_->local_obs_tally_.exchange(obs_level, std::memory_order_acq_rel);
    // Combined over every engine of this process bound to the same stream (see `LocalStreamBook`).
    const LocalStreamBook::Change c = local_stream_book().set_level(impl_.get(), obs_level);
    const uint8_t before = c.attached ? c.before : prev_lvl;
    const uint8_t after  = c.attached ? c.after  : obs_level;
    if (impl_->cfg_.is_obs_host) {
        impl_->tdma_reg_.update_obs_tally(impl_->cfg_.stream_id, after, mono_qpc_ns());
    } else {
        impl_->tdma_reg_.update_monitor_tally(impl_->cfg_.stream_id, after);
    }
    if (after != before) {
        impl_->shm_ring_.request_urgent_tally_push();
        {
            std::lock_guard<std::mutex> plk(impl_->pool_wake_mu_);
            if (impl_->active_rx_pool_ != nullptr) {
                impl_->active_rx_pool_->wake();
            }
        }
        // A Secondary has no socket of its own: wake the Primary process through its bound UDP port.
        if (!is_primary()) {
            if (const UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
                send_loopback_wake(rh->bound_udp_port.load(std::memory_order_acquire), impl_->cfg_.stream_id);
            }
        }
    }
}

void UllcD3d11ReceiverEngine::notify_epoch_info(uint8_t epoch_id, uint32_t width, uint32_t height,
                                                uint8_t thermal_level, uint32_t cam_t_hal_p50_us) noexcept {
    impl_->cam_thermal_level_.store(thermal_level, std::memory_order_relaxed);
    if (cam_t_hal_p50_us > 0u) {
        impl_->cam_t_hal_p50_us_.store(cam_t_hal_p50_us, std::memory_order_relaxed);
    }
    impl_->pending_ext_epoch_.store(epoch_id, std::memory_order_relaxed);
    impl_->pending_ext_width_.store(width, std::memory_order_relaxed);
    impl_->pending_ext_height_.store(height, std::memory_order_relaxed);
    impl_->has_pending_ext_epoch_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> plk(impl_->pool_wake_mu_);
    if (impl_->active_rx_pool_ != nullptr) {
        impl_->active_rx_pool_->wake();
    }
}

void UllcD3d11ReceiverEngine::notify_lvsp_camera_tx_frames(uint64_t tx_frames_sent) noexcept {
    if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
        rh->lvsp_confirmed_tx_frames.store(tx_frames_sent, std::memory_order_release);
        if (rh->lvsp_session_start_ns.load(std::memory_order_relaxed) == 0ull) {
            rh->lvsp_session_start_ns.store(mono_qpc_ns(), std::memory_order_release);
        }
    }
}

void UllcD3d11ReceiverEngine::notify_battery_status(uint8_t battery_pct, bool charging) noexcept {
    impl_->cam_battery_pct_.store(battery_pct, std::memory_order_relaxed);
    impl_->cam_battery_charging_.store(charging ? 1u : 0u, std::memory_order_relaxed);
}

void UllcD3d11ReceiverEngine::notify_audio_levels(float peak_dbfs, float rms_dbfs) noexcept {
    const float cp = std::clamp(peak_dbfs, -120.0f, 0.0f);
    const float cr = std::clamp(rms_dbfs, -120.0f, 0.0f);
    impl_->audio_peak_dbfs_x10_.store(static_cast<int16_t>(cp * 10.0f), std::memory_order_relaxed);
    impl_->audio_rms_dbfs_x10_.store(static_cast<int16_t>(cr * 10.0f), std::memory_order_relaxed);
}

void UllcD3d11ReceiverEngine::notify_lvsp_connected(bool connected) noexcept {
    const bool prev = impl_->lvsp_connected_.exchange(connected, std::memory_order_acq_rel);
    if (connected && !prev) {
        impl_->lvsp_connected_since_ns_.store(mono_qpc_ns(), std::memory_order_release);
    } else if (!connected) {
        impl_->lvsp_connected_since_ns_.store(0ull, std::memory_order_release);
    }
}

void UllcD3d11ReceiverEngine::notify_camera_ctrl_port(uint16_t canonical_ctrl_port) noexcept {
    impl_->camera_ctrl_port_.store(canonical_ctrl_port, std::memory_order_release);
    if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
        rh->camera_ctrl_port.store(canonical_ctrl_port, std::memory_order_release);
    }
    std::lock_guard<std::mutex> plk(impl_->pool_wake_mu_);
    if (impl_->active_rx_pool_ != nullptr) {
        impl_->active_rx_pool_->wake();
    }
}

bool UllcD3d11ReceiverEngine::is_primary() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->stats_mu_);
    return impl_->stats_.is_primary;
}

uint16_t UllcD3d11ReceiverEngine::bound_udp_port() const noexcept {
    const uint16_t p = impl_->bound_port_atomic_.load(std::memory_order_acquire);
    return (p != 0u) ? p : impl_->shm_ring_.bound_udp_port();
}

uint32_t UllcD3d11ReceiverEngine::ring_generation() const noexcept {
    return impl_->shm_ring_.ring_generation();
}

uint32_t UllcD3d11ReceiverEngine::active_consumer_count() noexcept {
    return impl_->shm_ring_.active_consumer_count();
}

bool UllcD3d11ReceiverEngine::acquire_latest_shared_frame(uint64_t min_seq_exclusive,
                                                          UllcSharedGpuSlot& out_slot) const noexcept {
    return impl_->shm_ring_.acquire_latest_gpu_frame(min_seq_exclusive, out_slot);
}

bool UllcD3d11ReceiverEngine::acquire_shared_frame_delayed(uint64_t min_seq_exclusive, uint32_t delay_frames,
                                                           UllcSharedGpuSlot& out_slot) const noexcept {
    return impl_->shm_ring_.acquire_delayed_gpu_frame(min_seq_exclusive, delay_frames, out_slot);
}

bool UllcD3d11ReceiverEngine::wait_for_shared_frame(uint64_t min_seq_exclusive,
                                                    uint32_t timeout_ms) const noexcept {
    const UllcShmRingLayout* hdr = impl_->shm_ring_.raw_header();
    if (hdr && hdr->published_seq.load(std::memory_order_acquire) > min_seq_exclusive) {
        return true;
    }
    if (impl_->frame_event_ != nullptr && timeout_ms > 0u) {
        (void)::WaitForSingleObject(impl_->frame_event_, static_cast<DWORD>(timeout_ms));
    }
    hdr = impl_->shm_ring_.raw_header();
    return hdr && hdr->published_seq.load(std::memory_order_acquire) > min_seq_exclusive;
}

uint64_t UllcD3d11ReceiverEngine::adapter_luid() const noexcept {
    return impl_->adapter_luid_;
}

std::string UllcD3d11ReceiverEngine::adapter_description() const {
    return impl_->adapter_desc_;
}

UllcD3d11ReceiverStats UllcD3d11ReceiverEngine::stats() const noexcept {
    UllcD3d11ReceiverStats out{};
    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu_);
        out = impl_->stats_;
    }
    out.ring_generation = impl_->shm_ring_.ring_generation();
    if (!out.is_primary) {
        UllcLiveStats ls{};
        if (impl_->shm_ring_.read_live_stats(ls)) {
            out.bound_udp_port                = ls.bound_udp_port;
            out.rx_packets                    = ls.rx_packets;
            out.frames_reconstructed          = ls.frames_reconstructed;
            out.fec_recovered_pkts            = ls.fec_recovered_pkts;
            out.measured_fps                  = double(ls.fps_x100) * 0.01;
            out.wire_mbps                     = double(ls.wire_kbps) * 0.001;
            out.qdel_p99_ms                   = double(ls.qdel_p99_us) * 1e-3;
            out.last_gpu_recon_us             = double(ls.gpu_recon_us);
            out.last_rans_dec_us              = double(ls.rans_dec_us);
            out.cam_t_hal_p50_ms              = double(ls.cam_t_hal_p50_us) * 1e-3;
            out.active_tdma_hold_us           = ls.active_tdma_hold_us;
            out.last_clean_sbs                = ls.clean_sbs;
            out.total_sbs                     = ls.total_sbs;
            out.effective_tally               = ls.effective_tally;
            out.epoch_id                      = ls.epoch_id;
            out.thermal_level                 = ls.thermal_level;
            out.battery_pct                   = ls.battery_pct;
            out.battery_charging              = (ls.battery_charging != 0u);
            out.obs_tally_state               = ls.obs_tally_state;
            out.wifi_rate_scale_pct           = (ls.wifi_rate_scale_pct >= 1u && ls.wifi_rate_scale_pct <= 100u)
                                                    ? ls.wifi_rate_scale_pct
                                                    : 100u;
            out.wifi_link_grade               = std::min<uint8_t>(2u, ls.wifi_link_grade);
            out.audio_peak_dbfs               = float(ls.audio_peak_dbfs_x10) * 0.1f;
            out.audio_rms_dbfs                = float(ls.audio_rms_dbfs_x10) * 0.1f;
            out.firewall_or_isolation_blocked = (ls.firewall_or_isolation_blocked != 0u);
            out.gpu_is_integrated_with_discrete = ((ls.diag_flags & 1u) != 0u);
            out.qwave_service_stopped         = ((ls.diag_flags & 2u) != 0u);
            out.qos2_cs6_active               = (ls.qos2_cs6_active != 0u);
            out.estimated_photon_to_obs_ms    = out.cam_t_hal_p50_ms + 10.0 +
                                                std::max(4.5, out.qdel_p99_ms) +
                                                (out.last_gpu_recon_us * 1e-3) + 3.40;
        }
        if (UllcShmRingLayout* rh = impl_->shm_ring_.raw_header()) {
            out.frame_width  = rh->frame_width.load(std::memory_order_acquire);
            out.frame_height = rh->frame_height.load(std::memory_order_acquire);
        }
    }
    return out;
}

} // namespace ullc

#endif // defined(_WIN32)
