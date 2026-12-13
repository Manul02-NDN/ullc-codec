#pragma once

// Gate M5 Cross-Process Receiver Coordination (`obs-lanvid` + `LanVid Monitor`):
//   1. `UllcStreamOwnerMutex` (`Local\LanVidUllcOwner_<stream_id>`):
//      Elects strictly ONE Primary UDP/C(t) owner per `stream_id` on a Windows Studio PC.
//      If the Primary (`obs64.exe`) exits or crashes, Windows NT hands `WAIT_ABANDONED` immediately (< 1 ms)
//      to `lanvid-monitor.exe` so socket + `C(t)` ownership transfers seamlessly in < 20 ms with 1.0x Wi-Fi airtime.
//   2. `UllcSharedFrameRing` (`Local\LanVidUllcShm_<stream_id>`, <= 4 KB):
//      Lock-free triple-buffered `DXGI Shared Handle` (`ID3D11Texture2D`, `DXGI_FORMAT_B8G8R8A8_UNORM`) ring
//      allowing secondary local apps to bind the already-reconstructed GPU texture in < 0.05 ms with 0 PCIe copies
//      and 0 duplicate `rans4`/GPU decoding.
//   3. `UllcSharedTdmaRegistry` (`Local\LanVidTdmaTable`, <= 1 KB):
//      Shared multi-process camera registry & OBS Tally aggregator computing a unified collision-free Quasi-TDMA
//      phase grid `\phi_k = floor(k * T_frame_us / N_active)` across all active cameras regardless of owning process.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "ullc/rans4.hpp"

namespace ullc {

// Deterministic 16-bit non-zero `stream_id` (`1..65535`) derived from a camera's 128-bit UUID string.
// Guarantees `obs64.exe` and `LanVidMonitor.exe` independently compute the identical `stream_id` for the same camera!
constexpr uint16_t fnv1a_16_nonzero(std::string_view camera_uuid) noexcept {
    uint32_t h = 2166136261u;
    for (unsigned char c : camera_uuid) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + ('a' - 'A'));
        h ^= static_cast<uint32_t>(c);
        h *= 16777619u;
    }
    const uint16_t folded = static_cast<uint16_t>((h >> 16u) ^ (h & 0xFFFFu));
    return (folded != 0u) ? folded : 1u;
}

// Fixed Windows Firewall UDP port pool (`51220..51235` -> up to 16 simultaneous ULLC cameras under one Firewall rule)
inline constexpr uint16_t kUllcFirewallPortMin = 51220u;
inline constexpr uint16_t kUllcFirewallPortMax = 51235u;

enum class OwnerElectionResult : uint8_t {
    SecondaryConsumer         = 0, // Another live local process owns the UDP socket & C(t) loop
    PrimaryAcquired           = 1, // Cleanly elected Primary owner
    PrimaryTakenOverAbandoned = 2  // Previous Primary crashed (`WAIT_ABANDONED`); immediately take over UDP socket!
};

class UllcStreamOwnerMutex {
public:
    UllcStreamOwnerMutex() noexcept = default;
    UllcStreamOwnerMutex(const UllcStreamOwnerMutex&) = delete;
    UllcStreamOwnerMutex& operator=(const UllcStreamOwnerMutex&) = delete;

    ~UllcStreamOwnerMutex() { release(); }

    bool open(uint16_t stream_id, const char* tag_suffix = "") noexcept {
        release();
        stream_id_ = stream_id;
#if defined(_WIN32)
        wchar_t wname[128]{};
        if (tag_suffix && tag_suffix[0] != '\0') {
            std::swprintf(wname, 128, L"Local\\LanVidUllcOwner_%u_%hs", unsigned(stream_id), tag_suffix);
        } else {
            std::swprintf(wname, 128, L"Local\\LanVidUllcOwner_%u", unsigned(stream_id));
        }
        mutex_ = ::CreateMutexW(nullptr, FALSE, wname);
        return mutex_ != nullptr;
#else
        char path[128]{};
        if (tag_suffix && tag_suffix[0] != '\0') {
            std::snprintf(path, sizeof(path), "/tmp/lanvid_ullc_owner_%u_%s.lock", unsigned(stream_id), tag_suffix);
        } else {
            std::snprintf(path, sizeof(path), "/tmp/lanvid_ullc_owner_%u.lock", unsigned(stream_id));
        }
        fd_ = ::open(path, O_CREAT | O_RDWR, 0666);
        return fd_ >= 0;
#endif
    }

    OwnerElectionResult try_acquire_primary() noexcept {
        if (owns_primary_) return OwnerElectionResult::PrimaryAcquired;
#if defined(_WIN32)
        if (!mutex_) return OwnerElectionResult::SecondaryConsumer;
        const DWORD rc = ::WaitForSingleObject(mutex_, 0);
        if (rc == WAIT_OBJECT_0) {
            owns_primary_ = true;
            return OwnerElectionResult::PrimaryAcquired;
        }
        if (rc == WAIT_ABANDONED) {
            owns_primary_ = true;
            return OwnerElectionResult::PrimaryTakenOverAbandoned;
        }
        return OwnerElectionResult::SecondaryConsumer;
#else
        if (fd_ < 0) return OwnerElectionResult::SecondaryConsumer;
        if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
            uint8_t prev_dirty = 0u;
            if (::pread(fd_, &prev_dirty, 1u, 0) != 1) prev_dirty = 0u; // empty lock file = clean
            const uint8_t live_mark = 1u;
            if (::pwrite(fd_, &live_mark, 1u, 0) != 1) { /* best-effort crash marker */ }
            owns_primary_ = true;
            return (prev_dirty == 1u) ? OwnerElectionResult::PrimaryTakenOverAbandoned
                                      : OwnerElectionResult::PrimaryAcquired;
        }
        return OwnerElectionResult::SecondaryConsumer;
#endif
    }

    // Simulates an abrupt process/thread termination WITHOUT `ReleaseMutex`:
    //   - On Windows: exiting a worker thread while holding `mutex_` (without `ReleaseMutex`) causes the NT kernel
    //     to mark the mutex abandoned and wake the secondary waiter with `WAIT_ABANDONED` in < 0.1 ms!
    //   - On POSIX: closing `fd_` without clearing `live_mark == 1u` releases `flock` immediately with dirty state.
    void simulate_abrupt_crash_for_test() noexcept {
#if defined(_WIN32)
        // Intentionally omit `ReleaseMutex(mutex_)` — caller thread exits right after this to trigger real NT `WAIT_ABANDONED`!
        mutex_ = nullptr;
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        owns_primary_ = false;
    }

    void release() noexcept {
#if defined(_WIN32)
        if (mutex_) {
            if (owns_primary_) {
                (void)::ReleaseMutex(mutex_);
            }
            ::CloseHandle(mutex_);
            mutex_ = nullptr;
        }
#else
        if (fd_ >= 0) {
            if (owns_primary_) {
                const uint8_t clean_mark = 0u;
                if (::pwrite(fd_, &clean_mark, 1u, 0) != 1) { /* best-effort crash marker */ }
                (void)::flock(fd_, LOCK_UN);
            }
            ::close(fd_);
            fd_ = -1;
        }
#endif
        owns_primary_ = false;
    }

    bool is_primary() const noexcept { return owns_primary_; }
    uint16_t stream_id() const noexcept { return stream_id_; }

private:
    uint16_t stream_id_    = 0u;
    bool     owns_primary_ = false;
#if defined(_WIN32)
    HANDLE   mutex_        = nullptr;
#else
    int      fd_           = -1;
#endif
};

// ==============================================================================
// Shared Triple-Buffered DXGI Texture Ring (`Local\LanVidUllcShm_<stream_id>`, <= 4 KB)
// ==============================================================================
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

struct alignas(64) UllcSharedGpuSlot {
    uint64_t dxgi_shared_handle = 0ull; // `IDXGIResource::GetSharedHandle` (`D3D11_RESOURCE_MISC_SHARED`)
    uint64_t gpu_fence_value    = 0ull; // Optional `ID3D11Fence` monotonic value
    uint64_t frame_seq          = 0ull; // Monotonic published sequence >= 1
    uint64_t capture_ts_ns      = 0ull; // Camera timestamp
    uint64_t publish_qpc_ns     = 0ull; // Studio PC monotonic timestamp when GPU CS 5.0 finished
    uint32_t width              = 0u;
    uint32_t height             = 0u;
    uint32_t dxgi_format        = 87u;  // `DXGI_FORMAT_B8G8R8A8_UNORM = 87`
    uint32_t protocol_frame_id  = 0u;
    uint16_t clean_sbs          = 0u;
    uint16_t total_sbs          = 4080u;
    uint32_t flags              = 0u;   // bit0 = anchor, bit1 = ref_excludes_l2, bits[15:8]=epoch_id, bits[31:16]=ring_gen_lsb
};

// Shared 10 Hz Live Telemetry Snapshot written by Primary into `UllcShmRingLayout` so both Primary & Secondary
// (`obs-lanvid` & `LanVid Monitor`) render identical diagnostics + Firewall/AP-Isolation status.
struct UllcLiveStats {
    uint64_t updated_qpc_ns               = 0ull;
    uint64_t rx_packets                   = 0ull;
    uint64_t frames_reconstructed         = 0ull;
    uint64_t fec_recovered_pkts           = 0ull;
    uint32_t fps_x100                     = 0u;    // e.g. 6000 = 60.00 fps
    uint32_t wire_kbps                    = 0u;    // Measured inbound UDP bitrate (kbps)
    uint32_t qdel_p99_us                  = 0u;    // P99 batch0-to-frame-completion span (us)
    uint32_t gpu_recon_us                 = 0u;    // HLSL CS 5.0 compute time (us)
    uint32_t rans_dec_us                  = 0u;    // Multi-thread rANS4 decode time (us)
    uint32_t cam_t_hal_p50_us             = 42860u;// Camera2 HAL P50 (us) for Photon-to-OBS Lip-Sync estimate
    uint32_t active_tdma_hold_us          = 0u;
    uint32_t primary_pid                  = 0u;
    uint16_t clean_sbs                    = 0u;
    uint16_t total_sbs                    = 4080u;
    uint16_t bound_udp_port               = 0u;
    uint8_t  effective_tally              = 0u;    // 0 = PreviewOffAir, 1 = ProgramOnAir
    uint8_t  epoch_id                     = 0u;
    uint8_t  thermal_level                = 0u;    // Android PowerManager.THERMAL_STATUS_* / iOS thermalState
    uint8_t  firewall_or_isolation_blocked = 0u;   // 1 if LVSP connected & 0 UDP rx for >= 1.5 s
    uint8_t  qos2_cs6_active              = 0u;
    uint8_t  battery_pct                  = 255u;  // 0..100, 255 = unknown
    uint8_t  battery_charging             = 0u;    // 1 = charging/full
    uint8_t  obs_tally_state              = 0u;    // 0 = STANDBY, 1 = PREVIEW, 2 = PROGRAM (ON AIR)
    uint8_t  diag_flags                   = 0u;    // bit0 = iGPU with discrete present, bit1 = QWAVE service stopped
    uint8_t  wifi_rate_scale_pct          = 100u;  // Closed-loop Wi-Fi adaptive rate scale (35..100%)
    uint8_t  wifi_link_grade              = 0u;    // 0 = Clean, 1 = FEC Active, 2 = Adaptive Trim
    uint8_t  reserved_pad0                = 0u;
    int16_t  audio_peak_dbfs_x10          = -1200; // -120.0 .. 0.0 dBFS * 10
    int16_t  audio_rms_dbfs_x10           = -1200; // -120.0 .. 0.0 dBFS * 10
};

struct alignas(64) UllcShmRingLayout {
    static constexpr uint32_t kMagic        = 0x5246564Cu; // "LVFR"
    static constexpr uint32_t kVersion      = 3u;          // v3: 8-slot ring (Gate M6.1 multicam sync delay)
    // 8 published slots <-> 8 `MISC_SHARED` BGRA8 KMT textures (lock-free, 0 `IDXGIKeyedMutex` stalls!).
    // Consumers may read up to `kMaxSyncDelayFrames` behind `published_seq` while the Primary writes
    // `published_seq + 1`, leaving >= kWriterGuardSlots untouched slots between reader and writer.
    static constexpr size_t   kSlotCount          = 8u;
    static constexpr uint32_t kMaxSyncDelayFrames = 4u;
    static constexpr size_t   kWriterGuardSlots   = 2u;
    static_assert(kMaxSyncDelayFrames + 1u + kWriterGuardSlots <= kSlotCount,
                  "sync delay window must never alias the slot the Primary is rendering into");
    static constexpr size_t   kMaxConsumers = 4u;          // Concurrent local PC consumers (`obs64.exe`, `LanVidMonitor.exe`, ...)

    uint32_t              magic               = 0u;
    uint32_t              version             = 0u;
    uint16_t              stream_id           = 0u;
    uint16_t              listen_port         = 0u;        // Legacy mirror of `bound_udp_port`
    uint32_t              primary_pid         = 0u;
    std::atomic<uint64_t> primary_heartbeat_ns{0ull};
    std::atomic<uint64_t> published_seq{0ull};
    std::atomic<uint32_t> latest_slot{0u};
    uint32_t              adapter_luid_low    = 0u;        // Verifies Secondary is on the same physical D3D11 adapter!
    int32_t               adapter_luid_high   = 0;
    std::atomic<uint16_t> bound_udp_port{0u};              // Exact UDP port (`51220..51235`) inherited on `WAIT_ABANDONED`!
    std::atomic<uint8_t>  active_epoch_id{0u};
    uint8_t               reserved_b0         = 0u;
    std::atomic<uint32_t> ring_generation{1u};             // Incremented whenever KMT shared textures are recreated (`1080p <-> 720p`)!
    std::atomic<uint32_t> frame_width{1920u};
    std::atomic<uint32_t> frame_height{1080u};
    std::atomic<uint32_t> urgent_tally_seq{0u};            // Incremented on `Preview -> Program` to fire immediate `< 1 ms` `C(t)`!

    std::array<std::atomic<uint32_t>, kMaxConsumers> consumer_pids{}; // Refcounted live PIDs (`LVSP_ULLC_STOP` sent iff drops to 0!)
    std::atomic<uint64_t> lvsp_confirmed_tx_frames{0ull};  // Updated by LVSP control loop for Firewall/AP-Isolation detector
    std::atomic<uint64_t> lvsp_session_start_ns{0ull};
    std::atomic<uint16_t> camera_ctrl_port{0u};            // Gate M6 §2.3: Canonical Darwin/Android camera control port from LVSP
    uint16_t              reserved_ctrl_pad   = 0u;

    std::array<UllcSharedGpuSlot, kSlotCount> slots{};

    std::atomic<uint64_t> live_stats_seq{0ull};            // Even = stable, Odd = write in progress
    UllcLiveStats         live_stats{};
};

static_assert(sizeof(UllcShmRingLayout) <= 4096u, "UllcShmRingLayout must fit inside one 4 KB shared page");

// ==============================================================================
// Shared Quasi-TDMA & OBS Tally Registry (`Local\LanVidTdmaTable`, <= 1 KB)
// ==============================================================================
struct UllcTdmaSlotEntry {
    std::atomic<uint32_t> stream_id{0u};            // 0 = free slot
    std::atomic<uint32_t> owner_pid{0u};            // Process holding UDP socket & sending C(t)
    std::atomic<uint64_t> owner_heartbeat_ns{0ull}; // Evicted if stale > 500 ms
    std::atomic<uint64_t> tally_heartbeat_ns{0ull}; // OBS scene bridge heartbeat
    std::atomic<uint32_t> natural_b0_phase_us{0xFFFFFFFFu}; // Observed un-delayed camera VSync phase `\psi_i` in `[0..T_frame_us)`
    std::atomic<uint16_t> assigned_hold_us{0u};     // Last assigned pacer hold `[0..5000 us]` (0 strictly for ProgramOnAir!)
    std::atomic<uint8_t>  obs_tally_state{0u};      // 0 = Standby/PreviewOffAir, 1 = Preview, 2 = ProgramOnAir
    std::atomic<uint8_t>  monitor_active{0u};       // 1 = Viewed in LanVid Monitor
};

struct alignas(64) UllcTdmaTableLayout {
    static constexpr uint32_t kMagic      = 0x414D4454u; // "TDMA"
    static constexpr uint32_t kVersion    = 2u;
    static constexpr size_t   kMaxStreams = 16u;

    std::atomic<uint32_t> magic{0u};
    uint32_t              version = kVersion;
    std::atomic<uint64_t> generation{0ull};
    // Dual-GPU `AdapterLuid` coordination (`Audit §1`): if `obs64.exe` runs on discrete GPU (`RX 570`),
    // it publishes its `ID3D11Device` LUID here so any earlier Primary on iGPU seamlessly yields Primary!
    std::atomic<uint64_t> obs_required_luid{0ull};
    std::atomic<uint64_t> obs_luid_heartbeat_ns{0ull};
    uint8_t               reserved_hdr[32]{};

    std::array<UllcTdmaSlotEntry, kMaxStreams> entries{};
};

static_assert(sizeof(UllcTdmaTableLayout) <= 1024u, "UllcTdmaTableLayout must fit inside 1 KB shared memory");

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace detail {

inline uint32_t current_process_id() noexcept {
#if defined(_WIN32)
    return static_cast<uint32_t>(::GetCurrentProcessId());
#else
    return static_cast<uint32_t>(::getpid());
#endif
}

inline bool is_process_alive(uint32_t pid) noexcept {
    if (pid == 0u) return false;
    if (pid == current_process_id()) return true;
#if defined(_WIN32)
    HANDLE h = ::OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        return (::GetLastError() == ERROR_ACCESS_DENIED);
    }
    const DWORD wr = ::WaitForSingleObject(h, 0);
    ::CloseHandle(h);
    return (wr == WAIT_TIMEOUT);
#else
    return (::kill(static_cast<pid_t>(pid), 0) == 0) || (errno == EPERM);
#endif
}

class RawSharedMapping {
public:
    RawSharedMapping() noexcept = default;
    RawSharedMapping(const RawSharedMapping&) = delete;
    RawSharedMapping& operator=(const RawSharedMapping&) = delete;
    ~RawSharedMapping() { close(); }

    bool open_or_create(const char* base_name, size_t bytes, bool& out_created) noexcept {
        close();
        size_        = bytes;
        out_created  = false;
#if defined(_WIN32)
        wchar_t wname[128]{};
        std::swprintf(wname, 128, L"Local\\%hs", base_name);
        handle_ = ::CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                       0, static_cast<DWORD>(bytes), wname);
        if (!handle_) return false;
        out_created = (::GetLastError() != ERROR_ALREADY_EXISTS);
        view_ = ::MapViewOfFile(handle_, FILE_MAP_ALL_ACCESS, 0, 0, bytes);
        if (!view_) {
            ::CloseHandle(handle_);
            handle_ = nullptr;
            return false;
        }
        return true;
#else
        std::snprintf(posix_path_, sizeof(posix_path_), "/tmp/%s.shm", base_name);
        fd_ = ::open(posix_path_, O_CREAT | O_RDWR, 0666);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) == 0 && static_cast<size_t>(st.st_size) < bytes) {
            if (::ftruncate(fd_, static_cast<off_t>(bytes)) != 0) {
                ::close(fd_);
                fd_ = -1;
                return false;
            }
            out_created = true;
        }
        view_ = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (view_ == MAP_FAILED) {
            view_ = nullptr;
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (view_) {
            ::UnmapViewOfFile(view_);
            view_ = nullptr;
        }
        if (handle_) {
            ::CloseHandle(handle_);
            handle_ = nullptr;
        }
#else
        if (view_) {
            (void)::munmap(view_, size_);
            view_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0u;
    }

    void* data() const noexcept { return view_; }

private:
    void*  view_ = nullptr;
    size_t size_ = 0u;
#if defined(_WIN32)
    HANDLE handle_ = nullptr;
#else
    int    fd_ = -1;
    char   posix_path_[160]{};
#endif
};

} // namespace detail

class UllcSharedFrameRing {
public:
    bool open(uint16_t stream_id, const char* tag_suffix = "") noexcept {
        char name[96]{};
        if (tag_suffix && tag_suffix[0] != '\0') {
            std::snprintf(name, sizeof(name), "LanVidUllcShm_%u_%s", unsigned(stream_id), tag_suffix);
        } else {
            std::snprintf(name, sizeof(name), "LanVidUllcShm_%u", unsigned(stream_id));
        }
        bool created = false;
        if (!map_.open_or_create(name, 4096u, created)) return false;
        hdr_ = static_cast<UllcShmRingLayout*>(map_.data());
        if (created || hdr_->magic != UllcShmRingLayout::kMagic || hdr_->version != UllcShmRingLayout::kVersion) {
            std::memset(static_cast<void*>(hdr_), 0, sizeof(UllcShmRingLayout)); // fresh mapping: atomics are lock-free PODs
            hdr_->version   = UllcShmRingLayout::kVersion;
            hdr_->stream_id = stream_id;
            hdr_->ring_generation.store(1u, std::memory_order_relaxed);
            hdr_->frame_width.store(1920u, std::memory_order_relaxed);
            hdr_->frame_height.store(1080u, std::memory_order_relaxed);
            hdr_->magic     = UllcShmRingLayout::kMagic;
        }
        return true;
    }

    // Registers `pid` (defaults to current process) in `consumer_pids[4]` after pruning any dead PIDs.
    // Returns total number of live local consumers (`1..4`).
    uint32_t register_consumer(uint32_t pid_override = 0u) noexcept {
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return 0u;
        const uint32_t self_pid = (pid_override != 0u) ? pid_override : detail::current_process_id();
        bool already_present = false;
        for (auto& slot : hdr_->consumer_pids) {
            const uint32_t p = slot.load(std::memory_order_acquire);
            if (p == self_pid) {
                already_present = true;
            } else if (p != 0u && !detail::is_process_alive(p)) {
                uint32_t expected = p;
                (void)slot.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel);
            }
        }
        if (!already_present) {
            for (auto& slot : hdr_->consumer_pids) {
                uint32_t expected = 0u;
                if (slot.compare_exchange_strong(expected, self_pid, std::memory_order_acq_rel)) {
                    break;
                }
            }
        }
        return active_consumer_count();
    }

    // Removes `pid` (defaults to current process) from `consumer_pids[4]`, prunes dead PIDs, and returns
    // `true` STRICTLY when this was the LAST remaining local consumer (`alive_count == 0` -> send `LVSP_ULLC_STOP`!).
    bool unregister_consumer_and_check_last(uint32_t pid_override = 0u) noexcept {
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return true;
        const uint32_t self_pid = (pid_override != 0u) ? pid_override : detail::current_process_id();
        uint32_t remaining = 0u;
        for (auto& slot : hdr_->consumer_pids) {
            const uint32_t p = slot.load(std::memory_order_acquire);
            if (p == 0u) continue;
            if (p == self_pid || !detail::is_process_alive(p)) {
                uint32_t expected = p;
                (void)slot.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel);
            } else {
                ++remaining;
            }
        }
        return (remaining == 0u);
    }

    uint32_t active_consumer_count() noexcept {
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return 0u;
        uint32_t alive = 0u;
        for (auto& slot : hdr_->consumer_pids) {
            const uint32_t p = slot.load(std::memory_order_acquire);
            if (p == 0u) continue;
            if (!detail::is_process_alive(p)) {
                uint32_t expected = p;
                (void)slot.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel);
            } else {
                ++alive;
            }
        }
        return alive;
    }

    void set_bound_udp_port(uint16_t port) noexcept {
        if (!hdr_) return;
        hdr_->listen_port = port;
        hdr_->bound_udp_port.store(port, std::memory_order_release);
    }

    uint16_t bound_udp_port() const noexcept {
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return 0u;
        return hdr_->bound_udp_port.load(std::memory_order_acquire);
    }

    uint32_t bump_ring_generation(uint32_t width, uint32_t height) noexcept {
        if (!hdr_) return 1u;
        hdr_->frame_width.store(width, std::memory_order_relaxed);
        hdr_->frame_height.store(height, std::memory_order_relaxed);
        return hdr_->ring_generation.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    }

    uint32_t ring_generation() const noexcept {
        return (hdr_ && hdr_->magic == UllcShmRingLayout::kMagic)
                   ? hdr_->ring_generation.load(std::memory_order_acquire)
                   : 0u;
    }

    void request_urgent_tally_push() noexcept {
        if (!hdr_) return;
        hdr_->urgent_tally_seq.fetch_add(1u, std::memory_order_acq_rel);
    }

    uint32_t urgent_tally_seq() const noexcept {
        return (hdr_ && hdr_->magic == UllcShmRingLayout::kMagic)
                   ? hdr_->urgent_tally_seq.load(std::memory_order_acquire)
                   : 0u;
    }

    void publish_live_stats(const UllcLiveStats& st) noexcept {
        if (!hdr_) return;
        const uint64_t s0 = hdr_->live_stats_seq.load(std::memory_order_relaxed);
        hdr_->live_stats_seq.store(s0 + 1ull, std::memory_order_release);
        hdr_->live_stats = st;
        hdr_->live_stats_seq.store(s0 + 2ull, std::memory_order_release);
    }

    bool read_live_stats(UllcLiveStats& out) const noexcept {
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return false;
        for (int attempt = 0; attempt < 4; ++attempt) {
            const uint64_t s1 = hdr_->live_stats_seq.load(std::memory_order_acquire);
            if (s1 == 0ull || (s1 & 1ull) != 0ull) continue;
            const UllcLiveStats tmp = hdr_->live_stats;
            const uint64_t s2 = hdr_->live_stats_seq.load(std::memory_order_acquire);
            if (s1 == s2) {
                out = tmp;
                return true;
            }
        }
        return false;
    }

    void publish_gpu_frame(const UllcSharedGpuSlot& slot_meta, uint64_t now_ns) noexcept {
        if (!hdr_) return;
        const uint64_t next_seq = hdr_->published_seq.load(std::memory_order_relaxed) + 1ull;
        const uint32_t slot_idx = static_cast<uint32_t>(next_seq % UllcShmRingLayout::kSlotCount);
        UllcSharedGpuSlot copy  = slot_meta;
        copy.frame_seq          = next_seq;
        copy.publish_qpc_ns     = now_ns;
        hdr_->slots[slot_idx]   = copy;
        hdr_->primary_pid       = detail::current_process_id();
        hdr_->primary_heartbeat_ns.store(now_ns, std::memory_order_relaxed);
        hdr_->latest_slot.store(slot_idx, std::memory_order_release);
        hdr_->published_seq.store(next_seq, std::memory_order_release);
    }

    bool acquire_latest_gpu_frame(uint64_t min_seq_exclusive, UllcSharedGpuSlot& out_slot) const noexcept {
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return false;
        const uint64_t seq = hdr_->published_seq.load(std::memory_order_acquire);
        if (seq == 0ull || seq <= min_seq_exclusive) return false;
        const uint32_t idx = hdr_->latest_slot.load(std::memory_order_acquire) % UllcShmRingLayout::kSlotCount;
        out_slot = hdr_->slots[idx];
        const uint64_t seq_after = hdr_->published_seq.load(std::memory_order_acquire);
        return (out_slot.frame_seq == seq) && (seq_after - seq < UllcShmRingLayout::kSlotCount);
    }

    // Gate M6.1 multicam alignment: returns the slot published `delay_frames` frames before the newest one
    // (pure index arithmetic on the 8-slot ring: 0 copies, 0 allocations). Fails (caller keeps its current
    // texture) if that frame is not newer than `min_seq_exclusive`, was already recycled by the writer, or
    // belongs to an older KMT ring generation (resolution / Primary change).
    bool acquire_delayed_gpu_frame(uint64_t min_seq_exclusive, uint32_t delay_frames,
                                   UllcSharedGpuSlot& out_slot) const noexcept {
        if (delay_frames == 0u) return acquire_latest_gpu_frame(min_seq_exclusive, out_slot);
        if (!hdr_ || hdr_->magic != UllcShmRingLayout::kMagic) return false;
        if (delay_frames > UllcShmRingLayout::kMaxSyncDelayFrames) delay_frames = UllcShmRingLayout::kMaxSyncDelayFrames;
        const uint64_t seq = hdr_->published_seq.load(std::memory_order_acquire);
        if (seq <= uint64_t(delay_frames)) return false;
        const uint64_t target = seq - uint64_t(delay_frames);
        if (target <= min_seq_exclusive) return false;
        out_slot = hdr_->slots[static_cast<size_t>(target % UllcShmRingLayout::kSlotCount)];
        const uint64_t seq_after = hdr_->published_seq.load(std::memory_order_acquire);
        const uint32_t gen = hdr_->ring_generation.load(std::memory_order_acquire);
        return out_slot.frame_seq == target &&
               (seq_after - target) + UllcShmRingLayout::kWriterGuardSlots < UllcShmRingLayout::kSlotCount &&
               ((out_slot.flags >> 16u) & 0xFFFFu) == (gen & 0xFFFFu);
    }

    uint64_t current_published_seq() const noexcept {
        return (hdr_ && hdr_->magic == UllcShmRingLayout::kMagic)
                   ? hdr_->published_seq.load(std::memory_order_acquire)
                   : 0ull;
    }

    UllcShmRingLayout* raw_header() const noexcept { return hdr_; }

private:
    detail::RawSharedMapping map_{};
    UllcShmRingLayout*       hdr_ = nullptr;
};

class UllcSharedTdmaRegistry {
public:
    static constexpr uint64_t kStaleTimeoutNs        = 500'000'000ULL; // 500 ms heartbeat expiry
    static constexpr uint32_t kOnAirActiveWindowUs   = 4500u;          // 4.5 ms active TX burst window of ProgramOnAir camera
    static constexpr uint32_t kMaxPreviewHoldDelayUs = 5000u;          // Maximum bounded pacer hold for colliding PreviewOffAir

    struct StreamAssignment {
        uint16_t   stream_id        = 0u;
        uint32_t   active_count     = 1u;
        uint32_t   rank_index       = 0u;
        uint32_t   phase_offset_us  = 0u; // Legacy synthetic grid `floor(k * T / N)` (kept for diagnostics)
        uint32_t   tx_hold_delay_us = 0u; // Normative Gate M5.2 VSync-aware pacer hold: `0` ALWAYS for `ProgramOnAir`!
        TallyState effective_tally  = TallyState::PreviewOffAir;
    };

    bool open(const char* table_name = "LanVidTdmaTable") noexcept {
        bool created = false;
        if (!map_.open_or_create(table_name, 1024u, created)) return false;
        tbl_ = static_cast<UllcTdmaTableLayout*>(map_.data());
        if (created || tbl_->magic.load(std::memory_order_acquire) != UllcTdmaTableLayout::kMagic ||
            tbl_->version != UllcTdmaTableLayout::kVersion) {
            std::memset(static_cast<void*>(tbl_), 0, sizeof(UllcTdmaTableLayout)); // fresh mapping: atomics are lock-free PODs
            tbl_->version = UllcTdmaTableLayout::kVersion;
            tbl_->magic.store(UllcTdmaTableLayout::kMagic, std::memory_order_release);
        }
        return true;
    }

    // Published by `obs-lanvid` inside `obs_enter_graphics()` so `LanVid Monitor` yields Primary if on a different GPU!
    void publish_obs_required_luid(uint64_t packed_luid, uint64_t now_ns) noexcept {
        if (!tbl_ || packed_luid == 0ull) return;
        tbl_->obs_required_luid.store(packed_luid, std::memory_order_relaxed);
        tbl_->obs_luid_heartbeat_ns.store(now_ns, std::memory_order_release);
    }

    uint64_t query_obs_required_luid(uint64_t now_ns) const noexcept {
        if (!tbl_) return 0ull;
        const uint64_t hb = tbl_->obs_luid_heartbeat_ns.load(std::memory_order_acquire);
        if (hb == 0ull || (now_ns > hb && (now_ns - hb) > 2'000'000'000ULL)) return 0ull;
        return tbl_->obs_required_luid.load(std::memory_order_acquire);
    }

    // Records observed arrival timestamp of `batch 0` (`t_rx_b0_ns`) and strips any previously applied hold delay
    // (`applied_hold_us`) to recover the camera's free-running quartz VSync phase `\psi_{i,nat} = t_nat mod T_frame_us`.
    void observe_batch0_arrival(uint16_t stream_id,
                                uint64_t t_rx_b0_ns,
                                uint16_t applied_hold_us,
                                uint64_t now_ns,
                                uint32_t frame_period_us = 16667u) noexcept {
        if (!tbl_ || stream_id == 0u || frame_period_us == 0u) return;
        UllcTdmaSlotEntry* slot = find_or_claim(stream_id);
        if (!slot) return;
        const uint64_t rx_us  = t_rx_b0_ns / 1000ULL;
        const uint64_t nat_us = (rx_us >= applied_hold_us) ? (rx_us - applied_hold_us) : 0ULL;
        const uint32_t psi_us = static_cast<uint32_t>(nat_us % uint64_t(frame_period_us));
        slot->natural_b0_phase_us.store(psi_us, std::memory_order_release);
        (void)now_ns;
    }

    // Called by the Primary UDP socket owner (`obs64.exe` or `lanvid-monitor.exe`) every frame / heartbeat
    void heartbeat_stream_owner(uint16_t stream_id, uint64_t now_ns, uint32_t pid_override = 0u) noexcept {
        if (!tbl_ || stream_id == 0u) return;
        evict_stale(now_ns);
        const uint32_t pid = (pid_override != 0u) ? pid_override : detail::current_process_id();
        UllcTdmaSlotEntry* slot = find_or_claim(stream_id);
        if (!slot) return;
        slot->owner_pid.store(pid, std::memory_order_relaxed);
        slot->owner_heartbeat_ns.store(now_ns, std::memory_order_release);
    }

    // Called by OBS Tally Bridge (`obs_tally_bridge.cpp`) regardless of whether OBS or Monitor holds the UDP socket!
    // `obs_level`: 0 = Standby, 1 = Preview, 2 = ProgramOnAir
    void update_obs_tally(uint16_t stream_id, uint8_t obs_level, uint64_t now_ns) noexcept {
        if (!tbl_ || stream_id == 0u) return;
        UllcTdmaSlotEntry* slot = find_or_claim(stream_id);
        if (!slot) return;
        slot->obs_tally_state.store(obs_level, std::memory_order_relaxed);
        slot->tally_heartbeat_ns.store(now_ns, std::memory_order_release);
    }

    // Called by standalone `LanVid Monitor` (`is_obs_host == false`):
    // `monitor_level`: 0 = Inactive, 1 = 2x2 Quad Preview, 2 = Solo Full-Quality ON AIR (used ONLY when no OBS host is live!).
    void update_monitor_tally(uint16_t stream_id, uint8_t monitor_level) noexcept {
        if (!tbl_ || stream_id == 0u) return;
        UllcTdmaSlotEntry* slot = find_or_claim(stream_id);
        if (!slot) return;
        slot->monitor_active.store(monitor_level, std::memory_order_relaxed);
    }

    void unregister_stream_owner(uint16_t stream_id, uint32_t pid_override = 0u) noexcept {
        if (!tbl_ || stream_id == 0u) return;
        const uint32_t pid = (pid_override != 0u) ? pid_override : detail::current_process_id();
        for (auto& e : tbl_->entries) {
            if (e.stream_id.load(std::memory_order_acquire) == stream_id &&
                e.owner_pid.load(std::memory_order_relaxed) == pid) {
                e.owner_heartbeat_ns.store(0ull, std::memory_order_release);
                e.stream_id.store(0u, std::memory_order_release);
            }
        }
    }

    // Computes unified Quasi-TDMA phase `\phi_k = floor(k * frame_period_us / N_active)` & effective Tally for `C(t)`!
    StreamAssignment compute_assignment(uint16_t stream_id,
                                        uint64_t now_ns,
                                        uint32_t frame_period_us = 16667u) noexcept {
        StreamAssignment out{};
        out.stream_id = stream_id;
        if (!tbl_ || stream_id == 0u) return out;

        evict_stale(now_ns);

        std::array<uint16_t, UllcTdmaTableLayout::kMaxStreams> active_ids{};
        size_t n_active = 0u;
        TallyState eff_tally = TallyState::PreviewOffAir;
        uint32_t psi_prog_us = 0xFFFFFFFFu;
        uint32_t psi_self_us = 0xFFFFFFFFu;
        UllcTdmaSlotEntry* self_entry = nullptr;

        bool any_obs_host_fresh = false;
        for (const auto& e : tbl_->entries) {
            if (e.stream_id.load(std::memory_order_acquire) == 0u) continue;
            const uint64_t thb = e.tally_heartbeat_ns.load(std::memory_order_acquire);
            if ((thb != 0ull) && (now_ns <= thb || (now_ns - thb) <= kStaleTimeoutNs)) {
                any_obs_host_fresh = true;
                break;
            }
        }

        for (auto& e : tbl_->entries) {
            const uint32_t sid = e.stream_id.load(std::memory_order_acquire);
            if (sid == 0u) continue;
            const uint64_t hb = e.owner_heartbeat_ns.load(std::memory_order_acquire);
            if (hb == 0ull || (now_ns > hb && (now_ns - hb) > kStaleTimeoutNs)) continue;
            active_ids[n_active++] = static_cast<uint16_t>(sid);

            const uint64_t thb = e.tally_heartbeat_ns.load(std::memory_order_acquire);
            const bool tally_fresh = (thb != 0ull) && (now_ns <= thb || (now_ns - thb) <= kStaleTimeoutNs);
            const bool is_on_air = any_obs_host_fresh
                                       ? (tally_fresh && (e.obs_tally_state.load(std::memory_order_relaxed) >= 2u))
                                       : (e.monitor_active.load(std::memory_order_relaxed) >= 2u);
            const uint32_t psi_e = e.natural_b0_phase_us.load(std::memory_order_acquire);

            if (is_on_air && psi_e != 0xFFFFFFFFu && psi_prog_us == 0xFFFFFFFFu) {
                psi_prog_us = psi_e;
            }
            if (sid == stream_id) {
                self_entry  = &e;
                psi_self_us = psi_e;
                if (is_on_air) eff_tally = TallyState::ProgramOnAir;
            }
        }

        if (n_active == 0u) {
            // Even before the Primary's first packet/heartbeat arrives, honor fresh OBS ProgramOnAir (or standalone Monitor Solo)!
            for (auto& e : tbl_->entries) {
                if (e.stream_id.load(std::memory_order_acquire) == stream_id) {
                    const uint64_t thb = e.tally_heartbeat_ns.load(std::memory_order_acquire);
                    const bool tally_fresh = (thb != 0ull) && (now_ns <= thb || (now_ns - thb) <= kStaleTimeoutNs);
                    const bool is_on_air = any_obs_host_fresh
                                               ? (tally_fresh && e.obs_tally_state.load(std::memory_order_relaxed) >= 2u)
                                               : (e.monitor_active.load(std::memory_order_relaxed) >= 2u);
                    if (is_on_air) {
                        out.effective_tally = TallyState::ProgramOnAir;
                    }
                    break;
                }
            }
            return out;
        }
        std::sort(active_ids.begin(), active_ids.begin() + n_active);
        n_active = static_cast<size_t>(std::unique(active_ids.begin(), active_ids.begin() + n_active) - active_ids.begin());

        uint32_t rank = 0u;
        for (size_t i = 0u; i < n_active; ++i) {
            if (active_ids[i] == stream_id) {
                rank = static_cast<uint32_t>(i);
                break;
            }
        }
        out.active_count    = static_cast<uint32_t>(n_active);
        out.rank_index      = rank;
        out.phase_offset_us = static_cast<uint32_t>((uint64_t(rank) * uint64_t(frame_period_us)) / uint64_t(n_active));
        out.effective_tally = eff_tally;

        // Gate M5 §4.2 Free-Running Camera VSync Quasi-TDMA Law:
        //   1) `ProgramOnAir` ALWAYS gets `tx_hold_delay_us = 0` (0 us Glass-to-Glass buffer penalty!).
        //   2) `PreviewOffAir` gets non-zero `tx_hold_delay_us in [0..5000 us]` EXCLUSIVELY when its natural
        //      first-batch arrival phase `\psi_i` collides with `ProgramOnAir`'s 4.5 ms window (`|\psi_i - \psi_prog| <= 4500 us`)!
        uint32_t hold_us = 0u;
        if (eff_tally == TallyState::PreviewOffAir &&
            psi_prog_us != 0xFFFFFFFFu && psi_self_us != 0xFFFFFFFFu && frame_period_us > 0u) {
            const int32_t T = static_cast<int32_t>(frame_period_us);
            int32_t delta = static_cast<int32_t>(psi_self_us) - static_cast<int32_t>(psi_prog_us);
            while (delta >  T / 2) delta -= T;
            while (delta <= -T / 2) delta += T;

            if (std::abs(delta) <= static_cast<int32_t>(kOnAirActiveWindowUs)) {
                // Push colliding PreviewOffAir burst right past `[psi_prog, psi_prog + 4500 us]`, bounded to `<= 5000 us`
                const int32_t needed = static_cast<int32_t>(kOnAirActiveWindowUs) + 250 - delta;
                hold_us = static_cast<uint32_t>(std::clamp<int32_t>(needed, 500, static_cast<int32_t>(kMaxPreviewHoldDelayUs)));
            }
        }
        out.tx_hold_delay_us = hold_us;
        if (self_entry) {
            self_entry->assigned_hold_us.store(static_cast<uint16_t>(hold_us), std::memory_order_release);
        }
        return out;
    }

    void reset_for_test() noexcept {
        if (!tbl_) return;
        tbl_->obs_required_luid.store(0ull, std::memory_order_relaxed);
        tbl_->obs_luid_heartbeat_ns.store(0ull, std::memory_order_relaxed);
        for (auto& e : tbl_->entries) {
            e.owner_heartbeat_ns.store(0ull, std::memory_order_relaxed);
            e.tally_heartbeat_ns.store(0ull, std::memory_order_relaxed);
            e.natural_b0_phase_us.store(0xFFFFFFFFu, std::memory_order_relaxed);
            e.assigned_hold_us.store(0u, std::memory_order_relaxed);
            e.obs_tally_state.store(0u, std::memory_order_relaxed);
            e.stream_id.store(0u, std::memory_order_release);
        }
    }

private:
    void evict_stale(uint64_t now_ns) noexcept {
        for (auto& e : tbl_->entries) {
            const uint32_t sid = e.stream_id.load(std::memory_order_acquire);
            if (sid == 0u) continue;
            const uint64_t hb = e.owner_heartbeat_ns.load(std::memory_order_acquire);
            if (hb != 0ull && now_ns > hb && (now_ns - hb) > kStaleTimeoutNs) {
                e.stream_id.store(0u, std::memory_order_release);
            }
        }
    }

    UllcTdmaSlotEntry* find_or_claim(uint16_t stream_id) noexcept {
        for (auto& e : tbl_->entries) {
            if (e.stream_id.load(std::memory_order_acquire) == stream_id) return &e;
        }
        for (auto& e : tbl_->entries) {
            uint32_t expected = 0u;
            if (e.stream_id.compare_exchange_strong(expected, stream_id, std::memory_order_acq_rel)) {
                e.owner_heartbeat_ns.store(0ull, std::memory_order_relaxed);
                e.tally_heartbeat_ns.store(0ull, std::memory_order_relaxed);
                e.natural_b0_phase_us.store(0xFFFFFFFFu, std::memory_order_relaxed);
                e.assigned_hold_us.store(0u, std::memory_order_relaxed);
                e.obs_tally_state.store(0u, std::memory_order_relaxed);
                return &e;
            }
        }
        return nullptr;
    }

    detail::RawSharedMapping map_{};
    UllcTdmaTableLayout*     tbl_ = nullptr;
};

} // namespace ullc
