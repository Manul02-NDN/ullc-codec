#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <span>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mswsock.h>
#include <qos2.h>
#include <avrt.h>
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#ifndef IP_RECVTOS
#define IP_RECVTOS 40
#endif
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <mach/mach_time.h>
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/prctl.h>
#endif

#include "ullc/tx_pacer.hpp"

namespace ullc {

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidNativeSocket = INVALID_SOCKET;

inline void ensure_winsock_initialized() noexcept {
    static const bool kInit = []() noexcept {
        WSADATA wsa{};
        return ::WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    (void)kInit;
}

inline void close_native_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::closesocket(s);
    }
}

// Mandatory Winsock2 guard: prevents a single ICMP Port Unreachable (e.g. during camera app restart)
// from poisoning the UDP socket with `WSAECONNRESET (10054)` on subsequent reads!
inline void disable_win32_udp_connreset(NativeSocket s) noexcept {
    BOOL bNewBehavior     = FALSE;
    DWORD dwBytesReturned = 0;
    (void)::WSAIoctl(s, SIO_UDP_CONNRESET, &bNewBehavior, sizeof(bNewBehavior),
                     nullptr, 0, &dwBytesReturned, nullptr, nullptr);
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidNativeSocket = -1;

inline void ensure_winsock_initialized() noexcept {}

inline void close_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::close(s);
    }
}
#endif

// Elevates the calling TX/RX/C(t) realtime thread and isolates its CPU core where applicable:
//   - Windows 10/11 (`_WIN32`): Registers in MMCSS (`AvSetMmThreadCharacteristicsW(L"Pro Audio")`) at
//     `AVRT_PRIORITY_CRITICAL` so DWM/Defender background activity never preempts UDP RX or `C(t)` TX!
//   - Apple XNU (macOS / iOS): `QOS_CLASS_USER_INTERACTIVE` disables background timer coalescing on 0.5 ms quanta!
//   - Linux / Android (8-core big.LITTLE): `PR_SET_TIMERSLACK = 1 ns` + pins TX pacer to dedicated `cpu4`.
inline void configure_realtime_pacer_thread() noexcept {
#if defined(_WIN32)
    ensure_winsock_initialized();
    thread_local HANDLE tl_mmcss = []() noexcept -> HANDLE {
        DWORD task_idx = 0;
        HANDLE h = ::AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_idx);
        if (h != nullptr) {
            (void)::AvSetMmThreadPriority(h, AVRT_PRIORITY_CRITICAL);
        }
        return h;
    }();
    (void)tl_mmcss;
#elif defined(__APPLE__)
    (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__)
#if defined(PR_SET_TIMERSLACK)
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
#endif
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 8) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(4u, &mask);
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    } else if (nprocs >= 6) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (long c = 4; c < nprocs; ++c) CPU_SET(static_cast<size_t>(c), &mask);
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#endif
}

// High-resolution sub-millisecond sleeper (~0.5 ms quantum on Windows 10/11 via
// `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`, bypassing the 15.625 ms default NT timer tick!).
class HighResSubMsSleeper {
public:
    HighResSubMsSleeper() noexcept {
#if defined(_WIN32)
        // Note: on Windows NT, `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` requires auto-reset (no MANUAL_RESET flag).
        timer_ = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
    }
    HighResSubMsSleeper(const HighResSubMsSleeper&) = delete;
    HighResSubMsSleeper& operator=(const HighResSubMsSleeper&) = delete;

    ~HighResSubMsSleeper() {
#if defined(_WIN32)
        if (timer_) ::CloseHandle(timer_);
#endif
    }

    void sleep_ns(uint64_t ns) const noexcept {
        if (ns == 0ull) return;
#if defined(_WIN32)
        if (timer_) {
            LARGE_INTEGER due{};
            // Negative `QuadPart` = relative wait in 100-nanosecond ticks
            const int64_t ticks_100ns = static_cast<int64_t>((ns + 99ull) / 100ull);
            due.QuadPart = -std::max<int64_t>(1LL, ticks_100ns);
            if (::SetWaitableTimerEx(timer_, &due, 0, nullptr, nullptr, nullptr, 0)) {
                (void)::WaitForSingleObject(timer_, INFINITE);
                return;
            }
        }
#endif
        std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
    }

private:
#if defined(_WIN32)
    HANDLE timer_ = nullptr;
#endif
};

// Pins parallel `rans4` worker `worker_idx in [0..2]` onto `cpu7..5` on 8-core Android SoCs
inline void configure_rans4_worker_thread(int worker_idx) noexcept {
#if defined(__linux__)
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 8 && worker_idx >= 0 && worker_idx < 3) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(static_cast<size_t>(nprocs - 1 - worker_idx), &mask);
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#elif defined(_WIN32)
    (void)worker_idx;
    configure_realtime_pacer_thread();
#else
    (void)worker_idx;
#endif
}

// ==============================================================================
// Dedicated Duplex `C(t)` & `NACK` Return Sender (`CS6` / `AC_VO`, `DSCP 48`)
//   - Windows 10/11: Uses Windows `QoS2 API` (`QOSCreateHandle` -> `QOSAddSocketToFlow`
//     with `QOSTrafficTypeControl` + optional elevated `QOSSetOutgoingDSCPValue = 48`)
//     because `tcpip.sys` silently zeros `setsockopt(IP_TOS)` to `CS0 (0)`!
//   - POSIX (macOS / Linux): Uses `IP_TOS = (48 << 2)` (`CS6`).
// ==============================================================================
class ControlFeedbackSender {
public:
    ControlFeedbackSender() noexcept = default;
    ControlFeedbackSender(const ControlFeedbackSender&) = delete;
    ControlFeedbackSender& operator=(const ControlFeedbackSender&) = delete;
    ~ControlFeedbackSender() { close(); }

    bool open() noexcept {
        close();
        ensure_winsock_initialized();
        sock_ = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (sock_ == kInvalidNativeSocket) return false;
#if defined(_WIN32)
        disable_win32_udp_connreset(sock_);
        u_long nb = 1;
        (void)::ioctlsocket(sock_, FIONBIO, &nb);
        QOS_VERSION ver{1, 0};
        if (::QOSCreateHandle(&ver, &qos_handle_) != TRUE) {
            qos_handle_ = nullptr;
        }
#else
        const int fl = ::fcntl(sock_, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(sock_, F_SETFL, fl | O_NONBLOCK);
        const int tos_cs6 = 48 << 2;
        (void)::setsockopt(sock_, IPPROTO_IP, IP_TOS, &tos_cs6, sizeof(tos_cs6));
#endif
        return true;
    }

    void close() noexcept {
#if defined(_WIN32)
        if (qos_handle_ != nullptr) {
            for (const auto& f : flows_) {
                if (f.flow_id != 0 && sock_ != INVALID_SOCKET) {
                    (void)::QOSRemoveSocketFromFlow(qos_handle_, sock_, f.flow_id, 0);
                }
            }
            ::QOSCloseHandle(qos_handle_);
            qos_handle_ = nullptr;
        }
        flows_.clear();
#endif
        close_native_socket(sock_);
        sock_ = kInvalidNativeSocket;
    }

    bool send_cs6(const sockaddr_in& peer_ctrl_addr, const uint8_t* data, size_t len) noexcept {
        if (sock_ == kInvalidNativeSocket) return false;
#if defined(_WIN32)
        ensure_qos2_flow(peer_ctrl_addr);
        const int rc = ::sendto(sock_, reinterpret_cast<const char*>(data), static_cast<int>(len), 0,
                                reinterpret_cast<const sockaddr*>(&peer_ctrl_addr), sizeof(peer_ctrl_addr));
        return rc == static_cast<int>(len);
#else
        const ssize_t rc = ::sendto(sock_, data, len, 0,
                                    reinterpret_cast<const sockaddr*>(&peer_ctrl_addr), sizeof(peer_ctrl_addr));
        return rc == static_cast<ssize_t>(len);
#endif
    }

    bool qos2_active() const noexcept {
#if defined(_WIN32)
        return qos_handle_ != nullptr && qos2_flow_ok_;
#else
        return true;
#endif
    }

private:
#if defined(_WIN32)
    struct PeerFlow {
        uint32_t   ipv4_be = 0u;
        uint16_t   port_be = 0u;
        QOS_FLOWID flow_id = 0;
    };

    void ensure_qos2_flow(const sockaddr_in& dst) noexcept {
        if (!qos_handle_) return;
        for (const auto& pf : flows_) {
            if (pf.ipv4_be == dst.sin_addr.s_addr && pf.port_be == dst.sin_port) return;
        }
        if (flows_.size() >= 16u) return;
        QOS_FLOWID fid = 0;
        sockaddr_in copy = dst;
        if (::QOSAddSocketToFlow(qos_handle_, sock_, reinterpret_cast<PSOCKADDR>(&copy),
                                 QOSTrafficTypeControl, QOS_NON_ADAPTIVE_FLOW, &fid) == TRUE) {
            qos2_flow_ok_ = true;
            // Attempt explicit DSCP 48 (`CS6`) override (succeeds when elevated; otherwise `QOSTrafficTypeControl`
            // already stamps `CS6 (48)` / `802.1p 6–7` via `pacer.sys` without needing Group Policy!).
            DWORD dscp_val = 48;
            (void)::QOSSetFlow(qos_handle_, fid, QOSSetOutgoingDSCPValue, sizeof(dscp_val), &dscp_val, 0, nullptr);
            flows_.push_back({dst.sin_addr.s_addr, dst.sin_port, fid});
        }
    }

    HANDLE                qos_handle_   = nullptr;
    bool                  qos2_flow_ok_ = false;
    std::vector<PeerFlow> flows_{};
#endif
    NativeSocket sock_ = kInvalidNativeSocket;
};

#if defined(_WIN32)
// ==============================================================================
// High-Throughput Winsock2 Overlapped `WSARecvMsg` IOCP Pool (`Gate M5 §2.1`)
//   - Replaces missing `recvmmsg()` on Windows with `256` pre-posted `WSARecvMsg`
//     buffers and `GetQueuedCompletionStatusEx` (reaps up to `32` packets per kernel call!),
//     amortizing Windows Defender (`WFP`) & `afd.sys` transitions at `20,000+ pkt/s`.
// ==============================================================================
class Win32UdpIocpRxPool {
public:
    static constexpr size_t kPoolSize   = 256u; // ~0.5 MB of posted buffers: absorbs a 2-camera burst while the RX thread works
    static constexpr size_t kMaxBatch   = 32u;
    static constexpr size_t kMaxPktSize = 2048u;

    struct ReceivedDatagram {
        const uint8_t* data    = nullptr;
        size_t         len     = 0u;
        sockaddr_in    peer{};
        uint8_t        rx_dscp = 0u;
        size_t         slot_id = 0u;
    };

    Win32UdpIocpRxPool() noexcept = default;
    Win32UdpIocpRxPool(const Win32UdpIocpRxPool&) = delete;
    Win32UdpIocpRxPool& operator=(const Win32UdpIocpRxPool&) = delete;
    ~Win32UdpIocpRxPool() { close(); }

    bool open(uint16_t listen_port, int rcvbuf_bytes = 4 * 1024 * 1024, bool exclusive_port = false) noexcept {
        close();
        ensure_winsock_initialized();

        sock_ = ::WSASocketW(AF_INET, SOCK_DGRAM, IPPROTO_UDP, nullptr, 0, WSA_FLAG_OVERLAPPED);
        if (sock_ == INVALID_SOCKET) return false;

        disable_win32_udp_connreset(sock_);

        const BOOL one = TRUE;
        if (exclusive_port) {
#ifdef SO_EXCLUSIVEADDRUSE
            (void)::setsockopt(sock_, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
        } else {
            (void)::setsockopt(sock_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        }
        (void)::setsockopt(sock_, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&rcvbuf_bytes), sizeof(rcvbuf_bytes));
        if (::setsockopt(sock_, IPPROTO_IP, IP_RECVTOS, reinterpret_cast<const char*>(&one), sizeof(one)) == 0) {
            has_recvtos_ = true;
        }

        GUID guid = WSAID_WSARECVMSG;
        DWORD bytes_ret = 0;
        if (::WSAIoctl(sock_, SIO_GET_EXTENSION_FUNCTION_POINTER, &guid, sizeof(guid),
                       &fn_wsarecvmsg_, sizeof(fn_wsarecvmsg_), &bytes_ret, nullptr, nullptr) != 0 ||
            fn_wsarecvmsg_ == nullptr) {
            close();
            return false;
        }

        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port        = htons(listen_port);
        if (::bind(sock_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            close();
            return false;
        }

        iocp_ = ::CreateIoCompletionPort(reinterpret_cast<HANDLE>(sock_), nullptr, 0, 1);
        if (!iocp_) {
            close();
            return false;
        }

        QOS_VERSION qver{1, 0};
        if (::QOSCreateHandle(&qver, &qos_handle_) != TRUE) {
            qos_handle_ = nullptr;
        }

        slots_.resize(kPoolSize);
        for (size_t i = 0u; i < kPoolSize; ++i) {
            post_slot(i);
        }
        return true;
    }

    void close() noexcept {
        if (qos_handle_ != nullptr) {
            for (const auto& pf : qos_flows_) {
                if (pf.flow_id != 0 && sock_ != INVALID_SOCKET) {
                    (void)::QOSRemoveSocketFromFlow(qos_handle_, sock_, pf.flow_id, 0);
                }
            }
            ::QOSCloseHandle(qos_handle_);
            qos_handle_ = nullptr;
        }
        qos_flows_.clear();
        qos2_flow_ok_ = false;
        if (sock_ != INVALID_SOCKET) {
            ::closesocket(sock_);
            sock_ = INVALID_SOCKET;
        }
        if (iocp_) {
            ::CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        slots_.clear();
        fn_wsarecvmsg_ = nullptr;
        has_recvtos_   = false;
    }

    // Reaps up to `kMaxBatch` completed datagrams in ONE syscall. Caller MUST call `repost_slot(d.slot_id)` after reading!
    size_t reap_batch(std::span<ReceivedDatagram> out_batch, uint32_t timeout_ms) noexcept {
        if (!iocp_ || out_batch.empty()) return 0u;
        OVERLAPPED_ENTRY entries[kMaxBatch]{};
        const ULONG max_pull = static_cast<ULONG>(std::min<size_t>(kMaxBatch, out_batch.size()));
        ULONG removed = 0;
        if (::GetQueuedCompletionStatusEx(iocp_, entries, max_pull, &removed, timeout_ms, FALSE) != TRUE || removed == 0) {
            return 0u;
        }

        size_t valid = 0u;
        for (ULONG i = 0; i < removed; ++i) {
            if (!entries[i].lpOverlapped) continue;
            const auto* sl_ptr = reinterpret_cast<const Slot*>(entries[i].lpOverlapped);
            if (sl_ptr < slots_.data() || sl_ptr >= slots_.data() + slots_.size()) continue;
            const auto slot_idx = static_cast<size_t>(sl_ptr - slots_.data());
            Slot& sl = slots_[slot_idx];
            const size_t nbytes = static_cast<size_t>(entries[i].dwNumberOfBytesTransferred);
            if (nbytes == 0u || nbytes > kMaxPktSize) {
                post_slot(slot_idx);
                continue;
            }

            uint8_t rx_tos = 0u;
            for (WSACMSGHDR* cm = WSA_CMSG_FIRSTHDR(&sl.msg); cm != nullptr; cm = WSA_CMSG_NXTHDR(&sl.msg, cm)) {
                if (cm->cmsg_level == IPPROTO_IP && (cm->cmsg_type == IP_RECVTOS || cm->cmsg_type == IP_TOS)) {
                    rx_tos = *reinterpret_cast<const uint8_t*>(WSA_CMSG_DATA(cm));
                }
            }

            out_batch[valid++] = ReceivedDatagram{
                sl.data.data(),
                nbytes,
                sl.peer,
                static_cast<uint8_t>(rx_tos >> 2u),
                slot_idx
            };
        }
        return valid;
    }

    void repost_slot(size_t slot_idx) noexcept {
        if (slot_idx < slots_.size() && sock_ != INVALID_SOCKET) {
            post_slot(slot_idx);
        }
    }

    // Sends duplex `C(t) / NACK` directly from the bound `:listen_port` socket (matching the camera's `connect()` 4-tuple!)
    // while tagging the outbound `(cam_ip, ctrl_port)` flow via Windows `QoS2` `QOSTrafficTypeControl` (`CS6 / AC_VO`)!
    bool send_ctrl_cs6(const sockaddr_in& peer_ctrl_addr, const uint8_t* data, size_t len) noexcept {
        if (sock_ == INVALID_SOCKET) return false;
        ensure_qos2_flow(peer_ctrl_addr);
        const int rc = ::sendto(sock_, reinterpret_cast<const char*>(data), static_cast<int>(len), 0,
                                reinterpret_cast<const sockaddr*>(&peer_ctrl_addr), sizeof(peer_ctrl_addr));
        return rc == static_cast<int>(len);
    }

    void wake() noexcept {
        if (iocp_ != nullptr) {
            (void)::PostQueuedCompletionStatus(iocp_, 0, 0, nullptr);
        }
    }

    bool has_recvtos() const noexcept { return has_recvtos_; }
    bool qos2_active() const noexcept { return qos_handle_ != nullptr && qos2_flow_ok_; }

private:
    struct PeerFlow {
        uint32_t   ipv4_be = 0u;
        uint16_t   port_be = 0u;
        QOS_FLOWID flow_id = 0;
    };

    void ensure_qos2_flow(const sockaddr_in& dst) noexcept {
        if (!qos_handle_) return;
        for (const auto& pf : qos_flows_) {
            if (pf.ipv4_be == dst.sin_addr.s_addr && pf.port_be == dst.sin_port) return;
        }
        if (qos_flows_.size() >= 16u) return;
        QOS_FLOWID fid = 0;
        sockaddr_in copy = dst;
        if (::QOSAddSocketToFlow(qos_handle_, sock_, reinterpret_cast<PSOCKADDR>(&copy),
                                 QOSTrafficTypeControl, QOS_NON_ADAPTIVE_FLOW, &fid) == TRUE) {
            qos2_flow_ok_ = true;
            DWORD dscp_val = 48;
            (void)::QOSSetFlow(qos_handle_, fid, QOSSetOutgoingDSCPValue, sizeof(dscp_val), &dscp_val, 0, nullptr);
            qos_flows_.push_back({dst.sin_addr.s_addr, dst.sin_port, fid});
        }
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    struct alignas(64) Slot {
        WSAOVERLAPPED                    ov{};
        WSAMSG                           msg{};
        WSABUF                           iov{};
        sockaddr_in                      peer{};
        alignas(8) std::array<char, 128> ctrl{};
        std::array<uint8_t, kMaxPktSize> data{};
    };
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    void post_slot(size_t idx) noexcept {
        Slot& sl = slots_[idx];
        std::memset(&sl.ov, 0, sizeof(sl.ov));
        std::memset(&sl.peer, 0, sizeof(sl.peer));
        std::memset(sl.ctrl.data(), 0, sl.ctrl.size());

        sl.iov.buf = reinterpret_cast<CHAR*>(sl.data.data());
        sl.iov.len = static_cast<ULONG>(sl.data.size());

        sl.msg.name          = reinterpret_cast<LPSOCKADDR>(&sl.peer);
        sl.msg.namelen       = sizeof(sl.peer);
        sl.msg.lpBuffers     = &sl.iov;
        sl.msg.dwBufferCount = 1;
        sl.msg.Control.buf   = has_recvtos_ ? sl.ctrl.data() : nullptr;
        sl.msg.Control.len   = has_recvtos_ ? static_cast<ULONG>(sl.ctrl.size()) : 0;
        sl.msg.dwFlags       = 0;

        DWORD recvd = 0;
        (void)fn_wsarecvmsg_(sock_, &sl.msg, &recvd, &sl.ov, nullptr);
    }

    SOCKET                sock_          = INVALID_SOCKET;
    HANDLE                iocp_          = nullptr;
    LPFN_WSARECVMSG       fn_wsarecvmsg_ = nullptr;
    bool                  has_recvtos_   = false;
    HANDLE                qos_handle_    = nullptr;
    bool                  qos2_flow_ok_  = false;
    std::vector<PeerFlow> qos_flows_{};
    std::vector<Slot>     slots_{};
};
#endif // defined(_WIN32)

// ==============================================================================
// Production Connected UDP Transport for ULLC Gate M4 & Gate M5
// ==============================================================================
class ConnectedDscpTransport {
public:
    ConnectedDscpTransport() noexcept = default;
    ConnectedDscpTransport(const ConnectedDscpTransport&) = delete;
    ConnectedDscpTransport& operator=(const ConnectedDscpTransport&) = delete;

    ~ConnectedDscpTransport() { close_all(); }

    bool open_connected(const char* dst_ipv4,
                        uint16_t dst_port,
                        int sndbuf_bytes = CapacityPacedTxQueue::kRecommendedSocketSndBufBytes) noexcept {
        close_all();
        ensure_winsock_initialized();
        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_port   = htons(dst_port);
        if (::inet_pton(AF_INET, dst_ipv4, &dst.sin_addr) != 1) {
            return false;
        }

#if defined(__linux__)
        const NativeSocket fd = make_nonblocking_udp(sndbuf_bytes, actual_sndbuf_);
        if (fd == kInvalidNativeSocket) return false;
        const int default_tos = static_cast<int>(kLinuxDefaultDscp) << 2;
        (void)::setsockopt(fd, IPPROTO_IP, IP_TOS, &default_tos, sizeof(default_tos));
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) != 0) {
            close_native_socket(fd);
            return false;
        }
        enable_recvtos_on_ctrl(fd);
        fds_[3]    = fd;
        ctrl_port_ = query_local_port(fd);
        return true;
#else
        static constexpr std::array<uint8_t, 4> kDscp = {0u, 8u, 32u, 48u};
#if defined(_WIN32)
        QOS_VERSION qver{1, 0};
        if (::QOSCreateHandle(&qver, &qos_handle_) != TRUE) {
            qos_handle_ = nullptr;
        }
        static constexpr std::array<QOS_TRAFFIC_TYPE, 4> kQosTypes = {
            QOSTrafficTypeBestEffort,
            QOSTrafficTypeBackground,
            QOSTrafficTypeAudioVideo,
            QOSTrafficTypeControl
        };
#endif
        for (size_t i = 0u; i < 4u; ++i) {
            int got_snd = 0;
            const NativeSocket fd = make_nonblocking_udp(sndbuf_bytes, got_snd);
            if (fd == kInvalidNativeSocket) { close_all(); return false; }
            if (i == 2u) actual_sndbuf_ = got_snd;
#if defined(_WIN32)
            if (qos_handle_ != nullptr) {
                sockaddr_in dcopy = dst;
                QOS_FLOWID fid = 0;
                if (::QOSAddSocketToFlow(qos_handle_, fd, reinterpret_cast<PSOCKADDR>(&dcopy),
                                         kQosTypes[i], QOS_NON_ADAPTIVE_FLOW, &fid) == TRUE) {
                    DWORD dscp_val = kDscp[i];
                    (void)::QOSSetFlow(qos_handle_, fid, QOSSetOutgoingDSCPValue, sizeof(dscp_val), &dscp_val, 0, nullptr);
                    qos_flows_[i] = fid;
                }
            }
#else
#if defined(__APPLE__) && defined(SO_NET_SERVICE_TYPE)
            // Gate M6 §2.2: Public XNU `SO_NET_SERVICE_TYPE` + BSD `IP_TOS` paired WMM classification
            // for AppleBCMWLANCore (App Store safe, zero private `sendmsg_x` SPI!):
            //   fds_[0]: NET_SERVICE_TYPE_BE + DSCP 0  (CS0) — non-reference U2
            //   fds_[1]: NET_SERVICE_TYPE_BK + DSCP 8  (CS1) — background U1 in PreviewOffAir
            //   fds_[2]: NET_SERVICE_TYPE_VI + DSCP 32 (CS4) — main video U0 + U1 + ProactiveFEC
            //   fds_[3]: NET_SERVICE_TYPE_VO + DSCP 48 (CS6) — canonical_ctrl_port() for C(t) & NACK
            static constexpr std::array<int, 4> kAppleNetSvc = {
                NET_SERVICE_TYPE_BE,
                NET_SERVICE_TYPE_BK,
                NET_SERVICE_TYPE_VI,
                NET_SERVICE_TYPE_VO
            };
            (void)::setsockopt(fd, SOL_SOCKET, SO_NET_SERVICE_TYPE, &kAppleNetSvc[i], sizeof(kAppleNetSvc[i]));
#endif
            const int tos = static_cast<int>(kDscp[i]) << 2;
            (void)::setsockopt(fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));
#endif
            if (::connect(fd, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) != 0) {
                close_native_socket(fd);
                close_all();
                return false;
            }
            fds_[i] = fd;
        }
        enable_recvtos_on_ctrl(fds_[3]);
        enable_recvtos_on_ctrl(fds_[2]);
        ctrl_port_ = query_local_port(fds_[3]);
        return true;
#endif
    }

    void close_all() noexcept {
#if defined(_WIN32)
        if (qos_handle_ != nullptr) {
            for (size_t i = 0u; i < 4u; ++i) {
                if (qos_flows_[i] != 0 && fds_[i] != INVALID_SOCKET) {
                    (void)::QOSRemoveSocketFromFlow(qos_handle_, fds_[i], qos_flows_[i], 0);
                }
                qos_flows_[i] = 0;
            }
            ::QOSCloseHandle(qos_handle_);
            qos_handle_ = nullptr;
        }
#endif
        for (NativeSocket& fd : fds_) {
            close_native_socket(fd);
            fd = kInvalidNativeSocket;
        }
        ctrl_port_ = 0u;
    }

    NativeSocket canonical_ctrl_fd()   const noexcept { return fds_[3]; }
    NativeSocket socket_fd_by_index(size_t idx) const noexcept { return (idx < 4u) ? fds_[idx] : kInvalidNativeSocket; }
    uint16_t     canonical_ctrl_port() const noexcept { return ctrl_port_; }
    uint16_t     cs4_video_port()      const noexcept {
#if defined(__linux__)
        return ctrl_port_;
#else
        return query_local_port(fds_[2]);
#endif
    }
    int          actual_sndbuf_bytes() const noexcept { return actual_sndbuf_; }
    size_t       syscalls_made()       const noexcept { return syscalls_; }

    static constexpr bool uses_unified_cmsg_socket() noexcept {
#if defined(__linux__)
        return true;
#else
        return false;
#endif
    }

    // `ECONNREFUSED` (POSIX) / `WSAECONNRESET` (Winsock) on a connected UDP socket is a pending ICMP Port Unreachable
    // from the receiver host, e.g. during the 3..30 ms window in which a Windows receiver hands the UDP port from the
    // old Primary to the new one. It is transient, never fatal: the failing call consumes the pending socket error,
    // so the datagram is retried once at once; if the port is still unbound the datagram is dropped
    // (`TransientDrop`) and the stream goes on with the next one.
    static bool last_error_is_icmp_refused() noexcept {
#if defined(_WIN32)
        return ::WSAGetLastError() == WSAECONNRESET;
#else
        return errno == ECONNREFUSED;
#endif
    }

    CapacityPacedTxQueue::SendResult send_one(const uint8_t* buf, size_t len, uint8_t dscp) noexcept {
        if (send_one_raw(buf, len, dscp)) return CapacityPacedTxQueue::SendResult::SentOk;
        if (last_error_is_icmp_refused()) {
            ++icmp_refused_;
            if (send_one_raw(buf, len, dscp)) return CapacityPacedTxQueue::SendResult::SentOk;
            if (last_error_is_icmp_refused()) {
                ++icmp_dropped_;
                return CapacityPacedTxQueue::SendResult::TransientDrop;
            }
        }
#if defined(_WIN32)
        const int err = ::WSAGetLastError();
        if (err == WSAEWOULDBLOCK || err == WSAENOBUFS) {
            return CapacityPacedTxQueue::SendResult::WouldBlock;
        }
#else
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS) {
            return CapacityPacedTxQueue::SendResult::WouldBlock;
        }
#endif
        return CapacityPacedTxQueue::SendResult::FatalError;
    }

    // ICMP Port Unreachable events seen by `send_one` / `send_mixed_batch`, and datagrams dropped by them.
    size_t icmp_refused_events() const noexcept { return icmp_refused_; }
    size_t icmp_dropped_datagrams() const noexcept { return icmp_dropped_; }

    // Non-blocking poll for incoming `C(t) / NACK` feedback datagram:
    //   - Polls `fds_[3]` (`canonical_ctrl_fd()`, `CS6 / VO`) first.
    //   - On 4-socket Darwin (`__APPLE__`), also non-blockingly polls `fds_[2]` (`fd_cs4`, `CS4 / VI`) so
    //     signalless receivers locking onto `U0_Base` source port deliver `C(t)` with 100% reliability!
    //   - `out_rx_host_ns`: kernel arrival time, so RTT does not include how late the TX loop polled. Darwin:
    //     `SO_TIMESTAMP_MONOTONIC`, i.e. `mach_absolute_time` in ns (the clock domain of `CMClockGetHostTimeClock`).
    //     Linux/Android: `SO_TIMESTAMPNS` (CLOCK_REALTIME) mapped to CLOCK_MONOTONIC (`std::chrono::steady_clock`)
    //     by the age of the stamp. 0 if the kernel gave no stamp.
    size_t try_recv_ctrl(uint8_t* out_buf, size_t cap, uint8_t& out_rx_dscp, uint64_t* out_rx_host_ns = nullptr) noexcept {
        out_rx_dscp = 0u;
        if (out_rx_host_ns) *out_rx_host_ns = 0ull;
#if defined(_WIN32)
        const std::array<NativeSocket, 2> poll_fds = {fds_[3], fds_[2]};
        for (NativeSocket fd : poll_fds) {
            if (fd == kInvalidNativeSocket) continue;
            const int rc = ::recv(fd, reinterpret_cast<char*>(out_buf), static_cast<int>(cap), 0);
            if (rc > 0) return static_cast<size_t>(rc);
        }
        return 0u;
#else
        const std::array<NativeSocket, 2> poll_fds = {fds_[3], fds_[2]};
        const size_t n_poll = uses_unified_cmsg_socket() ? 1u : 2u;
        for (size_t k = 0u; k < n_poll; ++k) {
            const NativeSocket fd = poll_fds[k];
            if (fd == kInvalidNativeSocket) continue;
            iovec iov{out_buf, cap};
            alignas(8) uint8_t cbuf[128]{};
            msghdr msg{};
            msg.msg_iov        = &iov;
            msg.msg_iovlen     = 1;
            msg.msg_control    = cbuf;
            msg.msg_controllen = sizeof(cbuf);
            const ssize_t rc = ::recvmsg(fd, &msg, MSG_DONTWAIT);
            if (rc <= 0) continue;
            for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm != nullptr; cm = CMSG_NXTHDR(&msg, cm)) {
#if defined(IP_RECVTOS)
                if (cm->cmsg_level == IPPROTO_IP && (cm->cmsg_type == IP_RECVTOS
#if defined(IP_TOS)
                    || cm->cmsg_type == IP_TOS
#endif
                )) {
                    out_rx_dscp = static_cast<uint8_t>((*reinterpret_cast<const uint8_t*>(CMSG_DATA(cm))) >> 2u);
                }
#endif
#if defined(__APPLE__) && defined(SCM_TIMESTAMP_MONOTONIC)
                if (out_rx_host_ns && cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_TIMESTAMP_MONOTONIC &&
                    cm->cmsg_len >= CMSG_LEN(sizeof(uint64_t))) {
                    uint64_t ticks = 0ull;
                    std::memcpy(&ticks, CMSG_DATA(cm), sizeof(ticks));
                    *out_rx_host_ns = mach_ticks_to_ns(ticks);
                }
#endif
#if defined(__linux__) && defined(SCM_TIMESTAMPNS)
                if (out_rx_host_ns && cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_TIMESTAMPNS &&
                    cm->cmsg_len >= CMSG_LEN(sizeof(timespec))) {
                    timespec ts{};
                    std::memcpy(&ts, CMSG_DATA(cm), sizeof(ts));
                    *out_rx_host_ns = linux_realtime_stamp_to_mono_ns(ts);
                }
#endif
            }
            return static_cast<size_t>(rc);
        }
        return 0u;
#endif
    }

    template <typename StampFn>
    size_t send_mixed_batch(std::span<CapacityPacedTxQueue::QueuedDatagram*> batch,
                            bool& out_would_block,
                            StampFn&& stamp_fn) noexcept {
        out_would_block = false;
        if (batch.empty()) return 0u;
#if defined(__linux__)
        mmsghdr msgs[32]{};
        iovec   iovs[32]{};
        alignas(cmsghdr) uint8_t cbufs[32][CMSG_SPACE(sizeof(int))]{};
        const size_t cnt = std::min<size_t>(32u, batch.size());
        for (size_t i = 0u; i < cnt; ++i) {
            uint8_t* ptr   = batch[i]->pkt.bytes.data();
            const size_t n = batch[i]->pkt.size;
            stamp_fn(ptr, n);
            iovs[i].iov_base           = ptr;
            iovs[i].iov_len            = n;
            msgs[i].msg_hdr.msg_iov    = &iovs[i];
            msgs[i].msg_hdr.msg_iovlen = 1;
            if (batch[i]->dscp != kLinuxDefaultDscp) {
                msgs[i].msg_hdr.msg_control    = cbufs[i];
                msgs[i].msg_hdr.msg_controllen = sizeof(cbufs[i]);
                cmsghdr* cm    = CMSG_FIRSTHDR(&msgs[i].msg_hdr);
                cm->cmsg_level = IPPROTO_IP;
                cm->cmsg_type  = IP_TOS;
                cm->cmsg_len   = CMSG_LEN(sizeof(int));
                const int tos  = static_cast<int>(batch[i]->dscp) << 2;
                std::memcpy(CMSG_DATA(cm), &tos, sizeof(int));
            }
        }
        ++syscalls_;
        int rc = ::sendmmsg(fds_[3], msgs, static_cast<unsigned int>(cnt), 0);
        if (rc < 0 && errno == ECONNREFUSED) {
            // Pending ICMP Port Unreachable (receiver port changing hands), consumed by the failed call: retry once.
            ++icmp_refused_;
            ++syscalls_;
            rc = ::sendmmsg(fds_[3], msgs, static_cast<unsigned int>(cnt), 0);
            if (rc < 0 && errno == ECONNREFUSED) {
                // Still unbound: drop this run (reported as sent so the pacer moves on) instead of stalling the queue.
                icmp_dropped_ += cnt;
                return cnt;
            }
        }
        if (rc > 0) return static_cast<size_t>(rc);
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS)) {
            out_would_block = true;
        }
        return 0u;
#else
        size_t ok = 0u;
        for (size_t i = 0u; i < batch.size(); ++i) {
            uint8_t* ptr   = batch[i]->pkt.bytes.data();
            const size_t n = batch[i]->pkt.size;
            stamp_fn(ptr, n);
            const auto sr = send_one(ptr, n, batch[i]->dscp);
            if (sr == CapacityPacedTxQueue::SendResult::SentOk ||
                sr == CapacityPacedTxQueue::SendResult::TransientDrop) {
                ++ok;
            } else {
                if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) out_would_block = true;
                break;
            }
        }
        return ok;
#endif
    }

private:
    static constexpr uint8_t kLinuxDefaultDscp = 32u;

    bool send_one_raw(const uint8_t* buf, size_t len, uint8_t dscp) noexcept {
        ++syscalls_;
#if defined(__linux__)
        if (dscp == kLinuxDefaultDscp) {
            return ::send(fds_[3], buf, len, 0) == static_cast<ssize_t>(len);
        }
        iovec iov{const_cast<uint8_t*>(buf), len};
        alignas(cmsghdr) uint8_t cbuf[CMSG_SPACE(sizeof(int))]{};
        msghdr msg{};
        msg.msg_iov        = &iov;
        msg.msg_iovlen     = 1;
        msg.msg_control    = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        cmsghdr* cm        = CMSG_FIRSTHDR(&msg);
        cm->cmsg_level     = IPPROTO_IP;
        cm->cmsg_type      = IP_TOS;
        cm->cmsg_len       = CMSG_LEN(sizeof(int));
        const int tos      = static_cast<int>(dscp) << 2;
        std::memcpy(CMSG_DATA(cm), &tos, sizeof(int));
        return ::sendmsg(fds_[3], &msg, 0) == static_cast<ssize_t>(len);
#elif defined(_WIN32)
        const NativeSocket fd = fd_for_dscp(dscp);
        return ::send(fd, reinterpret_cast<const char*>(buf), static_cast<int>(len), 0) == static_cast<int>(len);
#else
        const NativeSocket fd = fd_for_dscp(dscp);
        return ::send(fd, buf, len, 0) == static_cast<ssize_t>(len);
#endif
    }

    static void enable_recvtos_on_ctrl(NativeSocket fd) noexcept {
#if defined(IP_RECVTOS)
        const int one = 1;
        (void)::setsockopt(fd, IPPROTO_IP, IP_RECVTOS, reinterpret_cast<const char*>(&one), sizeof(one));
#if defined(__APPLE__) && defined(SO_TIMESTAMP_MONOTONIC)
        (void)::setsockopt(fd, SOL_SOCKET, SO_TIMESTAMP_MONOTONIC, &one, sizeof(one));
#endif
#if defined(__linux__) && defined(SO_TIMESTAMPNS)
        (void)::setsockopt(fd, SOL_SOCKET, SO_TIMESTAMPNS, &one, sizeof(one));
#endif
#else
        (void)fd;
#endif
    }

#if defined(__APPLE__)
    static uint64_t mach_ticks_to_ns(uint64_t ticks) noexcept {
        static const mach_timebase_info_data_t tb = [] {
            mach_timebase_info_data_t i{};
            (void)mach_timebase_info(&i);
            return i;
        }();
        if (tb.denom == 0u) return ticks;
        return static_cast<uint64_t>((static_cast<unsigned __int128>(ticks) * tb.numer) / tb.denom);
    }
#endif

#if defined(__linux__)
    // CLOCK_REALTIME kernel stamp -> CLOCK_MONOTONIC: subtract the stamp's age (now_real - stamp) from now_mono.
    // An NTP step between the stamp and now shows up as an implausible age and yields 0 (caller uses its poll time).
    static uint64_t linux_realtime_stamp_to_mono_ns(const timespec& ts) noexcept {
        timespec now_real{}, now_mono{};
        if (::clock_gettime(CLOCK_REALTIME, &now_real) != 0 || ::clock_gettime(CLOCK_MONOTONIC, &now_mono) != 0) {
            return 0ull;
        }
        const int64_t stamp_ns = int64_t(ts.tv_sec) * 1'000'000'000LL + int64_t(ts.tv_nsec);
        const int64_t real_ns  = int64_t(now_real.tv_sec) * 1'000'000'000LL + int64_t(now_real.tv_nsec);
        const int64_t mono_ns  = int64_t(now_mono.tv_sec) * 1'000'000'000LL + int64_t(now_mono.tv_nsec);
        const int64_t age_ns   = real_ns - stamp_ns;
        if (stamp_ns <= 0 || age_ns < 0 || age_ns >= 1'000'000'000LL || age_ns > mono_ns) return 0ull;
        return static_cast<uint64_t>(mono_ns - age_ns);
    }
#endif

    static NativeSocket make_nonblocking_udp(int sndbuf_bytes, int& out_actual_sndbuf) noexcept {
        const NativeSocket fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (fd == kInvalidNativeSocket) return kInvalidNativeSocket;
#if defined(_WIN32)
        disable_win32_udp_connreset(fd);
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&sndbuf_bytes), sizeof(sndbuf_bytes));
        int optlen = sizeof(out_actual_sndbuf);
        (void)::getsockopt(fd, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<char*>(&out_actual_sndbuf), &optlen);
        u_long nb = 1;
        (void)::ioctlsocket(fd, FIONBIO, &nb);
#else
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf_bytes, sizeof(sndbuf_bytes));
        socklen_t optlen = sizeof(out_actual_sndbuf);
        (void)::getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &out_actual_sndbuf, &optlen);
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#endif
        return fd;
    }

    static uint16_t query_local_port(NativeSocket fd) noexcept {
        sockaddr_in loc{};
#if defined(_WIN32)
        int len = sizeof(loc);
#else
        socklen_t len = sizeof(loc);
#endif
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&loc), &len) == 0) {
            return ntohs(loc.sin_port);
        }
        return 0u;
    }

    NativeSocket fd_for_dscp(uint8_t dscp) const noexcept {
        if (dscp >= 48u) return fds_[3];
        if (dscp >= 32u) return fds_[2];
        if (dscp >= 8u)  return fds_[1];
        return fds_[0];
    }

    std::array<NativeSocket, 4> fds_{kInvalidNativeSocket, kInvalidNativeSocket, kInvalidNativeSocket, kInvalidNativeSocket};
    uint16_t                    ctrl_port_     = 0u;
    int                         actual_sndbuf_ = 0;
    size_t                      syscalls_      = 0u;
    size_t                      icmp_refused_  = 0u;
    size_t                      icmp_dropped_  = 0u;
#if defined(_WIN32)
    HANDLE                      qos_handle_    = nullptr;
    std::array<QOS_FLOWID, 4>   qos_flows_{0, 0, 0, 0};
#endif
};

// Canonical 4-socket Darwin/Win32 DSCP bank alias (`BE/BK/VI/VO` + `IP_TOS` on `__APPLE__`)
using FixedDscpSocketBank = ConnectedDscpTransport;

// Clock-Drift-Compensated Sliding Lower-Envelope One-Way Queueing Delay Estimator (`Audit §3`, `T24`):
class OneWayDelayEnvelope {
public:
    struct Sample {
        uint64_t tx_ns        = 0ull;
        uint64_t tx_birth_ns  = 0ull;
        uint64_t rx_ns        = 0ull;
        uint32_t frame_id     = 0u;
        bool     is_critical  = true;
    };

    struct Result {
        double              skew_ppm = 0.0;
        std::vector<double> pkt_queue_delay_ms;
        std::vector<double> frame_first_qdel_ms;
        std::vector<double> frame_delivery_u0u1_ms;
    };

    static Result analyze(std::span<const Sample> samples) {
        Result res{};
        if (samples.empty()) return res;

        const uint64_t tx0  = samples[0].tx_ns;
        const int64_t  off0 = static_cast<int64_t>(samples[0].rx_ns) - static_cast<int64_t>(samples[0].tx_ns);

        struct RelPt {
            double   t_sec;
            double   off_ns;
            size_t   orig_idx;
        };
        std::vector<RelPt> pts(samples.size());
        double max_t_sec = 0.0;
        for (size_t i = 0u; i < samples.size(); ++i) {
            const double t_s  = static_cast<double>(static_cast<int64_t>(samples[i].tx_ns - tx0)) * 1e-9;
            const double o_ns = static_cast<double>((static_cast<int64_t>(samples[i].rx_ns) - static_cast<int64_t>(samples[i].tx_ns)) - off0);
            pts[i] = {t_s, o_ns, i};
            if (t_s > max_t_sec) max_t_sec = t_s;
        }

        double alpha_ns_per_sec = 0.0;
        if (max_t_sec >= 0.40) {
            constexpr double kBucketSec = 0.20;
            const size_t n_bkt = static_cast<size_t>(max_t_sec / kBucketSec) + 1u;
            struct BktMin { bool valid = false; double t_sec = 0.0; double off_ns = 0.0; };
            std::vector<BktMin> bkts(n_bkt);
            for (const auto& p : pts) {
                if (p.t_sec < 0.0) continue;
                const size_t b = std::min<size_t>(n_bkt - 1u, static_cast<size_t>(p.t_sec / kBucketSec));
                if (!bkts[b].valid || p.off_ns < bkts[b].off_ns) {
                    bkts[b] = {true, p.t_sec, p.off_ns};
                }
            }
            std::vector<BktMin> valid_bkts;
            for (const auto& bm : bkts) if (bm.valid) valid_bkts.push_back(bm);

            std::vector<double> slopes;
            for (size_t i = 0u; i < valid_bkts.size(); ++i) {
                for (size_t j = i + 1u; j < valid_bkts.size(); ++j) {
                    const double dt = valid_bkts[j].t_sec - valid_bkts[i].t_sec;
                    if (dt < 0.35) continue;
                    const double sl = (valid_bkts[j].off_ns - valid_bkts[i].off_ns) / dt;
                    if (std::abs(sl) <= 100'000.0) {
                        slopes.push_back(sl);
                    }
                }
            }
            if (!slopes.empty()) {
                std::sort(slopes.begin(), slopes.end());
                alpha_ns_per_sec = slopes[slopes.size() / 2u];
            }
        }
        res.skew_ppm = alpha_ns_per_sec * 1e-3;

        constexpr double kFloorWinSec = 1.0;
        const size_t n_fw = static_cast<size_t>(std::max(0.0, max_t_sec) / kFloorWinSec) + 1u;
        std::vector<double> win_min(n_fw, 1e30);
        double global_deskew_min = 1e30;
        std::vector<double> deskewed(samples.size(), 0.0);

        for (size_t i = 0u; i < samples.size(); ++i) {
            const double dsk = pts[i].off_ns - alpha_ns_per_sec * pts[i].t_sec;
            deskewed[i] = dsk;
            if (dsk < global_deskew_min) global_deskew_min = dsk;
            const size_t w = std::min<size_t>(n_fw - 1u, static_cast<size_t>(std::max(0.0, pts[i].t_sec) / kFloorWinSec));
            if (dsk < win_min[w]) win_min[w] = dsk;
        }
        for (size_t w = 0u; w < n_fw; ++w) {
            if (win_min[w] > 1e29) win_min[w] = global_deskew_min;
        }
        for (size_t w = 1u; w < n_fw; ++w) {
            win_min[w] = std::min(win_min[w], win_min[w - 1u] + 30'000.0);
        }
        for (size_t w = n_fw - 1u; w > 0u; --w) {
            win_min[w - 1u] = std::min(win_min[w - 1u], win_min[w] + 30'000.0);
        }

        res.pkt_queue_delay_ms.resize(samples.size());
        struct FrmAgg {
            bool     seen       = false;
            bool     seen_crit  = false;
            double   first_q_ms = 0.0;
            double   birth_t_s  = 0.0;
            uint64_t birth_ns   = 0ull;
            uint64_t last_crit_rx_ns = 0ull;
            size_t   floor_w    = 0u;
        };
        uint32_t max_fid = 0u;
        for (const auto& s : samples) if (s.frame_id > max_fid) max_fid = s.frame_id;
        std::vector<FrmAgg> frms(static_cast<size_t>(max_fid) + 1u);

        for (size_t i = 0u; i < samples.size(); ++i) {
            const size_t w    = std::min<size_t>(n_fw - 1u, static_cast<size_t>(std::max(0.0, pts[i].t_sec) / kFloorWinSec));
            const double q_ns = std::max(0.0, deskewed[i] - win_min[w]);
            const double q_ms = q_ns * 1e-6;
            res.pkt_queue_delay_ms[i] = q_ms;

            FrmAgg& fa = frms[samples[i].frame_id];
            if (!fa.seen) {
                fa.seen       = true;
                fa.first_q_ms = q_ms;
                fa.birth_ns   = (samples[i].tx_birth_ns != 0ull) ? samples[i].tx_birth_ns : samples[i].tx_ns;
                fa.birth_t_s  = static_cast<double>(static_cast<int64_t>(fa.birth_ns - tx0)) * 1e-9;
                fa.floor_w    = w;
            }
            if (samples[i].is_critical) {
                if (!fa.seen_crit || samples[i].rx_ns > fa.last_crit_rx_ns) {
                    fa.seen_crit       = true;
                    fa.last_crit_rx_ns = samples[i].rx_ns;
                }
            }
        }

        for (const auto& fa : frms) {
            if (!fa.seen) continue;
            res.frame_first_qdel_ms.push_back(fa.first_q_ms);
            if (fa.seen_crit) {
                const double raw_del_ns = static_cast<double>((static_cast<int64_t>(fa.last_crit_rx_ns) - static_cast<int64_t>(fa.birth_ns)) - off0);
                const double dsk_del_ns = raw_del_ns - alpha_ns_per_sec * fa.birth_t_s - win_min[fa.floor_w];
                res.frame_delivery_u0u1_ms.push_back(std::max(0.0, dsk_del_ns * 1e-6));
            }
        }
        return res;
    }
};

} // namespace ullc
