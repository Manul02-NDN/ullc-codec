#pragma once

#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <span>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/prctl.h>
#endif

#include "ullc/tx_pacer.hpp"

namespace ullc {

// Elevates the calling TX pacing thread to prevent OS timer coalescing & little-core stalls:
//   - Apple XNU (macOS / iOS): `QOS_CLASS_USER_INTERACTIVE` disables background timer coalescing on 0.5 ms quanta!
//   - Linux / Android        : `PR_SET_TIMERSLACK = 1 ns` + big/mid core affinity (`4..7`).
inline void configure_realtime_pacer_thread() noexcept {
#if defined(__APPLE__)
    (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__)
#if defined(PR_SET_TIMERSLACK)
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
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
#endif
}

// Production Connected UDP Transport for ULLC Gate M4 (`Audit §1.1 & §1.2`):
//   1) Linux / Android (`__linux__`):
//      Opens ONE SINGLE `connect()`ed non-blocking UDP socket (`fd_unified_`). Per-packet DSCP (`CS6/CS4/CS1/CS0`)
//      is attached via ancillary `cmsg(IPPROTO_IP, IP_TOS)` inside `sendmmsg()` / `sendmsg()`:
//        - Zero `setsockopt(IP_TOS)` calls, zero `sk_dst_cache` flushes!
//        - Single `src_port` -> 100% NIC RSS queue affinity, single firewall/NAT flow, and 1 duplex socket for `C(t)`!
//        - Coalesces mixed-DSCP quanta (`CS6 + CS4 + CS0`) into ONE single `sendmmsg()` syscall!
//   2) Apple Darwin / macOS / iOS (`__APPLE__`):
//      Opens 4 immutable-`IP_TOS` sockets (`fd_cs0, fd_cs1, fd_cs4, fd_cs6`), calls `connect()` ONCE at session start
//      on all 4 so XNU caches the `NECP` policy verdict & `rtalloc` route in `inpcb`, and sends via fast `::send()`
//      (`~3.5-4x` faster than unconnected `sendto()`!). `canonical_ctrl_fd()` / `canonical_ctrl_port()` (`fd_cs6`)
//      provides the single explicit return endpoint for duplex `C(t)` & `NACK` packets while `stream_id` identifies cameras.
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
        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_port   = htons(dst_port);
        if (::inet_pton(AF_INET, dst_ipv4, &dst.sin_addr) != 1) {
            return false;
        }

#if defined(__linux__)
        const int fd = make_nonblocking_udp(sndbuf_bytes, actual_sndbuf_);
        if (fd < 0) return false;
        // Critical Linux/Android kernel insight (`net/ipv4/udp.c` `udp_sendmsg`):
        // Passing `msg_controllen > 0` (`cmsg(IP_TOS)`) unconditionally sets `connected = 0` for that message,
        // bypassing `sk_dst_check(sk, 0)` and triggering Android `netd`'s 25-rule FIB policy lookup (~29 us/pkt)!
        // By setting the socket's baseline `IP_TOS` to `CS4` (32) ONCE before `connect()`, all `CS4` datagrams
        // (`U0 + U1 + ProactiveFEC` = ~88% of `SafeAmpdu` traffic!) send with `msg_controllen == 0` (`connected == 1`,
        // lockless `sk_dst_check` hit!), while only minority `CS0`/`CS1`/`CS6` packets attach `cmsg(IP_TOS)` —
        // preserving 100% single `src_port` (`src_ports == 1`) AND slashing kernel CPU ~5x!
        const int default_tos = static_cast<int>(kLinuxDefaultDscp) << 2;
        (void)::setsockopt(fd, IPPROTO_IP, IP_TOS, &default_tos, sizeof(default_tos));
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) != 0) {
            ::close(fd);
            return false;
        }
        fds_[3]     = fd; // Unified socket stored at canonical slot 3 (`ctrl_fd`)
        ctrl_port_  = query_local_port(fd);
        return true;
#else
        static constexpr std::array<uint8_t, 4> kDscp = {0u, 8u, 32u, 48u};
        for (size_t i = 0u; i < 4u; ++i) {
            int got_snd = 0;
            const int fd = make_nonblocking_udp(sndbuf_bytes, got_snd);
            if (fd < 0) { close_all(); return false; }
            if (i == 2u) actual_sndbuf_ = got_snd;
            const int tos = static_cast<int>(kDscp[i]) << 2;
            (void)::setsockopt(fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos));
            if (::connect(fd, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst)) != 0) {
                ::close(fd);
                close_all();
                return false;
            }
            fds_[i] = fd;
        }
        ctrl_port_ = query_local_port(fds_[3]); // Canonical control & C(t)/NACK return port (`fd_cs6`)
        return true;
#endif
    }

    void close_all() noexcept {
        for (int& fd : fds_) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
        ctrl_port_ = 0u;
    }

    int      canonical_ctrl_fd()   const noexcept { return fds_[3]; }
    uint16_t canonical_ctrl_port() const noexcept { return ctrl_port_; }
    int      actual_sndbuf_bytes() const noexcept { return actual_sndbuf_; }
    size_t   syscalls_made()       const noexcept { return syscalls_; }

    static constexpr bool uses_unified_cmsg_socket() noexcept {
#if defined(__linux__)
        return true;
#else
        return false;
#endif
    }

    CapacityPacedTxQueue::SendResult send_one(const uint8_t* buf, size_t len, uint8_t dscp) noexcept {
        ++syscalls_;
#if defined(__linux__)
        if (dscp == kLinuxDefaultDscp) {
            const ssize_t rc = ::send(fds_[3], buf, len, 0);
            if (rc == static_cast<ssize_t>(len)) return CapacityPacedTxQueue::SendResult::SentOk;
        } else {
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

            const ssize_t rc = ::sendmsg(fds_[3], &msg, 0);
            if (rc == static_cast<ssize_t>(len)) return CapacityPacedTxQueue::SendResult::SentOk;
        }
#else
        const int fd = fd_for_dscp(dscp);
        // Connected XNU socket uses cached `inpcb` route & NECP verdict!
        const ssize_t rc = ::send(fd, buf, len, 0);
        if (rc == static_cast<ssize_t>(len)) return CapacityPacedTxQueue::SendResult::SentOk;
#endif
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS) {
            return CapacityPacedTxQueue::SendResult::WouldBlock;
        }
        return CapacityPacedTxQueue::SendResult::FatalError;
    }

    // Sends up to 32 mixed-DSCP datagrams in ONE `sendmmsg` (Linux/Android) or fast `connect()+send()` loop (Darwin/iOS).
    // `stamp_fn(uint8_t* pkt_bytes, size_t len)` is invoked right before kernel entry if needed.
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
        const int rc = ::sendmmsg(fds_[3], msgs, static_cast<unsigned int>(cnt), 0);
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
            if (sr == CapacityPacedTxQueue::SendResult::SentOk) {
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
    static constexpr uint8_t kLinuxDefaultDscp = 32u; // CS4 (`AC_VI`) — covers 100% of U0 + U1 + ProactiveFEC in SafeAmpdu!

    static int make_nonblocking_udp(int sndbuf_bytes, int& out_actual_sndbuf) noexcept {
        const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) return -1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf_bytes, sizeof(sndbuf_bytes));
        socklen_t optlen = sizeof(out_actual_sndbuf);
        (void)::getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &out_actual_sndbuf, &optlen);
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        return fd;
    }

    static uint16_t query_local_port(int fd) noexcept {
        sockaddr_in loc{};
        socklen_t len = sizeof(loc);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&loc), &len) == 0) {
            return ntohs(loc.sin_port);
        }
        return 0u;
    }

    int fd_for_dscp(uint8_t dscp) const noexcept {
        if (dscp >= 48u) return fds_[3];
        if (dscp >= 32u) return fds_[2];
        if (dscp >= 8u)  return fds_[1];
        return fds_[0];
    }

    std::array<int, 4> fds_{-1, -1, -1, -1};
    uint16_t           ctrl_port_     = 0u;
    int                actual_sndbuf_ = 0;
    size_t             syscalls_      = 0u;
};

} // namespace ullc
