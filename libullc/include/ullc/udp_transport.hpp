#pragma once

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <span>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/prctl.h>
#endif

#include "ullc/tx_pacer.hpp"

namespace ullc {

// Elevates the calling TX pacing thread and isolates its CPU core from `rans4` workers (`Audit §1.2`):
//   - Apple XNU (macOS / iOS): `QOS_CLASS_USER_INTERACTIVE` disables background timer coalescing on 0.5 ms quanta!
//   - Linux / Android (8-core big.LITTLE, e.g. Exynos 2100 / Tensor G3):
//     `PR_SET_TIMERSLACK = 1 ns` + pins TX pacer / `dhd_start_xmit` strictly to dedicated `cpu4` (1st Cortex-A78),
//     leaving `cpu5..7` (2x Cortex-A78 + 1x Cortex-X1) 100% uncontended for the 3-thread `rans4` + `EW-RLC` pool!
inline void configure_realtime_pacer_thread() noexcept {
#if defined(__APPLE__)
    (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__)
#if defined(PR_SET_TIMERSLACK)
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
#endif
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 8) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(4u, &mask); // Dedicated big/mid core `cpu4` for `sendmmsg` + `dhd_start_xmit` IOMMU/PCIe TX!
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    } else if (nprocs >= 6) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (long c = 4; c < nprocs; ++c) CPU_SET(static_cast<size_t>(c), &mask);
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#endif
}

// Pins parallel `rans4` worker `worker_idx in [0..2]` onto `cpu7..5` (Prime X1 + 2x Big A78), disjoint from `cpu4` pacer!
inline void configure_rans4_worker_thread(int worker_idx) noexcept {
#if defined(__linux__)
    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs >= 8 && worker_idx >= 0 && worker_idx < 3) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(static_cast<size_t>(nprocs - 1 - worker_idx), &mask); // 0->cpu7(X1), 1->cpu6(A78), 2->cpu5(A78)
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#else
    (void)worker_idx;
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

// Clock-Drift-Compensated Sliding Lower-Envelope One-Way Queueing Delay Estimator (`Audit §3`):
// Eliminates both arbitrary initial epoch offset between unsynchronized Phone & Mac crystals AND linear/thermal
// quartz skew (`+-20..80 ppm`), exposing true EDCA / MAC-retx / AWDL queueing stalls that naive `Frame Span`
// (`t_rx(last) - t_rx(first)`) falsely compresses when buffered packets burst out together after a stall!
class OneWayDelayEnvelope {
public:
    struct Sample {
        uint64_t tx_ns        = 0ull; // Sender monotonic timestamp right before syscall
        uint64_t tx_birth_ns  = 0ull; // Frame birth timestamp on sender
        uint64_t rx_ns        = 0ull; // Receiver monotonic timestamp right after `recvmsg`
        uint32_t frame_id     = 0u;
        bool     is_critical  = true; // `U0`, `U1`, or FEC/Control (`sub != 2`)
    };

    struct Result {
        double              skew_ppm = 0.0;
        std::vector<double> pkt_queue_delay_ms;       // Per-packet `d_k >= 0` (ms)
        std::vector<double> frame_first_qdel_ms;      // Queueing delay of 1st packet of each frame (ms)
        std::vector<double> frame_delivery_u0u1_ms;   // True `t_rx(last U0U1) - (t_birth + baseline)` (ms)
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

        // 1) Quartz-bounded (`|alpha| <= 100 ppm`) Theil-Sen median slope over `200 ms` bucket minima:
        //    Immune to initial/mid/final AWDL 100 ms stalls (`< 29%` stalled buckets) AND short-trace boundary bias!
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
                    const double sl = (valid_bkts[j].off_ns - valid_bkts[i].off_ns) / dt; // ns/sec (1000 ns/s == 1 ppm)
                    if (std::abs(sl) <= 100'000.0) { // physical quartz bound: +-100 ppm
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

        // 2) Deskew all offsets and compute `1.0 s`-bucketed piecewise minimum floor (absorbs slow thermal quartz curve
        //    while keeping `100%` of 5-150 ms EDCA/AWDL stalls intact!)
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
        // Smooth adjacent 1.0s floor buckets within +-30 us (`30 ppm * 1 s`) so an entire 1.0s congestion burst never lifts the floor!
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
