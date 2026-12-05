#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#include <sys/prctl.h>
#endif

#include "ullc/rans4.hpp"
#include "ullc/tx_pacer.hpp"

namespace {

constexpr uint32_t kProbeMagic    = 0x344D5042u; // "BPM4"
constexpr uint32_t kPhaseEndMagic = 0xFFFFFFFFu;

inline uint64_t mono_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline double proc_cpu_us() noexcept {
    rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    const double u = double(ru.ru_utime.tv_sec) * 1e6 + double(ru.ru_utime.tv_usec);
    const double s = double(ru.ru_stime.tv_sec) * 1e6 + double(ru.ru_stime.tv_usec);
    return u + s;
}

inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    write_u32_le(p + 0u, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    write_u32_le(p + 4u, static_cast<uint32_t>(v >> 32u));
}

// 4 Pre-Opened Non-Blocking UDP Sockets with Immutable `IP_TOS` (`fd_cs0`, `fd_cs1`, `fd_cs4`, `fd_cs6`):
//   - `setsockopt(IP_TOS)` is executed ONCE at startup (`0` runtime `setsockopt` calls, `0` Linux `sk_dst_cache` route flushes,
//     and `0` AC_VI <-> AC_BK socket-state race in `PreviewOffAir`!).
struct FixedDscpSocketBank {
    static constexpr std::array<uint8_t, 4> kDscpValues = {0u, 8u, 32u, 48u}; // CS0, CS1, CS4, CS6
    std::array<int, 4> fds{-1, -1, -1, -1};
    int actual_sndbuf = 0;
    size_t init_tos_errors = 0u;

    bool init(int sndbuf_bytes) noexcept {
        for (size_t i = 0u; i < 4u; ++i) {
            const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
            if (fd < 0) return false;
            (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf_bytes, sizeof(sndbuf_bytes));
            if (i == 2u) {
                socklen_t optlen = sizeof(actual_sndbuf);
                (void)::getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &actual_sndbuf, &optlen);
            }
            const int tos = static_cast<int>(kDscpValues[i]) << 2;
            if (::setsockopt(fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos)) != 0) {
                ++init_tos_errors;
            }
            const int fl = ::fcntl(fd, F_GETFL, 0);
            if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
            fds[i] = fd;
        }
        return true;
    }

    int fd_for_dscp(uint8_t dscp) const noexcept {
        if (dscp >= 48u) return fds[3]; // CS6
        if (dscp >= 32u) return fds[2]; // CS4
        if (dscp >= 8u)  return fds[1]; // CS1
        return fds[0];                  // CS0
    }

    ~FixedDscpSocketBank() {
        for (int fd : fds) {
            if (fd >= 0) ::close(fd);
        }
    }
};

struct PhaseSpec {
    uint32_t          phase_id;
    const char*       name;
    ullc::DscpProfile profile;
    ullc::TallyState  tally;
    bool              use_pacer;
    bool              inject_proactive_fec;
};

} // namespace

int main(int argc, char** argv) {
    using namespace ullc;
#if defined(__linux__) && defined(PR_SET_TIMERSLACK)
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
#endif
#if defined(__linux__)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int c = 4; c < 8; ++c) CPU_SET(c, &mask);
        if (::sched_setaffinity(0, sizeof(mask), &mask) != 0) {
            CPU_ZERO(&mask);
            for (int c = 0; c < 8; ++c) CPU_SET(c, &mask);
            (void)::sched_setaffinity(0, sizeof(mask), &mask);
        }
    }
#endif

    const char* dst_ip     = "127.0.0.1";
    const char* topology   = "auto";
    uint16_t    dst_port   = 51220u;
    double      mbps       = 35.0;
    int         fps        = 60;
    int         frames_ph  = 180;
    uint16_t    pkt_bytes  = 1140u;
    uint64_t    cap_mbps   = 220u;
    bool        smoke_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dst") == 0 && i + 1 < argc) {
            dst_ip = argv[++i];
        } else if (std::strcmp(argv[i], "--topology") == 0 && i + 1 < argc) {
            topology = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            dst_port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--mbps") == 0 && i + 1 < argc) {
            mbps = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames_ph = std::max(5, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--cap-mbps") == 0 && i + 1 < argc) {
            cap_mbps = static_cast<uint64_t>(std::max(10, std::atoi(argv[++i])));
        } else if (std::strcmp(argv[i], "--smoke") == 0) {
            smoke_only = true;
            frames_ph  = 12;
            mbps       = 25.0;
        }
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(dst_port);
    if (::inet_pton(AF_INET, dst_ip, &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[BurstProbe TX] Invalid destination IPv4: %s\n", dst_ip);
        return 1;
    }
    const bool is_loopback = ((ntohl(addr.sin_addr.s_addr) >> 24u) == 127u);
    const uint8_t topo_code = is_loopback ? 0u
                            : ((std::strcmp(topology, "studio_eth") == 0) ? 1u
                            : ((std::strcmp(topology, "wifi_relay") == 0) ? 2u : 3u));

    FixedDscpSocketBank sock_bank{};
    const int req_sndbuf = CapacityPacedTxQueue::kRecommendedSocketSndBufBytes; // 320 KB
    if (!sock_bank.init(req_sndbuf)) {
        std::perror("socket");
        return 1;
    }

    const double bytes_per_frame = (mbps * 1e6) / (8.0 * static_cast<double>(fps));
    const int    pkts_per_frame  = std::max(8, static_cast<int>((bytes_per_frame + pkt_bytes - 1) / pkt_bytes));
    const int n_u0 = std::max(2, (pkts_per_frame * 29 + 50) / 100);
    const int n_u2 = std::max(2, (pkts_per_frame * 14 + 50) / 100);
    const int n_u1 = std::max(2, pkts_per_frame - n_u0 - n_u2);

    std::printf("[Gate M4 BurstProbe TX] Target=%s:%u | Mode=%s | Rate=%.1f Mbps @ %d fps (%d pkts/f: U0=%d, U1=%d, U2=%d) | 4 Fixed-TOS Sockets (0 runtime setsockopt!) | SO_SNDBUF=%d B\n",
                dst_ip, unsigned(dst_port),
                is_loopback ? "LOOPBACK_KERNEL_ONLY (NOT radio WMM/NAT)" : topology,
                mbps, fps, pkts_per_frame, n_u0, n_u1, n_u2, sock_bank.actual_sndbuf);

    const std::array<PhaseSpec, 5> phases = {{
        {0u, "P0_FlatCS4_Paced",      DscpProfile::FlatCs4,          TallyState::ProgramOnAir,  true,  false},
        {1u, "P1_VoU0_CS6_CS4_CS0",   DscpProfile::ExperimentalVoU0, TallyState::ProgramOnAir,  true,  false},
        {2u, "P2_SafeAmpdu_ProFEC",   DscpProfile::SafeAmpdu,        TallyState::ProgramOnAir,  true,  true },
        {3u, "P3_SingleSendto_Loop",  DscpProfile::SafeAmpdu,        TallyState::ProgramOnAir,  false, true },
        {4u, "P4_PreviewOffAir_4Sock",DscpProfile::SafeAmpdu,        TallyState::PreviewOffAir, true,  false}
    }};

    size_t syscalls_made = 0u;
    uint64_t send_wall_ns_acc = 0ull;

    auto send_udp = [&](uint8_t* buf, size_t len, uint8_t dscp) -> CapacityPacedTxQueue::SendResult {
        const int fd = sock_bank.fd_for_dscp(dscp);
        const uint64_t t0 = mono_ns();
        write_u64_le(buf + 20u, t0);
        ++syscalls_made;
        const ssize_t rc = ::sendto(fd, buf, len, 0, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
        send_wall_ns_acc += (mono_ns() - t0);
        if (rc == static_cast<ssize_t>(len)) return CapacityPacedTxQueue::SendResult::SentOk;
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS) {
            return CapacityPacedTxQueue::SendResult::WouldBlock;
        }
        return CapacityPacedTxQueue::SendResult::FatalError;
    };

    auto send_udp_mmsg = [&](std::span<CapacityPacedTxQueue::QueuedDatagram*> batch,
                             uint8_t dscp, bool& out_would_block) -> size_t {
        out_would_block = false;
#if defined(__linux__)
        const int fd = sock_bank.fd_for_dscp(dscp);
        const uint64_t t0 = mono_ns();
        mmsghdr msgs[32]{};
        iovec   iovs[32]{};
        for (size_t i = 0u; i < batch.size(); ++i) {
            uint8_t* ptr = batch[i]->pkt.bytes.data();
            write_u64_le(ptr + 20u, t0);
            iovs[i].iov_base            = ptr;
            iovs[i].iov_len             = batch[i]->pkt.size;
            msgs[i].msg_hdr.msg_name    = &addr;
            msgs[i].msg_hdr.msg_namelen = sizeof(addr);
            msgs[i].msg_hdr.msg_iov     = &iovs[i];
            msgs[i].msg_hdr.msg_iovlen  = 1;
        }
        ++syscalls_made;
        const int rc = ::sendmmsg(fd, msgs, static_cast<unsigned int>(batch.size()), 0);
        send_wall_ns_acc += (mono_ns() - t0);
        if (rc > 0) return static_cast<size_t>(rc);
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS)) {
            out_would_block = true;
        }
        return 0u;
#else
        size_t ok = 0u;
        for (size_t i = 0u; i < batch.size(); ++i) {
            const auto sr = send_udp(batch[i]->pkt.bytes.data(), batch[i]->pkt.size, dscp);
            if (sr == CapacityPacedTxQueue::SendResult::SentOk) {
                ++ok;
            } else {
                if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) out_would_block = true;
                break;
            }
        }
        return ok;
#endif
    };

    const int64_t frame_period_ns = 1'000'000'000LL / fps;
    uint32_t seq_global = 0u;

    for (const PhaseSpec& ph : phases) {
        CapacityPacedTxQueue pacer(cap_mbps * 1'000'000ULL);
        size_t unpaced_sent = 0u, unpaced_eagain = 0u;
        const size_t   syscalls_before  = syscalls_made;
        const uint64_t send_wall_before = send_wall_ns_acc;
        const double   cpu_us_before    = proc_cpu_us();
        const uint64_t t_phase_start    = mono_ns();

        for (int f = 0; f < frames_ph; ++f) {
            const uint64_t t_frame_target = t_phase_start + static_cast<uint64_t>(f) * static_cast<uint64_t>(frame_period_ns);
            if (ph.use_pacer) {
                (void)pacer.on_new_frame_shed_stale_l2();
            }

            // Proactive FEC (`PacketRole::ProactiveFecParity`, CS4 in SafeAmpdu!) sits at tail of U0+U1;
            // Urgent NACK/Ctrl (`PacketRole::UrgentNackRetxOrCtrl`, CS6!) fires sparsely (1 pkt every 4 frames = <0.4%!).
            const int pro_fec_cnt  = ph.inject_proactive_fec ? 4 : 0; // ~6% proactive RLC parity for U0
            const int nack_ctl_cnt = (ph.inject_proactive_fec && (f & 3) == 0) ? 1 : 0;
            const uint16_t tot_f   = static_cast<uint16_t>(pkts_per_frame + pro_fec_cnt + nack_ctl_cnt);
            const bool ref_excl    = pacer.recommend_ref_excludes_l2();

            for (uint16_t pi = 0u; pi < tot_f; ++pi) {
                PacketRole   role     = PacketRole::VideoSublayer;
                SubbandLayer lay      = SubbandLayer::L0_Base;
                uint8_t      sub_code = 0u; // 0=U0, 1=U1, 2=U2, 3=ProactiveFEC(CS4), 4=UrgentNackCtrl(CS6)

                if (pi < static_cast<uint16_t>(nack_ctl_cnt)) {
                    role     = PacketRole::UrgentNackRetxOrCtrl;
                    lay      = SubbandLayer::L0_Base;
                    sub_code = 4u;
                } else if (pi < static_cast<uint16_t>(nack_ctl_cnt + n_u0)) {
                    lay      = SubbandLayer::L0_Base;
                    sub_code = 0u;
                } else if (pi < static_cast<uint16_t>(nack_ctl_cnt + n_u0 + n_u1)) {
                    lay      = SubbandLayer::L1_Mid;
                    sub_code = 1u;
                } else if (pi < static_cast<uint16_t>(nack_ctl_cnt + n_u0 + n_u1 + pro_fec_cnt)) {
                    role     = PacketRole::ProactiveFecParity;
                    lay      = SubbandLayer::L0_Base;
                    sub_code = 3u;
                } else {
                    lay      = SubbandLayer::L2_Detail;
                    sub_code = 2u;
                }

                const uint8_t dscp = select_wmm_dscp_role(lay, ph.tally, role, ph.profile);

                AlfPacket pkt{};
                pkt.size = pkt_bytes;
                uint8_t* b = pkt.bytes.data();
                write_u32_le(b +  0u, kProbeMagic);
                write_u32_le(b +  4u, ph.phase_id);
                write_u32_le(b +  8u, static_cast<uint32_t>(f));
                write_u16_le(b + 12u, pi);
                write_u16_le(b + 14u, tot_f);
                b[16] = sub_code;
                b[17] = dscp;
                b[18] = topo_code;
                b[19] = pack_alf_flags(f % 8 == 0, lay, 7u, ref_excl, ph.tally == TallyState::ProgramOnAir);
                write_u64_le(b + 20u, 0ull);
                write_u32_le(b + 28u, seq_global++);

                uint32_t prng = 0x9E3779B9u ^ (seq_global * 0x85EBCA6Bu);
                for (size_t k = 32u; k + 4u <= pkt_bytes; k += 4u) {
                    prng ^= prng << 13u; prng ^= prng >> 17u; prng ^= prng << 5u;
                    write_u32_le(b + k, prng);
                }

                if (ph.use_pacer) {
                    pacer.enqueue_role(pkt, static_cast<int64_t>(mono_ns()), ph.profile, role);
                } else {
                    const auto sr = send_udp(pkt.bytes.data(), pkt.size, dscp);
                    if (sr == CapacityPacedTxQueue::SendResult::SentOk) ++unpaced_sent;
                    else if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) ++unpaced_eagain;
                }
            }

            const uint64_t t_next_frame = t_frame_target + static_cast<uint64_t>(frame_period_ns);
            while (true) {
                const uint64_t now = mono_ns();
                if (ph.use_pacer && !pacer.empty()) {
                    (void)pacer.pump_quantum_mmsg(static_cast<int64_t>(now), send_udp_mmsg);
                }
                if (now >= t_next_frame) break;
                const uint64_t rem_ns   = t_next_frame - now;
                const uint64_t sleep_ns = ph.use_pacer ? std::min<uint64_t>(rem_ns, 450'000ULL) : rem_ns;
                std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
            }
        }

        const uint64_t drain_end = mono_ns() + 15'000'000ULL;
        while (ph.use_pacer && !pacer.empty() && mono_ns() < drain_end) {
            (void)pacer.pump_quantum_mmsg(static_cast<int64_t>(mono_ns()), send_udp_mmsg);
            std::this_thread::sleep_for(std::chrono::microseconds(400));
        }

        const size_t phase_syscalls    = syscalls_made - syscalls_before;
        const double send_us_per_frame = double(send_wall_ns_acc - send_wall_before) * 1e-3 / double(frames_ph);
        const double cpu_us_per_frame  = (proc_cpu_us() - cpu_us_before) / double(frames_ph);
        const double send_us_per_pkt   = double(send_wall_ns_acc - send_wall_before) * 1e-3
                                       / double(std::max<size_t>(1u, ph.use_pacer ? pacer.sent_packets() : unpaced_sent));

        if (ph.use_pacer) {
            std::printf("  [TX %-23s] sent=%zu | syscalls=%zu | send=%.1f us/f (%.2f us/pkt, tot_cpu=%.1f us/f) | shed_L2=%zu | EAGAIN=%zu\n",
                        ph.name, pacer.sent_packets(), phase_syscalls,
                        send_us_per_frame, send_us_per_pkt, cpu_us_per_frame,
                        pacer.shed_l2_packets(), pacer.would_block_events());
        } else {
            std::printf("  [TX %-23s] sent=%zu | syscalls=%zu | send=%.1f us/f (%.2f us/pkt, tot_cpu=%.1f us/f) | EAGAIN_drops=%zu\n",
                        ph.name, unpaced_sent, phase_syscalls,
                        send_us_per_frame, send_us_per_pkt, cpu_us_per_frame,
                        unpaced_eagain);
        }
        std::fflush(stdout);
        if (!smoke_only) {
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
        }
    }

    uint8_t fin[32]{};
    write_u32_le(fin + 0u, kProbeMagic);
    write_u32_le(fin + 4u, kPhaseEndMagic);
    for (int k = 0; k < 5; ++k) {
        (void)send_udp(fin, sizeof(fin), 32u);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return 0;
}
