#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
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

struct PhaseSpec {
    uint32_t          phase_id;
    const char*       name;
    ullc::DscpProfile profile;
    ullc::TallyState  tally;
    bool              use_pacer;
    bool              inject_repair_cs6;
};

} // namespace

int main(int argc, char** argv) {
    using namespace ullc;
#if defined(__linux__) && defined(PR_SET_TIMERSLACK)
    // Eliminate Android/Linux default 50us..5ms background timer_slack_ns so 500 us pacing quanta wake accurately!
    (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
#endif
#if defined(__linux__)
    // Pin TX pacer off 1.8 GHz Cortex-A55 little cores onto big/prime cores (4..7) where BPF+socket path is 3.5x faster!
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
    uint16_t    dst_port   = 51220u;
    double      mbps       = 35.0;
    int         fps        = 60;
    int         frames_ph  = 180; // 3.0 s per phase at 60 fps
    uint16_t    pkt_bytes  = 1140u;
    uint64_t    cap_mbps   = 220u;
    bool        smoke_only = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dst") == 0 && i + 1 < argc) {
            dst_ip = argv[++i];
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

    const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        std::perror("socket");
        return 1;
    }

    const int sndbuf = CapacityPacedTxQueue::kRecommendedSocketSndBufBytes; // 320 KB
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    int actual_sndbuf = 0;
    socklen_t optlen = sizeof(actual_sndbuf);
    (void)::getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &actual_sndbuf, &optlen);

    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(dst_port);
    if (::inet_pton(AF_INET, dst_ip, &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[BurstProbe TX] Invalid destination IPv4: %s\n", dst_ip);
        ::close(fd);
        return 1;
    }

    const double bytes_per_frame = (mbps * 1e6) / (8.0 * static_cast<double>(fps));
    const int    pkts_per_frame  = std::max(8, static_cast<int>((bytes_per_frame + pkt_bytes - 1) / pkt_bytes));
    // Match real Pixel 8 Pro / S21 camera residual SoA shares: U0 ~ 29%, U1 ~ 57%, U2 ~ 14%
    const int n_u0 = std::max(2, (pkts_per_frame * 29 + 50) / 100);
    const int n_u2 = std::max(2, (pkts_per_frame * 14 + 50) / 100);
    const int n_u1 = std::max(2, pkts_per_frame - n_u0 - n_u2);

    std::printf("[Gate M4 BurstProbe TX] Target=%s:%u | Rate=%.1f Mbps @ %d fps (%d pkts/frame: U0=%d, U1=%d, U2=%d, %u B) | SO_SNDBUF=%d B (req %d B)\n",
                dst_ip, unsigned(dst_port), mbps, fps, pkts_per_frame, n_u0, n_u1, n_u2, unsigned(pkt_bytes), actual_sndbuf, sndbuf);

    const std::array<PhaseSpec, 5> phases = {{
        {0u, "P0_FlatCS4_Paced",      DscpProfile::FlatCs4,          TallyState::ProgramOnAir,  true,  false},
        {1u, "P1_VoU0_CS6_CS4_CS0",   DscpProfile::ExperimentalVoU0, TallyState::ProgramOnAir,  true,  false},
        {2u, "P2_SafeAmpdu_Def",      DscpProfile::SafeAmpdu,        TallyState::ProgramOnAir,  true,  true },
        {3u, "P3_Unpaced_BurstDump",  DscpProfile::SafeAmpdu,        TallyState::ProgramOnAir,  false, true },
        {4u, "P4_PreviewOffAir_Tally",DscpProfile::SafeAmpdu,        TallyState::PreviewOffAir, true,  false}
    }};

    int cur_tos = -1;
    size_t tos_errors = 0u;
    size_t syscalls_made = 0u;
    auto set_dscp_if_needed = [&](uint8_t dscp) noexcept {
        const int tos = static_cast<int>(dscp) << 2;
        if (tos != cur_tos) {
            if (::setsockopt(fd, IPPROTO_IP, IP_TOS, &tos, sizeof(tos)) != 0) {
                ++tos_errors;
            } else {
                cur_tos = tos;
            }
        }
    };

    auto send_udp = [&](uint8_t* buf, size_t len, uint8_t dscp) -> CapacityPacedTxQueue::SendResult {
        set_dscp_if_needed(dscp);
        write_u64_le(buf + 20u, mono_ns());
        ++syscalls_made;
        const ssize_t rc = ::sendto(fd, buf, len, 0, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
        if (rc == static_cast<ssize_t>(len)) return CapacityPacedTxQueue::SendResult::SentOk;
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS) {
            return CapacityPacedTxQueue::SendResult::WouldBlock;
        }
        return CapacityPacedTxQueue::SendResult::FatalError;
    };

    auto send_udp_mmsg = [&](std::span<CapacityPacedTxQueue::QueuedDatagram*> batch,
                             uint8_t dscp, bool& out_would_block) -> size_t {
        out_would_block = false;
        set_dscp_if_needed(dscp);
#if defined(__linux__)
        const uint64_t ts = mono_ns();
        mmsghdr msgs[32]{};
        iovec   iovs[32]{};
        for (size_t i = 0u; i < batch.size(); ++i) {
            uint8_t* ptr = batch[i]->pkt.bytes.data();
            write_u64_le(ptr + 20u, ts);
            iovs[i].iov_base           = ptr;
            iovs[i].iov_len            = batch[i]->pkt.size;
            msgs[i].msg_hdr.msg_name    = &addr;
            msgs[i].msg_hdr.msg_namelen = sizeof(addr);
            msgs[i].msg_hdr.msg_iov     = &iovs[i];
            msgs[i].msg_hdr.msg_iovlen  = 1;
        }
        ++syscalls_made;
        const int rc = ::sendmmsg(fd, msgs, static_cast<unsigned int>(batch.size()), 0);
        if (rc > 0) {
            return static_cast<size_t>(rc);
        }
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
        const size_t syscalls_before = syscalls_made;
        const uint64_t t_phase_start = mono_ns();

        for (int f = 0; f < frames_ph; ++f) {
            const uint64_t t_frame_target = t_phase_start + static_cast<uint64_t>(f) * static_cast<uint64_t>(frame_period_ns);
            if (ph.use_pacer) {
                (void)pacer.on_new_frame_shed_stale_l2();
            }

            const int repair_cnt = ph.inject_repair_cs6 ? 2 : 0;
            const uint16_t tot_f = static_cast<uint16_t>(pkts_per_frame + repair_cnt);
            const bool ref_excl  = pacer.recommend_ref_excludes_l2();

            for (uint16_t pi = 0u; pi < tot_f; ++pi) {
                const bool is_rep = (pi < static_cast<uint16_t>(repair_cnt));
                const SubbandLayer lay = is_rep ? SubbandLayer::L0_Base
                    : ((pi < static_cast<uint16_t>(repair_cnt + n_u0)) ? SubbandLayer::L0_Base
                    : ((pi < static_cast<uint16_t>(repair_cnt + n_u0 + n_u1)) ? SubbandLayer::L1_Mid
                                                                              : SubbandLayer::L2_Detail));
                const uint8_t sub_code = is_rep ? 3u : static_cast<uint8_t>(lay);
                const uint8_t dscp     = select_wmm_dscp(lay, ph.tally, is_rep, ph.profile);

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
                b[18] = ph.use_pacer ? 1u : 0u;
                b[19] = pack_alf_flags(f % 8 == 0, lay, 7u, ref_excl, ph.tally == TallyState::ProgramOnAir);
                write_u64_le(b + 20u, 0ull);
                write_u32_le(b + 28u, seq_global++);

                // Pseudo-random non-compressible payload fill
                uint32_t prng = 0x9E3779B9u ^ (seq_global * 0x85EBCA6Bu);
                for (size_t k = 32u; k + 4u <= pkt_bytes; k += 4u) {
                    prng ^= prng << 13u; prng ^= prng >> 17u; prng ^= prng << 5u;
                    write_u32_le(b + k, prng);
                }

                if (ph.use_pacer) {
                    pacer.enqueue(pkt, static_cast<int64_t>(mono_ns()), ph.profile, is_rep);
                } else {
                    const auto sr = send_udp(pkt.bytes.data(), pkt.size, dscp);
                    if (sr == CapacityPacedTxQueue::SendResult::SentOk) {
                        ++unpaced_sent;
                    } else if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) {
                        ++unpaced_eagain;
                    }
                }
            }

            // Pace in 500 us quanta until next 60 fps frame boundary
            const uint64_t t_next_frame = t_frame_target + static_cast<uint64_t>(frame_period_ns);
            while (true) {
                const uint64_t now = mono_ns();
                if (ph.use_pacer && !pacer.empty()) {
                    (void)pacer.pump_quantum_mmsg(static_cast<int64_t>(now), send_udp_mmsg);
                }
                if (now >= t_next_frame) break;
                const uint64_t rem_ns = t_next_frame - now;
                const uint64_t sleep_ns = ph.use_pacer ? std::min<uint64_t>(rem_ns, 450'000ULL) : rem_ns;
                std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
            }
        }

        // Drain residual paced tail (up to 15 ms) and pause 80 ms between phases
        const uint64_t drain_end = mono_ns() + 15'000'000ULL;
        while (ph.use_pacer && !pacer.empty() && mono_ns() < drain_end) {
            (void)pacer.pump_quantum_mmsg(static_cast<int64_t>(mono_ns()), send_udp_mmsg);
            std::this_thread::sleep_for(std::chrono::microseconds(400));
        }

        const size_t phase_syscalls = syscalls_made - syscalls_before;
        if (ph.use_pacer) {
            std::printf("  [TX %-23s] sent=%zu | syscalls=%zu | shed_L2=%zu | EAGAIN=%zu | ref_excl_l2=%d | tos_err=%zu\n",
                        ph.name, pacer.sent_packets(), phase_syscalls, pacer.shed_l2_packets(),
                        pacer.would_block_events(), int(pacer.recommend_ref_excludes_l2()), tos_errors);
        } else {
            std::printf("  [TX %-23s] sent=%zu | syscalls=%zu | unpaced_EAGAIN_drops=%zu | tos_err=%zu\n",
                        ph.name, unpaced_sent, phase_syscalls, unpaced_eagain, tos_errors);
        }
        std::fflush(stdout);
        if (!smoke_only) {
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
        }
    }

    // Send 5 small end-of-run sentinel packets so RX prints summary immediately without waiting for timeout
    uint8_t fin[32]{};
    write_u32_le(fin + 0u, kProbeMagic);
    write_u32_le(fin + 4u, kPhaseEndMagic);
    for (int k = 0; k < 5; ++k) {
        (void)send_udp(fin, sizeof(fin), 32u);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ::close(fd);
    return 0;
}
