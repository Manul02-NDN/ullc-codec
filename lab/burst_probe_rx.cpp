#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

#include "ullc/shm_coordinator.hpp"
#include "ullc/udp_transport.hpp"

namespace {

constexpr uint32_t kProbeMagic    = 0x344D5042u; // "BPM4"
constexpr uint32_t kCtrlEchoMagic = 0x354D5443u; // "CTM5" — Gate M5 Duplex C(t) CS6 echo
constexpr uint32_t kPhaseEndMagic = 0xFFFFFFFFu;
constexpr uint32_t kMaxPhases     = 5u;

inline uint64_t mono_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p)) | (static_cast<uint64_t>(read_u32_le(p + 4u)) << 32u);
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

struct FrameWindow {
    uint64_t first_rx_ns      = 0ull;
    uint64_t last_rx_ns       = 0ull;
    uint64_t last_u0u1_rx_ns  = 0ull;
    uint16_t expected_pkts    = 0u;
    uint16_t rx_pkts          = 0u;
    uint16_t rx_u0u1_pkts     = 0u;
    bool     ctrl_sent        = false;
};

struct PhaseStats {
    size_t   rx_pkts_sub[5]{};   // 0=U0, 1=U1, 2=U2, 3=ProFEC(CS4), 4=NackCtrl(CS6)
    size_t   dscp_preserved[5]{};
    size_t   dscp_bleached0[5]{};
    uint8_t  last_rx_dscp[5]{};
    uint8_t  last_tx_dscp[5]{};
    uint8_t  topo_code = 0u;

    uint64_t prev_rx_ns          = 0ull;
    uint32_t cur_ampdu_train     = 0u;
    std::vector<uint32_t> ampdu_trains;
    std::vector<uint32_t> u0_ampdu_trains;
    uint64_t prev_u0_rx_ns       = 0ull;
    uint32_t cur_u0_train        = 0u;

    bool     has_seq             = false;
    uint32_t max_seq             = 0u;
    uint32_t min_seq             = 0u;
    size_t   out_of_order_pkts   = 0u;
    size_t   max_burst_gap       = 0u;
    std::vector<uint32_t> rx_seqs;
    std::vector<uint8_t>  rx_seq_sub;
    std::vector<uint32_t> burst_loss_lengths;
    std::set<uint16_t>    seen_src_ports;
    uint16_t stream_id            = 0u;
    uint16_t advertised_ctrl_port = 0u;
    size_t   ctrl_echoes_sent     = 0u;
    size_t   gaps_gt_25ms         = 0u;
    size_t   gaps_gt_80ms         = 0u;
    double   max_silence_ms       = 0.0;

    std::vector<ullc::OneWayDelayEnvelope::Sample> owd_samples;
    std::map<uint32_t, FrameWindow> frames;
};

double pct(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(v.size() - 1u, static_cast<size_t>((p / 100.0) * double(v.size())));
    return v[idx];
}

double mean_u32(const std::vector<uint32_t>& v) {
    if (v.empty()) return 0.0;
    uint64_t s = 0ull;
    for (uint32_t x : v) s += x;
    return static_cast<double>(s) / static_cast<double>(v.size());
}

uint32_t pct_u32(std::vector<uint32_t> v, double p) {
    if (v.empty()) return 0u;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(v.size() - 1u, static_cast<size_t>((p / 100.0) * double(v.size())));
    return v[idx];
}

} // namespace

int main(int argc, char** argv) {
    ullc::configure_realtime_pacer_thread();
#if defined(__linux__)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int c = 4; c < 8; ++c) CPU_SET(c, &mask);
        (void)::sched_setaffinity(0, sizeof(mask), &mask);
    }
#endif
    uint16_t listen_port    = 51220u;
    int      idle_timeout_s = 10;
    bool     echo_ctrl_cs6  = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            listen_port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--timeout-sec") == 0 && i + 1 < argc) {
            idle_timeout_s = std::max(2, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--no-ctrl-echo") == 0) {
            echo_ctrl_cs6 = false;
        }
    }

    ullc::UllcSharedTdmaRegistry tdma_reg{};
    (void)tdma_reg.open();

    std::array<PhaseStats, kMaxPhases> stats{};
    bool started = false;
    bool qos2_flow_verified = false;
    uint64_t last_pkt_ns = mono_ns();

#if defined(_WIN32)
    ullc::Win32UdpIocpRxPool rx_pool{};
    if (!rx_pool.open(listen_port)) {
        std::fprintf(stderr, "[BurstProbe RX] Failed to open Win32 IOCP WSARecvMsg pool on port %u\n", unsigned(listen_port));
        return 1;
    }
#else
    const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        std::perror("socket");
        return 1;
    }
    const int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    const int rcvbuf = 4 * 1024 * 1024;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
    const int tos_cs6 = 48 << 2;
    (void)::setsockopt(fd, IPPROTO_IP, IP_TOS, &tos_cs6, sizeof(tos_cs6));

    bool has_recvtos = false;
#if defined(IP_RECVTOS)
    if (::setsockopt(fd, IPPROTO_IP, IP_RECVTOS, &one, sizeof(one)) == 0) {
        has_recvtos = true;
    }
#endif

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port        = htons(listen_port);
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(fd);
        return 1;
    }
#endif

    auto ingest_packet = [&](const uint8_t* buf, size_t n, const sockaddr_in& peer, uint8_t rx_dscp, uint64_t rx_ns) -> bool {
        if (n < 44u) return false;
        if (read_u32_le(buf + 0u) != kProbeMagic) return false;

        const uint32_t phase_id = read_u32_le(buf + 4u);
        if (phase_id == kPhaseEndMagic) {
            return true; // signal end-of-run
        }
        if (phase_id >= kMaxPhases) return false;

        started     = true;
        last_pkt_ns = rx_ns;

        const uint32_t frame_id    = read_u32_le(buf +  8u);
        const uint16_t pi          = read_u16_le(buf + 12u);
        const uint16_t tot_f       = read_u16_le(buf + 14u);
        const uint8_t  sub         = std::min<uint8_t>(4u, buf[16]);
        const uint8_t  tx_dscp     = buf[17];
        const uint8_t  topo        = buf[18];
        const uint64_t tx_send_ns  = read_u64_le(buf + 20u);
        const uint32_t seq         = read_u32_le(buf + 28u);
        const uint16_t sid         = read_u16_le(buf + 32u);
        const uint16_t ctrl_port   = read_u16_le(buf + 34u);
        const uint64_t tx_birth_ns = read_u64_le(buf + 36u);

        PhaseStats& ps = stats[phase_id];
        if (tx_send_ns != 0ull) {
            ps.owd_samples.push_back({tx_send_ns, tx_birth_ns, rx_ns, frame_id, sub != 2u});
        }
        ps.topo_code            = topo;
        ps.seen_src_ports.insert(ntohs(peer.sin_port));
        ps.stream_id            = sid;
        ps.advertised_ctrl_port = ctrl_port;
        ++ps.rx_pkts_sub[sub];
        ps.last_tx_dscp[sub] = tx_dscp;
        ps.last_rx_dscp[sub] = rx_dscp;
        if (rx_dscp == tx_dscp) ++ps.dscp_preserved[sub];
        if (tx_dscp != 0u && rx_dscp == 0u) ++ps.dscp_bleached0[sub];

        if (ps.prev_rx_ns != 0ull) {
            const uint64_t dt_ns = rx_ns - ps.prev_rx_ns;
            const double   dt_ms = static_cast<double>(dt_ns) * 1e-6;
            if (dt_ms > ps.max_silence_ms) ps.max_silence_ms = dt_ms;
            if (dt_ms >= 25.0) ++ps.gaps_gt_25ms;
            if (dt_ms >= 80.0) ++ps.gaps_gt_80ms;

            if (dt_ns <= 35'000ULL) {
                ++ps.cur_ampdu_train;
            } else {
                ps.ampdu_trains.push_back(ps.cur_ampdu_train);
                ps.cur_ampdu_train = 1u;
            }
        } else {
            ps.cur_ampdu_train = 1u;
        }
        ps.prev_rx_ns = rx_ns;

        if (sub == 0u) {
            if (ps.prev_u0_rx_ns != 0ull && (rx_ns - ps.prev_u0_rx_ns) <= 35'000ULL) {
                ++ps.cur_u0_train;
            } else {
                if (ps.cur_u0_train > 0u) ps.u0_ampdu_trains.push_back(ps.cur_u0_train);
                ps.cur_u0_train = 1u;
            }
            ps.prev_u0_rx_ns = rx_ns;
        }

        if (!ps.has_seq) {
            ps.has_seq = true;
            ps.min_seq = seq;
            ps.max_seq = seq;
        } else {
            if (seq < ps.max_seq) {
                ++ps.out_of_order_pkts;
                if (seq < ps.min_seq) ps.min_seq = seq;
            } else {
                ps.max_seq = seq;
            }
        }
        ps.rx_seqs.push_back(seq);
        ps.rx_seq_sub.push_back(sub);

        FrameWindow& fw = ps.frames[frame_id];
        if (fw.expected_pkts == 0u) {
            fw.expected_pkts = tot_f;
            fw.first_rx_ns   = rx_ns;
        } else {
            fw.first_rx_ns   = std::min(fw.first_rx_ns, rx_ns);
        }
        fw.last_rx_ns = std::max(fw.last_rx_ns, rx_ns);
        ++fw.rx_pkts;
        if (sub != 2u) {
            fw.last_u0u1_rx_ns = std::max(fw.last_u0u1_rx_ns, rx_ns);
            ++fw.rx_u0u1_pkts;
        }

        // Send duplex `C(t)` feedback packet (`CS6` / Windows `QoS2 QOSTrafficTypeControl`) once per frame
        // upon receiving the first packet of each frame (or mid-frame `pi == 0`) to measure true `C(t)` RTT & DSCP!
        if (echo_ctrl_cs6 && ctrl_port != 0u && !fw.ctrl_sent && (pi == 0u || fw.rx_u0u1_pkts == 4u)) {
            fw.ctrl_sent = true;
            tdma_reg.heartbeat_stream_owner(sid, rx_ns);
            const auto assign = tdma_reg.compute_assignment(sid, rx_ns);

            uint8_t cmsg_pkt[32]{};
            write_u32_le(cmsg_pkt +  0u, kCtrlEchoMagic);
            write_u32_le(cmsg_pkt +  4u, phase_id);
            write_u32_le(cmsg_pkt +  8u, frame_id);
            write_u16_le(cmsg_pkt + 12u, sid);
            cmsg_pkt[14] = 48u; // Expected TX DSCP (`CS6`)
            cmsg_pkt[15] = static_cast<uint8_t>(assign.active_count);
            write_u64_le(cmsg_pkt + 16u, tx_send_ns); // Echo sender timestamp for exact 1-clock RTT on phone!
            write_u32_le(cmsg_pkt + 24u, assign.phase_offset_us);
            write_u32_le(cmsg_pkt + 28u, 0x1Fu);      // 5-slot `ack_slot_mask`

            sockaddr_in ctrl_dst = peer;
            ctrl_dst.sin_port    = htons(ctrl_port);
#if defined(_WIN32)
            if (rx_pool.send_ctrl_cs6(ctrl_dst, cmsg_pkt, sizeof(cmsg_pkt))) {
                ++ps.ctrl_echoes_sent;
                if (rx_pool.qos2_active()) qos2_flow_verified = true;
            }
#else
            if (::sendto(fd, cmsg_pkt, sizeof(cmsg_pkt), 0,
                         reinterpret_cast<const sockaddr*>(&ctrl_dst), sizeof(ctrl_dst)) == static_cast<ssize_t>(sizeof(cmsg_pkt))) {
                ++ps.ctrl_echoes_sent;
                qos2_flow_verified = true;
            }
#endif
        }
        return false;
    };

#if defined(_WIN32)
    std::printf("[Gate M4/M5 BurstProbe RX] Win32 IOCP WSARecvMsg(64) on UDP *:%u | IP_RECVTOS=%s | QoS2_CS6=%s | IdleTimeout=%d s\n",
                unsigned(listen_port),
                rx_pool.has_recvtos() ? "ENABLED" : "UNAVAILABLE",
                echo_ctrl_cs6 ? "ENABLED" : "OFF",
                idle_timeout_s);
    std::fflush(stdout);

    std::array<ullc::Win32UdpIocpRxPool::ReceivedDatagram, ullc::Win32UdpIocpRxPool::kMaxBatch> batch{};
    bool done = false;
    while (!done) {
        const uint32_t wait_ms = started ? 1500u : static_cast<uint32_t>(idle_timeout_s * 1000);
        const size_t got = rx_pool.reap_batch(batch, wait_ms);
        const uint64_t rx_ns = mono_ns();
        if (got == 0u) {
            if (started || (rx_ns - last_pkt_ns) >= static_cast<uint64_t>(idle_timeout_s) * 1'000'000'000ULL) {
                break;
            }
            continue;
        }
        for (size_t i = 0u; i < got; ++i) {
            if (ingest_packet(batch[i].data, batch[i].len, batch[i].peer, batch[i].rx_dscp, rx_ns)) {
                done = true;
            }
            rx_pool.repost_slot(batch[i].slot_id);
        }
    }
    rx_pool.close();
#else
    std::printf("[Gate M4/M5 BurstProbe RX] Listening on UDP *:%u | IP_RECVTOS=%s | DuplexCtrlCS6=%s | IdleTimeout=%d s\n",
                unsigned(listen_port), has_recvtos ? "ENABLED" : "UNAVAILABLE",
                echo_ctrl_cs6 ? "ENABLED" : "OFF", idle_timeout_s);
    std::fflush(stdout);

    uint8_t buf[2048];
    alignas(8) uint8_t cbuf[256];

    while (true) {
        pollfd pfd{fd, POLLIN, 0};
        const int wait_ms = started ? 1500 : (idle_timeout_s * 1000);
        const int prc = ::poll(&pfd, 1, wait_ms);
        if (prc == 0) {
            if (started || (mono_ns() - last_pkt_ns) >= static_cast<uint64_t>(idle_timeout_s) * 1'000'000'000ULL) {
                break;
            }
            continue;
        }
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }

        sockaddr_in peer{};
        iovec iov{buf, sizeof(buf)};
        msghdr msg{};
        msg.msg_name       = &peer;
        msg.msg_namelen    = sizeof(peer);
        msg.msg_iov        = &iov;
        msg.msg_iovlen     = 1;
        msg.msg_control    = cbuf;
        msg.msg_controllen = sizeof(cbuf);

        const ssize_t n = ::recvmsg(fd, &msg, 0);
        const uint64_t rx_ns = mono_ns();
        if (n < 44) continue;

        uint8_t rx_tos = 0u;
        for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm != nullptr; cm = CMSG_NXTHDR(&msg, cm)) {
#if defined(IP_RECVTOS)
            if (cm->cmsg_level == IPPROTO_IP && (cm->cmsg_type == IP_RECVTOS
#if defined(IP_TOS)
                || cm->cmsg_type == IP_TOS
#endif
            )) {
                rx_tos = *reinterpret_cast<const uint8_t*>(CMSG_DATA(cm));
            }
#endif
        }
        if (ingest_packet(buf, static_cast<size_t>(n), peer, static_cast<uint8_t>(rx_tos >> 2u), rx_ns)) {
            break;
        }
    }
    ::close(fd);
#endif

    static const char* kPhaseNames[kMaxPhases] = {
        "P0_FlatCS4_Paced",
        "P1_VoU0_CS6_CS4_CS0",
        "P2_SafeAmpdu_ProFEC",
        "P3_Connected_SingleSend",
        "P4_PreviewOffAir_Conn"
    };
    static const char* kTopoDesc[4] = {
        "LOOPBACK_KERNEL_ONLY (127.0.0.1 / lo — socket/syscall test ONLY; NOT over-the-air WMM/NAT!)",
        "TOPOLOGY_A_STUDIO_ETH (Phone Wi-Fi -> Router -> PC Ethernet: 1.0x R airtime, canonical Gate M4/M5)",
        "TOPOLOGY_B_WIFI_RELAY (Phone Wi-Fi -> Router -> Laptop Wi-Fi: >=2.0x R airtime + AP AC_VI preemption)",
        "LIVE_LAN_UNSPECIFIED  (Specify --topology studio_eth or wifi_relay for Gate M4/M5 certification)"
    };

    uint8_t seen_topo = 0u;
    for (const auto& ps : stats) {
        if (ps.rx_pkts_sub[0] > 0u) { seen_topo = std::min<uint8_t>(3u, ps.topo_code); break; }
    }
    std::printf("\n==================== GATE M4/M5 ULLC BURST PROBE REPORT ====================\n");
    std::printf("[Transport ] %s | QoS2_CS6_Flow=%s\n",
                kTopoDesc[seen_topo], qos2_flow_verified ? "ACTIVE" : "FALLBACK/OFF");
    for (uint32_t pid = 0u; pid < kMaxPhases; ++pid) {
        PhaseStats& ps = stats[pid];
        if (ps.cur_ampdu_train > 0u) ps.ampdu_trains.push_back(ps.cur_ampdu_train);
        if (ps.cur_u0_train > 0u)    ps.u0_ampdu_trains.push_back(ps.cur_u0_train);

        const size_t rx_tot = ps.rx_pkts_sub[0] + ps.rx_pkts_sub[1] + ps.rx_pkts_sub[2]
                            + ps.rx_pkts_sub[3] + ps.rx_pkts_sub[4];
        if (rx_tot == 0u) continue;

        const size_t exp_tot = ps.has_seq ? static_cast<size_t>(ps.max_seq - ps.min_seq + 1u) : rx_tot;
        ps.burst_loss_lengths.clear();
        ps.max_burst_gap = 0u;
        size_t true_lost_pkts = 0u;
        if (ps.has_seq && exp_tot <= 2'000'000u) {
            std::vector<uint8_t> present(exp_tot, 0u);
            for (uint32_t s : ps.rx_seqs) {
                if (s >= ps.min_seq && s <= ps.max_seq) present[s - ps.min_seq] = 1u;
            }
            uint32_t cur_loss_run = 0u;
            for (size_t idx = 0u; idx < exp_tot; ++idx) {
                if (present[idx] == 0u) {
                    ++cur_loss_run;
                    ++true_lost_pkts;
                } else if (cur_loss_run > 0u) {
                    ps.burst_loss_lengths.push_back(cur_loss_run);
                    ps.max_burst_gap = std::max<size_t>(ps.max_burst_gap, cur_loss_run);
                    cur_loss_run = 0u;
                }
            }
            if (cur_loss_run > 0u) {
                ps.burst_loss_lengths.push_back(cur_loss_run);
                ps.max_burst_gap = std::max<size_t>(ps.max_burst_gap, cur_loss_run);
            }
        }
        const double loss_pct = (exp_tot > 0u) ? (100.0 * double(true_lost_pkts) / double(exp_tot)) : 0.0;

        std::vector<double> span_all_ms, span_u0u1_ms;
        for (const auto& kv : ps.frames) {
            const FrameWindow& fw = kv.second;
            if (fw.rx_pkts >= 2u) {
                span_all_ms.push_back(static_cast<double>(fw.last_rx_ns - fw.first_rx_ns) * 1e-6);
            }
            if (fw.rx_u0u1_pkts >= 2u) {
                span_u0u1_ms.push_back(static_cast<double>(fw.last_u0u1_rx_ns - fw.first_rx_ns) * 1e-6);
            }
        }

        auto count_ge = [&](uint32_t k) -> size_t {
            size_t c = 0u;
            for (uint32_t bl : ps.burst_loss_lengths) if (bl >= k) ++c;
            return c;
        };
        auto owd = ullc::OneWayDelayEnvelope::analyze(ps.owd_samples);
        std::printf("\n[%s] Stream=%u (CtrlPort=%u, src_ports=%zu, C(t)_sent=%zu) | RX=%zu/%zu (loss=%.2f%%, max_burst=%zu, OoO=%zu) | Silence max=%.2f ms (>=80ms AWDL:%zu)\n",
                    kPhaseNames[pid], unsigned(ps.stream_id), unsigned(ps.advertised_ctrl_port),
                    ps.seen_src_ports.size(), ps.ctrl_echoes_sent,
                    rx_tot, exp_tot, loss_pct, ps.max_burst_gap, ps.out_of_order_pkts,
                    ps.max_silence_ms, ps.gaps_gt_80ms);
        std::printf("  [Burst Loss ] Events=%zu | N(L>=1)=%zu, N(L>=2)=%zu, N(L>=4)=%zu, N(L>=8)=%zu, N(L>=16)=%zu\n",
                    ps.burst_loss_lengths.size(), count_ge(1u), count_ge(2u), count_ge(4u), count_ge(8u), count_ge(16u));
        std::printf("  [OneWay QDel] Pkt Queueing d_k: P50=%.2f ms, P95=%.2f ms, P99=%.2f ms, Max=%.2f ms | 1st-Pkt P99=%.2f ms (skew=%+.1f ppm)\n",
                    pct(owd.pkt_queue_delay_ms, 50.0), pct(owd.pkt_queue_delay_ms, 95.0),
                    pct(owd.pkt_queue_delay_ms, 99.0), pct(owd.pkt_queue_delay_ms, 100.0),
                    pct(owd.frame_first_qdel_ms, 99.0), owd.skew_ppm);
        std::printf("  [True FrmDel] Playout U0+U1 Delivery (immune to burst compression!): P50=%.2f ms, P95=%.2f ms, P99=%.2f ms, Max=%.2f ms\n",
                    pct(owd.frame_delivery_u0u1_ms, 50.0), pct(owd.frame_delivery_u0u1_ms, 95.0),
                    pct(owd.frame_delivery_u0u1_ms, 99.0), pct(owd.frame_delivery_u0u1_ms, 100.0));
        std::printf("  [Frame Span ] U0+U1 RX Dispersion: P50=%.2f ms, P95=%.2f ms, P99=%.2f ms | Full(incl L2): P50=%.2f ms, P95=%.2f ms\n",
                    pct(span_u0u1_ms, 50.0), pct(span_u0u1_ms, 95.0), pct(span_u0u1_ms, 99.0),
                    pct(span_all_ms, 50.0), pct(span_all_ms, 95.0));
        std::printf("  [A-MPDU Trn ] All-Pkts (<=35us): mean=%.2f pkts/burst (P90=%u) | U0-Sublayer: mean=%.2f pkts/burst (P90=%u)\n",
                    mean_u32(ps.ampdu_trains), pct_u32(ps.ampdu_trains, 90.0),
                    mean_u32(ps.u0_ampdu_trains), pct_u32(ps.u0_ampdu_trains, 90.0));
        std::printf("  [DSCP Check ] ");
        static const char* kSubLbl[5] = {"U0", "U1", "U2", "ProFEC", "NackCtl"};
        for (int s = 0; s < 5; ++s) {
            if (ps.rx_pkts_sub[s] == 0u) continue;
            const double keep = 100.0 * double(ps.dscp_preserved[s]) / double(ps.rx_pkts_sub[s]);
            std::printf("%s(tx=%u->rx=%u, keep=%.0f%%, n=%zu) ",
                        kSubLbl[s], unsigned(ps.last_tx_dscp[s]), unsigned(ps.last_rx_dscp[s]), keep, ps.rx_pkts_sub[s]);
        }
        std::printf("\n");
    }
    std::printf("===============================================================================\n");
    return started ? 0 : 2;
}
