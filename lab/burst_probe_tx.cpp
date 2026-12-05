#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

#include "ullc/rans4.hpp"
#include "ullc/tx_pacer.hpp"
#include "ullc/udp_transport.hpp"

namespace {

constexpr uint32_t kProbeMagic    = 0x344D5042u; // "BPM4"
constexpr uint32_t kCtrlEchoMagic = 0x354D5443u; // "CTM5"
constexpr uint32_t kPhaseEndMagic = 0xFFFFFFFFu;

inline uint64_t mono_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline double proc_cpu_us() noexcept {
#if defined(_WIN32)
    FILETIME ct{}, et{}, kt{}, ut{};
    if (!::GetProcessTimes(::GetCurrentProcess(), &ct, &et, &kt, &ut)) return 0.0;
    const uint64_t k = (uint64_t(kt.dwHighDateTime) << 32u) | uint64_t(kt.dwLowDateTime);
    const uint64_t u = (uint64_t(ut.dwHighDateTime) << 32u) | uint64_t(ut.dwLowDateTime);
    return static_cast<double>(k + u) * 0.1; // 100-ns ticks -> us
#else
    rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    const double u = double(ru.ru_utime.tv_sec) * 1e6 + double(ru.ru_utime.tv_usec);
    const double s = double(ru.ru_stime.tv_sec) * 1e6 + double(ru.ru_stime.tv_usec);
    return u + s;
#endif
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

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p)) | (static_cast<uint64_t>(read_u32_le(p + 4u)) << 32u);
}

double pct(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min<size_t>(v.size() - 1u, static_cast<size_t>((p / 100.0) * double(v.size())));
    return v[idx];
}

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
    configure_realtime_pacer_thread();
    HighResSubMsSleeper sleeper{};

    const char* dst_ip     = "127.0.0.1";
    const char* topology   = "auto";
    uint16_t    dst_port   = 51220u;
    uint16_t    stream_id  = 1u;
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
        } else if (std::strcmp(argv[i], "--stream-id") == 0 && i + 1 < argc) {
            stream_id = static_cast<uint16_t>(std::atoi(argv[++i]));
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

    ensure_winsock_initialized();
    in_addr parsed_ip{};
    if (::inet_pton(AF_INET, dst_ip, &parsed_ip) != 1) {
        std::fprintf(stderr, "[BurstProbe TX] Invalid destination IPv4: %s\n", dst_ip);
        return 1;
    }
    const bool    is_loopback = ((ntohl(parsed_ip.s_addr) >> 24u) == 127u);
    const uint8_t topo_code   = is_loopback ? 0u
                              : ((std::strcmp(topology, "studio_eth") == 0) ? 1u
                              : ((std::strcmp(topology, "wifi_relay") == 0) ? 2u : 3u));

    ConnectedDscpTransport transport{};
    if (!transport.open_connected(dst_ip, dst_port)) {
        std::perror("open_connected");
        return 1;
    }

    const double bytes_per_frame = (mbps * 1e6) / (8.0 * static_cast<double>(fps));
    const int    pkts_per_frame  = std::max(8, static_cast<int>((bytes_per_frame + pkt_bytes - 1) / pkt_bytes));
    const int n_u0 = std::max(2, (pkts_per_frame * 29 + 50) / 100);
    const int n_u2 = std::max(2, (pkts_per_frame * 14 + 50) / 100);
    const int n_u1 = std::max(2, pkts_per_frame - n_u0 - n_u2);

    std::printf("[Gate M4/M5 BurstProbe TX] Target=%s:%u | Mode=%s | StreamID=%u | CtrlPort=%u (%s) | Rate=%.1f Mbps @ %d fps (%d pkts/f) | SO_SNDBUF=%d B\n",
                dst_ip, unsigned(dst_port),
                is_loopback ? "LOOPBACK_KERNEL_ONLY (NOT radio WMM/NAT)" : topology,
                unsigned(stream_id), unsigned(transport.canonical_ctrl_port()),
                ConnectedDscpTransport::uses_unified_cmsg_socket() ? "1-Connected-Sock+cmsg(IP_TOS)+sendmmsg"
                                                                   : "4-Connected-Socks+send()+QoS",
                mbps, fps, pkts_per_frame, transport.actual_sndbuf_bytes());

    const std::array<PhaseSpec, 5> phases = {{
        {0u, "P0_FlatCS4_Paced",       DscpProfile::FlatCs4,          TallyState::ProgramOnAir,  true,  false},
        {1u, "P1_VoU0_CS6_CS4_CS0",    DscpProfile::ExperimentalVoU0, TallyState::ProgramOnAir,  true,  false},
        {2u, "P2_SafeAmpdu_ProFEC",    DscpProfile::SafeAmpdu,        TallyState::ProgramOnAir,  true,  true },
        {3u, "P3_Connected_SingleSend",DscpProfile::SafeAmpdu,        TallyState::ProgramOnAir,  false, true },
        {4u, "P4_PreviewOffAir_Conn",  DscpProfile::SafeAmpdu,        TallyState::PreviewOffAir, true,  false}
    }};

    uint64_t send_wall_ns_acc = 0ull;
    const int64_t frame_period_ns = 1'000'000'000LL / fps;
    uint32_t seq_global = 0u;

    for (const PhaseSpec& ph : phases) {
        CapacityPacedTxQueue pacer(cap_mbps * 1'000'000ULL);
        size_t unpaced_sent = 0u, unpaced_eagain = 0u;
        size_t ctrl_rx_cnt = 0u, ctrl_cs6_cnt = 0u;
        uint8_t last_ctrl_rx_dscp = 0u;
        uint32_t last_tdma_phase_us = 0u;
        std::vector<double> ctrl_rtt_ms;

        auto drain_ctrl_echoes = [&]() noexcept {
            uint8_t cbuf[64];
            uint8_t rx_dscp = 0u;
            while (const size_t cn = transport.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp)) {
                if (cn < 32u || read_u32_le(cbuf + 0u) != kCtrlEchoMagic) continue;
                if (read_u32_le(cbuf + 4u) != ph.phase_id) continue;
                const uint64_t t_rx = mono_ns();
                const uint64_t t_tx = read_u64_le(cbuf + 16u);
                ++ctrl_rx_cnt;
                last_ctrl_rx_dscp  = rx_dscp;
                last_tdma_phase_us = read_u32_le(cbuf + 24u);
                if (rx_dscp >= 46u) ++ctrl_cs6_cnt; // CS6 (48) or EF (46)
                if (t_tx != 0ull && t_rx >= t_tx) {
                    ctrl_rtt_ms.push_back(static_cast<double>(t_rx - t_tx) * 1e-6);
                }
            }
        };

        const size_t   syscalls_before  = transport.syscalls_made();
        const uint64_t send_wall_before = send_wall_ns_acc;
        const double   cpu_us_before    = proc_cpu_us();
        const uint64_t t_phase_start    = mono_ns();

        for (int f = 0; f < frames_ph; ++f) {
            const uint64_t t_frame_target = t_phase_start + static_cast<uint64_t>(f) * static_cast<uint64_t>(frame_period_ns);
            if (ph.use_pacer) {
                (void)pacer.on_new_frame_shed_stale_l2();
            }

            const int pro_fec_cnt  = ph.inject_proactive_fec ? 4 : 0;
            const int nack_ctl_cnt = (ph.inject_proactive_fec && (f & 3) == 0) ? 1 : 0;
            const uint16_t tot_f   = static_cast<uint16_t>(pkts_per_frame + pro_fec_cnt + nack_ctl_cnt);
            const bool ref_excl    = pacer.recommend_ref_excludes_l2();

            for (uint16_t pi = 0u; pi < tot_f; ++pi) {
                PacketRole   role     = PacketRole::VideoSublayer;
                SubbandLayer lay      = SubbandLayer::L0_Base;
                uint8_t      sub_code = 0u;

                if (pi < static_cast<uint16_t>(nack_ctl_cnt)) {
                    role = PacketRole::UrgentNackRetxOrCtrl; lay = SubbandLayer::L0_Base; sub_code = 4u;
                } else if (pi < static_cast<uint16_t>(nack_ctl_cnt + n_u0)) {
                    lay = SubbandLayer::L0_Base; sub_code = 0u;
                } else if (pi < static_cast<uint16_t>(nack_ctl_cnt + n_u0 + n_u1)) {
                    lay = SubbandLayer::L1_Mid; sub_code = 1u;
                } else if (pi < static_cast<uint16_t>(nack_ctl_cnt + n_u0 + n_u1 + pro_fec_cnt)) {
                    role = PacketRole::ProactiveFecParity; lay = SubbandLayer::L0_Base; sub_code = 3u;
                } else {
                    lay = SubbandLayer::L2_Detail; sub_code = 2u;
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
                write_u16_le(b + 32u, stream_id);
                write_u16_le(b + 34u, transport.canonical_ctrl_port());
                write_u64_le(b + 36u, t_frame_target);

                uint32_t prng = 0x9E3779B9u ^ (seq_global * 0x85EBCA6Bu);
                for (size_t k = 44u; k + 4u <= pkt_bytes; k += 4u) {
                    prng ^= prng << 13u; prng ^= prng >> 17u; prng ^= prng << 5u;
                    write_u32_le(b + k, prng);
                }

                if (ph.use_pacer) {
                    pacer.enqueue_role(pkt, static_cast<int64_t>(mono_ns()), ph.profile, role);
                } else {
                    const uint64_t t0 = mono_ns();
                    write_u64_le(pkt.bytes.data() + 20u, t0);
                    const auto sr = transport.send_one(pkt.bytes.data(), pkt.size, dscp);
                    send_wall_ns_acc += (mono_ns() - t0);
                    if (sr == CapacityPacedTxQueue::SendResult::SentOk) ++unpaced_sent;
                    else if (sr == CapacityPacedTxQueue::SendResult::WouldBlock) ++unpaced_eagain;
                }
            }

            auto pump_fn = [&](std::span<CapacityPacedTxQueue::QueuedDatagram*> batch, bool& wb) -> size_t {
                const uint64_t t0 = mono_ns();
                const size_t ok = transport.send_mixed_batch(batch, wb, [&](uint8_t* ptr, size_t) {
                    write_u64_le(ptr + 20u, t0);
                });
                send_wall_ns_acc += (mono_ns() - t0);
                return ok;
            };

            const uint64_t t_next_frame = t_frame_target + static_cast<uint64_t>(frame_period_ns);
            while (true) {
                const uint64_t now = mono_ns();
                if (ph.use_pacer && !pacer.empty()) {
                    (void)pacer.pump_quantum_unified_mmsg(static_cast<int64_t>(now), pump_fn);
                }
                drain_ctrl_echoes();
                if (now >= t_next_frame) break;
                const uint64_t rem_ns   = t_next_frame - now;
                const uint64_t sleep_ns = ph.use_pacer ? std::min<uint64_t>(rem_ns, 450'000ULL) : rem_ns;
                sleeper.sleep_ns(sleep_ns);
            }
        }

        const uint64_t drain_end = mono_ns() + 18'000'000ULL;
        while (mono_ns() < drain_end) {
            if (ph.use_pacer && !pacer.empty()) {
                (void)pacer.pump_quantum_unified_mmsg(static_cast<int64_t>(mono_ns()), [&](auto batch, bool& wb) {
                    const uint64_t t0 = mono_ns();
                    const size_t ok = transport.send_mixed_batch(batch, wb, [&](uint8_t* ptr, size_t) {
                        write_u64_le(ptr + 20u, t0);
                    });
                    send_wall_ns_acc += (mono_ns() - t0);
                    return ok;
                });
            }
            drain_ctrl_echoes();
            if (!ph.use_pacer || pacer.empty()) {
                sleeper.sleep_ns(1'500'000ULL);
                drain_ctrl_echoes();
                break;
            }
            sleeper.sleep_ns(400'000ULL);
        }

        const size_t phase_syscalls    = transport.syscalls_made() - syscalls_before;
        const double send_us_per_frame = double(send_wall_ns_acc - send_wall_before) * 1e-3 / double(frames_ph);
        const double cpu_us_per_frame  = (proc_cpu_us() - cpu_us_before) / double(frames_ph);
        const double send_us_per_pkt   = double(send_wall_ns_acc - send_wall_before) * 1e-3
                                       / double(std::max<size_t>(1u, ph.use_pacer ? pacer.sent_packets() : unpaced_sent));
        const double cs6_keep          = (ctrl_rx_cnt > 0u) ? (100.0 * double(ctrl_cs6_cnt) / double(ctrl_rx_cnt)) : 0.0;

        if (ph.use_pacer) {
            std::printf("  [TX %-23s] sent=%zu | syscalls=%zu | send=%.1f us/f (%.2f us/pkt, tot_cpu=%.1f us/f) | shed_L2=%zu | EAGAIN=%zu | C(t)_RX=%zu (rx_dscp=%u, CS6_keep=%.0f%%, RTT P50=%.2f P95=%.2f ms, phi=%u us)\n",
                        ph.name, pacer.sent_packets(), phase_syscalls,
                        send_us_per_frame, send_us_per_pkt, cpu_us_per_frame,
                        pacer.shed_l2_packets(), pacer.would_block_events(),
                        ctrl_rx_cnt, unsigned(last_ctrl_rx_dscp), cs6_keep,
                        pct(ctrl_rtt_ms, 50.0), pct(ctrl_rtt_ms, 95.0), last_tdma_phase_us);
        } else {
            std::printf("  [TX %-23s] sent=%zu | syscalls=%zu | send=%.1f us/f (%.2f us/pkt, tot_cpu=%.1f us/f) | EAGAIN_drops=%zu | C(t)_RX=%zu (rx_dscp=%u, CS6_keep=%.0f%%, RTT P50=%.2f ms)\n",
                        ph.name, unpaced_sent, phase_syscalls,
                        send_us_per_frame, send_us_per_pkt, cpu_us_per_frame,
                        unpaced_eagain, ctrl_rx_cnt, unsigned(last_ctrl_rx_dscp), cs6_keep,
                        pct(ctrl_rtt_ms, 50.0));
        }
        std::fflush(stdout);
        if (!smoke_only) {
            sleeper.sleep_ns(80'000'000ULL);
        }
    }

    uint8_t fin[48]{};
    write_u32_le(fin + 0u, kProbeMagic);
    write_u32_le(fin + 4u, kPhaseEndMagic);
    for (int k = 0; k < 5; ++k) {
        (void)transport.send_one(fin, sizeof(fin), 32u);
        sleeper.sleep_ns(5'000'000ULL);
    }
    return 0;
}
