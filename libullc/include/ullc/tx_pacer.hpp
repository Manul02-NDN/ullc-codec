#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>

#include "ullc/rans4.hpp"

namespace ullc {

// User-Space Capacity-Paced Priority TX Queue (Gate M4 §4 — solves the 1.15 Gbit/s rans4 vs SO_SNDBUF dilemma!):
//   - Pairs with a moderate UDP socket `SO_SNDBUF = 327,680` (320 KB: zero `EAGAIN` on 500 us bursts, zero 2 MB ring bloat).
//   - Releases datagrams in 500 us (`kDefaultQuantumNs = 500,000`) quanta governed by wireless link capacity `c_hat_bps`.
//   - Strict 3-tier priority drain: `Q0 (U0_Base / Urgent Repair)` -> `Q1 (U1_Main)` -> `Q2 (U2_Detail / L2)`.
//   - Pre-Driver `L2` Shedding: if wireless channel stalls on MAC retries (`backlog > max_backlog_ns` or `sendto` returns
//     `EAGAIN` or next frame begins), unsent `Q2 (L2)` packets are dropped IN USER SPACE BEFORE ENTERING THE KERNEL DRIVER,
//     raising `recommend_ref_excludes_l2()` so encoder & decoder switch cleanly to `ref_excludes_l2 = 1`!
class CapacityPacedTxQueue {
public:
    static constexpr int      kRecommendedSocketSndBufBytes = 327680;     // 320 KB
    static constexpr int64_t  kDefaultQuantumNs             = 500'000LL;  // 0.5 ms pacing quantum
    static constexpr int64_t  kDefaultL2DeadlineNs          = 8'000'000LL;// shed unsent L2 older than 8.0 ms

    struct QueuedDatagram {
        AlfPacket pkt{};
        uint8_t   dscp          = 0u;
        int64_t   enqueue_ts_ns = 0;
    };

    enum class SendResult : uint8_t {
        SentOk      = 0,
        WouldBlock  = 1, // EAGAIN / ENOBUFS backpressure from kernel socket buffer
        FatalError  = 2,
        TransientDrop = 3  // ICMP Port Unreachable (receiver port changing hands): datagram dropped, stream goes on
    };

    explicit CapacityPacedTxQueue(uint64_t initial_capacity_bps = 220'000'000ULL,
                                  int64_t quantum_ns = kDefaultQuantumNs,
                                  int64_t l2_deadline_ns = kDefaultL2DeadlineNs) noexcept
        : c_hat_bps_(std::max<uint64_t>(5'000'000ULL, initial_capacity_bps)),
          quantum_ns_(quantum_ns),
          l2_deadline_ns_(l2_deadline_ns) {}

    void set_estimated_capacity_bps(uint64_t c_hat_bps) noexcept {
        c_hat_bps_ = std::max<uint64_t>(5'000'000ULL, c_hat_bps);
    }

    uint64_t estimated_capacity_bps() const noexcept { return c_hat_bps_; }

    // Gate M5 §4.2 Free-Running Camera VSync Quasi-TDMA Hold Law:
    //   - `TallyState::ProgramOnAir` UNCONDITIONALLY forces `hold_delay_ns_ = 0` (`0 us` Glass-to-Glass penalty!).
    //   - `TallyState::PreviewOffAir` applies bounded `tx_hold_delay_us in [0..5000 us]` relative to `frame_birth_ns`
    //     only when colliding with the `ProgramOnAir` camera's 4.5 ms burst window!
    void set_quasi_tdma_hold(uint32_t tx_hold_delay_us, TallyState tally, int64_t frame_birth_ns) noexcept {
        if (tally == TallyState::ProgramOnAir || tx_hold_delay_us == 0u) {
            hold_delay_ns_   = 0LL;
            hold_release_ns_ = 0LL;
        } else {
            const uint32_t clamped_us = std::min<uint32_t>(tx_hold_delay_us, 5000u);
            hold_delay_ns_   = static_cast<int64_t>(clamped_us) * 1000LL;
            hold_release_ns_ = frame_birth_ns + hold_delay_ns_;
        }
    }

    uint32_t active_hold_delay_us() const noexcept { return static_cast<uint32_t>(hold_delay_ns_ / 1000LL); }
    bool is_holding_for_tdma(int64_t now_ns) const noexcept { return hold_release_ns_ > now_ns; }

    // Called at start of a new video frame: immediately sheds any stale L2 tail still sitting in user space
    // from previous frame(s) so fresh U0/U1 packets NEVER queue behind stale high-frequency grain!
    size_t on_new_frame_shed_stale_l2() noexcept {
        const size_t dropped = q_[2].size();
        q_[2].clear();
        shed_l2_pkts_ += dropped;
        if (dropped > 0u) recommend_ref_excl_l2_ = true;
        return dropped;
    }

    void enqueue_role(const AlfPacket& pkt, int64_t now_ns,
                      DscpProfile prof = DscpProfile::SafeAmpdu,
                      PacketRole role = PacketRole::VideoSublayer) {
        if (empty()) {
            // Reset pacing clock on idle -> active transition so an idle gap never accumulates a giant burst credit!
            last_pump_ns_ = now_ns - quantum_ns_;
            credit_bytes_ = 0u;
        }
        const SubbandLayer lay = pkt.layer();
        // Priority routing:
        //   - Q0: Urgent NACK/Ctrl (`CS6`) & `U0_Base`
        //   - Q1: `U1_Main` followed by `ProactiveFecParity` (shares `CS4` with U0+U1 in SafeAmpdu -> 1 sendmmsg / 1 A-MPDU!)
        //   - Q2: `U2_Detail (L2)` (`CS0`, sheddable in user space before socket!)
        size_t q_idx = 2u;
        if (role == PacketRole::UrgentNackRetxOrCtrl) {
            q_idx = 0u;
        } else if (role == PacketRole::ProactiveFecParity) {
            q_idx = 1u;
        } else {
            q_idx = (lay == SubbandLayer::L0_Base) ? 0u : ((lay == SubbandLayer::L1_Mid) ? 1u : 2u);
        }
        q_[q_idx].push_back(QueuedDatagram{pkt, pkt.dscp(prof, role), now_ns});
    }

    void enqueue(const AlfPacket& pkt, int64_t now_ns,
                 DscpProfile prof = DscpProfile::SafeAmpdu,
                 bool urgent_nack_or_ctrl = false) {
        enqueue_role(pkt, now_ns, prof,
                     urgent_nack_or_ctrl ? PacketRole::UrgentNackRetxOrCtrl : PacketRole::VideoSublayer);
    }

    // In-place pacing gate for senders that write each batch straight to connected sockets (Darwin/iOS TX: ALF source
    // packets + EW-RLC repairs, which do not fit `QueuedDatagram`). Same `c_hat_bps_` token bucket as `pump_quantum`,
    // but with a burst cap of a quarter quantum (~4 datagrams at 280 Mbit/s): a frame leaves as an even stream instead
    // of a line-rate burst. Returns the ns to wait before `bytes` may be sent (0 = now); call `gate_consume` after sending.
    int64_t gate_wait_ns(size_t bytes, int64_t now_ns) noexcept {
        const uint64_t burst = std::max<uint64_t>(kAlfMaxDatagramBytes * 2u,
                                                  (c_hat_bps_ * static_cast<uint64_t>(quantum_ns_ / 4)) / 8'000'000'000ULL);
        if (gate_last_ns_ == 0 || (now_ns - gate_last_ns_) > 4LL * quantum_ns_) {
            gate_credit_ = burst; // idle -> active: one small burst, never credit accumulated over an idle gap
        } else if (now_ns > gate_last_ns_) {
            gate_credit_ = std::min<uint64_t>(
                burst, gate_credit_ + (c_hat_bps_ * static_cast<uint64_t>(now_ns - gate_last_ns_)) / 8'000'000'000ULL);
        }
        gate_last_ns_ = now_ns;
        if (gate_credit_ >= bytes) return 0;
        return static_cast<int64_t>(((bytes - gate_credit_) * 8'000'000'000ULL) / c_hat_bps_) + 1;
    }

    void gate_consume(size_t bytes) noexcept {
        gate_credit_ = (gate_credit_ > bytes) ? (gate_credit_ - bytes) : 0u;
        sent_bytes_ += bytes;
        ++sent_pkts_;
    }

    // Drains up to one `0.5 ms` capacity quantum (with up to `4 * quantum_ns` OS timer-slack catchup cap) via `send_fn`.
    // `send_fn(const uint8_t* data, size_t len, uint8_t dscp) -> SendResult`
    template <typename SendFn>
    size_t pump_quantum(int64_t now_ns, SendFn&& send_fn) {
        if (now_ns < hold_release_ns_) {
            last_pump_ns_ = now_ns - quantum_ns_;
            return 0u;
        }
        // 1) Shed expired L2 packets before touching the socket
        while (!q_[2].empty() && (now_ns - q_[2].front().enqueue_ts_ns) > l2_deadline_ns_) {
            q_[2].pop_front();
            ++shed_l2_pkts_;
            recommend_ref_excl_l2_ = true;
        }

        if (last_pump_ns_ == 0) {
            last_pump_ns_ = now_ns - quantum_ns_;
        }
        const int64_t elapsed_ns = std::clamp<int64_t>(now_ns - last_pump_ns_, 0LL, 6LL * quantum_ns_);
        last_pump_ns_ = now_ns;

        const uint64_t add_bytes = (c_hat_bps_ * static_cast<uint64_t>(elapsed_ns)) / 8'000'000'000ULL;
        const uint64_t max_burst = std::max<uint64_t>(kAlfMaxDatagramBytes * 2u,
                                                      (c_hat_bps_ * static_cast<uint64_t>(4LL * quantum_ns_)) / 8'000'000'000ULL);
        credit_bytes_ = std::min<uint64_t>(max_burst, credit_bytes_ + add_bytes);

        size_t sent_cnt = 0u;
        for (size_t prio = 0u; prio < 3u; ++prio) {
            auto& dq = q_[prio];
            while (!dq.empty()) {
                const QueuedDatagram& front = dq.front();
                if (credit_bytes_ < front.pkt.size) {
                    return sent_cnt; // Pacing budget for this 0.5 ms quantum exhausted
                }
                const SendResult res = send_fn(front.pkt.bytes.data(), front.pkt.size, front.dscp);
                if (res == SendResult::WouldBlock) {
                    // Kernel 320 KB SO_SNDBUF hit Wi-Fi MAC retry backpressure: immediately shed remaining L2 in user space!
                    ++would_block_events_;
                    if (!q_[2].empty()) {
                        shed_l2_pkts_ += q_[2].size();
                        q_[2].clear();
                        recommend_ref_excl_l2_ = true;
                    }
                    return sent_cnt;
                }
                if (res == SendResult::TransientDrop) {
                    // Receiver port changing hands (ICMP Port Unreachable): drop this datagram, keep pacing the rest.
                    credit_bytes_ -= front.pkt.size;
                    ++icmp_dropped_pkts_;
                    dq.pop_front();
                    continue;
                }
                if (res != SendResult::SentOk) {
                    return sent_cnt;
                }
                credit_bytes_ -= front.pkt.size;
                sent_bytes_   += front.pkt.size;
                ++sent_pkts_;
                ++sent_cnt;
                dq.pop_front();
            }
        }
        return sent_cnt;
    }

    // Batched `sendmmsg`-friendly quantum drain (eliminates 50 us/pkt Android BPF/KPTI syscall overhead!):
    // Collects up to `kMaxMmsg = 32` ready datagrams that share the SAME `dscp` within `credit_bytes_`,
    // invoking `send_batch_fn(std::span<QueuedDatagram*> batch, uint8_t dscp, bool& out_would_block) -> size_t`
    // once per homogeneous DSCP run (`SafeAmpdu` merges U0 + U1 into a single CS4 `sendmmsg` call!).
    template <typename SendBatchFn>
    size_t pump_quantum_mmsg(int64_t now_ns, SendBatchFn&& send_batch_fn) {
        if (now_ns < hold_release_ns_) {
            last_pump_ns_ = now_ns - quantum_ns_;
            return 0u;
        }
        while (!q_[2].empty() && (now_ns - q_[2].front().enqueue_ts_ns) > l2_deadline_ns_) {
            q_[2].pop_front();
            ++shed_l2_pkts_;
            recommend_ref_excl_l2_ = true;
        }

        if (last_pump_ns_ == 0) {
            last_pump_ns_ = now_ns - quantum_ns_;
        }
        const int64_t elapsed_ns = std::clamp<int64_t>(now_ns - last_pump_ns_, 0LL, 6LL * quantum_ns_);
        last_pump_ns_ = now_ns;

        const uint64_t add_bytes = (c_hat_bps_ * static_cast<uint64_t>(elapsed_ns)) / 8'000'000'000ULL;
        const uint64_t max_burst = std::max<uint64_t>(kAlfMaxDatagramBytes * 2u,
                                                      (c_hat_bps_ * static_cast<uint64_t>(4LL * quantum_ns_)) / 8'000'000'000ULL);
        credit_bytes_ = std::min<uint64_t>(max_burst, credit_bytes_ + add_bytes);

        size_t total_sent = 0u;
        while (true) {
            QueuedDatagram* batch[32];
            size_t   b_cnt   = 0u;
            uint64_t b_bytes = 0u;
            uint8_t  b_dscp  = 0u;

            for (size_t prio = 0u; prio < 3u && b_cnt < 32u; ++prio) {
                for (auto& item : q_[prio]) {
                    if (b_cnt > 0u && item.dscp != b_dscp) {
                        goto dispatch_run;
                    }
                    if (b_bytes + item.pkt.size > credit_bytes_) {
                        goto dispatch_run;
                    }
                    if (b_cnt == 0u) b_dscp = item.dscp;
                    batch[b_cnt++] = &item;
                    b_bytes += item.pkt.size;
                    if (b_cnt == 32u) goto dispatch_run;
                }
            }

        dispatch_run:
            if (b_cnt == 0u) break;

            bool would_block = false;
            const size_t n_ok = send_batch_fn(std::span<QueuedDatagram*>(batch, b_cnt), b_dscp, would_block);
            size_t rem_pop = n_ok;
            for (size_t prio = 0u; prio < 3u && rem_pop > 0u; ++prio) {
                while (!q_[prio].empty() && rem_pop > 0u) {
                    const uint16_t sz = q_[prio].front().pkt.size;
                    credit_bytes_ -= sz;
                    sent_bytes_   += sz;
                    ++sent_pkts_;
                    ++total_sent;
                    q_[prio].pop_front();
                    --rem_pop;
                }
            }
            if (would_block) {
                ++would_block_events_;
                if (!q_[2].empty()) {
                    shed_l2_pkts_ += q_[2].size();
                    q_[2].clear();
                    recommend_ref_excl_l2_ = true;
                }
                break;
            }
            if (n_ok < b_cnt) break;
        }
        return total_sent;
    }

    // Unified single-syscall quantum drain for Linux/Android `sendmmsg` with per-message `cmsg(IPPROTO_IP, IP_TOS)`:
    // Collects up to `32` ready datagrams across `Q0 -> Q1 -> Q2` EVEN WHEN THEIR DSCP VALUES DIFFER, emitting the
    // entire `0.5 ms` quantum on ONE connected socket in a SINGLE `sendmmsg` kernel transition (`1` single `src_port`!).
    template <typename SendMixedBatchFn>
    size_t pump_quantum_unified_mmsg(int64_t now_ns, SendMixedBatchFn&& send_mixed_fn) {
        if (now_ns < hold_release_ns_) {
            last_pump_ns_ = now_ns - quantum_ns_;
            return 0u;
        }
        while (!q_[2].empty() && (now_ns - q_[2].front().enqueue_ts_ns) > l2_deadline_ns_) {
            q_[2].pop_front();
            ++shed_l2_pkts_;
            recommend_ref_excl_l2_ = true;
        }

        if (last_pump_ns_ == 0) {
            last_pump_ns_ = now_ns - quantum_ns_;
        }
        const int64_t elapsed_ns = std::clamp<int64_t>(now_ns - last_pump_ns_, 0LL, 6LL * quantum_ns_);
        last_pump_ns_ = now_ns;

        const uint64_t add_bytes = (c_hat_bps_ * static_cast<uint64_t>(elapsed_ns)) / 8'000'000'000ULL;
        const uint64_t max_burst = std::max<uint64_t>(kAlfMaxDatagramBytes * 2u,
                                                      (c_hat_bps_ * static_cast<uint64_t>(4LL * quantum_ns_)) / 8'000'000'000ULL);
        credit_bytes_ = std::min<uint64_t>(max_burst, credit_bytes_ + add_bytes);

        size_t total_sent = 0u;
        while (true) {
            QueuedDatagram* batch[32];
            size_t   b_cnt   = 0u;
            uint64_t b_bytes = 0u;

            for (size_t prio = 0u; prio < 3u && b_cnt < 32u; ++prio) {
                for (auto& item : q_[prio]) {
                    if (b_bytes + item.pkt.size > credit_bytes_) {
                        goto dispatch_unified;
                    }
                    batch[b_cnt++] = &item;
                    b_bytes += item.pkt.size;
                    if (b_cnt == 32u) goto dispatch_unified;
                }
            }

        dispatch_unified:
            if (b_cnt == 0u) break;

            bool would_block = false;
            const size_t n_ok = send_mixed_fn(std::span<QueuedDatagram*>(batch, b_cnt), would_block);
            size_t rem_pop = n_ok;
            for (size_t prio = 0u; prio < 3u && rem_pop > 0u; ++prio) {
                while (!q_[prio].empty() && rem_pop > 0u) {
                    const uint16_t sz = q_[prio].front().pkt.size;
                    credit_bytes_ -= sz;
                    sent_bytes_   += sz;
                    ++sent_pkts_;
                    ++total_sent;
                    q_[prio].pop_front();
                    --rem_pop;
                }
            }
            if (would_block) {
                ++would_block_events_;
                if (!q_[2].empty()) {
                    shed_l2_pkts_ += q_[2].size();
                    q_[2].clear();
                    recommend_ref_excl_l2_ = true;
                }
                break;
            }
            if (n_ok < b_cnt) break;
        }
        return total_sent;
    }

    bool   empty() const noexcept { return q_[0].empty() && q_[1].empty() && q_[2].empty(); }
    size_t queued_packets() const noexcept { return q_[0].size() + q_[1].size() + q_[2].size(); }
    size_t queued_packets(size_t prio) const noexcept { return (prio < 3u) ? q_[prio].size() : 0u; }
    size_t shed_l2_packets() const noexcept { return shed_l2_pkts_; }
    size_t sent_packets() const noexcept { return sent_pkts_; }
    size_t would_block_events() const noexcept { return would_block_events_; }
    size_t icmp_dropped_packets() const noexcept { return icmp_dropped_pkts_; }
    bool   recommend_ref_excludes_l2() const noexcept { return recommend_ref_excl_l2_; }
    void   clear_ref_excludes_l2_hint() noexcept { recommend_ref_excl_l2_ = false; }

private:
    uint64_t c_hat_bps_             = 220'000'000ULL;
    int64_t  quantum_ns_            = kDefaultQuantumNs;
    int64_t  l2_deadline_ns_        = kDefaultL2DeadlineNs;
    int64_t  hold_delay_ns_         = 0LL;
    int64_t  hold_release_ns_       = 0LL;
    int64_t  last_pump_ns_          = 0;
    uint64_t credit_bytes_          = 0u;
    int64_t  gate_last_ns_          = 0;
    uint64_t gate_credit_           = 0u;
    size_t   sent_pkts_             = 0u;
    uint64_t sent_bytes_            = 0u;
    size_t   shed_l2_pkts_          = 0u;
    size_t   icmp_dropped_pkts_     = 0u;
    size_t   would_block_events_    = 0u;
    bool     recommend_ref_excl_l2_ = false;
    std::deque<QueuedDatagram> q_[3];
};

} // namespace ullc
