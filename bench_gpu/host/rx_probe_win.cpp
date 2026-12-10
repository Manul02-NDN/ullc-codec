// ullc_rx_probe — standalone live run of UllcD3d11ReceiverEngine (no OBS) with per-second diagnostics.
// Pairs with a camera that streams straight to this port (e.g. `ullc_vcam_mac --direct <ip>:<port>`).
//
//   ullc_rx_probe --port 51230 --sid 4660 [--seconds 20] [--luid 0x14A2F] [--tally 2] [--tag probe]
//
// Prints one line per second: fps, Mbit/s, partial frames, why frames were finalized, ALF packets dropped
// inside the receiver, dirty SBs per missing layer, GPU recon time and the max RX-thread stall in GPU wait.
#include "ullc/d3d11_receiver.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    ullc::UllcD3d11ReceiverConfig cfg{};
    cfg.listen_port = 51230u;
    cfg.stream_id = 4660u;
    cfg.is_obs_host = true;
    cfg.shm_tag_suffix = "rxprobe";
    int seconds = 20;
    int tally = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : "0"; };
        if (a == "--port") cfg.listen_port = static_cast<uint16_t>(std::atoi(nxt()));
        else if (a == "--sid") cfg.stream_id = static_cast<uint16_t>(std::atoi(nxt()));
        else if (a == "--seconds") seconds = std::atoi(nxt());
        else if (a == "--luid") cfg.obs_required_luid = std::strtoull(nxt(), nullptr, 0);
        else if (a == "--tally") tally = std::atoi(nxt());
        else if (a == "--tag") cfg.shm_tag_suffix = nxt();
        else if (a == "--hash") cfg.compute_slot_hash = std::atoi(nxt()) != 0; // reference-slot drift audit against the sender
    }
    ullc::UllcD3d11ReceiverEngine eng;
    if (!eng.start(cfg)) {
        std::printf("[rx_probe] start FAILED (port %u sid %u)\n", cfg.listen_port, cfg.stream_id);
        return 2;
    }
    eng.set_obs_tally_state(static_cast<uint8_t>(tally));
    {
        const auto s0 = eng.stats();
        std::printf("[rx_probe] shaders %.1f ms (cache hits %u/3)\n", s0.shader_init_ms, s0.shader_cache_hits);
    }
    std::printf("[rx_probe] port %u sid %u adapter 0x%llX '%s' primary=%d tally=%d\n", eng.bound_udp_port(),
                cfg.stream_id, static_cast<unsigned long long>(eng.adapter_luid()), eng.adapter_description().c_str(),
                eng.is_primary() ? 1 : 0, tally);
    std::fflush(stdout);

    ullc::UllcD3d11ReceiverStats p{};
    uint64_t tot_frames = 0, tot_partial = 0, tot_alf = 0, tot_late = 0;
    for (int s = 0; s < seconds; ++s) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const auto st = eng.stats();
        const uint64_t fr = st.frames_reconstructed - p.frames_reconstructed;
        const uint64_t pa = st.frames_partial - p.frames_partial;
        std::printf("[rx_probe] t=%2d fr=%3llu partial=%3llu | fin cmpl=%llu next=%llu quiet=%llu dl=%llu | alf=%llu late=%llu "
                    "epoch=%llu decfail=%llu fec=%llu | dirty L0=%llu L1=%llu L2=%llu | gpu=%.0fus maxwall=%.0fus clean=%u/%u "
                    "%.1fMbps qdel99=%.1fms tally=%u gpudrop=%llu gpuq=%u\n",
                    s + 1, (unsigned long long)fr, (unsigned long long)pa,
                    (unsigned long long)(st.fin_complete - p.fin_complete),
                    (unsigned long long)(st.fin_next_frame - p.fin_next_frame),
                    (unsigned long long)(st.fin_quiet_gap - p.fin_quiet_gap),
                    (unsigned long long)(st.fin_deadline - p.fin_deadline),
                    (unsigned long long)(st.alf_rx_pkts - p.alf_rx_pkts),
                    (unsigned long long)(st.alf_late_drops - p.alf_late_drops),
                    (unsigned long long)(st.alf_epoch_drops - p.alf_epoch_drops),
                    (unsigned long long)(st.alf_decode_fail - p.alf_decode_fail),
                    (unsigned long long)(st.fec_recovered_pkts - p.fec_recovered_pkts),
                    (unsigned long long)(st.dirty_sb_no_l0 - p.dirty_sb_no_l0),
                    (unsigned long long)(st.dirty_sb_no_l1 - p.dirty_sb_no_l1),
                    (unsigned long long)(st.dirty_sb_no_l2 - p.dirty_sb_no_l2),
                    st.last_gpu_recon_us, st.max_recon_wall_us, st.last_clean_sbs, st.total_sbs, st.wire_mbps,
                    st.qdel_p99_ms, unsigned(st.effective_tally),
                    (unsigned long long)(st.gpu_overload_drops - p.gpu_overload_drops), st.gpu_inflight_max);
        std::fflush(stdout);
        if (s >= 2) { tot_frames += fr; tot_partial += pa; tot_alf += st.alf_rx_pkts - p.alf_rx_pkts; tot_late += st.alf_late_drops - p.alf_late_drops; }
        p = st;
    }
    std::printf("[rx_probe] SUMMARY frames %llu partial %llu (%.1f%%) alf %llu late-drops %llu (%.2f%%)\n",
                (unsigned long long)tot_frames, (unsigned long long)tot_partial,
                tot_frames ? 100.0 * double(tot_partial) / double(tot_frames) : 0.0, (unsigned long long)tot_alf,
                (unsigned long long)tot_late, tot_alf ? 100.0 * double(tot_late) / double(tot_alf) : 0.0);
    (void)eng.stop_and_check_last_consumer();
    return 0;
}
