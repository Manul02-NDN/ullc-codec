#if defined(_WIN32)

#include "ullc/d3d11_receiver.hpp"
#include "ullc/udp_transport.hpp"

#include <d3d11.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ullc;
using Microsoft::WRL::ComPtr;

inline uint64_t mono_ns() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

std::array<int, 64> build_freq_order() {
    std::array<int, 64> order{};
    for (int i = 0; i < 64; ++i) order[size_t(i)] = i;
    std::sort(order.begin(), order.end(), [](int a, int b) {
        const int ua = a / 8, va = a % 8, ub = b / 8, vb = b % 8;
        const int da = ua * ua + va * va, db = ub * ub + vb * vb;
        return (da != db) ? (da < db) : (a < b);
    });
    return order;
}

int sample_chroma_cpu_u8(const uint8_t* plane, int cw, int ch, int x_q4, int y_q4) noexcept {
    const int32_t s6 = sample_4tap_catmull_q4_s6(plane, cw, ch, cw, x_q4, y_q4);
    return std::clamp<int>((s6 + 32) >> 6, 0, 255);
}

// Exact CPU reference slot reconstruction (`ullc_normative`) for 20-frame closed-loop comparison against RX 570 HLSL CS 5.0
void reconstruct_frame_cpu_normative(
    int width, int height,
    std::span<const QuantizedSuperblock> frame_sbs,
    const ReferenceSlotBank& slot_bank,
    uint32_t cur_slot,
    uint32_t fallback_slot,
    uint16_t frame_delta_q4,
    int batch_height_px,
    int eff_y_clean,
    bool ref_excludes_l2,
    bool gmc_identity,
    std::array<std::vector<uint8_t>, 5>& slots_y,
    std::array<std::vector<uint8_t>, 5>& slots_cb,
    std::array<std::vector<uint8_t>, 5>& slots_cr)
{
    const int sb_cols = width / 32;
    const int sb_rows = height / 16;
    const int cw      = width / 2;
    const int ch      = height / 2;
    const auto order  = build_freq_order();

    const uint16_t base_freq_q4 = static_cast<uint16_t>(std::clamp<uint32_t>(uint32_t(frame_delta_q4) * 32u, 1u, 65535u));
    const uint16_t dy_dc_q4     = scale_step_q4(base_freq_q4, kDcStepScaleQ8);
    const uint16_t dy_lay[3]    = {
        scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[0]),
        scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[1]),
        scale_step_q4(base_freq_q4, kLumaLayerScaleQ8[2])
    };
    const uint16_t duv_lay[3]   = {
        scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[0]),
        scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[1]),
        scale_step_q4(base_freq_q4, kChromaLayerScaleQ8[2])
    };

    auto get_mv16 = [&](int bx16, int by16, int16_t out_mv[2]) {
        const int cx = std::clamp(bx16, 0, sb_cols * 2 - 1);
        const int cy = std::clamp(by16, 0, sb_rows - 1);
        const QuantizedSuperblock& s = frame_sbs[size_t(cy * sb_cols + (cx >> 1))];
        if ((cx & 1) == 0) {
            out_mv[0] = s.mv_diff_qpel[0];
            out_mv[1] = s.mv_diff_qpel[1];
        } else {
            out_mv[0] = s.mv_diff_qpel[2];
            out_mv[1] = s.mv_diff_qpel[3];
        }
    };

    std::vector<uint8_t> next_y(size_t(width * height), 128u);
    std::vector<uint8_t> next_cb(size_t(cw * ch), 128u);
    std::vector<uint8_t> next_cr(size_t(cw * ch), 128u);

    for (int sby = 0; sby < sb_rows; ++sby) {
        for (int sbx = 0; sbx < sb_cols; ++sbx) {
            const int sb_idx = sby * sb_cols + sbx;
            const QuantizedSuperblock& qsb = frame_sbs[size_t(sb_idx)];
            if (slot_bank.state(int(cur_slot), sb_idx) == SuperblockCleanState::Dirty) {
                for (int r = 0; r < 16; ++r) {
                    const int y = sby * 16 + r;
                    std::memcpy(&next_y[size_t(y * width + sbx * 32)],
                                &slots_y[fallback_slot][size_t(y * width + sbx * 32)], 32u);
                }
                for (int r = 0; r < 8; ++r) {
                    const int uy = sby * 8 + r;
                    std::memcpy(&next_cb[size_t(uy * cw + sbx * 16)],
                                &slots_cb[fallback_slot][size_t(uy * cw + sbx * 16)], 16u);
                    std::memcpy(&next_cr[size_t(uy * cw + sbx * 16)],
                                &slots_cr[fallback_slot][size_t(uy * cw + sbx * 16)], 16u);
                }
                continue;
            }

            const uint32_t rslot = (qsb.ref_slot < 5u) ? qsb.ref_slot : 0u;
            uint8_t pred_y[16 * 32]{};
            if (!qsb.is_intra) {
                for (int sub = 0; sub < 2; ++sub) {
                    const int bx16 = sbx * 2 + sub;
                    int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                    get_mv16(bx16,     sby,     mc);
                    get_mv16(bx16 - 1, sby,     ml);
                    get_mv16(bx16 + 1, sby,     mr);
                    get_mv16(bx16,     sby - 1, mt);
                    get_mv16(bx16,     sby + 1, mb);
                    obmc_luma_block_16x16_14b(
                        slots_y[rslot].data(), width, height, width,
                        sbx * 32 + sub * 16, sby * 16,
                        0, 0, nullptr, nullptr, mc, ml, mr, mt, mb,
                        gmc_identity, pred_y + sub * 16, 32);
                }
            } else {
                std::memset(pred_y, 128, sizeof(pred_y));
            }

            // Luma 8 blocks
            for (int blk = 0; blk < 8; ++blk) {
                int16_t rc[64]{}, rec[64]{};
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = rk >> 2;
                    const int lay = (g < 2) ? 0 : ((g < 8) ? 1 : 2);
                    if (ref_excludes_l2 && lay == 2) continue;
                    const uint16_t dq4 = (rk == 0) ? dy_dc_q4 : dy_lay[lay];
                    const int16_t  qv  = qsb.q[g * 32 + (rk & 3) * 8 + blk];
                    rc[order[size_t(rk)]] = dequantize_centroid_q4(qv, dq4);
                }
                inverse_edct8x8(rc, rec, 8);
                const int bx = blk & 3;
                const int by = blk >> 2;
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        const int lx = bx * 8 + c;
                        const int ly = by * 8 + r;
                        const int pr = int(pred_y[ly * 32 + lx]);
                        next_y[size_t((sby * 16 + ly) * width + sbx * 32 + lx)] =
                            static_cast<uint8_t>(std::clamp(pr + int(rec[r * 8 + c]), 0, 255));
                    }
                }
            }

            // Chroma 4 blocks (0..1 = Cb, 2..3 = Cr)
            for (int buv = 0; buv < 4; ++buv) {
                int16_t rc[64]{}, rec[64]{};
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = 16 + (rk >> 3);
                    const int lay = (g == 16) ? 0 : ((g < 20) ? 1 : 2);
                    if (ref_excludes_l2 && lay == 2) continue;
                    const int16_t qv = qsb.q[g * 32 + (rk & 7) * 4 + buv];
                    rc[order[size_t(rk)]] = dequantize_centroid_q4(qv, duv_lay[lay]);
                }
                inverse_edct8x8(rc, rec, 8);
                const int sub = buv & 1;
                const bool is_cr = (buv >= 2);
                int16_t mv[2]{0, 0};
                if (!qsb.is_intra) get_mv16(sbx * 2 + sub, sby, mv);
                auto& ref_pl = is_cr ? slots_cr[rslot] : slots_cb[rslot];
                auto& dst_pl = is_cr ? next_cr        : next_cb;

                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        const int cx = sbx * 16 + sub * 8 + c;
                        const int cy = sby * 8 + r;
                        const int pr = qsb.is_intra
                                           ? 128
                                           : sample_chroma_cpu_u8(ref_pl.data(), cw, ch, (cx << 4) + (mv[0] << 1), (cy << 4) + (mv[1] << 1));
                        dst_pl[size_t(cy * cw + cx)] = static_cast<uint8_t>(std::clamp(pr + int(rec[r * 8 + c]), 0, 255));
                    }
                }
            }
        }
    }

    deblock_8x8_luma_normative(next_y.data(), width, height, width, frame_delta_q4, batch_height_px, eff_y_clean, &slot_bank, int(cur_slot));
    slots_y[cur_slot].swap(next_y);
    slots_cb[cur_slot].swap(next_cb);
    slots_cr[cur_slot].swap(next_cr);
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min<size_t>(v.size() - 1u, static_cast<size_t>((p / 100.0) * double(v.size())))];
}

int run_child_primary_mode(uint16_t port, uint16_t stream_id) {
    UllcD3d11ReceiverEngine eng{};
    UllcD3d11ReceiverConfig cfg{};
    cfg.listen_port    = port;
    cfg.stream_id      = stream_id;
    cfg.width          = 1920u;
    cfg.visible_height = 1080u;
    cfg.shm_tag_suffix = "m5kill";
    if (!eng.start(cfg)) return 2;
    // Stay alive until forcibly killed (`TerminateProcess`) by parent harness!
    while (true) {
        ::Sleep(100);
    }
}

int run_coexist_monitor_mode(const char* monitor_exe_path) {
    constexpr uint16_t kPort = 51450u;
    constexpr uint16_t kSid  = 1u;
    constexpr int W = 1920, H = 1088, VH = 1080;
    constexpr int TOTAL_SB = (W / 32) * (H / 16);

    UllcD3d11ReceiverEngine probe_gpu{};
    if (!probe_gpu.init_gpu_only(W, VH, 0ull)) {
        std::fprintf(stderr, "[FAIL] probe_gpu init_gpu_only failed\n");
        return 1;
    }
    const uint64_t discrete_luid = probe_gpu.adapter_luid();

    const char* stats_file = "mon_coexist_stats.txt";
    ::DeleteFileA(stats_file);

    char cmd[1024]{};
    std::snprintf(cmd, sizeof(cmd),
                  "\"%s\" --ullc-stream %u --ullc-port %u --no-audio --run-seconds 4.5 --stats-out \"%s\"",
                  monitor_exe_path, unsigned(kSid), unsigned(kPort), stats_file);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!::CreateProcessA(nullptr, cmd, nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "[FAIL] Failed to launch LanVidMonitor.exe: %s\n", cmd);
        return 1;
    }

    // Let LanVidMonitor.exe claim Primary FIRST (testing reverse launch order + OBS LUID & Tally sync!)
    ::Sleep(600);

    UllcD3d11ReceiverEngine obs_host{};
    UllcD3d11ReceiverConfig ocfg{};
    ocfg.listen_port       = kPort;
    ocfg.stream_id         = kSid;
    ocfg.width             = W;
    ocfg.visible_height    = VH;
    ocfg.obs_required_luid = discrete_luid;
    ocfg.is_obs_host       = true;
    if (!obs_host.start(ocfg)) {
        ::TerminateProcess(pi.hProcess, 9);
        std::fprintf(stderr, "[FAIL] obs_host start() failed\n");
        return 1;
    }
    obs_host.set_obs_tally_state(1u); // Preview initially

    std::vector<QuantizedSuperblock> frame_sbs(TOTAL_SB);
    for (int i = 0; i < TOTAL_SB; ++i) {
        frame_sbs[size_t(i)].is_intra = 1u;
        frame_sbs[size_t(i)].q[0] = static_cast<int16_t>((i % 31) - 15);
    }

    std::atomic<bool> stop_tx{false};
    std::atomic<uint32_t> rx_ctrl_on_air_seen{0u};
    std::atomic<uint32_t> rx_ctrl_pvw_seen{0u};
    std::atomic<uint32_t> rx_ctrl_total{0u};

    std::thread live_tx([&]() {
        ConnectedDscpTransport tx{};
        (void)tx.open_connected("127.0.0.1", kPort);
        EwRlcEncoder fec_enc{};
        std::vector<AlfPacket> pkts;
        std::vector<EwRlcRepairPacket> reps;
        uint32_t fid = 1u;
        uint8_t cbuf[128]{};
        const uint16_t cport = tx.canonical_ctrl_port();
        while (!stop_tx.load(std::memory_order_acquire)) {
            uint8_t hello[20]{};
            // kUllcSenderHelloMagic = 0x49484C55u ("ULHI"), ctrl_port @ +6
            hello[0] = 0x55u; hello[1] = 0x4Cu; hello[2] = 0x48u; hello[3] = 0x49u;
            hello[4] = uint8_t(kSid); hello[5] = uint8_t(kSid >> 8u);
            hello[6] = uint8_t(cport); hello[7] = uint8_t(cport >> 8u);
            (void)tx.send_one(hello, sizeof(hello), 48u);

            for (uint8_t b = 0u; b < 8u; ++b) {
                const uint16_t sb0 = static_cast<uint16_t>(b * 540u);
                const uint16_t cnt = (b == 7u) ? 300u : 540u;
                pkts.clear();
                encode_batch_rans4_alf({&frame_sbs[sb0], cnt}, fid, b, sb0, 128u, 160, 0u, 8u, pkts);
                fec_enc.encode_batch(pkts, fid, kSid, b, b == 7u, reps);
                for (const auto& p : pkts) (void)tx.send_one(p.bytes.data(), p.size, 32u);
                for (const auto& r : reps) (void)tx.send_one(r.bytes.data(), r.size, 32u);
            }
            for (int poll = 0; poll < 8; ++poll) {
                uint8_t rx_dscp = 0u;
                const size_t n = tx.try_recv_ctrl(cbuf, sizeof(cbuf), rx_dscp);
                if (n == 0u) break;
                UllcCtrlFeedbackWire fb{};
                if (parse_ctrl_feedback(cbuf, n, fb)) {
                    rx_ctrl_total.fetch_add(1u, std::memory_order_relaxed);
                    if (fb.tally_on_air != 0u && fb.tx_hold_delay_us == 0u) {
                        rx_ctrl_on_air_seen.fetch_add(1u, std::memory_order_relaxed);
                    } else if (fb.tally_on_air == 0u) {
                        rx_ctrl_pvw_seen.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
            ++fid;
            ::Sleep(16);
        }
    });

    ::Sleep(1200);
    // Switch OBS scene from Preview (1) -> Program ON AIR (2)!
    obs_host.set_obs_tally_state(2u);
    ::Sleep(1600);

    UllcSharedGpuSlot obs_slot{};
    const bool obs_got_frame = obs_host.acquire_latest_shared_frame(0ull, obs_slot);
    const auto obs_st = obs_host.stats();

    (void)::WaitForSingleObject(pi.hProcess, 6000);
    DWORD mon_exit = 99;
    ::GetExitCodeProcess(pi.hProcess, &mon_exit);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    stop_tx.store(true);
    live_tx.join();
    obs_host.stop();

    std::printf("--- LanVidMonitor.exe Coexistence Telemetry ---\n");
    std::ifstream in(stats_file);
    std::string line;
    bool mon_has_frame = false;
    while (std::getline(in, line)) {
        std::printf("  %s\n", line.c_str());
        if (line.find("video_has_frame=1") != std::string::npos) mon_has_frame = true;
    }

    const uint32_t c_tot = rx_ctrl_total.load();
    const uint32_t c_air = rx_ctrl_on_air_seen.load();
    const uint32_t c_pvw = rx_ctrl_pvw_seen.load();
    if (!obs_got_frame || !mon_has_frame || mon_exit != 0 || c_air == 0u || c_pvw == 0u) {
        std::fprintf(stderr,
                     "[FAIL] Coexist gate failed: obs_frame=%d mon_frame=%d mon_exit=%lu C(t)_tot=%u pvw=%u air=%u\n",
                     obs_got_frame ? 1 : 0, mon_has_frame ? 1 : 0,
                     static_cast<unsigned long>(mon_exit), c_tot, c_pvw, c_air);
        return 1;
    }

    std::printf("[PASS] Gate M5.3 Coexistence: Simultaneous OBS-Host + LanVidMonitor.exe on Stream #1 (1.0x socket, OBS_role=%s, KMT=0x%llX, Seq=%llu, C(t) PVW=%u -> ON_AIR(0us)=%u)\n",
                obs_st.is_primary ? "PRIMARY" : "SECONDARY-SHM",
                static_cast<unsigned long long>(obs_slot.dxgi_shared_handle),
                static_cast<unsigned long long>(obs_slot.frame_seq),
                c_pvw, c_air);
    return 0;
}

int run_obs_live_consumer_mode(uint16_t port, uint16_t sid, int run_seconds) {
    constexpr int W = 1920, VH = 1080;
    UllcD3d11ReceiverEngine probe_gpu{};
    if (!probe_gpu.init_gpu_only(W, VH, 0ull)) {
        std::fprintf(stderr, "[FAIL] obs_live_consumer init_gpu_only failed\n");
        return 1;
    }
    const uint64_t discrete_luid = probe_gpu.adapter_luid();

    ComPtr<IDXGIFactory1> fac1;
    (void)::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(fac1.GetAddressOf()));
    ComPtr<IDXGIAdapter1> match_adp;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> cand;
        if (fac1->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        cand->GetDesc1(&d);
        const uint64_t cluid = (uint64_t(uint32_t(d.AdapterLuid.HighPart)) << 32u) | uint64_t(d.AdapterLuid.LowPart);
        if (cluid == discrete_luid) { match_adp = cand; break; }
    }
    ComPtr<ID3D11Device> obs_dev;
    ComPtr<ID3D11DeviceContext> obs_ctx;
    const D3D_FEATURE_LEVEL fl11 = D3D_FEATURE_LEVEL_11_0;
    D3D_FEATURE_LEVEL got_fl{};
    (void)::D3D11CreateDevice(match_adp.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                              D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl11, 1u, D3D11_SDK_VERSION,
                              &obs_dev, &got_fl, &obs_ctx);

    UllcD3d11ReceiverEngine obs_host{};
    UllcD3d11ReceiverConfig ocfg{};
    ocfg.listen_port       = port;
    ocfg.stream_id         = sid;
    ocfg.width             = W;
    ocfg.visible_height    = VH;
    ocfg.obs_required_luid = discrete_luid;
    ocfg.is_obs_host       = true;
    if (!obs_host.start(ocfg)) {
        std::fprintf(stderr, "[FAIL] obs_live_consumer start() failed\n");
        return 1;
    }

    // Start in Preview (1) for first 6 seconds, then cut live to Program ON AIR (2 -> 0 us TDMA hold)!
    obs_host.set_obs_tally_state(1u);
    uint64_t last_seq = 0ull, acquired_frames = 0ull, opened_kmt_ok = 0ull, last_kmt = 0ull;
    std::array<uint64_t, 3> cached_kmt{0ull, 0ull, 0ull};
    std::array<ComPtr<ID3D11Texture2D>, 3> cached_tex{};
    const auto t0 = std::chrono::steady_clock::now();
    bool switched_on_air = false;
    while (true) {
        const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el_s >= double(run_seconds)) break;
        if (!switched_on_air && el_s >= 6.0) {
            obs_host.set_obs_tally_state(2u);
            switched_on_air = true;
        }
        UllcSharedGpuSlot sl{};
        if (obs_host.acquire_latest_shared_frame(last_seq, sl) && sl.dxgi_shared_handle != 0ull) {
            last_seq = sl.frame_seq;
            ++acquired_frames;
            last_kmt = sl.dxgi_shared_handle;
            const size_t ring_idx = sl.frame_seq % 3u;
            if (obs_dev && cached_kmt[ring_idx] != sl.dxgi_shared_handle) {
                ComPtr<ID3D11Texture2D> shared_tex;
                if (SUCCEEDED(obs_dev->OpenSharedResource(
                        reinterpret_cast<HANDLE>(static_cast<uintptr_t>(sl.dxgi_shared_handle)),
                        __uuidof(ID3D11Texture2D),
                        reinterpret_cast<void**>(shared_tex.GetAddressOf()))) && shared_tex) {
                    cached_kmt[ring_idx] = sl.dxgi_shared_handle;
                    cached_tex[ring_idx] = shared_tex;
                    ++opened_kmt_ok;
                }
            }
        }
        ::Sleep(4);
    }
    const auto st = obs_host.stats();
    obs_host.stop();
    std::printf("OBS_LIVE_CONSUMER role=%s luid=0x%llX acquired_frames=%llu last_seq=%llu kmt_opens=%llu last_kmt=0x%llX rx_pkts=%llu\n",
                st.is_primary ? "PRIMARY" : "SECONDARY-SHM",
                static_cast<unsigned long long>(discrete_luid),
                static_cast<unsigned long long>(acquired_frames),
                static_cast<unsigned long long>(last_seq),
                static_cast<unsigned long long>(opened_kmt_ok),
                static_cast<unsigned long long>(last_kmt),
                static_cast<unsigned long long>(st.rx_packets));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--child-primary") == 0 && i + 2 < argc) {
            const auto port = static_cast<uint16_t>(std::atoi(argv[i + 1]));
            const auto sid  = static_cast<uint16_t>(std::atoi(argv[i + 2]));
            return run_child_primary_mode(port, sid);
        }
        if (std::strcmp(argv[i], "--coexist-monitor") == 0 && i + 1 < argc) {
            return run_coexist_monitor_mode(argv[i + 1]);
        }
        if (std::strcmp(argv[i], "--obs-live-consumer") == 0 && i + 3 < argc) {
            const auto port = static_cast<uint16_t>(std::atoi(argv[i + 1]));
            const auto sid  = static_cast<uint16_t>(std::atoi(argv[i + 2]));
            const int  secs = std::atoi(argv[i + 3]);
            return run_obs_live_consumer_mode(port, sid, secs);
        }
    }

    constexpr int W = 1920, H = 1088, VH = 1080;
    constexpr int SB_COLS = W / 32, SB_ROWS = H / 16, TOTAL_SB = SB_COLS * SB_ROWS;

    UllcD3d11ReceiverEngine rx{};
    if (!rx.init_gpu_only(W, VH, 0ull)) {
        std::fprintf(stderr, "[FAIL] init_gpu_only failed!\n");
        return 1;
    }
    std::printf("[Gate M5.1] Selected High-Performance GPU: %s (AdapterLuid=0x%016llX)\n",
                rx.adapter_description().c_str(),
                static_cast<unsigned long long>(rx.adapter_luid()));

    // Seed Slot 0 (`S_anchor`) with rich high-frequency textured pattern on BOTH CPU and RX 570 VRAM
    std::array<std::vector<uint8_t>, 5> cpu_y, cpu_cb, cpu_cr;
    for (size_t s = 0; s < 5u; ++s) {
        cpu_y[s].assign(size_t(W * H), 128u);
        cpu_cb[s].assign(size_t((W / 2) * (H / 2)), 128u);
        cpu_cr[s].assign(size_t((W / 2) * (H / 2)), 128u);
    }
    uint32_t rng = 0x243F6A88u;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u;
        return rng;
    };
    for (size_t i = 0; i < cpu_y[0].size(); ++i)  cpu_y[0][i]  = static_cast<uint8_t>(20u + (next_u32() % 215u));
    for (size_t i = 0; i < cpu_cb[0].size(); ++i) cpu_cb[0][i] = static_cast<uint8_t>(40u + (next_u32() % 175u));
    for (size_t i = 0; i < cpu_cr[0].size(); ++i) cpu_cr[0][i] = static_cast<uint8_t>(40u + (next_u32() % 175u));

    if (!rx.upload_seed_slot_yuv(0u, cpu_y[0].data(), cpu_cb[0].data(), cpu_cr[0].data())) {
        std::fprintf(stderr, "[FAIL] upload_seed_slot_yuv failed!\n");
        return 1;
    }

    // ==========================================================================
    // 1) T25 Silicon Bit-Exactness Gate: 20 Closed-Loop 1080p Frames on RX 570
    //    Includes T17 +-48px (`+-192 qpel`) counter-shear, Intra wave, Dirty SBs,
    //    and `ref_excludes_l2 = 0/1`!
    // ==========================================================================
    ReferenceSlotBank bank(W, H);
    std::vector<QuantizedSuperblock> frame_sbs(TOTAL_SB);
    uint64_t final_gpu_fnv = 0ull, final_cpu_fnv = 0ull;
    int max_diff_all = 0;

    for (int f = 0; f < 20; ++f) {
        const uint32_t cur_slot   = (f % 8 == 7) ? 0u : uint32_t((f % 4) + 1);
        const uint32_t prev_slot  = (f == 0) ? 0u : ((f - 1) % 8 == 7 ? 0u : uint32_t(((f - 1) % 4) + 1));
        const uint16_t delta_q4   = static_cast<uint16_t>(96u + (f * 11) % 112);
        const int      eff_y      = ((f * 3) % SB_ROWS) * 16;
        const bool     ref_excl   = (f >= 10);
        const bool     gmc_id     = (f % 3 != 0);

        for (int sby = 0; sby < SB_ROWS; ++sby) {
            for (int sbx = 0; sbx < SB_COLS; ++sbx) {
                const int idx = sby * SB_COLS + sbx;
                QuantizedSuperblock& qsb = frame_sbs[size_t(idx)];
                qsb = QuantizedSuperblock{};

                const bool is_dirty = (f % 5 == 2) && (sbx == 17 && sby == 12);
                bank.set_state_direct(int(cur_slot), idx, is_dirty ? SuperblockCleanState::Dirty : SuperblockCleanState::CleanConfirmed);
                if (is_dirty) continue;

                qsb.is_intra = (sby * 16 == eff_y) ? 1u : 0u;
                qsb.ref_slot = qsb.is_intra ? 0u : static_cast<uint8_t>((sbx % 5 == 0) ? 0u : prev_slot);
                if (!qsb.is_intra) {
                    if (sby >= 20 && sby < 26) {
                        // Exact T17 head-on +-48 px (`+192` vs `-192` qpel!) counter-shear!
                        const int16_t sh = (sby < 23) ? int16_t(192) : int16_t(-192);
                        qsb.mv_diff_qpel[0] = sh; qsb.mv_diff_qpel[1] = int16_t((sbx & 1) ? 3 : -3);
                        qsb.mv_diff_qpel[2] = sh; qsb.mv_diff_qpel[3] = int16_t((sbx & 1) ? -2 : 5);
                    } else if ((next_u32() & 3u) != 0u) {
                        qsb.mv_diff_qpel[0] = static_cast<int16_t>(int(next_u32() % 65u) - 32);
                        qsb.mv_diff_qpel[1] = static_cast<int16_t>(int(next_u32() % 49u) - 24);
                        qsb.mv_diff_qpel[2] = static_cast<int16_t>(int(next_u32() % 65u) - 32);
                        qsb.mv_diff_qpel[3] = static_cast<int16_t>(int(next_u32() % 49u) - 24);
                    }
                }

                for (int k = 0; k < 768; ++k) {
                    const uint32_t r = next_u32();
                    if ((r & 7u) == 0u) {
                        qsb.q[k] = static_cast<int16_t>(int(r % 31u) - 15);
                    }
                }
            }
        }

        double gpu_us = 0.0;
        uint64_t sh_handle = 0ull;
        if (!rx.reconstruct_frame_gpu(frame_sbs, &bank, cur_slot, prev_slot, delta_q4,
                                      kDefaultBatchHeightPx, eff_y, ref_excl, gmc_id, false,
                                      gpu_us, sh_handle)) {
            std::fprintf(stderr, "[FAIL] reconstruct_frame_gpu failed on frame %d!\n", f);
            return 1;
        }

        reconstruct_frame_cpu_normative(W, H, frame_sbs, bank, cur_slot, prev_slot, delta_q4,
                                        kDefaultBatchHeightPx, eff_y, ref_excl, gmc_id,
                                        cpu_y, cpu_cb, cpu_cr);

        std::vector<uint8_t> gpu_y, gpu_cb, gpu_cr;
        if (!rx.readback_slot_yuv(cur_slot, gpu_y, gpu_cb, gpu_cr)) {
            std::fprintf(stderr, "[FAIL] readback_slot_yuv failed!\n");
            return 1;
        }

        for (size_t i = 0; i < gpu_y.size(); ++i) {
            max_diff_all = std::max(max_diff_all, std::abs(int(gpu_y[i]) - int(cpu_y[cur_slot][i])));
        }
        for (size_t i = 0; i < gpu_cb.size(); ++i) {
            max_diff_all = std::max(max_diff_all, std::abs(int(gpu_cb[i]) - int(cpu_cb[cur_slot][i])));
            max_diff_all = std::max(max_diff_all, std::abs(int(gpu_cr[i]) - int(cpu_cr[cur_slot][i])));
        }

        final_gpu_fnv = ReferenceSlotBank::fnv1a_hash64(gpu_y)
                      ^ ReferenceSlotBank::fnv1a_hash64(gpu_cb)
                      ^ ReferenceSlotBank::fnv1a_hash64(gpu_cr);
        final_cpu_fnv = ReferenceSlotBank::fnv1a_hash64(cpu_y[cur_slot])
                      ^ ReferenceSlotBank::fnv1a_hash64(cpu_cb[cur_slot])
                      ^ ReferenceSlotBank::fnv1a_hash64(cpu_cr[cur_slot]);

        if (max_diff_all != 0 || final_gpu_fnv != final_cpu_fnv) {
            std::fprintf(stderr, "[FAIL] Frame %d mismatch: max_abs_diff=%d LSB, GPU_FNV=0x%016llX vs CPU_FNV=0x%016llX\n",
                         f, max_diff_all,
                         static_cast<unsigned long long>(final_gpu_fnv),
                         static_cast<unsigned long long>(final_cpu_fnv));
            return 1;
        }
    }
    std::printf("[PASS] T25-Silicon: 20 Closed-Loop 1080p Frames (T17 +-48px + Wave + Dirty + ref_excl_l2=0/1) -> max_abs_diff=%d LSB, FNV1a=0x%016llX (GPU==CPU EXACT!)\n",
                max_diff_all, static_cast<unsigned long long>(final_gpu_fnv));

    // ==========================================================================
    // 2) Benchmark 3-Dispatch HLSL CS 5.0 Latency on RX 570 & Verify Cross-Device DXGI OpenSharedResource
    // ==========================================================================
    std::vector<double> gpu_times_us;
    uint64_t last_shared_handle = 0ull;
    for (int it = 0; it < 120; ++it) {
        double gus = 0.0;
        (void)rx.reconstruct_frame_gpu(frame_sbs, &bank, 1u, 0u, 128u,
                                       kDefaultBatchHeightPx, 160, false, true, false,
                                       gus, last_shared_handle);
        if (it >= 20 && gus > 0.0) gpu_times_us.push_back(gus);
    }

    // Open `last_shared_handle` (`D3D11_RESOURCE_MISC_SHARED` 32-bit KMT handle) on a SECOND independent ID3D11Device
    // matching `rx.adapter_luid()` — exact path used by `obs-lanvid` (`gs_texture_open_shared`) & `LanVid Monitor`!
    ComPtr<IDXGIFactory1> fac1;
    (void)::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(fac1.GetAddressOf()));
    ComPtr<IDXGIAdapter1> match_adp;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> cand;
        if (fac1->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        cand->GetDesc1(&d);
        const uint64_t cluid = (uint64_t(uint32_t(d.AdapterLuid.HighPart)) << 32u) | uint64_t(d.AdapterLuid.LowPart);
        if (cluid == rx.adapter_luid()) { match_adp = cand; break; }
    }
    ComPtr<ID3D11Device> consumer_dev;
    ComPtr<ID3D11DeviceContext> consumer_ctx;
    const D3D_FEATURE_LEVEL fl11 = D3D_FEATURE_LEVEL_11_0;
    D3D_FEATURE_LEVEL got_fl{};
    if (FAILED(::D3D11CreateDevice(match_adp.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                                   D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl11, 1u, D3D11_SDK_VERSION,
                                   &consumer_dev, &got_fl, &consumer_ctx))) {
        std::fprintf(stderr, "[FAIL] Secondary consumer D3D11CreateDevice failed!\n");
        return 1;
    }
    ComPtr<ID3D11Texture2D> opened_shared_tex;
    const HRESULT hr_open = consumer_dev->OpenSharedResource(
        reinterpret_cast<HANDLE>(static_cast<uintptr_t>(last_shared_handle)),
        __uuidof(ID3D11Texture2D),
        reinterpret_cast<void**>(opened_shared_tex.GetAddressOf()));
    if (FAILED(hr_open) || !opened_shared_tex) {
        std::fprintf(stderr, "[FAIL] OpenSharedResource(KMT=0x%llX) failed: hr=0x%08X\n",
                     static_cast<unsigned long long>(last_shared_handle), unsigned(hr_open));
        return 1;
    }
    D3D11_TEXTURE2D_DESC otd{};
    opened_shared_tex->GetDesc(&otd);
    std::printf("[PASS] HLSL-CS5.0 1080p Timing (%s): P50=%.1f us, P95=%.1f us, P99=%.1f us | Cross-Device KMT SharedTex=0x%llX (%ux%u fmt=%u)\n",
                rx.adapter_description().c_str(),
                pct(gpu_times_us, 50.0), pct(gpu_times_us, 95.0), pct(gpu_times_us, 99.0),
                static_cast<unsigned long long>(last_shared_handle),
                otd.Width, otd.Height, unsigned(otd.Format));

    // ==========================================================================
    // 3) Live Multi-Process Primary Kill-Failover Gate (`<= 25 ms`, `0` crashes)
    // ==========================================================================
    constexpr uint16_t kTestPort = 51377u;
    constexpr uint16_t kTestSid  = 91u;

    char exe_path[MAX_PATH]{};
    ::GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
    char cmd_line[512]{};
    std::snprintf(cmd_line, sizeof(cmd_line), "\"%s\" --child-primary %u %u", exe_path, unsigned(kTestPort), unsigned(kTestSid));

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!::CreateProcessA(nullptr, cmd_line, nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "[FAIL] Failed to spawn child Primary process!\n");
        return 1;
    }

    ::Sleep(250); // Let child Primary bind UDP `:51377` and claim `Local\LanVidUllcOwner_91_m5kill`

    UllcD3d11ReceiverEngine secondary_rx{};
    UllcD3d11ReceiverConfig scfg{};
    scfg.listen_port    = kTestPort;
    scfg.stream_id      = kTestSid;
    scfg.width          = W;
    scfg.visible_height = VH;
    scfg.shm_tag_suffix = "m5kill";
    if (!secondary_rx.start(scfg)) {
        ::TerminateProcess(pi.hProcess, 9);
        std::fprintf(stderr, "[FAIL] Secondary start() failed!\n");
        return 1;
    }

    // Launch live 60 fps ULLC ALF + EW-RLC transmitter thread into `127.0.0.1:51377`
    std::atomic<bool> stop_tx{false};
    std::thread live_tx([&]() {
        ConnectedDscpTransport tx{};
        (void)tx.open_connected("127.0.0.1", kTestPort);
        EwRlcEncoder fec_enc{};
        std::vector<AlfPacket> pkts;
        std::vector<EwRlcRepairPacket> reps;
        uint32_t fid = 1u;
        while (!stop_tx.load(std::memory_order_acquire)) {
            for (uint8_t b = 0u; b < 8u; ++b) {
                const uint16_t sb0 = static_cast<uint16_t>(b * 540u);
                const uint16_t cnt = (b == 7u) ? 300u : 540u;
                pkts.clear();
                encode_batch_rans4_alf({&frame_sbs[sb0], cnt}, fid, b, sb0, 128u, 160, 0u, 8u, pkts);
                fec_enc.encode_batch(pkts, fid, kTestSid, b, b == 7u, reps);
                for (const auto& p : pkts) (void)tx.send_one(p.bytes.data(), p.size, 32u);
                for (const auto& r : reps) (void)tx.send_one(r.bytes.data(), r.size, 32u);
            }
            ++fid;
            ::Sleep(8); // ~120 fps fast stream so takeover latency is measured with sub-8ms precision
        }
    });

    // Wait until Secondary sees >= 5 frames published into SHM by the child Primary process
    UllcSharedGpuSlot slot_before{};
    const uint64_t wait_deadline = mono_ns() + 3'000'000'000ULL;
    while (mono_ns() < wait_deadline) {
        if (secondary_rx.acquire_latest_shared_frame(0ull, slot_before) && slot_before.protocol_frame_id >= 4u) {
            break;
        }
        ::Sleep(2);
    }
    if (slot_before.frame_seq == 0ull || secondary_rx.stats().is_primary) {
        stop_tx.store(true);
        live_tx.join();
        ::TerminateProcess(pi.hProcess, 9);
        std::fprintf(stderr, "[FAIL] Child Primary did not publish frames or Secondary wrongly claimed Primary!\n");
        return 1;
    }

    // FORCIBLY KILL Primary OS process (`kill -9` equivalent) mid-stream and measure Secondary takeover latency!
    const uint64_t seq_at_kill = slot_before.frame_seq;
    const uint64_t t_kill_ns   = mono_ns();
    (void)::TerminateProcess(pi.hProcess, 9);
    (void)::WaitForSingleObject(pi.hProcess, 100);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    double socket_takeover_ms = -1.0;
    double first_new_frame_ms = -1.0;
    while ((mono_ns() - t_kill_ns) < 500'000'000ULL) {
        const auto st = secondary_rx.stats();
        if (st.is_primary && socket_takeover_ms < 0.0) {
            socket_takeover_ms = static_cast<double>(mono_ns() - t_kill_ns) * 1e-6;
        }
        UllcSharedGpuSlot slot_after{};
        if (st.is_primary && st.frames_reconstructed >= 1ull &&
            secondary_rx.acquire_latest_shared_frame(seq_at_kill, slot_after)) {
            first_new_frame_ms = static_cast<double>(mono_ns() - t_kill_ns) * 1e-6;
            break;
        }
        ::SwitchToThread();
    }

    stop_tx.store(true);
    live_tx.join();
    const auto final_st = secondary_rx.stats();
    secondary_rx.stop();

    if (socket_takeover_ms < 0.0 || socket_takeover_ms > 25.0 || final_st.takeover_events == 0u) {
        std::fprintf(stderr, "[FAIL] Primary kill failover exceeded 25 ms (sock_takeover=%.2f ms, events=%u)!\n",
                     socket_takeover_ms, final_st.takeover_events);
        return 1;
    }

    std::printf("[PASS] Kill-Failover Gate: Primary `TerminateProcess` -> Secondary WAIT_ABANDONED Socket Takeover=%.2f ms (<= 25 ms!), First Reconstructed GPU Frame=%.2f ms, Crashes=0\n",
                socket_takeover_ms, first_new_frame_ms);
    return 0;
}

#else
int main() { return 0; }
#endif
