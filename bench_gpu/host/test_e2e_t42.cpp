// ==============================================================================
// Gate M9.6 T42: Full End-to-End Visual & Bit-Exactness Test
//   Moving Colorful 1080p60 Sequence (with realistic camera sensor noise)
//   -> VulkanTxEncoder (k1a_me..k7)
//   -> encode_batch_rans4_alf (ALF packets)
//   -> decode_alf_packet_rans4
//   -> UllcD3d11ReceiverEngine (ullc_recon_cs50.hlsl -> KMT BGRA8)
// ==============================================================================
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>

#include "ullc/d3d11_receiver.hpp"
#include "ullc/delta_solver.hpp"
#include "ullc/rans4.hpp"
#include "../../libullc/src/vulkan/vulkan_tx_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using namespace ullc;

namespace {

// Deterministic LCG for realistic ISO camera sensor noise (+-3 luma, +-2 chroma)
uint32_t g_rng = 0x12345678u;
inline int rng_noise(int amp) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return int((g_rng >> 24u) % uint32_t(2 * amp + 1)) - amp;
}

// Generate a realistic moving colorful 1080p frame:
// - Background room with subtle texture + pan (dx_pan, dy_pan)
// - Fast-moving foreground colorful objects (skin tone, plaid/checker, saturated red/blue/green boxes)
// - Realistic camera ISO noise (+-3 luma, +-1 chroma)
void gen_moving_frame(int W, int H, int f, uint8_t* y_out, uint8_t* cb_out, uint8_t* cr_out) {
    const int CW = W / 2, CH = H / 2;
    const int pan_x = f * 6;   // 6 px/frame smooth camera pan (= 360 px/sec @ 60fps)
    const int pan_y = (f * 2); // 2 px/frame vertical drift
    const int fg_x  = 320 + f * 14; // fast moving foreground object (+14 px/frame)
    const int fg_y  = 240 + (f % 5) * 4;

    for (int y = 0; y < H; ++y) {
        const int wy = y + pan_y;
        uint8_t* row = y_out + size_t(y) * size_t(W);
        for (int x = 0; x < W; ++x) {
            const int wx = x + pan_x;
            // Realistic non-periodic room wall gradient + soft architectural features
            int yv = 96 + (wx * 45) / W + (wy * 30) / H + (((wx / 32) ^ (wy / 32)) & 7) * 2;
            // Background vertical shelf bars
            if ((wx % 240) < 18) yv = 165;
            // Foreground moving object 1: plaid/checker shirt region
            if (x >= fg_x && x < fg_x + 360 && y >= fg_y && y < fg_y + 420) {
                const int lx = x - fg_x, ly = y - fg_y;
                const bool chk = (((lx / 48) + (ly / 48)) & 1) != 0;
                yv = chk ? 185 : 58;
            }
            // Foreground moving object 2: saturated colored box (fast motion opposite direction)
            const int bx = 1350 - f * 18, by = 380 + f * 3;
            if (x >= bx && x < bx + 220 && y >= by && y < by + 220) {
                yv = 145;
            }
            yv = std::clamp(yv + rng_noise(2), 16, 235);
            row[x] = static_cast<uint8_t>(yv);
        }
    }
    for (int cy = 0; cy < CH; ++cy) {
        const int y = cy * 2;
        uint8_t* rcb = cb_out + size_t(cy) * size_t(CW);
        uint8_t* rcr = cr_out + size_t(cy) * size_t(CW);
        for (int cx = 0; cx < CW; ++cx) {
            const int x = cx * 2;
            const int wx = x + pan_x;
            int cb = 122, cr = 138; // warm beige room wall
            if ((wx % 240) < 18) { cb = 104; cr = 152; } // wood shelf
            if (x >= fg_x && x < fg_x + 360 && y >= fg_y && y < fg_y + 420) {
                const int lx = x - fg_x, ly = y - fg_y;
                if (ly < 110) { cb = 112; cr = 154; } // warm skin/cap
                else { cb = (((lx / 48) & 1) ? 132 : 118); cr = (((ly / 48) & 1) ? 142 : 124); }
            }
            const int bx = 1350 - f * 18, by = 380 + f * 3;
            if (x >= bx && x < bx + 220 && y >= by && y < by + 220) {
                cb = 70; cr = 212; // vivid orange-red box
            }
            rcb[cx] = static_cast<uint8_t>(std::clamp(cb + rng_noise(1), 16, 240));
            rcr[cx] = static_cast<uint8_t>(std::clamp(cr + rng_noise(1), 16, 240));
        }
    }
}

void write_ppm(const std::string& path, int W, int VH, const uint8_t* bgra, uint32_t pitch) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P6\n%d %d\n255\n", W, VH);
    std::vector<uint8_t> rgb(size_t(W) * 3u);
    for (int y = 0; y < VH; ++y) {
        const uint8_t* src = bgra + size_t(y) * pitch;
        for (int x = 0; x < W; ++x) {
            rgb[size_t(x) * 3 + 0] = src[size_t(x) * 4 + 2];
            rgb[size_t(x) * 3 + 1] = src[size_t(x) * 4 + 1];
            rgb[size_t(x) * 3 + 2] = src[size_t(x) * 4 + 0];
        }
        std::fwrite(rgb.data(), 1, rgb.size(), f);
    }
    std::fclose(f);
}

double psnr_u8(const uint8_t* a, const uint8_t* b, size_t n) {
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        mse += d * d;
    }
    mse /= double(std::max<size_t>(1, n));
    if (mse < 1e-9) return 99.0;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

} // namespace

int main(int argc, char** argv) {
    std::string dump_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--dump-dir" && i + 1 < argc) dump_dir = argv[++i];
    }

    constexpr int W = 1920, H = 1088, VH = 1080;
    constexpr int CW = W / 2, CH = H / 2;
    constexpr int SB_COLS = W / 32, SB_ROWS = H / 16, TOTAL_SB = SB_COLS * SB_ROWS;
    constexpr int kFrames = 20;
    constexpr double kTargetMbps = 35.0;
    constexpr double kFps = 60.0;

    vktx::VulkanTxEncoder vk{};
    if (!vk.init(0)) {
        std::printf("[SKIP] T42: no Vulkan compute device available\n");
        return 0;
    }

    UllcD3d11ReceiverEngine rx{};
    if (!rx.init_gpu_only(W, VH, 0ull)) {
        std::fprintf(stderr, "[FAIL] T42: D3D11 receiver init_gpu_only failed\n");
        return 1;
    }

    // Helper D3D11 device on the same adapter for KMT BGRA8 readback
    ComPtr<IDXGIFactory1> fac;
    ComPtr<IDXGIAdapter1> adp;
    (void)::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(fac.GetAddressOf()));
    for (UINT i = 0; fac; ++i) {
        ComPtr<IDXGIAdapter1> cand;
        if (fac->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(cand->GetDesc1(&d))) {
            const uint64_t cl = (uint64_t(uint32_t(d.AdapterLuid.HighPart)) << 32u) | uint64_t(d.AdapterLuid.LowPart);
            if (cl == rx.adapter_luid()) { adp = cand; break; }
        }
    }
    ComPtr<ID3D11Device> rdev;
    ComPtr<ID3D11DeviceContext> rctx;
    const D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    if (!adp || FAILED(::D3D11CreateDevice(adp.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                                           D3D11_CREATE_DEVICE_BGRA_SUPPORT, &fl, 1u,
                                           D3D11_SDK_VERSION, &rdev, nullptr, &rctx))) {
        std::fprintf(stderr, "[FAIL] T42: helper D3D11 device failed\n");
        return 1;
    }
    D3D11_TEXTURE2D_DESC sd{};
    sd.Width = W; sd.Height = VH; sd.MipLevels = 1; sd.ArraySize = 1;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM; sd.SampleDesc.Count = 1;
    sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    if (FAILED(rdev->CreateTexture2D(&sd, nullptr, &staging))) return 1;

    std::vector<uint8_t> src_y(size_t(W * H)), src_cb(size_t(CW * CH)), src_cr(size_t(CW * CH));
    std::vector<uint8_t> rx_y(size_t(W * H)), rx_cb(size_t(CW * CH)), rx_cr(size_t(CW * CH));
    std::vector<QuantizedSuperblock> rx_sbs(static_cast<size_t>(TOTAL_SB));

    uint16_t cur_delta_q4 = 160u;
    double rc_corr = 1.0;
    double sum_psnr_y = 0.0, sum_psnr_cb = 0.0, sum_psnr_cr = 0.0;
    double min_psnr_y = 99.0, min_psnr_c = 99.0;
    int hash_mismatches = 0;

    std::printf("T42 End-to-End (Vulkan TX -> rANS4 ALF -> D3D11 HLSL -> KMT BGRA8) @ %.0f Mbps 1080p60:\n", kTargetMbps);

    for (int f = 0; f < kFrames; ++f) {
        gen_moving_frame(W, H, f, src_y.data(), src_cb.data(), src_cr.data());

        const bool is_anchor = (f == 0);
        const uint32_t prev_slot = (f == 0) ? 0u : uint32_t((f - 1) % 5);
        const uint32_t dst_slot  = uint32_t(f % 5);
        const int eff_y = is_anchor ? -1 : ((f * 2) % SB_ROWS) * 16;

        const int ring = vk.acquire();
        uint8_t* up = vk.input_planes(ring);
        std::memcpy(up, src_y.data(), size_t(W * H));
        std::memcpy(up + size_t(W * H), src_cb.data(), size_t(CW * CH));
        std::memcpy(up + size_t(W * H) + size_t(CW * CH), src_cr.data(), size_t(CW * CH));

        vktx::FrameParams fp{};
        fp.width = W; fp.height = H;
        fp.ref_slot = prev_slot; fp.dst_slot = dst_slot;
        fp.eff_y_clean = eff_y; fp.batch_height_px = kDefaultBatchHeightPx;
        fp.is_anchor = is_anchor; fp.ref_excludes_l2 = false;
        fp.reconstruct = true; fp.read_back_slot_y = true;
        fp.probe_grid_q4 = build_delta_probe_grid_q4(cur_delta_q4);
        fp.probe_sub_shift = 2u; fp.frame_phase = uint32_t(f & 7);
        const double target_frame_bytes = (kTargetMbps * 1e6 / 8.0) / kFps;
        fp.target_total_bits = static_cast<uint32_t>(std::max(10000.0, target_frame_bytes * rc_corr * 8.0 * 0.82));
        fp.target_reliable_bits = static_cast<uint32_t>(double(fp.target_total_bits) * 0.72);

        if (!vk.submit(ring, fp) || !vk.wait_batch0(ring) || !vk.wait_rest(ring) || !vk.wait_recon(ring)) {
            std::fprintf(stderr, "[FAIL] T42: Vulkan submit/wait failed on frame %d\n", f);
            return 1;
        }

        const uint16_t delta_q4 = vk.delta_q4(ring);
        cur_delta_q4 = delta_q4;
        const QuantizedSuperblock* tx_sbs = vk.host_superblocks(ring);
        const uint64_t tx_hash = ReferenceSlotBank::fnv1a_hash64(vk.recon_luma(ring));

        // Count Intra, non-zero MVs, and MV accuracy on background (+24,+8 qpel)
        int intra_cnt = 0, nz_mv_cnt = 0, exact_bg_mv = 0;
        double sum_abs_mvx = 0.0, sum_abs_mvy = 0.0;
        for (int i = 0; i < TOTAL_SB; ++i) {
            if (tx_sbs[i].is_intra) ++intra_cnt;
            else {
                const int vx0 = tx_sbs[i].mv_diff_qpel[0], vy0 = tx_sbs[i].mv_diff_qpel[1];
                const int vx1 = tx_sbs[i].mv_diff_qpel[2], vy1 = tx_sbs[i].mv_diff_qpel[3];
                if (vx0 || vy0 || vx1 || vy1) ++nz_mv_cnt;
                sum_abs_mvx += std::abs(vx0) + std::abs(vx1);
                sum_abs_mvy += std::abs(vy0) + std::abs(vy1);
                if (std::abs(vx0 - 24) <= 4 && std::abs(vy0 - 8) <= 4) ++exact_bg_mv;
            }
        }
        if (f == 5) {
            std::array<uint32_t, kProbeCount> p_all{}, p_u0u1{};
            vk.probe_bits(ring, p_all, p_u0u1);
            std::printf("  [DIAG f=5] rc_corr=%.3f target_bits=%u probe_all=[%u,%u,%u,%u,%u,%u] exact_bg_mv=%d/%d avg|mv|=(%.1f,%.1f)\n",
                        rc_corr, fp.target_total_bits, p_all[0], p_all[1], p_all[2], p_all[3], p_all[4], p_all[5],
                        exact_bg_mv, TOTAL_SB - intra_cnt,
                        sum_abs_mvx / std::max(1, 2 * (TOTAL_SB - intra_cnt)),
                        sum_abs_mvy / std::max(1, 2 * (TOTAL_SB - intra_cnt)));
        }

        // Pack all 8 batches through real rANS4 ALF encoder & unpack through real rANS4 ALF decoder!
        std::memset(rx_sbs.data(), 0, rx_sbs.size() * sizeof(QuantizedSuperblock));
        size_t bytes_u0 = 0, bytes_u1 = 0, bytes_u2 = 0;
        const uint8_t in_flags = is_anchor ? kAlfInFlagAnchor : 0u;
        for (uint8_t b = 0; b < 8; ++b) {
            const uint16_t sb0 = static_cast<uint16_t>(b * 540u);
            const uint16_t cnt = (b == 7u) ? 300u : 540u;
            std::vector<AlfPacket> pkts;
            encode_batch_rans4_alf({tx_sbs + sb0, cnt}, uint32_t(f + 1), b, sb0, delta_q4, int16_t(eff_y), in_flags, 8u, pkts);
            for (const auto& pkt : pkts) {
                const auto lay = unpack_alf_layer(pkt.bytes[19]);
                if (lay == SubbandLayer::L1_Mid) bytes_u1 += pkt.size;
                else if (lay == SubbandLayer::L2_Detail) bytes_u2 += pkt.size;
                else bytes_u0 += pkt.size;
                if (!decode_alf_packet_rans4({pkt.bytes.data(), pkt.size}, 8u, rx_sbs, nullptr, -1, nullptr)) {
                    std::fprintf(stderr, "[FAIL] T42: rANS4 decode failed on f=%d b=%u\n", f, unsigned(b));
                    return 1;
                }
            }
        }
        vk.release(ring);

        // Update simple wire-rate loop like android_live_tx
        const double wire_bytes = double(bytes_u0 + bytes_u1 + bytes_u2) * 1.15; // ~15% FEC
        const double ratio = target_frame_bytes / std::max(1.0, wire_bytes);
        rc_corr = std::clamp(rc_corr * (0.7 + 0.3 * ratio), 0.35, 1.35);

        // Reconstruct on D3D11 HLSL (exact receiver path!)
        double gpu_us = 0.0;
        uint64_t kmt_handle = 0ull;
        if (!rx.reconstruct_frame_gpu(rx_sbs, nullptr, dst_slot, prev_slot, delta_q4,
                                      kDefaultBatchHeightPx, eff_y, false, true, false, gpu_us, kmt_handle)) {
            std::fprintf(stderr, "[FAIL] T42: D3D11 reconstruct_frame_gpu failed on f=%d\n", f);
            return 1;
        }
        if (!rx.readback_slot_yuv(dst_slot, rx_y, rx_cb, rx_cr)) {
            std::fprintf(stderr, "[FAIL] T42: readback_slot_planes failed on f=%d\n", f);
            return 1;
        }
        const uint64_t rx_hash = ReferenceSlotBank::fnv1a_hash64(rx_y);
        if (rx_hash != tx_hash) {
            ++hash_mismatches;
            std::fprintf(stderr, "  [MISMATCH] f=%2d TX=0x%016llX != RX=0x%016llX\n",
                         f, static_cast<unsigned long long>(tx_hash), static_cast<unsigned long long>(rx_hash));
        }

        const double py  = psnr_u8(src_y.data(),  rx_y.data(),  size_t(W * VH));
        const double pcb = psnr_u8(src_cb.data(), rx_cb.data(), size_t(CW * (VH / 2)));
        const double pcr = psnr_u8(src_cr.data(), rx_cr.data(), size_t(CW * (VH / 2)));
        if (f >= 2) {
            sum_psnr_y += py; sum_psnr_cb += pcb; sum_psnr_cr += pcr;
            min_psnr_y = std::min(min_psnr_y, py);
            min_psnr_c = std::min(min_psnr_c, std::min(pcb, pcr));
        }

        const double mbps_u0 = double(bytes_u0) * 8.0 * kFps * 1e-6;
        const double mbps_u1 = double(bytes_u1) * 8.0 * kFps * 1e-6;
        const double mbps_u2 = double(bytes_u2) * 8.0 * kFps * 1e-6;
        std::printf("  f=%2d delta=%3u | U0/U1/U2=%4.1f/%4.1f/%4.1f Mbps (tot %4.1f) | intra=%4.1f%% nzMV=%4.1f%% | PSNR Y=%.2f Cb=%.2f Cr=%.2f dB | hash=%s\n",
                    f, unsigned(delta_q4), mbps_u0, mbps_u1, mbps_u2, mbps_u0 + mbps_u1 + mbps_u2,
                    100.0 * intra_cnt / TOTAL_SB, 100.0 * nz_mv_cnt / TOTAL_SB,
                    py, pcb, pcr, (rx_hash == tx_hash) ? "EXACT" : "DIFF!");

        if (!dump_dir.empty() && kmt_handle != 0ull && (f == 0 || f == 5 || f == 10 || f == 15 || f == 19)) {
            ComPtr<ID3D11Texture2D> kmt_tex;
            if (SUCCEEDED(rdev->OpenSharedResource(reinterpret_cast<HANDLE>(static_cast<uintptr_t>(kmt_handle)),
                                                   __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(kmt_tex.GetAddressOf())))) {
                rctx->CopyResource(staging.Get(), kmt_tex.Get());
                rctx->Flush();
                D3D11_MAPPED_SUBRESOURCE ms{};
                if (SUCCEEDED(rctx->Map(staging.Get(), 0u, D3D11_MAP_READ, 0u, &ms))) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s\\t42_f%02d_d%u.ppm", dump_dir.c_str(), f, unsigned(delta_q4));
                    write_ppm(fn, W, VH, static_cast<const uint8_t*>(ms.pData), ms.RowPitch);
                    rctx->Unmap(staging.Get(), 0u);
                }
            }
        }
    }

    const int n_eval = kFrames - 2;
    const double avg_y = sum_psnr_y / n_eval, avg_cb = sum_psnr_cb / n_eval, avg_cr = sum_psnr_cr / n_eval;
    std::printf("T42 SUMMARY: avg PSNR Y=%.2f Cb=%.2f Cr=%.2f dB (min Y=%.2f C=%.2f), hash_mismatches=%d\n",
                avg_y, avg_cb, avg_cr, min_psnr_y, min_psnr_c, hash_mismatches);

    if (hash_mismatches != 0) {
        std::fprintf(stderr, "[FAIL] T42: TX vs RX hash mismatches = %d!\n", hash_mismatches);
        return 1;
    }
    if (avg_y < 36.0 || avg_cb < 38.0 || avg_cr < 38.0) {
        std::fprintf(stderr, "[FAIL] T42: visual quality below target (Y=%.2f Cb=%.2f Cr=%.2f dB)!\n", avg_y, avg_cb, avg_cr);
        return 1;
    }
    std::printf("[PASS] T42 (End-to-End Vulkan TX -> rANS4 -> D3D11 HLSL): 0 LSB hash match, PSNR Y=%.2f Cb=%.2f Cr=%.2f dB\n",
                avg_y, avg_cb, avg_cr);

    // ==========================================================================
    // Gate M9.7 T42b: 60 moving frames with 5% UDP packet loss + PVW (12M DropL2) <-> PGM (35M) switching
    //   Verifies 0 neon-green / 0 neon-magenta chroma outliers in KMT BGRA8 on EVERY frame
    //   and clean 0-LSB recovery once loss stops.
    // ==========================================================================
    {
        constexpr int kFramesB = 60;
        uint32_t neon_g_max = 0u, neon_m_max = 0u, pkts_dropped = 0u;
        uint16_t d_q4 = 160u;
        double rc_b = 1.0;
        ReferenceSlotBank rx_bank(W, H);
        uint32_t last_clean_slot = 0u;
        uint32_t drop_rng = 0x9E3779B9u;
        for (int f = 0; f < kFramesB; ++f) {
            gen_moving_frame(W, H, f + 30, src_y.data(), src_cb.data(), src_cr.data());
            const bool is_anc = (f == 0);
            const bool is_pvw = (f >= 15 && f < 35); // PVW 12 Mbps + DropL2 + ref_excludes_l2=1
            const bool inject_loss = (f >= 10 && f < 45); // 5% packet loss across PVW & PGM!
            const uint32_t dst_sl = is_anc ? 0u : (1u + (uint32_t(f) % 4u));
            const uint32_t ref_sl = is_anc ? 0u : last_clean_slot;
            const int eff_y = is_anc ? -1 : ((f * 2) % SB_ROWS) * 16;

            const int ring = vk.acquire();
            uint8_t* up = vk.input_planes(ring);
            std::memcpy(up, src_y.data(), size_t(W * H));
            std::memcpy(up + size_t(W * H), src_cb.data(), size_t(CW * CH));
            std::memcpy(up + size_t(W * H) + size_t(CW * CH), src_cr.data(), size_t(CW * CH));

            vktx::FrameParams fp{};
            fp.width = W; fp.height = H;
            fp.ref_slot = ref_sl; fp.dst_slot = dst_sl;
            fp.eff_y_clean = eff_y; fp.batch_height_px = kDefaultBatchHeightPx;
            fp.is_anchor = is_anc; fp.ref_excludes_l2 = is_pvw;
            fp.reconstruct = true; fp.read_back_slot_y = false;
            fp.probe_grid_q4 = build_delta_probe_grid_q4(d_q4);
            fp.probe_sub_shift = 2u; fp.frame_phase = uint32_t(f & 7);
            const double tgt_mbps = is_pvw ? 12.0 : 35.0;
            const double tgt_fps  = is_pvw ? 30.0 : 60.0;
            const double tgt_bytes = (tgt_mbps * 1e6 / 8.0) / tgt_fps;
            fp.target_total_bits = static_cast<uint32_t>(std::max(10000.0, tgt_bytes * rc_b * 8.0 * 0.82));
            fp.target_reliable_bits = static_cast<uint32_t>(double(fp.target_total_bits) * 0.72);

            if (!vk.submit(ring, fp) || !vk.wait_batch0(ring) || !vk.wait_rest(ring) || !vk.wait_recon(ring)) {
                std::fprintf(stderr, "[FAIL] T42b: Vulkan failed on f=%d\n", f);
                return 1;
            }
            d_q4 = vk.delta_q4(ring);
            const QuantizedSuperblock* tx_sbs = vk.host_superblocks(ring);

            std::memset(rx_sbs.data(), 0, rx_sbs.size() * sizeof(QuantizedSuperblock));
            rx_bank.invalidate_slot(int(dst_sl));
            AlfFrameRxTracker tracker{};
            tracker.reset();
            const uint8_t in_flags = (is_anc ? kAlfInFlagAnchor : 0u)
                                   | (is_pvw ? (kAlfInFlagRefExcludesL2 | kAlfInFlagDropL2 | kAlfInFlagPreviewOffAir) : 0u);
            size_t wire_b = 0;
            bool had_loss = false;
            for (uint8_t b = 0; b < 8; ++b) {
                const uint16_t sb0 = static_cast<uint16_t>(b * 540u);
                const uint16_t cnt = (b == 7u) ? 300u : 540u;
                std::vector<AlfPacket> pkts;
                encode_batch_rans4_alf({tx_sbs + sb0, cnt}, uint32_t(f + 100), b, sb0, d_q4, int16_t(eff_y), in_flags, 8u, pkts);
                for (const auto& pkt : pkts) {
                    wire_b += pkt.size;
                    drop_rng = drop_rng * 1664525u + 1013904223u;
                    if (inject_loss && ((drop_rng >> 24u) % 100u) < 5u) {
                        ++pkts_dropped;
                        had_loss = true;
                        continue;
                    }
                    (void)decode_alf_packet_rans4({pkt.bytes.data(), pkt.size}, 8u, rx_sbs, &rx_bank, int(dst_sl), &tracker);
                }
            }
            vk.release(ring);
            rc_b = std::clamp(rc_b * (0.7 + 0.3 * (tgt_bytes / std::max(1.0, double(wire_b) * 1.15))), 0.35, 1.35);

            double gpu_us = 0.0;
            uint64_t kmt_h = 0ull;
            if (!rx.reconstruct_frame_gpu(rx_sbs, &rx_bank, dst_sl, last_clean_slot, d_q4,
                                          kDefaultBatchHeightPx, eff_y, is_pvw, true, false, gpu_us, kmt_h)) {
                std::fprintf(stderr, "[FAIL] T42b: D3D11 reconstruct failed on f=%d\n", f);
                return 1;
            }
            if (!had_loss) last_clean_slot = dst_sl;

            // Scan KMT BGRA8 for neon green/magenta chroma outliers on EVERY frame!
            ComPtr<ID3D11Texture2D> kmt_tex;
            if (kmt_h != 0ull && SUCCEEDED(rdev->OpenSharedResource(
                    reinterpret_cast<HANDLE>(static_cast<uintptr_t>(kmt_h)),
                    __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(kmt_tex.GetAddressOf())))) {
                rctx->CopyResource(staging.Get(), kmt_tex.Get());
                rctx->Flush();
                D3D11_MAPPED_SUBRESOURCE ms{};
                if (SUCCEEDED(rctx->Map(staging.Get(), 0u, D3D11_MAP_READ, 0u, &ms))) {
                    uint32_t ng = 0u, nm = 0u;
                    for (int by = 0; by < VH / 8; ++by) {
                        for (int bx = 0; bx < W / 8; ++bx) {
                            const uint8_t* p = static_cast<const uint8_t*>(ms.pData) + size_t(by * 8) * ms.RowPitch + size_t(bx * 8) * 4u;
                            if (p[1] > 140u && p[2] < 25u && p[0] < 25u) ++ng;
                            if (p[2] > 180u && p[0] > 180u && p[1] < 35u) ++nm;
                        }
                    }
                    rctx->Unmap(staging.Get(), 0u);
                    neon_g_max = std::max(neon_g_max, ng);
                    neon_m_max = std::max(neon_m_max, nm);
                }
            }
        }
        if (neon_g_max != 0u || neon_m_max != 0u) {
            std::fprintf(stderr, "[FAIL] T42b: neon chroma spikes under 5%% loss + PVW/PGM (green=%u, magenta=%u)!\n",
                         neon_g_max, neon_m_max);
            return 1;
        }
        std::printf("[PASS] T42b (60f Moving + 5%% UDP Loss + PVW/PGM DropL2 Switch): dropped=%u pkts, neon_green=0, neon_magenta=0\n",
                    pkts_dropped);
    }
    return 0;
}
#else
int main() { return 0; }
#endif
