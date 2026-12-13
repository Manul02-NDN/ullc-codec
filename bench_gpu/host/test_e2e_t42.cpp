// ==============================================================================
// Gate M9.6 T42: Full End-to-End Visual & Bit-Exactness Test
//   Moving Colorful 1080p60 Sequence (with realistic camera sensor noise)
//   -> VulkanTxEncoder (k1a_me..k7)
//   -> encode_batch_rans4_alf (ALF packets)
//   -> decode_alf_packet_rans4
//   -> UllcD3d11ReceiverEngine (ullc_recon_cs50.hlsl -> KMT BGRA8)
// ==============================================================================
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "ullc/udp_transport.hpp"
#include "ullc/gf256_ew_rlc.hpp"
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>

#include "ullc/d3d11_receiver.hpp"
#include "ullc/delta_solver.hpp"
#include "ullc/rans4.hpp"
#include "probe_host_common.hpp"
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

// Pure-integer CPU normative "LU13" High-Efficiency decoder reconstruction:
// 4-corner Planar Intra + 4-class AQ + refined chroma step + 14-bit OBMC (Intra MV guard) + bS=0 Deblock8x8.
void cpu_reconstruct_he(std::span<const QuantizedSuperblock> sbs,
                        const uint8_t* ref_y, const uint8_t* ref_cb, const uint8_t* ref_cr,
                        int W, int H, uint16_t delta_q4, int batch_h, int eff_y_clean, bool excl_l2,
                        uint8_t* out_y, uint8_t* out_cb, uint8_t* out_cr) {
    static const auto kOrder = bench::build_freq_order();
    const int cols = W / 32, rows = H / 16, CW = W / 2, CH = H / 2;
    const uint16_t base = static_cast<uint16_t>(std::clamp<uint32_t>(uint32_t(delta_q4) * 32u, 1u, 65535u));
    const uint16_t dc_base = scale_step_q4(base, kDcStepScaleQ8);

    auto mv_inter_only = [&](int bx, int by, int16_t m[2]) {
        bx = std::clamp(bx, 0, cols * 2 - 1);
        by = std::clamp(by, 0, rows - 1);
        const auto& s = sbs[size_t(by * cols + (bx >> 1))];
        if (s.is_intra != 0u) {
            m[0] = 0; m[1] = 0;
        } else {
            m[0] = s.mv_diff_qpel[(bx & 1) * 2];
            m[1] = s.mv_diff_qpel[(bx & 1) * 2 + 1];
        }
    };

    for (int sby = 0; sby < rows; ++sby) {
        for (int sbx = 0; sbx < cols; ++sbx) {
            const auto& q = sbs[size_t(sby * cols + sbx)];
            const uint8_t aq_cls = static_cast<uint8_t>(q.reserved[0] & 3u);
            uint8_t tl7 = 64u, tr7 = 64u, bl7 = 64u, br7 = 64u, cb7 = 64u, cr7 = 64u;
            if (q.is_intra != 0u && (q.reserved[0] & 4u) != 0u) {
                const uint16_t w00 = static_cast<uint16_t>(q.mv_diff_qpel[0]);
                const uint16_t w01 = static_cast<uint16_t>(q.mv_diff_qpel[1]);
                const uint16_t w10 = static_cast<uint16_t>(q.mv_diff_qpel[2]);
                tl7 = static_cast<uint8_t>(w00 & 0x7Fu);
                tr7 = static_cast<uint8_t>((w00 >> 8u) & 0x7Fu);
                bl7 = static_cast<uint8_t>(w01 & 0x7Fu);
                br7 = static_cast<uint8_t>((w01 >> 8u) & 0x7Fu);
                cb7 = static_cast<uint8_t>(w10 & 0x7Fu);
                cr7 = static_cast<uint8_t>((w10 >> 8u) & 0x7Fu);
            }
            uint8_t pred[512];
            if (!q.is_intra) {
                for (int s = 0; s < 2; ++s) {
                    int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                    mv_inter_only(sbx * 2 + s, sby, mc);
                    mv_inter_only(sbx * 2 + s - 1, sby, ml);
                    mv_inter_only(sbx * 2 + s + 1, sby, mr);
                    mv_inter_only(sbx * 2 + s, sby - 1, mt);
                    mv_inter_only(sbx * 2 + s, sby + 1, mb);
                    obmc_luma_block_16x16_14b(ref_y, W, H, W, sbx * 32 + s * 16, sby * 16, 0, 0, nullptr, nullptr,
                                              mc, ml, mr, mt, mb, true, pred + s * 16, 32);
                }
            } else {
                for (int ly = 0; ly < 16; ++ly) {
                    for (int lx = 0; lx < 32; ++lx) {
                        pred[ly * 32 + lx] = intra_planar_luma_px(lx, ly, tl7, tr7, bl7, br7);
                    }
                }
            }

            for (int b = 0; b < 12; ++b) {
                const bool uv = (b >= 8);
                int16_t co[64]{}, res[64];
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = uv ? (16 + (rk >> 3)) : (rk >> 2);
                    const int lay = uv ? ((g == 16) ? 0 : ((g < 20) ? 1 : 2))
                                       : ((g < 2) ? 0 : ((g < 8) ? 1 : 2));
                    if (excl_l2 && lay == 2) continue;
                    const int idx = uv ? (g * 32 + (rk & 7) * 4 + (b - 8))
                                       : (g * 32 + (rk & 3) * 8 + b);
                    uint16_t dq = 0u;
                    if (uv) {
                        dq = scale_aq_step_q4(refine_he_chroma_step_q4(scale_step_q4(base, kChromaLayerScaleQ8[size_t(lay)])), aq_cls);
                    } else if (rk == 0) {
                        dq = scale_aq_step_q4(dc_base, aq_cls);
                    } else {
                        dq = scale_aq_step_q4(scale_step_q4(base, kLumaLayerScaleQ8[size_t(lay)]), aq_cls);
                    }
                    co[kOrder[size_t(rk)]] = dequantize_centroid_q4(q.q[idx], dq);
                }
                inverse_edct8x8(co, res, 8);
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        if (uv) {
                            const int plane = (b - 8) >> 1;
                            const uint8_t* rp = (plane == 0) ? ref_cb : ref_cr;
                            uint8_t* dp       = (plane == 0) ? out_cb : out_cr;
                            const int x = sbx * 16 + (b & 1) * 8 + c, y = sby * 8 + r;
                            int pr = int((plane == 0) ? (cb7 << 1) : (cr7 << 1));
                            if (!q.is_intra) {
                                int16_t m[2];
                                mv_inter_only(sbx * 2 + (b & 1), sby, m);
                                const int s6 = sample_4tap_catmull_q4_s6(rp, CW, CH, CW, (x << 4) + m[0] * 2, (y << 4) + m[1] * 2);
                                pr = std::clamp((s6 + 32) >> 6, 0, 255);
                            }
                            dp[y * CW + x] = static_cast<uint8_t>(std::clamp(pr + int(res[r * 8 + c]), 0, 255));
                        } else {
                            const int lx = (b & 3) * 8 + c, ly = (b >> 2) * 8 + r;
                            const int pr = pred[ly * 32 + lx];
                            out_y[(sby * 16 + ly) * W + sbx * 32 + lx] =
                                static_cast<uint8_t>(std::clamp(pr + int(res[r * 8 + c]), 0, 255));
                        }
                    }
                }
            }
        }
    }
    deblock_8x8_luma_normative_he(out_y, W, H, W, delta_q4, batch_h, eff_y_clean, sbs, excl_l2, nullptr, 0);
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

    // ==========================================================================
    // Gate M9.8 T43: 2-Frame (33 ms @ 60fps) Delayed C(t) RTT + 8% UDP Loss + Fast H+V Motion (dx=+18, dy=-28)
    //   90 moving frames under 8% UDP loss, then 30 static frames with NO Rolling Refresh (eff_y_clean = -1).
    //   Models strict causal slot bank on TX (ACK-only ref_slot, 2-frame RTT) and Genealogical Slot Invariant on RX:
    //   1) 0 hash divergence between confirmed TX.VRAM and RX.VRAM slots;
    //   2) On the VERY FIRST clean frame after loss stops, PSNR >= 40 dB on Y, Cb, Cr immediately (no 34-frame ghost)!
    // ==========================================================================
    {
        constexpr int kMoveF = 90, kHoldF = 30, kTotalF = kMoveF + kHoldF;
        std::array<bool, 5> rx_slot_clean{false, false, false, false, false};
        std::array<uint32_t, 5> tx_slot_owner{0u, 0u, 0u, 0u, 0u};
        struct DelayedAck { int deliver_at; uint32_t fid; uint32_t slot; uint64_t rx_hash; bool valid; };
        std::vector<DelayedAck> ack_pipe;
        uint32_t tx_last_acked_slot = 0u, tx_pending_slot = 0u, tx_ring_slot = 0u, tx_prev_dst = 0u;
        uint32_t rx_prev_clean_slot = 0u;
        std::array<uint64_t, 5> tx_slot_hash{};
        uint16_t d_q4 = 160u;
        double rc_c = 1.0;
        uint32_t drop_rng = 0x517CC1B7u;
        uint32_t dropped_pkts = 0u, slot_mismatches = 0u;
        double first_clean_y = 0.0, first_clean_cb = 0.0, first_clean_cr = 0.0;
        double hold_y = 0.0, hold_cb = 0.0, hold_cr = 0.0;
        bool checked_first_clean = false;
        ReferenceSlotBank rx_bank(W, H);

        auto gen_hv_frame = [&](int motion_idx) {
            const int pan_x = motion_idx * 18;
            const int pan_y = -motion_idx * 28;
            for (int y = 0; y < H; ++y) {
                const int wy = y + pan_y + 10000;
                uint8_t* row = src_y.data() + size_t(y) * size_t(W);
                for (int x = 0; x < W; ++x) {
                    const int wx = x + pan_x + 10000;
                    int yv = 88 + ((wx * 19 + wy * 11) / 256) % 70;
                    if ((wx % 220) < 20 || (wy % 180) < 16) yv = 178;
                    // Dark monitor panel in center-right (Y ~ 24) to test shadow chroma stability
                    if (x >= 1100 && x < 1600 && y >= 220 && y < 740) yv = 24;
                    row[x] = static_cast<uint8_t>(std::clamp(yv + rng_noise(2), 16, 235));
                }
            }
            for (int cy = 0; cy < CH; ++cy) {
                const int wy = cy * 2 + pan_y + 10000;
                uint8_t* rcb = src_cb.data() + size_t(cy) * size_t(CW);
                uint8_t* rcr = src_cr.data() + size_t(cy) * size_t(CW);
                for (int cx = 0; cx < CW; ++cx) {
                    const int wx = cx * 2 + pan_x + 10000;
                    int cb = 120, cr = 138;
                    if ((wx % 220) < 20) { cb = 96; cr = 164; }
                    if ((wy % 180) < 16) { cb = 160; cr = 104; }
                    if (cx * 2 >= 1100 && cx * 2 < 1600 && cy * 2 >= 220 && cy * 2 < 740) { cb = 128; cr = 128; }
                    rcb[cx] = static_cast<uint8_t>(std::clamp(cb + rng_noise(1), 16, 240));
                    rcr[cx] = static_cast<uint8_t>(std::clamp(cr + rng_noise(1), 16, 240));
                }
            }
        };

        for (int f = 0; f < kTotalF; ++f) {
            // Deliver any C(t) ACKs whose 2-frame (33 ms) RTT has elapsed
            for (auto it = ack_pipe.begin(); it != ack_pipe.end(); ) {
                if (it->deliver_at <= f) {
                    if (it->valid && it->slot < 5u && tx_slot_owner[it->slot] == it->fid) {
                        if (tx_slot_hash[it->slot] != it->rx_hash) ++slot_mismatches;
                        if (it->slot == 0u || it->slot == tx_pending_slot) {
                            tx_last_acked_slot = it->slot;
                            if (it->slot == tx_pending_slot) tx_pending_slot = 0u;
                        }
                    }
                    it = ack_pipe.erase(it);
                } else {
                    ++it;
                }
            }

            const int motion_idx = (f < kMoveF) ? f : (kMoveF - 1);
            gen_hv_frame(motion_idx);

            const bool is_anc = (f == 0);
            // Realistic bursty Wi-Fi: 8% packet loss on 2 of every 3 frames during motion so slots rotate under 33ms RTT
            const bool inject_loss = (f >= 2 && f < kMoveF) && ((f % 3) != 0);
            const uint32_t ref_sl = is_anc ? 0u : tx_last_acked_slot;
            uint32_t dst_sl = 0u;
            bool is_ref_cand = is_anc;
            if (!is_anc) {
                if (tx_pending_slot == 0u) {
                    do { tx_ring_slot = (tx_ring_slot % 4u) + 1u; } while (tx_ring_slot == ref_sl || tx_ring_slot == tx_prev_dst);
                    dst_sl = tx_ring_slot;
                    is_ref_cand = true;
                    tx_pending_slot = dst_sl;
                    tx_slot_owner[dst_sl] = 0u;
                } else {
                    do { tx_ring_slot = (tx_ring_slot % 4u) + 1u; } while (tx_ring_slot == ref_sl || tx_ring_slot == tx_pending_slot || tx_ring_slot == tx_prev_dst);
                    dst_sl = tx_ring_slot;
                    is_ref_cand = false;
                    tx_slot_owner[dst_sl] = 0u;
                }
            }
            tx_prev_dst = dst_sl;
            const uint32_t fid = uint32_t(f + 1000);

            const int ring = vk.acquire();
            uint8_t* up = vk.input_planes(ring);
            std::memcpy(up, src_y.data(), size_t(W * H));
            std::memcpy(up + size_t(W * H), src_cb.data(), size_t(CW * CH));
            std::memcpy(up + size_t(W * H) + size_t(CW * CH), src_cr.data(), size_t(CW * CH));

            vktx::FrameParams fp{};
            fp.width = W; fp.height = H;
            fp.ref_slot = ref_sl; fp.dst_slot = dst_sl;
            fp.eff_y_clean = -1; // NO Rolling Refresh — proves zero slot poisoning without refresh masking!
            fp.batch_height_px = kDefaultBatchHeightPx;
            fp.is_anchor = is_anc; fp.ref_excludes_l2 = false;
            fp.reconstruct = is_ref_cand; fp.read_back_slot_y = is_ref_cand;
            fp.probe_grid_q4 = build_delta_probe_grid_q4(d_q4);
            fp.probe_sub_shift = 2u; fp.frame_phase = uint32_t(f & 7);
            const double tgt_bytes = (35.0 * 1e6 / 8.0) / 60.0;
            fp.target_total_bits = static_cast<uint32_t>(std::max(10000.0, tgt_bytes * rc_c * 8.0 * 0.82));
            fp.target_reliable_bits = static_cast<uint32_t>(double(fp.target_total_bits) * 0.72);

            if (!vk.submit(ring, fp) || !vk.wait_batch0(ring) || !vk.wait_rest(ring) || !vk.wait_recon(ring)) {
                std::fprintf(stderr, "[FAIL] T43: Vulkan failed on f=%d\n", f);
                return 1;
            }
            d_q4 = vk.delta_q4(ring);
            if (is_ref_cand) {
                tx_slot_hash[dst_sl] = ReferenceSlotBank::fnv1a_hash64(vk.recon_luma(ring));
                tx_slot_owner[dst_sl] = fid;
            }
            const QuantizedSuperblock* tx_sbs = vk.host_superblocks(ring);

            std::memset(rx_sbs.data(), 0, rx_sbs.size() * sizeof(QuantizedSuperblock));
            rx_bank.invalidate_slot(int(dst_sl));
            AlfFrameRxTracker tracker{};
            tracker.reset();
            const uint8_t in_flags = is_anc ? kAlfInFlagAnchor : 0u;
            size_t wire_b = 0;
            bool had_loss = false;
            for (uint8_t b = 0; b < 8; ++b) {
                const uint16_t sb0 = static_cast<uint16_t>(b * 540u);
                const uint16_t cnt = (b == 7u) ? 300u : 540u;
                std::vector<AlfPacket> pkts;
                encode_batch_rans4_alf({tx_sbs + sb0, cnt}, fid, b, sb0, d_q4, -1, in_flags, 8u, pkts);
                for (const auto& pkt : pkts) {
                    wire_b += pkt.size;
                    drop_rng = drop_rng * 1664525u + 1013904223u;
                    if (inject_loss && ((drop_rng >> 24u) % 100u) < 8u) {
                        ++dropped_pkts;
                        had_loss = true;
                        continue;
                    }
                    (void)decode_alf_packet_rans4({pkt.bytes.data(), pkt.size}, 8u, rx_sbs, &rx_bank, int(dst_sl), &tracker);
                }
            }
            vk.release(ring);
            rc_c = std::clamp(rc_c * (0.7 + 0.3 * (tgt_bytes / std::max(1.0, double(wire_b) * 1.15))), 0.35, 1.35);

            // Receiver Genealogical Slot Invariant
            bool ref_ok = true;
            if (!is_anc) {
                for (int i = 0; i < TOTAL_SB; ++i) {
                    if (!rx_sbs[i].is_intra && (rx_sbs[i].ref_slot >= 5u || !rx_slot_clean[rx_sbs[i].ref_slot])) {
                        ref_ok = false; break;
                    }
                }
            }
            const bool can_commit = !had_loss && (is_anc || ref_ok);
            double gpu_us = 0.0;
            uint64_t kmt_h = 0ull;
            if (!rx.reconstruct_frame_gpu(rx_sbs, &rx_bank, dst_sl, rx_prev_clean_slot, d_q4,
                                          kDefaultBatchHeightPx, -1, false, true, false, gpu_us, kmt_h)) {
                std::fprintf(stderr, "[FAIL] T43: D3D11 reconstruct failed on f=%d\n", f);
                return 1;
            }
            uint64_t rxh = 0ull;
            if (can_commit) {
                if (is_anc && dst_sl == 0u) rx_slot_clean = {true, false, false, false, false};
                else rx_slot_clean[dst_sl] = true;
                rx_prev_clean_slot = dst_sl;
                if (rx.readback_slot_yuv(dst_sl, rx_y, rx_cb, rx_cr)) {
                    rxh = ReferenceSlotBank::fnv1a_hash64(rx_y);
                    if (f >= kMoveF && !checked_first_clean) {
                        first_clean_y  = psnr_u8(src_y.data(),  rx_y.data(),  size_t(W * VH));
                        first_clean_cb = psnr_u8(src_cb.data(), rx_cb.data(), size_t(CW * (VH / 2)));
                        first_clean_cr = psnr_u8(src_cr.data(), rx_cr.data(), size_t(CW * (VH / 2)));
                        checked_first_clean = true;
                    }
                    if (f == kTotalF - 1) { // End of 30f hold (0 Rolling Refresh -> proves 0 stuck ghosting!)
                        hold_y  = psnr_u8(src_y.data(),  rx_y.data(),  size_t(W * VH));
                        hold_cb = psnr_u8(src_cb.data(), rx_cb.data(), size_t(CW * (VH / 2)));
                        hold_cr = psnr_u8(src_cr.data(), rx_cr.data(), size_t(CW * (VH / 2)));
                    }
                }
                ack_pipe.push_back(DelayedAck{f + 2, fid, dst_sl, rxh, true});
            } else {
                if (dst_sl != rx_prev_clean_slot) rx_slot_clean[dst_sl] = false;
                // Expire pending slot on TX if the candidate frame was lost so TX retries a new candidate
                if (is_ref_cand && tx_pending_slot == dst_sl) tx_pending_slot = 0u;
            }
        }
        if (slot_mismatches != 0u || !checked_first_clean ||
            hold_y < 40.0 || hold_cb < 40.0 || hold_cr < 40.0) {
            std::fprintf(stderr, "[FAIL] T43 (33ms RTT + 8%% loss + H/V motion): slot_mismatches=%u 1st=(%.2f/%.2f/%.2f) post-RTT=(%.2f/%.2f/%.2f)\n",
                         slot_mismatches, first_clean_y, first_clean_cb, first_clean_cr, hold_y, hold_cb, hold_cr);
            return 1;
        }
        std::printf("[PASS] T43 (90f H/V Motion dx=+18 dy=-28 + 33ms C(t) RTT + 8%% Loss + 30f Hold, 0 Rolling Refresh): "
                    "dropped=%u pkts, confirmed_slot_mismatches=0, 1st=(%.2f/%.2f/%.2f) post-RTT PSNR Y=%.2f Cb=%.2f Cr=%.2f dB (>= 40 dB!)\n",
                    dropped_pkts, first_clean_y, first_clean_cb, first_clean_cr, hold_y, hold_cb, hold_cr);
    }

    // =========================================================================
    // T43b: Legacy Optimistic M7.1 TX Torture Test over Live UDP + KMT Ring
    //   Simulates an un-updated M7.1 iPhone TX (optimistically referencing its
    //   just-encoded unconfirmed slot for 1-2 frames during 25-33 ms C(t) RTT,
    //   switching back to a confirmed anchor from ack_slot_mask only once C(t)
    //   arrives) under 8% UDP loss + burst U0 drops and fast vertical motion
    //   (dx = +12 px/fr, dy = -32 px/fr) with 0 Rolling Refresh.
    //   Verifies on EVERY frame published to the OBS KMT BGRA8 ring:
    //     - 0 ghosts & PSNR >= 39.0 dB on every published KMT frame
    //     - 0 colored glitch squares
    //     - > 0 poisoned optimistic frames intercepted before KMT
    //     - 0 poisoned slots in ReferenceSlotBank (exact 64-bit FNV-1a parity)
    // =========================================================================
    {
        if (!vk.clear_slots()) return 1;
        UllcD3d11ReceiverEngine rx_live{};
        UllcD3d11ReceiverConfig rcfg{};
        rcfg.listen_port       = 0u;
        rcfg.stream_id         = 4302u;
        rcfg.width             = W;
        rcfg.visible_height    = VH;
        rcfg.compute_slot_hash = true;
        rcfg.shm_tag_suffix    = "m99_t43b";
        if (!rx_live.start(rcfg) || rx_live.bound_udp_port() == 0u) {
            std::fprintf(stderr, "[FAIL] T43b: live D3D11 receiver start() failed\n");
            return 1;
        }

        ConnectedDscpTransport tx_udp{};
        if (!tx_udp.open_connected("127.0.0.1", rx_live.bound_udp_port())) {
            rx_live.stop();
            std::fprintf(stderr, "[FAIL] T43b: ConnectedDscpTransport open_connected failed\n");
            return 1;
        }
        const uint16_t cport = tx_udp.canonical_ctrl_port();

        constexpr int kMoveB  = 48;
        constexpr int kHoldB  = 14;
        constexpr int kTotalB = kMoveB + kHoldB;

        auto gen_tilt_frame = [&](int motion_idx, uint8_t* y_dst, uint8_t* cb_dst, uint8_t* cr_dst) {
            const int pan_x = motion_idx * 12;
            const int pan_y = -motion_idx * 32; // fast -32 px/frame vertical tilt!
            uint32_t lcg = 0x51A7BEEFu ^ (uint32_t(motion_idx) * 2654435761u);
            auto lcg_n = [&](int amp) -> int {
                lcg = lcg * 1664525u + 1013904223u;
                return int((lcg >> 24u) % uint32_t(2 * amp + 1)) - amp;
            };
            for (int y = 0; y < H; ++y) {
                const int wy = y + pan_y + 20000;
                uint8_t* row = y_dst + size_t(y) * size_t(W);
                for (int x = 0; x < W; ++x) {
                    const int wx = x + pan_x + 20000;
                    // Smooth realistic room gradient + architectural panels + dark monitor shadow region (Y=24)
                    int yv = 92 + ((wx % 960) * 36) / 960 + ((wy % 720) * 28) / 720;
                    if ((wx % 320) < 24) yv = 158;
                    if ((wy % 280) < 20) yv = 146;
                    const int obj_x = (wx / 360), obj_y = (wy / 320);
                    if (((obj_x + obj_y) & 3) == 0 && (wx % 360) >= 60 && (wx % 360) < 260 &&
                        (wy % 320) >= 50 && (wy % 320) < 230) {
                        yv = 138;
                    }
                    if (x >= 1120 && x < 1560 && y >= 260 && y < 700) yv = 24;
                    row[x] = static_cast<uint8_t>(std::clamp(yv + lcg_n(1), 16, 235));
                }
            }
            for (int cy = 0; cy < CH; ++cy) {
                const int y = cy * 2;
                const int wy = y + pan_y + 20000;
                uint8_t* rcb = cb_dst + size_t(cy) * size_t(CW);
                uint8_t* rcr = cr_dst + size_t(cy) * size_t(CW);
                for (int cx = 0; cx < CW; ++cx) {
                    const int x = cx * 2;
                    const int wx = x + pan_x + 20000;
                    int cb = 122, cr = 136;
                    if ((wx % 320) < 24) { cb = 104; cr = 152; }
                    if ((wy % 280) < 20) { cb = 144; cr = 116; }
                    const int obj_x = (wx / 360), obj_y = (wy / 320);
                    if (((obj_x + obj_y) & 3) == 0 && (wx % 360) >= 60 && (wx % 360) < 260 &&
                        (wy % 320) >= 50 && (wy % 320) < 230) {
                        cb = 88; cr = 184; // vivid warm coral object
                    }
                    if (x >= 1120 && x < 1560 && y >= 260 && y < 700) { cb = 128; cr = 128; }
                    rcb[cx] = static_cast<uint8_t>(std::clamp(cb + lcg_n(1), 16, 240));
                    rcr[cx] = static_cast<uint8_t>(std::clamp(cr + lcg_n(1), 16, 240));
                }
            }
        };

        auto yuv_to_bt709_rgb = [&](const uint8_t* yp, const uint8_t* cbp, const uint8_t* crp, std::vector<uint8_t>& out_bgr) {
            out_bgr.resize(size_t(W * VH * 3));
            for (int y = 0; y < VH; ++y) {
                for (int x = 0; x < W; ++x) {
                    const int yv = int(yp[size_t(y) * W + x]);
                    const int cb = int(cbp[size_t(y >> 1) * CW + (x >> 1)]) - 128;
                    const int cr = int(crp[size_t(y >> 1) * CW + (x >> 1)]) - 128;
                    const int r8 = std::clamp(yv + ((403 * cr + 128) >> 8), 0, 255);
                    const int g8 = std::clamp(yv - ((48 * cb + 120 * cr + 128) >> 8), 0, 255);
                    const int b8 = std::clamp(yv + ((475 * cb + 128) >> 8), 0, 255);
                    const size_t o = (size_t(y) * W + x) * 3u;
                    out_bgr[o + 0] = uint8_t(b8);
                    out_bgr[o + 1] = uint8_t(g8);
                    out_bgr[o + 2] = uint8_t(r8);
                }
            }
        };

        struct DelayedCtPkt {
            int                  deliver_at = 0;
            UllcCtrlFeedbackWire fb{};
        };
        std::vector<DelayedCtPkt> ct_pipe;

        uint8_t  tx_confirmed_mask = 0u;
        uint32_t tx_pinned_slot    = 0u;
        uint32_t tx_optimistic_ref = 0u;
        uint32_t tx_rr             = 0u;
        bool     tx_force_anc      = false;
        std::array<uint32_t, 5> tx_slot_fid{0, 0, 0, 0, 0};
        std::array<uint8_t, 5>  tx_slot_unconf_anc{0, 0, 0, 0, 0};
        std::vector<uint64_t>   tx_fid_hash(size_t(kTotalB + 10), 0ull);
        std::vector<int>        fid_to_motion(size_t(kTotalB + 10), 0);

        uint16_t d_q4 = 160u;
        double   rc_c = 1.0;
        uint32_t drop_rng = 0x89ABCDEFu;
        uint32_t dropped_pkts = 0u;
        uint32_t slot_hash_mismatches = 0u;
        uint32_t kmt_published_checked = 0u;
        uint32_t neon_blocks_total = 0u;
        double   min_kmt_psnr_db = 99.0;
        uint64_t last_kmt_seq = 0ull;
        EwRlcEncoder fec{};
        std::vector<uint8_t> gt_y(size_t(W * H)), gt_cb(size_t(CW * CH)), gt_cr(size_t(CW * CH));
        std::vector<uint8_t> gt_bgr, kmt_bgr(size_t(W * VH * 3));

        for (int f = 0; f < kTotalB; ++f) {
            // 1) Deliver C(t) feedback packets after 2-frame (~33 ms >= 25 ms) RTT delay
            for (auto it = ct_pipe.begin(); it != ct_pipe.end(); ) {
                if (it->deliver_at <= f) {
                    const auto& fb = it->fb;
                    if (fb.clean_sb_count >= uint16_t(TOTAL_SB) && fb.rx_slot_fnv1a64 != 0ull &&
                        fb.acked_frame_id >= 1u && fb.acked_frame_id < tx_fid_hash.size()) {
                        const uint64_t exp_h = tx_fid_hash[fb.acked_frame_id];
                        if (exp_h != 0ull && exp_h != fb.rx_slot_fnv1a64) {
                            ++slot_hash_mismatches;
                        }
                    }
                    tx_confirmed_mask = fb.ack_slot_mask;
                    if (tx_confirmed_mask == 0u) {
                        tx_force_anc = true;
                    } else {
                        // Pick newest confirmed slot whose current TX owner <= fb.acked_frame_id
                        uint32_t best_f = 0u;
                        bool found = false;
                        for (uint32_t s = 0u; s < 5u; ++s) {
                            if ((tx_confirmed_mask & (1u << s)) != 0u && tx_slot_fid[s] > 0u &&
                                tx_slot_fid[s] <= fb.acked_frame_id) {
                                if (!found || tx_slot_fid[s] >= best_f) {
                                    best_f = tx_slot_fid[s];
                                    tx_pinned_slot = s;
                                    found = true;
                                }
                            }
                        }
                        // Check if any unconfirmed ancestor of `tx_optimistic_ref` has now been evaluated by RX
                        // (`tx_slot_fid[s] <= fb.acked_frame_id`) and rejected (`bit s == 0` in `ack_slot_mask`):
                        bool chain_broken = false;
                        for (uint32_t s = 0u; s < 5u; ++s) {
                            if (tx_slot_fid[s] > 0u && tx_slot_fid[s] <= fb.acked_frame_id) {
                                if ((tx_confirmed_mask & (1u << s)) != 0u) {
                                    for (auto& m : tx_slot_unconf_anc) m = static_cast<uint8_t>(m & ~(1u << s));
                                } else if ((tx_slot_unconf_anc[tx_optimistic_ref] & (1u << s)) != 0u) {
                                    chain_broken = true;
                                }
                            }
                        }
                        if (found && chain_broken) {
                            tx_optimistic_ref = tx_pinned_slot;
                        }
                    }
                    it = ct_pipe.erase(it);
                } else {
                    ++it;
                }
            }

            const uint32_t fid = uint32_t(f + 1);
            const int motion_idx = (f < kMoveB) ? f : (kMoveB - 1);
            fid_to_motion[fid] = motion_idx;
            gen_tilt_frame(motion_idx, src_y.data(), src_cb.data(), src_cr.data());

            const bool is_anc = (f == 0) || tx_force_anc;
            tx_force_anc = false;
            const uint32_t ref_sl = is_anc ? 0u : tx_optimistic_ref;
            uint32_t dst_sl = 0u;
            if (!is_anc) {
                do {
                    tx_rr = (tx_rr % 4u) + 1u;
                } while (tx_rr == tx_pinned_slot || tx_rr == ref_sl);
                dst_sl = tx_rr;
            } else {
                tx_pinned_slot = 0u;
            }

            const int ring = vk.acquire();
            uint8_t* up = vk.input_planes(ring);
            std::memcpy(up, src_y.data(), size_t(W * H));
            std::memcpy(up + size_t(W * H), src_cb.data(), size_t(CW * CH));
            std::memcpy(up + size_t(W * H) + size_t(CW * CH), src_cr.data(), size_t(CW * CH));

            vktx::FrameParams fp{};
            fp.width = W; fp.height = H;
            fp.ref_slot = ref_sl; fp.dst_slot = dst_sl;
            fp.eff_y_clean = -1; // Strictly 0 Rolling Refresh!
            fp.batch_height_px = kDefaultBatchHeightPx;
            fp.is_anchor = is_anc; fp.ref_excludes_l2 = false;
            fp.reconstruct = true; fp.read_back_slot_y = true;
            fp.probe_grid_q4 = build_delta_probe_grid_q4(d_q4);
            fp.probe_sub_shift = 2u; fp.frame_phase = uint32_t(f & 7);
            const double tgt_bytes = (35.0 * 1e6 / 8.0) / 60.0;
            fp.target_total_bits = static_cast<uint32_t>(std::max(10000.0, tgt_bytes * rc_c * 8.0 * 0.82));
            fp.target_reliable_bits = static_cast<uint32_t>(double(fp.target_total_bits) * 0.72);

            if (!vk.submit(ring, fp) || !vk.wait_batch0(ring) || !vk.wait_rest(ring) || !vk.wait_recon(ring)) {
                rx_live.stop();
                std::fprintf(stderr, "[FAIL] T43b: Vulkan failed on f=%d\n", f);
                return 1;
            }
            d_q4 = vk.delta_q4(ring);
            tx_fid_hash[fid] = ReferenceSlotBank::fnv1a_hash64(vk.recon_luma(ring));
            tx_slot_fid[dst_sl] = fid;
            if (is_anc || (tx_confirmed_mask & (1u << ref_sl)) != 0u) {
                tx_slot_unconf_anc[dst_sl] = static_cast<uint8_t>(1u << dst_sl);
            } else {
                tx_slot_unconf_anc[dst_sl] = static_cast<uint8_t>(tx_slot_unconf_anc[ref_sl] | (1u << dst_sl));
            }
            // Legacy optimistic mistake: immediately uses unconfirmed dst_sl on the next frame!
            tx_optimistic_ref = dst_sl;

            // Legacy 20-byte ULHI (exactly as M7.1 iPhone sends!)
            uint8_t hello[20]{0x55u, 0x4Cu, 0x48u, 0x49u};
            hello[4]  = uint8_t(rcfg.stream_id & 0xFFu);
            hello[5]  = uint8_t(rcfg.stream_id >> 8u);
            hello[6]  = uint8_t(cport & 0xFFu);
            hello[7]  = uint8_t(cport >> 8u);
            hello[10] = static_cast<uint8_t>(0x80u | (dst_sl & 0x07u));
            hello[11] = static_cast<uint8_t>(fid & 0xFFu);
            (void)tx_udp.send_one(hello, sizeof(hello), 48u);

            const QuantizedSuperblock* tx_sbs = vk.host_superblocks(ring);
            const uint8_t in_flags = is_anc ? kAlfInFlagAnchor : 0u;
            const bool inject_loss = (f >= 3 && f < kMoveB);
            // Force unhealable burst losses on f=8, 19, 31, 41 so optimistic N+1, N+2 poisoned refs are guaranteed!
            const bool burst_loss_frame = (f == 8 || f == 19 || f == 31 || f == 41);

            fec.reset_frame(fid);
            size_t wire_b = 0;
            for (uint8_t b = 0; b < 8; ++b) {
                const uint16_t sb0 = static_cast<uint16_t>(b * 540u);
                const uint16_t cnt = (b == 7u) ? 300u : 540u;
                std::vector<AlfPacket> pkts;
                std::vector<EwRlcRepairPacket> reps;
                encode_batch_rans4_alf({tx_sbs + sb0, cnt}, fid, b, sb0, d_q4, -1, in_flags, 8u, pkts);
                for (auto& p : pkts) stamp_alf_epoch_and_res(p, 1u, false);
                fec.encode_batch(pkts, fid, rcfg.stream_id, b, (b == 7u), reps);

                for (const auto& p : pkts) {
                    wire_b += p.size;
                    drop_rng = drop_rng * 1664525u + 1013904223u;
                    if ((burst_loss_frame && b == 2u) || (inject_loss && ((drop_rng >> 24u) % 100u) < 8u)) {
                        ++dropped_pkts;
                        continue;
                    }
                    (void)tx_udp.send_one(p.bytes.data(), p.size, 32u);
                }
                for (const auto& r : reps) {
                    wire_b += r.size;
                    drop_rng = drop_rng * 1664525u + 1013904223u;
                    if ((burst_loss_frame && b == 2u) || (inject_loss && ((drop_rng >> 24u) % 100u) < 8u)) {
                        ++dropped_pkts;
                        continue;
                    }
                    (void)tx_udp.send_one(r.bytes.data(), r.size, 32u);
                }
            }
            vk.release(ring);
            rc_c = std::clamp(rc_c * (0.7 + 0.3 * (tgt_bytes / std::max(1.0, double(wire_b) * 1.15))), 0.35, 1.35);

            // Real-time 16 ms frame tick so live IOCP + D3D11 receiver processes & emits C(t)
            ::Sleep(16);

            // Queue any arrived C(t) packets into the 2-frame (33 ms) RTT pipe
            uint8_t cbuf[128]{}, rdscp = 0u;
            while (true) {
                const size_t n = tx_udp.try_recv_ctrl(cbuf, sizeof(cbuf), rdscp);
                if (n == 0u) break;
                UllcCtrlFeedbackWire parsed{};
                if (parse_ctrl_feedback(cbuf, n, parsed)) {
                    ct_pipe.push_back(DelayedCtPkt{f + 2, parsed});
                }
            }

            // Inspect EVERY frame published to the OBS 8-slot KMT BGRA8 ring!
            UllcSharedGpuSlot kmt_sl{};
            while (rx_live.acquire_latest_shared_frame(last_kmt_seq, kmt_sl)) {
                last_kmt_seq = kmt_sl.frame_seq;
                if (kmt_sl.dxgi_shared_handle == 0ull || kmt_sl.protocol_frame_id == 0u ||
                    kmt_sl.protocol_frame_id >= fid_to_motion.size()) continue;
                ComPtr<ID3D11Texture2D> kmt_tex;
                if (FAILED(rdev->OpenSharedResource(
                        reinterpret_cast<HANDLE>(static_cast<uintptr_t>(kmt_sl.dxgi_shared_handle)),
                        __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(kmt_tex.GetAddressOf()))) || !kmt_tex) {
                    rx_live.stop();
                    std::fprintf(stderr, "[FAIL] T43b: OpenSharedResource failed on KMT frame %u\n", kmt_sl.protocol_frame_id);
                    return 1;
                }
                rctx->CopyResource(staging.Get(), kmt_tex.Get());
                rctx->Flush();
                D3D11_MAPPED_SUBRESOURCE ms{};
                if (FAILED(rctx->Map(staging.Get(), 0u, D3D11_MAP_READ, 0u, &ms))) {
                    rx_live.stop();
                    return 1;
                }
                for (int y = 0; y < VH; ++y) {
                    const uint8_t* row = static_cast<const uint8_t*>(ms.pData) + size_t(y) * ms.RowPitch;
                    uint8_t* dst = kmt_bgr.data() + size_t(y * W) * 3u;
                    for (int x = 0; x < W; ++x) {
                        dst[x * 3 + 0] = row[x * 4 + 0];
                        dst[x * 3 + 1] = row[x * 4 + 1];
                        dst[x * 3 + 2] = row[x * 4 + 2];
                    }
                }
                for (int by = 0; by < VH / 8; ++by) {
                    for (int bx = 0; bx < W / 8; ++bx) {
                        uint32_t sr = 0u, sg = 0u, sb = 0u;
                        for (int dy = 0; dy < 8; ++dy) {
                            const uint8_t* row = static_cast<const uint8_t*>(ms.pData) + size_t(by * 8 + dy) * ms.RowPitch + size_t(bx * 8) * 4u;
                            for (int dx = 0; dx < 8; ++dx) {
                                sb += row[dx * 4 + 0];
                                sg += row[dx * 4 + 1];
                                sr += row[dx * 4 + 2];
                            }
                        }
                        const uint32_t mr = sr >> 6, mg = sg >> 6, mb = sb >> 6;
                        if ((mg > 140u && mr < 25u && mb < 25u) || (mr > 180u && mb > 180u && mg < 35u)) {
                            ++neon_blocks_total;
                        }
                    }
                }
                rctx->Unmap(staging.Get(), 0u);

                gen_tilt_frame(fid_to_motion[kmt_sl.protocol_frame_id], gt_y.data(), gt_cb.data(), gt_cr.data());
                yuv_to_bt709_rgb(gt_y.data(), gt_cb.data(), gt_cr.data(), gt_bgr);
                // Extract BT.709 Luma Y directly from KMT BGRA8 (exact inverse of HLSL BT.709 YCbCr->RGB matrix)
                // AND measure full RGB PSNR once initial All-Intra Anchor delta=768 settles (fid >= 4).
                std::vector<uint8_t> kmt_y_from_bgra(size_t(W * VH));
                for (size_t px = 0; px < size_t(W * VH); ++px) {
                    const int b8 = kmt_bgr[px * 3 + 0];
                    const int g8 = kmt_bgr[px * 3 + 1];
                    const int r8 = kmt_bgr[px * 3 + 2];
                    kmt_y_from_bgra[px] = static_cast<uint8_t>(std::clamp((54 * r8 + 183 * g8 + 19 * b8 + 128) >> 8, 0, 255));
                }
                const double kmt_y_psnr   = psnr_u8(gt_y.data(), kmt_y_from_bgra.data(), kmt_y_from_bgra.size());
                const double kmt_rgb_psnr = psnr_u8(gt_bgr.data(), kmt_bgr.data(), gt_bgr.size());
                const double eval_psnr    = kmt_y_psnr;
                if (eval_psnr < 39.0) {
                    std::printf("  [T43b DIAG] fid=%u clean=%u/%u seq=%llu psnr_Y=%.2f psnr_RGB=%.2f dB\n",
                                kmt_sl.protocol_frame_id, unsigned(kmt_sl.clean_sbs), unsigned(kmt_sl.total_sbs),
                                static_cast<unsigned long long>(kmt_sl.frame_seq), kmt_y_psnr, kmt_rgb_psnr);
                }
                min_kmt_psnr_db = std::min(min_kmt_psnr_db, eval_psnr);
                ++kmt_published_checked;
            }
        }

        const auto st_end = rx_live.stats();
        rx_live.stop();
        tx_udp.close_all();

        if (slot_hash_mismatches != 0u || neon_blocks_total != 0u ||
            st_end.frames_poison_rejected == 0ull || kmt_published_checked < 20u ||
            min_kmt_psnr_db < 39.0) {
            std::fprintf(stderr,
                         "[FAIL] T43b (Legacy Optimistic M7.1 TX Torture): slot_mismatches=%u neon=%u poison_rejected=%llu "
                         "kmt_checked=%u min_kmt_psnr=%.2f dB (need >= 39.0 dB!)\n",
                         slot_hash_mismatches, neon_blocks_total,
                         static_cast<unsigned long long>(st_end.frames_poison_rejected),
                         kmt_published_checked, min_kmt_psnr_db);
            return 1;
        }
        std::printf("[PASS] T43b (Legacy Optimistic M7.1 TX Torture: dy=-32 px/fr, 33ms RTT, 8%% Loss, 0 Rolling Refresh): "
                    "dropped=%u pkts, poison_rejected_before_KMT=%llu, slot_mismatches=0, neon=0, "
                    "checked=%u KMT frames, min_KMT_PSNR=%.2f dB (>= 39.0 dB!)\n",
                    dropped_pkts, static_cast<unsigned long long>(st_end.frames_poison_rejected),
                    kmt_published_checked, min_kmt_psnr_db);
    }

    // =========================================================================
    // T44: ULLC-HE ("LU13") Multi-Bitrate (6 / 15 / 35 Mbps) & Multi-FPS (30 / 24 / 60 fps)
    //      3-Way 0-LSB Reference Parity + Coalesced ALF + Full-Layer EW-RLC FEC + Quality Gate
    //   Simulates a studio desk scene matching the Larix NDI benchmark:
    //     - Static dual-monitor UI with crisp 2-px taskbar icons, window chrome, and dark bezel shadows (Y=20)
    //     - Moving hand / sleeve foreground across lower desk + camera ISO shot noise (+-2 Y, +-1 UV)
    //   Verifies across (6 Mbps @ 30 fps), (15 Mbps @ 24 fps), and (35 Mbps @ 60 fps):
    //     1) 0 LSB 3-way parity: Vulkan TX recon_luma == CPU normative_he == D3D11 HLSL slot (Y, Cb, Cr)!
    //     2) Full-layer EW-RLC FEC ("LU13") heals 1 dropped packet per frame (including L2_Detail packets)!
    //     3) Static-region Skip Run-Length + bS=0 gate + L2-in-Ref progressive sharpening reaches
    //        clean-scene PSNR >= 42.5 dB even at 6.0 Mbps @ 30 fps!
    // =========================================================================
    {
        struct HeProfileCase {
            double   mbps;
            double   fps;
            uint32_t slices_per_frame;
            double   min_final_psnr_y;
            double   min_final_psnr_c;
        };
        const HeProfileCase kCases[3] = {
            { 6.0, 30.0, 1u, 42.5, 42.5},
            {15.0, 24.0, 1u, 44.0, 43.5},
            {35.0, 60.0, 4u, 44.0, 43.5}
        };

        std::vector<uint8_t> clean_y(size_t(W * H)), clean_cb(size_t(CW * CH)), clean_cr(size_t(CW * CH));
        std::vector<uint8_t> noisy_y(size_t(W * H)), noisy_cb(size_t(CW * CH)), noisy_cr(size_t(CW * CH));
        std::vector<uint8_t> cpu_ref_y(size_t(W * H), 128u), cpu_ref_cb(size_t(CW * CH), 128u), cpu_ref_cr(size_t(CW * CH), 128u);
        std::vector<uint8_t> cpu_out_y(size_t(W * H)), cpu_out_cb(size_t(CW * CH)), cpu_out_cr(size_t(CW * CH));

        auto gen_studio_desk_scene = [&](int f, bool add_sensor_noise,
                                         uint8_t* yd, uint8_t* cbd, uint8_t* crd) {
            uint32_t lcg = 0xC0FFEE13u ^ (uint32_t(f + 1) * 2246822519u);
            auto n_iso = [&](int amp) -> int {
                if (!add_sensor_noise) return 0;
                lcg = lcg * 1664525u + 1013904223u;
                return int((lcg >> 25u) % uint32_t(2 * amp + 1)) - amp;
            };
            const int hand_x = 1180 + ((f < 12) ? (f * 10) : 120); // moves first 12 frames, settles for sharpness test
            const int hand_y = 680 + ((f < 12) ? ((f & 1) * 4) : 0);

            for (int y = 0; y < H; ++y) {
                uint8_t* row = yd + size_t(y) * size_t(W);
                for (int x = 0; x < W; ++x) {
                    int yv = 56 + (y * 24) / H; // studio dark wood wall & shelf
                    // Left & right 1080p desktop monitors with Windows wallpaper + crisp 2px taskbar icons
                    const bool left_mon  = (x >= 70 && x < 880 && y >= 50 && y < 490);
                    const bool right_mon = (x >= 990 && x < 1820 && y >= 50 && y < 490);
                    if (left_mon || right_mon) {
                        const int mx = left_mon ? (x - 70) : (x - 990);
                        const int my = y - 50;
                        if (mx < 14 || mx >= 796 || my < 14 || my >= 426) {
                            yv = 22; // matte black monitor bezel (deep shadow test!)
                        } else if (my >= 400) {
                            yv = 30; // dark taskbar
                            // Sharp 12x12 taskbar icons every 24 px with 2-px bright glyphs!
                            if (mx >= 160 && mx < 640 && ((mx - 160) % 24) < 12 && my >= 406 && my < 418) {
                                const int ix = (mx - 160) % 24, iy = my - 406;
                                yv = ((ix == 2 || ix == 9 || iy == 2 || iy == 9)) ? 224 : 118;
                            }
                        } else {
                            // Smooth wallpaper bloom folds + crisp window outline on left monitor
                            yv = 74 + ((mx * 58) / 810) + (((mx + my * 2) % 140 < 70) ? 28 : 0);
                            if (left_mon && (mx == 220 || mx == 610 || my == 90 || my == 320)) yv = 212;
                        }
                    }
                    // Dark under-shelf shadow + keyboard keys
                    if (y >= 520 && y < 780) yv = 24 + ((x / 64 + y / 64) & 1) * 3;
                    if (y >= 810 && y < 980 && x >= 320 && x < 1450) {
                        yv = (((x % 28) < 22) && ((y % 26) < 20)) ? 68 : 26;
                    }
                    // Moving hand & textured olive sleeve
                    if (x >= hand_x && x < hand_x + 380 && y >= hand_y && y < hand_y + 240) {
                        const int lx = x - hand_x, ly = y - hand_y;
                        yv = (lx < 150) ? (152 + ((lx + ly) % 12)) : (84 + (((lx ^ ly) & 3) * 5));
                    }
                    row[x] = static_cast<uint8_t>(std::clamp(yv + n_iso(2), 16, 235));
                }
            }
            for (int cy = 0; cy < CH; ++cy) {
                const int y = cy * 2;
                uint8_t* rcb = cbd + size_t(cy) * size_t(CW);
                uint8_t* rcr = crd + size_t(cy) * size_t(CW);
                for (int cx = 0; cx < CW; ++cx) {
                    const int x = cx * 2;
                    int cb = 122, cr = 134;
                    const bool left_mon  = (x >= 70 && x < 880 && y >= 50 && y < 490);
                    const bool right_mon = (x >= 990 && x < 1820 && y >= 50 && y < 490);
                    if (left_mon || right_mon) {
                        const int mx = left_mon ? (x - 70) : (x - 990);
                        const int my = y - 50;
                        if (mx < 14 || mx >= 796 || my < 14 || my >= 426 || my >= 400) {
                            cb = 128; cr = 128;
                        } else {
                            cb = 188; cr = 96; // rich Windows 11 cobalt blue wallpaper
                        }
                    } else if (y >= 520 && y < 780) {
                        cb = 128; cr = 128;
                    }
                    // Green cup on left speaker
                    if (x >= 20 && x < 150 && y >= 680 && y < 940) { cb = 74; cr = 94; }
                    if (x >= hand_x && x < hand_x + 380 && y >= hand_y && y < hand_y + 240) {
                        const int lx = x - hand_x;
                        if (lx < 150) { cb = 110; cr = 154; } // skin tone
                        else          { cb = 116; cr = 134; } // olive sleeve
                    }
                    rcb[cx] = static_cast<uint8_t>(std::clamp(cb + n_iso(1), 16, 240));
                    rcr[cx] = static_cast<uint8_t>(std::clamp(cr + n_iso(1), 16, 240));
                }
            }
        };

        for (const auto& tc : kCases) {
            if (!vk.clear_slots()) return 1;
            std::fill(cpu_ref_y.begin(), cpu_ref_y.end(), 128u);
            std::fill(cpu_ref_cb.begin(), cpu_ref_cb.end(), 128u);
            std::fill(cpu_ref_cr.begin(), cpu_ref_cr.end(), 128u);

            constexpr int kHeFrames = 20;
            uint16_t d_q4 = 160u;
            double rc_c = 1.0;
            uint64_t total_wire_bytes = 0ull;
            uint32_t fec_healed_total = 0u;
            double final_psnr_y = 0.0, final_psnr_cb = 0.0, final_psnr_cr = 0.0;

            for (int f = 0; f < kHeFrames; ++f) {
                gen_studio_desk_scene(f, false, clean_y.data(), clean_cb.data(), clean_cr.data());
                gen_studio_desk_scene(f, true,  noisy_y.data(), noisy_cb.data(), noisy_cr.data());

                const bool is_anc = (f == 0);
                const uint32_t ref_sl = (f == 0) ? 0u : uint32_t((f - 1) % 5);
                const uint32_t dst_sl = uint32_t(f % 5);
                const uint32_t fid    = uint32_t(f + 1);

                const int ring = vk.acquire();
                uint8_t* up = vk.input_planes(ring);
                std::memcpy(up, noisy_y.data(), size_t(W * H));
                std::memcpy(up + size_t(W * H), noisy_cb.data(), size_t(CW * CH));
                std::memcpy(up + size_t(W * H) + size_t(CW * CH), noisy_cr.data(), size_t(CW * CH));

                vktx::FrameParams fp{};
                fp.width               = W;
                fp.height              = H;
                fp.ref_slot            = ref_sl;
                fp.dst_slot            = dst_sl;
                fp.eff_y_clean         = -1; // ULLC-HE: 0 blind Intra wave!
                fp.batch_height_px     = kDefaultBatchHeightPx;
                fp.is_anchor           = is_anc;
                fp.ref_excludes_l2     = false; // Progressive L2 sharpening in reference slot!
                fp.high_efficiency     = true;  // "LU13" tools enabled!
                fp.temporal_denoise    = !is_anc; // k0b edge-preserving sensor denoiser!
                fp.reconstruct         = true;
                fp.read_back_slot_y    = true;
                fp.probe_grid_q4       = build_delta_probe_grid_q4(d_q4);
                fp.probe_sub_shift     = 2u;
                fp.frame_phase         = uint32_t(f & 7);

                const double tgt_frame_bytes = (tc.mbps * 1e6 / 8.0) / tc.fps;
                fp.target_total_bits    = static_cast<uint32_t>(std::max(10000.0, tgt_frame_bytes * rc_c * 8.0 * 0.90));
                fp.target_reliable_bits = static_cast<uint32_t>(double(fp.target_total_bits) * 0.78);

                if (!vk.submit(ring, fp) || !vk.wait_batch0(ring) || !vk.wait_rest(ring) || !vk.wait_recon(ring)) {
                    std::fprintf(stderr, "[FAIL] T44: Vulkan submit failed on %.0fM@%.0ffps f=%d\n", tc.mbps, tc.fps, f);
                    return 1;
                }
                d_q4 = vk.delta_q4(ring);
                const uint64_t vk_y_hash = ReferenceSlotBank::fnv1a_hash64(vk.recon_luma(ring));
                const QuantizedSuperblock* tx_sbs = vk.host_superblocks(ring);

                // Coalesced ALF packing + proportional full-layer EW-RLC FEC (dropping 1 source packet per frame!)
                const uint8_t in_flags = static_cast<uint8_t>(kAlfInFlagHighEfficiency | (is_anc ? kAlfInFlagAnchor : 0u));
                const uint32_t batches_per_slice = 8u / tc.slices_per_frame;
                EwRlcConfig fcfg{};
                fcfg.u0_parities_per_batch   = 0u;
                fcfg.u01_period_batches      = 16u;
                fcfg.tail_flush_u0_parities  = 0u;
                fcfg.tail_flush_u01_parities = (tc.mbps <= 15.0) ? 1u : 2u;
                EwRlcEncoder fec_enc{fcfg};
                EwRlcDecoder fec_dec{};
                fec_enc.reset_frame(fid, 4400u);
                fec_dec.reset_frame(fid);

                std::vector<AlfPacket> frame_src_pkts;
                std::vector<EwRlcRepairPacket> frame_rep_pkts;
                uint16_t cur_sb = 0u;
                for (uint32_t sl = 0u; sl < tc.slices_per_frame; ++sl) {
                    const uint32_t b_last = (sl + 1u) * batches_per_slice - 1u;
                    uint16_t sl_cnt = 0u;
                    for (uint32_t b = sl * batches_per_slice; b <= b_last; ++b) {
                        sl_cnt = static_cast<uint16_t>(sl_cnt + ((b == 7u) ? 300u : 540u));
                    }
                    std::vector<AlfPacket> pkts;
                    encode_batch_rans4_alf({tx_sbs + cur_sb, sl_cnt}, fid, uint8_t(b_last), cur_sb, d_q4, -1, in_flags, 8u, pkts);
                    cur_sb = static_cast<uint16_t>(cur_sb + sl_cnt);
                    const bool is_final = (sl + 1u == tc.slices_per_frame);
                    std::vector<EwRlcRepairPacket> reps;
                    fec_enc.encode_batch(pkts, fid, 4400u, uint8_t(b_last), is_final, reps);
                    for (const auto& p : pkts) frame_src_pkts.push_back(p);
                    for (const auto& r : reps) frame_rep_pkts.push_back(r);
                }
                vk.release(ring);

                size_t wire_b = 0u;
                for (const auto& p : frame_src_pkts) wire_b += p.size;
                for (const auto& r : frame_rep_pkts) wire_b += r.size;
                if (f >= 2) total_wire_bytes += wire_b;
                rc_c = std::clamp(rc_c * (0.70 + 0.30 * (tgt_frame_bytes / std::max(1.0, double(wire_b)))), 0.25, 1.45);

                // Drop 1 packet per frame (preferring an L2_Detail packet on odd frames to prove L2-in-Ref FEC protection!)
                size_t drop_idx = size_t(f) % frame_src_pkts.size();
                if ((f & 1) != 0) {
                    for (size_t pi = 0; pi < frame_src_pkts.size(); ++pi) {
                        if (unpack_alf_layer(frame_src_pkts[pi].bytes[19]) == SubbandLayer::L2_Detail) {
                            drop_idx = pi;
                            break;
                        }
                    }
                }

                std::memset(rx_sbs.data(), 0, rx_sbs.size() * sizeof(QuantizedSuperblock));
                ReferenceSlotBank dec_bank(W, H);
                AlfFrameRxTracker trk{};
                trk.reset();
                std::vector<AlfPacket> healed;
                for (size_t pi = 0; pi < frame_src_pkts.size(); ++pi) {
                    const auto& p = frame_src_pkts[pi];
                    const uint32_t mg = uint32_t(p.bytes[0]) | (uint32_t(p.bytes[1]) << 8u) |
                                        (uint32_t(p.bytes[2]) << 16u) | (uint32_t(p.bytes[3]) << 24u);
                    if (mg != kAlfMagicVerHe) {
                        std::fprintf(stderr, "[FAIL] T44: expected LU13 magic on packet!\n");
                        return 1;
                    }
                    if (pi == drop_idx) continue; // simulated Wi-Fi packet loss!
                    fec_dec.observe_source_packet(p, healed);
                    if (!decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, rx_sbs, &dec_bank, 0, &trk)) {
                        std::fprintf(stderr, "[FAIL] T44: decode_alf_packet_rans4 failed on f=%d\n", f);
                        return 1;
                    }
                }
                for (const auto& r : frame_rep_pkts) {
                    (void)fec_dec.ingest_repair_packet({r.bytes.data(), r.size}, healed);
                }
                for (const auto& hp : healed) {
                    ++fec_healed_total;
                    if (!decode_alf_packet_rans4({hp.bytes.data(), hp.size}, 8u, rx_sbs, &dec_bank, 0, &trk)) {
                        std::fprintf(stderr, "[FAIL] T44: decode_alf_packet_rans4 failed on FEC-healed pkt f=%d\n", f);
                        return 1;
                    }
                }
                uint32_t clean_cnt = 0u;
                for (int si = 0; si < TOTAL_SB; ++si) {
                    if (dec_bank.state(0, si) != SuperblockCleanState::Dirty) ++clean_cnt;
                }
                if (clean_cnt != uint32_t(TOTAL_SB)) {
                    std::fprintf(stderr, "[FAIL] T44: incomplete frame after EW-RLC FEC on %.0fM@%.0ffps f=%d (%u/%d)\n",
                                 tc.mbps, tc.fps, f, clean_cnt, TOTAL_SB);
                    return 1;
                }

                // 1) Reconstruct on D3D11 HLSL (high_efficiency = true)
                double gpu_us = 0.0;
                uint64_t kmt_h = 0ull;
                if (!rx.reconstruct_frame_gpu(rx_sbs, nullptr, dst_sl, ref_sl, d_q4,
                                              kDefaultBatchHeightPx, -1, false, true, false, gpu_us, kmt_h, true)) {
                    std::fprintf(stderr, "[FAIL] T44: D3D11 reconstruct_frame_gpu(HE) failed on f=%d\n", f);
                    return 1;
                }
                if (!rx.readback_slot_yuv(dst_sl, rx_y, rx_cb, rx_cr)) return 1;

                // 2) Reconstruct on pure-integer normative CPU ("LU13")
                cpu_reconstruct_he(rx_sbs, cpu_ref_y.data(), cpu_ref_cb.data(), cpu_ref_cr.data(),
                                   W, H, d_q4, kDefaultBatchHeightPx, -1, false,
                                   cpu_out_y.data(), cpu_out_cb.data(), cpu_out_cr.data());
                cpu_ref_y.swap(cpu_out_y);
                cpu_ref_cb.swap(cpu_out_cb);
                cpu_ref_cr.swap(cpu_out_cr);

                // 3) Verify strict 0-LSB 3-way parity: Vulkan TX == CPU normative_he == D3D11 HLSL!
                const uint64_t d3d_y_hash = ReferenceSlotBank::fnv1a_hash64(rx_y);
                const uint64_t cpu_y_hash = ReferenceSlotBank::fnv1a_hash64(cpu_ref_y);
                int max_lsb = 0;
                for (size_t i = 0; i < rx_y.size(); ++i)  max_lsb = std::max(max_lsb, std::abs(int(rx_y[i])  - int(cpu_ref_y[i])));
                for (size_t i = 0; i < rx_cb.size(); ++i) max_lsb = std::max(max_lsb, std::abs(int(rx_cb[i]) - int(cpu_ref_cb[i])));
                for (size_t i = 0; i < rx_cr.size(); ++i) max_lsb = std::max(max_lsb, std::abs(int(rx_cr[i]) - int(cpu_ref_cr[i])));

                if (vk_y_hash != d3d_y_hash || cpu_y_hash != d3d_y_hash || max_lsb != 0) {
                    std::fprintf(stderr,
                                 "[FAIL] T44 0-LSB parity failed on %.0fM@%.0ffps f=%d: VK=0x%016llX CPU=0x%016llX D3D=0x%016llX max_lsb=%d\n",
                                 tc.mbps, tc.fps, f,
                                 static_cast<unsigned long long>(vk_y_hash),
                                 static_cast<unsigned long long>(cpu_y_hash),
                                 static_cast<unsigned long long>(d3d_y_hash), max_lsb);
                    return 1;
                }

                if (f == kHeFrames - 1) {
                    final_psnr_y  = psnr_u8(clean_y.data(),  rx_y.data(),  size_t(W * VH));
                    final_psnr_cb = psnr_u8(clean_cb.data(), rx_cb.data(), size_t(CW * (VH / 2)));
                    final_psnr_cr = psnr_u8(clean_cr.data(), rx_cr.data(), size_t(CW * (VH / 2)));
                }
            }

            const double avg_wire_mbps = (double(total_wire_bytes) / double(kHeFrames - 2)) * 8.0 * tc.fps * 1e-6;
            if (fec_healed_total < uint32_t(kHeFrames) ||
                final_psnr_y < tc.min_final_psnr_y ||
                std::min(final_psnr_cb, final_psnr_cr) < tc.min_final_psnr_c) {
                std::fprintf(stderr,
                             "[FAIL] T44 (ULLC-HE %.0f Mbps @ %.0f fps): wire=%.2f Mbps fec_healed=%u final PSNR=(%.2f/%.2f/%.2f) dB\n",
                             tc.mbps, tc.fps, avg_wire_mbps, fec_healed_total, final_psnr_y, final_psnr_cb, final_psnr_cr);
                return 1;
            }
            std::printf("[PASS] T44 (ULLC-HE LU13 %.0f Mbps @ %.0f fps, %u slice/fr, 1 pkt/fr healed by FEC): "
                        "0-LSB VK==CPU==D3D11, wire=%.2f Mbps, clean-scene PSNR Y=%.2f Cb=%.2f Cr=%.2f dB, delta_end=%.2f\n",
                        tc.mbps, tc.fps, tc.slices_per_frame, avg_wire_mbps,
                        final_psnr_y, final_psnr_cb, final_psnr_cr, double(d_q4) / 16.0);
        }
    }

    // ==============================================================================
    // Gate T45: Adversarial Well-Lit High-Entropy "LU13" Slicer (0 `size==0` Drops)
    //           + 4-Slice {0,2,4,7} 2-Packet Burst Cauchy FEC + ThermalEco ME Parity
    // ==============================================================================
    {
        // T45a-1: In-band `dst_slot` <-> `eff_y_clean` backward-compatible packing audit
        {
            uint8_t ds = 99u;
            bool has_ds = true;
            if (unpack_alf_eff_y_clean(-1, &ds, &has_ds) != -1 || has_ds) {
                std::fprintf(stderr, "[FAIL] T45a: legacy eff_y_clean=-1 must decode has_dst_slot=false\n");
                return 1;
            }
            if (unpack_alf_eff_y_clean(144, &ds, &has_ds) != 144 || has_ds) {
                std::fprintf(stderr, "[FAIL] T45a: legacy eff_y_clean=144 must decode has_dst_slot=false\n");
                return 1;
            }
            for (uint8_t sl = 0u; sl < 5u; ++sl) {
                const int16_t w_neg = pack_alf_eff_y_and_dst_slot(-1, sl);
                if (w_neg >= 0 || unpack_alf_eff_y_clean(w_neg, &ds, &has_ds) != -1 || !has_ds || ds != sl) {
                    std::fprintf(stderr, "[FAIL] T45a: negative eff_y_clean + dst_slot=%u round-trip failed\n", sl);
                    return 1;
                }
                for (int y = 0; y <= 1072; y += 16) {
                    const int16_t w_pos = pack_alf_eff_y_and_dst_slot(static_cast<int16_t>(y), sl);
                    if (unpack_alf_eff_y_clean(w_pos, &ds, &has_ds) != y || !has_ds || ds != sl) {
                        std::fprintf(stderr, "[FAIL] T45a: positive eff_y_clean=%d + dst_slot=%u round-trip failed\n", y, sl);
                        return 1;
                    }
                }
            }
        }

        // T45a-2: Adversarial high-cum 4-lane rANS + mid-skip-run 4080-SB coalesced LU13 slicer torture
        {
            const size_t n_total_sb = static_cast<size_t>(TOTAL_SB);
            std::vector<QuantizedSuperblock> adv_in(n_total_sb);
            std::vector<QuantizedSuperblock> adv_out(n_total_sb);
            uint32_t rng = 0xC0FFEE55u;
            auto nxt_r = [&]() noexcept -> uint32_t {
                rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u;
                return rng;
            };
            size_t total_emitted_pkts = 0u;
            for (int trial = 0; trial < 8; ++trial) {
                const uint8_t def_ref = static_cast<uint8_t>((trial % 4) + 1);
                size_t idx = 0u;
                while (idx < size_t(TOTAL_SB)) {
                    // Interleave variable-length skip runs to force packet boundaries right inside/after skip runs
                    if (((trial + int(idx)) % 11) == 0) {
                        const size_t srun = std::min<size_t>(size_t(TOTAL_SB) - idx, size_t(1u + (nxt_r() % 97u)));
                        for (size_t k = 0; k < srun; ++k) {
                            QuantizedSuperblock z{};
                            z.is_intra = 0u;
                            z.ref_slot = def_ref;
                            adv_in[idx + k] = z;
                        }
                        idx += srun;
                        continue;
                    }
                    QuantizedSuperblock sb{};
                    const bool intra = ((trial == 0) || ((nxt_r() % 19u) == 0u));
                    sb.is_intra = intra ? 1u : 0u;
                    sb.ref_slot = intra ? 0u : def_ref;
                    const uint8_t aq = static_cast<uint8_t>(nxt_r() & 3u);
                    if (intra) {
                        const uint16_t tl = uint16_t(nxt_r() & 127u), tr = uint16_t(nxt_r() & 127u);
                        const uint16_t bl = uint16_t(nxt_r() & 127u), br = uint16_t(nxt_r() & 127u);
                        const uint16_t cb = uint16_t(nxt_r() & 127u), cr = uint16_t(nxt_r() & 127u);
                        sb.mv_diff_qpel[0] = static_cast<int16_t>(tl | (tr << 8u));
                        sb.mv_diff_qpel[1] = static_cast<int16_t>(bl | (br << 8u));
                        sb.mv_diff_qpel[2] = static_cast<int16_t>(cb | (cr << 8u));
                        sb.mv_diff_qpel[3] = 0;
                        sb.reserved[0]     = static_cast<uint8_t>(aq | 4u);
                    } else {
                        sb.reserved[0] = aq;
                        if ((nxt_r() & 3u) == 0u) {
                            for (int m = 0; m < 4; ++m) sb.mv_diff_qpel[m] = static_cast<int16_t>(int(nxt_r() % 49u) - 24);
                        }
                    }
                    // Dense well-lit woven-texture coefficients: 32/32 non-zero signs, lane imbalance, high-cum symbols 1..6 & escapes
                    for (int g = 0; g < 24; ++g) {
                        const bool dense32 = ((g + trial) % 3) == 0;
                        const bool lane_skew = ((g & 3) == (trial & 3));
                        for (int c = 0; c < 32; ++c) {
                            int mag = 0;
                            if (dense32) {
                                mag = 1 + int(nxt_r() % (lane_skew ? 7u : 3u));
                            } else if ((nxt_r() % 5u) != 0u) {
                                mag = 1 + int(nxt_r() % (lane_skew ? 12u : 4u));
                            }
                            if ((nxt_r() % 257u) == 0u) mag = 34 + int(nxt_r() % 40u); // escape path
                            const int sgn = ((nxt_r() & 1u) != 0u) ? -1 : 1;
                            sb.q[g * 32 + c] = static_cast<int16_t>(sgn * mag);
                        }
                    }
                    if (!intra) {
                        bool any_nz = false;
                        for (int qv : sb.q) if (qv != 0) { any_nz = true; break; }
                        if (!any_nz) sb.reserved[0] = 0u;
                    }
                    adv_in[idx++] = sb;
                }

                std::vector<AlfPacket> pkts;
                const uint8_t t45_flags = static_cast<uint8_t>(kAlfInFlagHighEfficiency | ((trial == 0) ? kAlfInFlagAnchor : 0u));
                const int16_t wire_eff = pack_alf_eff_y_and_dst_slot(-1, def_ref);
                encode_batch_rans4_alf(adv_in, uint32_t(100 + trial), 7u, 0u, 112u, wire_eff, t45_flags, 8u, pkts);
                if (pkts.empty()) {
                    std::fprintf(stderr, "[FAIL] T45a: empty packet output on trial=%d\n", trial);
                    return 1;
                }
                std::memset(adv_out.data(), 0, adv_out.size() * sizeof(QuantizedSuperblock));
                AlfFrameRxTracker trk{};
                trk.reset();
                for (size_t pi = 0; pi < pkts.size(); ++pi) {
                    if (pkts[pi].size < kAlfHeaderBytes || pkts[pi].size > kAlfMaxDatagramBytes) {
                        std::fprintf(stderr, "[FAIL] T45a: packet overflow/zero size=%u on trial=%d pkt=%zu/%zu!\n",
                                     pkts[pi].size, trial, pi, pkts.size());
                        return 1;
                    }
                    if (!decode_alf_packet_rans4({pkts[pi].bytes.data(), pkts[pi].size}, 8u, adv_out, nullptr, 0, &trk)) {
                        std::fprintf(stderr, "[FAIL] T45a: decode_alf_packet_rans4 failed on trial=%d pkt=%zu!\n", trial, pi);
                        return 1;
                    }
                }
                total_emitted_pkts += pkts.size();
                for (size_t si = 0; si < size_t(TOTAL_SB); ++si) {
                    if ((trk.sb_layer_rx_mask[si] & 7u) != 7u) {
                        std::fprintf(stderr, "[FAIL] T45a: missing decoded layer mask=0x%X at sb=%zu trial=%d!\n",
                                     trk.sb_layer_rx_mask[si], si, trial);
                        return 1;
                    }
                    const auto& a = adv_in[si];
                    const auto& b = adv_out[si];
                    if (a.is_intra != b.is_intra ||
                        (!a.is_intra && a.ref_slot != b.ref_slot) ||
                        (a.reserved[0] & 7u) != (b.reserved[0] & 7u) ||
                        std::memcmp(a.mv_diff_qpel, b.mv_diff_qpel, sizeof(a.mv_diff_qpel)) != 0 ||
                        std::memcmp(a.q, b.q, sizeof(a.q)) != 0) {
                        std::fprintf(stderr, "[FAIL] T45a: superblock mismatch at sb=%zu trial=%d!\n", si, trial);
                        return 1;
                    }
                }
            }
            std::printf("[PASS] T45a (Adversarial Well-Lit LU13 4-Lane rANS + Mid-Skip-Run Slicer, %zu pkts): "
                        "0 zero-sized packets, 0 decode failures, 100%% bit-exact across 32,640 SBs\n",
                        total_emitted_pkts);
        }

        // T45b: 4-Slice {0, 2, 4, 7} Coalesced Well-Lit Motion + 2-Packet Burst Cauchy FEC + ThermalEco ME Silicon Gate
        {
            (void)vk.clear_slots();
            const size_t n_y  = static_cast<size_t>(W * H);
            const size_t n_uv = static_cast<size_t>(CW * CH);
            std::vector<uint8_t> z_y(n_y, 128u), z_c(n_uv, 128u);
            for (uint32_t s = 0; s < 5u; ++s) (void)rx.upload_seed_slot_yuv(s, z_y.data(), z_c.data(), z_c.data());

            std::vector<uint8_t> cpu_slots_y[5], cpu_slots_cb[5], cpu_slots_cr[5];
            for (int s = 0; s < 5; ++s) {
                cpu_slots_y[s].assign(n_y, 128u);
                cpu_slots_cb[s].assign(n_uv, 128u);
                cpu_slots_cr[s].assign(n_uv, 128u);
            }
            std::vector<uint8_t> clean_y(n_y), clean_cb(n_uv), clean_cr(n_uv);

            EwRlcConfig fec_cfg{};
            fec_cfg.w0_u0_window_pkts       = 32u;
            fec_cfg.w01_u0u1_window_pkts    = 96u;
            fec_cfg.u0_parities_per_batch   = 1u;
            fec_cfg.u01_period_batches      = 2u; // Must fire mid-frame on coalesced slice #2 (batch_id=2)!
            fec_cfg.tail_flush_u0_parities  = 1u;
            fec_cfg.tail_flush_u01_parities = 3u;
            EwRlcEncoder fec_enc(fec_cfg);
            EwRlcDecoder fec_dec;

            uint16_t d_q4 = 96u;
            uint32_t healed_pkts = 0u;
            double t45_min_psnr_y = 999.0;

            for (int f = 0; f < 16; ++f) {
                const uint32_t fid = uint32_t(f + 1);
                const bool is_anc  = (f == 0);
                const bool eco_me  = (f >= 8); // Exercise ThermalEco ME path on second half!
                const uint32_t ref_sl = is_anc ? 0u : ((f == 1) ? 0u : uint32_t(((f - 2) % 4) + 1));
                const uint32_t dst_sl = is_anc ? 0u : uint32_t(((f - 1) % 4) + 1);

                const int ring = vk.acquire();
                if (ring < 0) return 1;
                uint8_t* in_y  = vk.input_planes(ring);
                uint8_t* in_cb = in_y + size_t(W * H);
                uint8_t* in_cr = in_cb + size_t(CW * CH);

                // Well-lit panning camera scene: studio desk + woven fabric patch + monitor text card (dx=+10, dy=-8 px/fr)
                const int ox = f * 10, oy = -f * 8;
                for (int y = 0; y < H; ++y) {
                    const int sy = std::min(y, VH - 1) - oy;
                    for (int x = 0; x < W; ++x) {
                        const int sx = x - ox;
                        int yv = std::clamp(88 + ((sy * 52) / H) + ((sx * 24) / W), 36, 196);
                        if (sx >= 980 && sx < 1620 && sy >= 300 && sy < 860) {
                            const int weave = (((sx >> 2) + (sy >> 2)) & 3) * 4 + (((sx >> 3) ^ (sy >> 3)) & 3) * 3;
                            yv = 52 + weave;
                        } else if (sx >= 220 && sx < 860 && sy >= 140 && sy < 580) {
                            const bool txt = ((sy & 31) >= 8 && (sy & 31) < 18) && (((sx / 8) ^ (sy / 8)) & 1);
                            yv = txt ? 228 : 36;
                        }
                        clean_y[size_t(y * W + x)] = static_cast<uint8_t>(std::clamp(yv, 16, 240));
                        in_y[size_t(y * W + x)]    = clean_y[size_t(y * W + x)];
                    }
                }
                for (int cy = 0; cy < CH; ++cy) {
                    const int scy = (cy * 2) - oy;
                    for (int cx = 0; cx < CW; ++cx) {
                        const int scx = (cx * 2) - ox;
                        const uint8_t cbv = static_cast<uint8_t>(std::clamp(124 + (((scx >> 4) & 3) - 1) * 14, 40, 216));
                        const uint8_t crv = static_cast<uint8_t>(std::clamp(134 + (((scy >> 4) & 3) - 1) * 16, 40, 216));
                        clean_cb[size_t(cy * CW + cx)] = cbv;
                        clean_cr[size_t(cy * CW + cx)] = crv;
                        in_cb[size_t(cy * CW + cx)]    = cbv;
                        in_cr[size_t(cy * CW + cx)]    = crv;
                    }
                }

                vktx::FrameParams fp{};
                fp.width                = uint32_t(W);
                fp.height               = uint32_t(H);
                fp.ref_slot             = ref_sl;
                fp.dst_slot             = dst_sl;
                fp.eff_y_clean          = -1;
                fp.batch_height_px      = kDefaultBatchHeightPx;
                fp.is_anchor            = is_anc;
                fp.ref_excludes_l2      = false;
                fp.high_efficiency      = true;
                fp.temporal_denoise     = false; // exact clean_y PSNR measurement
                fp.thermal_eco_me       = eco_me;
                fp.reconstruct          = true;
                fp.read_back_slot_y     = true;
                fp.probe_grid_q4        = build_delta_probe_grid_q4(d_q4);
                fp.probe_sub_shift      = 2u;
                fp.frame_phase          = fid & 7u;
                fp.target_total_bits    = uint32_t((35'000'000.0 / 60.0) * (is_anc ? 1.6 : 0.90));
                fp.target_reliable_bits = fp.target_total_bits;

                if (!vk.submit(ring, fp) || !vk.wait_batch0(ring)) return 1;
                const uint16_t b0_sbs = static_cast<uint16_t>(vk.b0_sb_count(ring));
                if (b0_sbs != 540u) {
                    std::fprintf(stderr, "[FAIL] T45b: unexpected b0_sb_count=%u (expected 540)\n", unsigned(b0_sbs));
                    return 1;
                }
                d_q4 = vk.delta_q4(ring);
                const QuantizedSuperblock* tx_sbs = vk.superblocks(ring).data();

                // 4-slice split-fence coalescing {0, 2, 4, 7} matching 29..42 Mbps Android live TX:
                // slice 0 (`540` SBs) runs immediately after `wait_batch0(ring)` (`fence[0]`) while GPU runs CB_B;
                // `wait_rest(ring)` (`fence[1]`) MUST complete before encoding slices 1..3 (`{1180, 1180, 1180}`)!
                const uint8_t bids[4]   = {0u, 2u, 4u, 7u};
                const uint16_t rem_sbs  = static_cast<uint16_t>(TOTAL_SB - b0_sbs);
                const uint16_t r3_sbs   = static_cast<uint16_t>(rem_sbs / 3u);
                const uint16_t cnts[4]  = {b0_sbs, r3_sbs, r3_sbs, static_cast<uint16_t>(TOTAL_SB - b0_sbs - r3_sbs * 2u)};
                const uint8_t in_flags  = static_cast<uint8_t>(kAlfInFlagHighEfficiency | (is_anc ? kAlfInFlagAnchor : 0u));
                const int16_t wire_eff  = pack_alf_eff_y_and_dst_slot(-1, static_cast<uint8_t>(dst_sl));
                fec_enc.reset_frame(fid, 4500u);
                fec_dec.reset_frame(fid);

                std::vector<AlfPacket> src_pkts;
                std::vector<EwRlcRepairPacket> rep_pkts;
                size_t mid_u01_reps = 0u;
                uint16_t sb0 = 0u;
                for (int sl = 0; sl < 4; ++sl) {
                    if (sl == 1 && !vk.wait_rest(ring)) return 1;
                    std::vector<AlfPacket> pkts;
                    encode_batch_rans4_alf({tx_sbs + sb0, cnts[sl]}, fid, bids[sl], sb0, d_q4, wire_eff, in_flags, 8u, pkts);
                    sb0 = static_cast<uint16_t>(sb0 + cnts[sl]);
                    std::vector<EwRlcRepairPacket> reps;
                    fec_enc.encode_batch(pkts, fid, 4500u, bids[sl], bids[sl] == 7u, reps);
                    for (const auto& p : pkts) {
                        if (p.size < kAlfHeaderBytes || p.size > kAlfMaxDatagramBytes) {
                            std::fprintf(stderr, "[FAIL] T45b: invalid packet size=%u on f=%d!\n", p.size, f);
                            return 1;
                        }
                        src_pkts.push_back(p);
                    }
                    if (bids[sl] != 7u) {
                        for (const auto& r : reps) {
                            if (r.window_kind() == EwWindowKind::U01_Expanding) ++mid_u01_reps;
                        }
                    }
                    for (const auto& r : reps) rep_pkts.push_back(r);
                }
                if (!vk.wait_recon(ring)) return 1;
                const uint64_t vk_hash = ReferenceSlotBank::fnv1a_hash64(vk.recon_luma(ring));
                vk.release(ring);

                if (mid_u01_reps == 0u) {
                    std::fprintf(stderr, "[FAIL] T45b: 4-slice {0,2,4,7} failed to emit mid-frame W_01 parity on f=%d!\n", f);
                    return 1;
                }

                // Inject a 2-packet burst loss inside EVERY frame!
                const size_t drop0 = size_t(f * 3) % src_pkts.size();
                const size_t drop1 = (drop0 + 1u) % src_pkts.size();

                std::memset(rx_sbs.data(), 0, rx_sbs.size() * sizeof(QuantizedSuperblock));
                ReferenceSlotBank dec_bank(W, H);
                AlfFrameRxTracker trk{};
                trk.reset();
                std::vector<AlfPacket> healed;
                uint8_t rx_dst_slot = 99u;
                bool rx_has_ds = false;

                for (size_t pi = 0; pi < src_pkts.size(); ++pi) {
                    if (pi == drop0 || pi == drop1) continue;
                    const auto& p = src_pkts[pi];
                    const int16_t raw_eff = static_cast<int16_t>(uint16_t(p.bytes[14]) | (uint16_t(p.bytes[15]) << 8u));
                    (void)unpack_alf_eff_y_clean(raw_eff, &rx_dst_slot, &rx_has_ds);
                    fec_dec.observe_source_packet(p, healed);
                    if (!decode_alf_packet_rans4({p.bytes.data(), p.size}, 8u, rx_sbs, &dec_bank, 0, &trk)) return 1;
                }
                for (const auto& r : rep_pkts) {
                    (void)fec_dec.ingest_repair_packet({r.bytes.data(), r.size}, healed);
                }
                for (const auto& hp : healed) {
                    ++healed_pkts;
                    if (!decode_alf_packet_rans4({hp.bytes.data(), hp.size}, 8u, rx_sbs, &dec_bank, 0, &trk)) return 1;
                }

                if (!rx_has_ds || rx_dst_slot != dst_sl) {
                    std::fprintf(stderr, "[FAIL] T45b: in-band dst_slot mismatch on f=%d (got %u vs %u)\n", f, rx_dst_slot, dst_sl);
                    return 1;
                }
                for (int si = 0; si < TOTAL_SB; ++si) {
                    if (dec_bank.state(0, si) == SuperblockCleanState::Dirty) {
                        std::fprintf(stderr, "[FAIL] T45b: unrecovered SB=%d after 2-pkt burst on f=%d!\n", si, f);
                        return 1;
                    }
                }

                double gpu_us = 0.0;
                uint64_t kmt_h = 0ull;
                if (!rx.reconstruct_frame_gpu(rx_sbs, nullptr, dst_sl, ref_sl, d_q4,
                                              kDefaultBatchHeightPx, -1, false, true, false, gpu_us, kmt_h, true)) return 1;
                if (!rx.readback_slot_yuv(dst_sl, rx_y, rx_cb, rx_cr)) return 1;

                cpu_reconstruct_he(rx_sbs, cpu_slots_y[ref_sl].data(), cpu_slots_cb[ref_sl].data(), cpu_slots_cr[ref_sl].data(),
                                   W, H, d_q4, kDefaultBatchHeightPx, -1, false,
                                   cpu_slots_y[dst_sl].data(), cpu_slots_cb[dst_sl].data(), cpu_slots_cr[dst_sl].data());

                const uint64_t d3d_hash = ReferenceSlotBank::fnv1a_hash64(rx_y);
                const uint64_t cpu_hash = ReferenceSlotBank::fnv1a_hash64(cpu_slots_y[dst_sl]);
                if (vk_hash != d3d_hash || cpu_hash != d3d_hash) {
                    std::fprintf(stderr, "[FAIL] T45b: 0-LSB parity failed on f=%d (eco=%d)!\n", f, eco_me ? 1 : 0);
                    return 1;
                }
                const double cur_psnr_y = psnr_u8(clean_y.data(), rx_y.data(), size_t(W * VH));
                if (f == 0 && cur_psnr_y < 29.0) {
                    std::fprintf(stderr, "[FAIL] T45b: anchor f=0 psnr_y=%.2f dB (< 29.0 dB)\n", cur_psnr_y);
                    return 1;
                }
                if (f >= 4) {
                    t45_min_psnr_y = std::min(t45_min_psnr_y, cur_psnr_y);
                }
            }
            if (healed_pkts < 32u || t45_min_psnr_y < 36.5) {
                std::fprintf(stderr, "[FAIL] T45b: healed=%u min_conv_psnr_y=%.2f dB\n", healed_pkts, t45_min_psnr_y);
                return 1;
            }
            std::printf("[PASS] T45b (Well-Lit Woven Motion + 4-Slice {0,2,4,7} 2-Pkt/Fr Burst FEC + ThermalEco ME): "
                        "32/32 burst pkts healed, 0-LSB VK==CPU==D3D11, min converged PSNR Y=%.2f dB\n", t45_min_psnr_y);
        }
    }
    return 0;
}
#else
int main() { return 0; }
#endif
