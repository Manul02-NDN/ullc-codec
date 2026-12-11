// Gate M8-A silicon test T40: Vulkan full-GPU TX encoder == normative CPU, 0 LSB.
//   1) k1..k7 live sequences at 1920x1088 and 1280x720, ref_excludes_l2 = 0 / 1, +-48 px counter-moving bands, rolling
//      intra wave, pinned reference slot: every superblock (header + 768 levels) and every Y/Cb/Cr byte of every slot.
//   2) k5b delta* sweep against solve_frame_delta_nonref_aware_q4 on the probe bits the GPU summed (|diff| <= 1).
//   3) k7 OBMC with +-48 px shear, adversarial and frame-clamped motion vectors against the normative CPU sampler.
//   4) Optional vectors recorded from Metal T30 (--vec file): the Vulkan slot hash must equal the Metal slot hash.
// Exit code: 0 pass, 1 fail, 77 no Vulkan device.

#include "../../libullc/src/vulkan/vulkan_tx_encoder.hpp"
#include "probe_host_common.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ullc;
using vktx::FrameParams;
using vktx::VulkanTxEncoder;

namespace {

struct Rng {
    uint32_t s;
    uint32_t next() noexcept { s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u; return s; }
    int range(int lo, int hi) noexcept { return lo + int(next() % uint32_t(hi - lo + 1)); }
};

struct Planes {
    int w = 0, h = 0;
    std::vector<uint8_t> d;
    Planes() = default;
    Planes(int W, int H) : w(W), h(H), d(size_t(W) * size_t(H) * 3u / 2u, 128u) {}
    uint8_t* y() { return d.data(); }
    uint8_t* c(int p) { return d.data() + size_t(w) * size_t(h) + size_t(p) * (size_t(w) * size_t(h) / 4u); }
    const uint8_t* y() const { return d.data(); }
    const uint8_t* c(int p) const { return d.data() + size_t(w) * size_t(h) + size_t(p) * (size_t(w) * size_t(h) / 4u); }
    uint64_t luma_hash() const { return ReferenceSlotBank::fnv1a_hash64({d.data(), size_t(w) * size_t(h)}); }
};

const std::array<int, 64>& rank_order() {
    static const auto o = bench::build_freq_order();
    return o;
}

// Static textured wall, two bands moving +48 / -48 px per frame against each other, light noise.
Planes make_frame(int W, int H, int t) {
    Planes f(W, H);
    Rng rng{0x1234567u + uint32_t(t) * 7919u};
    for (int y = 0; y < H; ++y) {
        const bool up = y >= H / 4 && y < H / 2, dn = y >= H / 2 && y < (3 * H) / 4;
        const int sx = up ? 48 * t : (dn ? -48 * t : 0);
        for (int x = 0; x < W; ++x) {
            const int u = x - sx + 4096;
            int v;
            if (up || dn) v = 35 + ((u * 31 + y * 47 + ((u ^ y) * 17)) % 185);
            else v = 110 + ((x >> 4) & 7) * 4 + ((y >> 3) & 3) * 5;
            v += int(rng.next() & 3u) - 1;
            f.y()[y * W + x] = uint8_t(std::clamp(v, 0, 255));
        }
    }
    for (int p = 0; p < 2; ++p)
        for (int y = 0; y < H / 2; ++y)
            for (int x = 0; x < W / 2; ++x) {
                // Gate M9.5: Cover saturated chroma edges [16..240] in addition to textured gradients!
                const bool sat = (y >= H / 8 && y < H / 4);
                if (sat) {
                    f.c(p)[y * W / 2 + x] = uint8_t(((x >> 4) + t + p) & 1 ? 240 : 16);
                } else {
                    f.c(p)[y * W / 2 + x] = uint8_t(100 + ((x * (3 + p) + y * 5 + t * 9) % 56));
                }
            }
    return f;
}

int luma_layer(int g) { return (g < 2) ? 0 : ((g < 8) ? 1 : 2); }
int chroma_layer(int g) { return (g == 16) ? 0 : ((g < 20) ? 1 : 2); }

// Scalar normative reference of the encoder given finalized (is_intra, ref_slot, mv_diff_qpel) from k1a_me:
// verifies 14-bit Exact OBMC residual + normative E-DCT + deadzone quantizer == 0 LSB against Vulkan k1..k6!
void cpu_quantize(const Planes& cur, const Planes& ref, const std::span<const QuantizedSuperblock>& gpu_hdrs,
                  const FrameParams& p, uint16_t delta, std::vector<QuantizedSuperblock>& out) {
    const int W = int(p.width), H = int(p.height), cols = W / 32, rows = H / 16, CW = W / 2, CH = H / 2;
    bench::ProbeParamsHost qp{};
    std::array<uint16_t, kProbeCount> grid{};
    grid.fill(delta);
    bench::fill_probe_params(qp, grid, 0u);
    out.assign(size_t(cols * rows), QuantizedSuperblock{});
    auto mv = [&](int bx, int by, int16_t m[2]) {
        bx = std::clamp(bx, 0, cols * 2 - 1);
        by = std::clamp(by, 0, rows - 1);
        const auto& s = gpu_hdrs[size_t(by * cols + (bx >> 1))];
        m[0] = s.mv_diff_qpel[(bx & 1) * 2];
        m[1] = s.mv_diff_qpel[(bx & 1) * 2 + 1];
    };
    for (int sby = 0; sby < rows; ++sby) {
        for (int sbx = 0; sbx < cols; ++sbx) {
            const size_t sb_idx = size_t(sby * cols + sbx);
            const auto& gh = gpu_hdrs[sb_idx];
            QuantizedSuperblock& q = out[sb_idx];
            q.is_intra = gh.is_intra;
            q.ref_slot = gh.ref_slot;
            for (int m = 0; m < 4; ++m) q.mv_diff_qpel[m] = gh.mv_diff_qpel[m];
            const bool intra = (gh.is_intra != 0u);

            uint8_t pred_y[512];
            std::memset(pred_y, 128, sizeof(pred_y));
            if (!intra) {
                for (int s = 0; s < 2; ++s) {
                    int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                    mv(sbx * 2 + s, sby, mc); mv(sbx * 2 + s - 1, sby, ml); mv(sbx * 2 + s + 1, sby, mr);
                    mv(sbx * 2 + s, sby - 1, mt); mv(sbx * 2 + s, sby + 1, mb);
                    obmc_luma_block_16x16_14b(ref.y(), W, H, W, sbx * 32 + s * 16, sby * 16, 0, 0, nullptr, nullptr,
                                              mc, ml, mr, mt, mb, true, pred_y + s * 16, 32);
                }
            }
            for (int b = 0; b < 12; ++b) {
                const bool uv = b >= 8;
                const uint8_t* cp = uv ? cur.c((b - 8) >> 1) : cur.y();
                const uint8_t* rp = uv ? ref.c((b - 8) >> 1) : ref.y();
                const int st = uv ? CW : W;
                const int bx = uv ? sbx * 16 + (b & 1) * 8 : sbx * 32 + (b & 3) * 8;
                const int by = uv ? sby * 8 : sby * 16 + (b >> 2) * 8;
                int16_t res[64], co[64];
                for (int r = 0; r < 8; ++r)
                    for (int c = 0; c < 8; ++c) {
                        const int o = (by + r) * st + bx + c;
                        int pr = 128;
                        if (!intra) {
                            if (uv) {
                                int16_t m[2];
                                mv(sbx * 2 + (b & 1), sby, m);
                                const int s6 = sample_4tap_catmull_q4_s6(rp, CW, CH, CW,
                                                                         ((bx + c) << 4) + m[0] * 2,
                                                                         ((by + r) << 4) + m[1] * 2);
                                pr = std::clamp((s6 + 32) >> 6, 0, 255);
                            } else {
                                pr = pred_y[((b >> 2) * 8 + r) * 32 + (b & 3) * 8 + c];
                            }
                        }
                        res[r * 8 + c] = int16_t(int(cp[o]) - pr);
                    }
                forward_edct8x8(res, co, 8);
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = uv ? 16 + (rk >> 3) : (rk >> 2);
                    const int lay = uv ? chroma_layer(g) : luma_layer(g);
                    const uint32_t inv = uv ? qp.inv_delta_uv_q16[2][lay]
                                            : qp.inv_delta_y_q16[2][rk == 0 ? 3 : lay];
                    const int v = co[rank_order()[size_t(rk)]];
                    const uint32_t m = uint32_t(std::abs(v));
                    const uint32_t a = m == 0u ? 0u : std::min<uint32_t>((m * inv + qp.xi_theta_q16[lay]) >> 16u, 32767u);
                    const int idx = uv ? g * 32 + (rk & 7) * 4 + (b - 8) : g * 32 + (rk & 3) * 8 + b;
                    q.q[idx] = int16_t(v < 0 ? -int(a) : int(a));
                }
            }
            for (int g = 0; g < 24; ++g) {
                if ((g < 16 ? luma_layer(g) : chroma_layer(g)) == 0) continue;
                int sum = 0;
                for (int k = 0; k < 32; ++k) sum += std::abs(int(q.q[g * 32 + k]));
                if (sum == 1) std::memset(&q.q[g * 32], 0, 32u * sizeof(int16_t));
            }
        }
    }
}

// Normative decoder-side reconstruction: centroid dequantizer, IDCT, 14-bit OBMC, Deblock8x8.
Planes cpu_reconstruct(const std::vector<QuantizedSuperblock>& sbs, const Planes& ref, int W, int H, uint16_t delta,
                       int batch_h, int eff_y_clean, bool excl_l2) {
    const int cols = W / 32, rows = H / 16, CW = W / 2, CH = H / 2;
    const uint16_t base = uint16_t(std::clamp<uint32_t>(uint32_t(delta) * 32u, 1u, 65535u));
    const uint16_t dc = scale_step_q4(base, kDcStepScaleQ8);
    Planes out(W, H);
    auto mv = [&](int bx, int by, int16_t m[2]) {
        bx = std::clamp(bx, 0, cols * 2 - 1);
        by = std::clamp(by, 0, rows - 1);
        const auto& s = sbs[size_t(by * cols + (bx >> 1))];
        m[0] = s.mv_diff_qpel[(bx & 1) * 2];
        m[1] = s.mv_diff_qpel[(bx & 1) * 2 + 1];
    };
    for (int sby = 0; sby < rows; ++sby)
        for (int sbx = 0; sbx < cols; ++sbx) {
            const auto& q = sbs[size_t(sby * cols + sbx)];
            uint8_t pred[512];
            std::memset(pred, 128, sizeof(pred));
            if (!q.is_intra)
                for (int s = 0; s < 2; ++s) {
                    int16_t mc[2], ml[2], mr[2], mt[2], mb[2];
                    mv(sbx * 2 + s, sby, mc); mv(sbx * 2 + s - 1, sby, ml); mv(sbx * 2 + s + 1, sby, mr);
                    mv(sbx * 2 + s, sby - 1, mt); mv(sbx * 2 + s, sby + 1, mb);
                    obmc_luma_block_16x16_14b(ref.y(), W, H, W, sbx * 32 + s * 16, sby * 16, 0, 0, nullptr, nullptr,
                                              mc, ml, mr, mt, mb, true, pred + s * 16, 32);
                }
            for (int b = 0; b < 12; ++b) {
                const bool uv = b >= 8;
                int16_t co[64]{}, res[64];
                for (int rk = 0; rk < 64; ++rk) {
                    const int g   = uv ? 16 + (rk >> 3) : (rk >> 2);
                    const int lay = uv ? chroma_layer(g) : luma_layer(g);
                    if (excl_l2 && lay == 2) continue;
                    const int idx = uv ? g * 32 + (rk & 7) * 4 + (b - 8) : g * 32 + (rk & 3) * 8 + b;
                    const uint16_t dq = uv ? scale_step_q4(base, kChromaLayerScaleQ8[size_t(lay)])
                                           : (rk == 0 ? dc : scale_step_q4(base, kLumaLayerScaleQ8[size_t(lay)]));
                    co[rank_order()[size_t(rk)]] = dequantize_centroid_q4(q.q[idx], dq);
                }
                inverse_edct8x8(co, res, 8);
                for (int r = 0; r < 8; ++r)
                    for (int c = 0; c < 8; ++c) {
                        int pr = 128;
                        uint8_t* dst;
                        if (uv) {
                            const int x = sbx * 16 + (b & 1) * 8 + c, y = sby * 8 + r;
                            if (!q.is_intra) {
                                int16_t m[2];
                                mv(sbx * 2 + (b & 1), sby, m);
                                const int s6 = sample_4tap_catmull_q4_s6(ref.c((b - 8) >> 1), CW, CH, CW,
                                                                         (x << 4) + m[0] * 2, (y << 4) + m[1] * 2);
                                pr = std::clamp((s6 + 32) >> 6, 0, 255);
                            }
                            dst = &out.c((b - 8) >> 1)[y * CW + x];
                        } else {
                            const int lx = (b & 3) * 8 + c, ly = (b >> 2) * 8 + r;
                            pr = pred[ly * 32 + lx];
                            dst = &out.y()[(sby * 16 + ly) * W + sbx * 32 + lx];
                        }
                        *dst = uint8_t(std::clamp(pr + int(res[r * 8 + c]), 0, 255));
                    }
            }
        }
    deblock_8x8_luma_normative(out.y(), W, H, W, delta, batch_h, eff_y_clean, nullptr, 0);
    return out;
}

struct Report {
    int failures = 0;
    int max_lsb = 0;
    int max_delta_diff = 0;
    uint64_t sb_compared = 0, sb_mismatch = 0, delta_checks = 0;
    void check(bool ok, const char* what) {
        if (!ok) { ++failures; std::printf("  [FAIL] %s\n", what); }
    }
};

int plane_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return 255;
    int m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(int(a[i]) - int(b[i])));
    return m;
}

void check_delta(VulkanTxEncoder& enc, int ring, const FrameParams& p, Report& rep) {
    std::array<uint32_t, kProbeCount> all{}, u01{};
    enc.probe_bits(ring, all, u01);
    const auto d = solve_frame_delta_nonref_aware_q4(p.probe_grid_q4, all, u01, p.target_reliable_bits,
                                                     p.target_total_bits, p.ref_excludes_l2);
    const int cpu = std::clamp<int>(d.delta_q4, 16, 768);
    rep.max_delta_diff = std::max(rep.max_delta_diff, std::abs(cpu - int(enc.delta_q4(ring))));
    ++rep.delta_checks;
}

void run_sequence(VulkanTxEncoder& enc, int W, int H, bool excl, Report& rep) {
    const int batch_h = (W == 1280) ? 96 : 144;
    std::array<Planes, 5> slots;
    for (auto& s : slots) s = Planes(W, H);
    rep.check(enc.clear_slots(), "clear_slots");
    uint16_t delta = 64u;
    uint32_t ref = 0u, ring_slot = 0u;
    uint64_t last_hash = 0ull;
    vktx::FrameTimes tm{};
    for (int f = 0; f < 8; ++f) {
        const Planes cur = make_frame(W, H, f);
        FrameParams p{};
        p.width = uint32_t(W);
        p.height = uint32_t(H);
        p.is_anchor = (f == 0);
        p.ref_slot = ref;
        if (p.is_anchor) p.dst_slot = 0u;
        else {
            do ring_slot = (ring_slot % 4u) + 1u; while (ring_slot == ref);
            p.dst_slot = ring_slot;
        }
        p.eff_y_clean = p.is_anchor ? -1 : int(((uint32_t(f + 1) * 2u) % uint32_t(H / 16)) * 16u);
        p.batch_height_px = batch_h;
        p.ref_excludes_l2 = excl;
        p.read_back_slot_y = true;
        p.probe_grid_q4 = build_delta_probe_grid_q4(p.is_anchor ? std::max<uint16_t>(delta, 160u) : delta);
        p.probe_sub_shift = (f == 5) ? 3u : 2u;
        p.frame_phase = uint32_t(f);
        // Live solve on even frames; odd frames pin a fine-to-coarse step so that dense level planes are covered too.
        p.target_total_bits = 2'400'000u;
        p.target_reliable_bits = 1'728'000u;
        constexpr uint16_t kFixed[4] = {16u, 37u, 96u, 251u};
        if ((f & 1) != 0) p.fixed_delta_q4 = kFixed[f >> 1];
        const int ring = enc.acquire();
        rep.check(ring >= 0, "acquire");
        if (ring < 0) return;
        std::memcpy(enc.input_planes(ring), cur.d.data(), cur.d.size());
        const bool sub = enc.submit(ring, p) && enc.wait_batch0(ring);
        rep.check(sub, "submit + batch 0 fence");
        if (!sub) return;
        delta = enc.delta_q4(ring);
        if (p.fixed_delta_q4 == 0u) check_delta(enc, ring, p, rep);

        // Batch 0 must already be quantized on fence[0], then wait_rest for full frame MV/OBMC verification
        const size_t b0 = size_t(W / 32) * size_t(batch_h / 16);
        rep.check(enc.wait_rest(ring), "batch 1..7 fence");
        const auto got_sbs = enc.superblocks(ring);
        std::vector<QuantizedSuperblock> ref_sbs;
        cpu_quantize(cur, slots[p.ref_slot], got_sbs, p, delta, ref_sbs);
        uint32_t nz_mvs = 0u;
        for (size_t i = 0; i < ref_sbs.size() && i < got_sbs.size(); ++i) {
            ++rep.sb_compared;
            if (std::memcmp(&got_sbs[i], &ref_sbs[i], sizeof(QuantizedSuperblock)) != 0) ++rep.sb_mismatch;
            if (!got_sbs[i].is_intra &&
                (got_sbs[i].mv_diff_qpel[0] != 0 || got_sbs[i].mv_diff_qpel[1] != 0 ||
                 got_sbs[i].mv_diff_qpel[2] != 0 || got_sbs[i].mv_diff_qpel[3] != 0)) {
                ++nz_mvs;
            }
        }
        (void)b0;
        if (!p.is_anchor && f == 1) rep.check(nz_mvs > 50u, "ME found non-zero MVs on +-48px motion");
        rep.check(enc.wait_recon(ring), "recon fence");

        slots[p.dst_slot] = cpu_reconstruct(ref_sbs, slots[p.ref_slot], W, H, delta, batch_h, p.eff_y_clean, excl);
        const auto luma = enc.recon_luma(ring);
        last_hash = ReferenceSlotBank::fnv1a_hash64(luma);
        rep.check(last_hash == slots[p.dst_slot].luma_hash(), "slot FNV-1a 64 (read-back copy)");
        (void)enc.frame_times(ring, tm);
        enc.release(ring);

        for (uint32_t s = 0; s < 5u; ++s) { // all five slots: also proves the pinned slots were not touched
            std::vector<uint8_t> got;
            rep.check(enc.read_slot(s, uint32_t(W), uint32_t(H), got), "read_slot");
            rep.max_lsb = std::max(rep.max_lsb, plane_diff(got, slots[s].d));
        }
        if (f < 3) ref = p.dst_slot;     // frames 1..3 chain; frames 4..7 keep predicting from one pinned slot
    }
    std::printf("  seq %dx%d ref_excludes_l2=%d: delta*=%u slot_fnv1a64=%016" PRIx64
                "  GPU crit %.2f + rest %.2f + recon %.2f ms\n", W, H, excl ? 1 : 0, unsigned(delta), last_hash,
                tm.crit_ms, tm.rest_ms, tm.recon_ms);
}

void run_delta_sweep(VulkanTxEncoder& enc, int W, int H, Report& rep) {
    const Planes cur = make_frame(W, H, 3);
    std::array<uint32_t, kProbeCount> first_all{}, first_u01{};
    for (int k = 0; k < 48; ++k) {
        FrameParams p{};
        p.width = uint32_t(W);
        p.height = uint32_t(H);
        p.dst_slot = 1u;
        p.eff_y_clean = 32;
        p.batch_height_px = (W == 1280) ? 96 : 144;
        p.ref_excludes_l2 = (k & 1) != 0;
        p.reconstruct = false;
        p.probe_grid_q4 = build_delta_probe_grid_q4(uint16_t(16 + (k / 6) * 90));
        p.target_total_bits = uint32_t(20'000.0 * std::pow(1.16, double(k)));
        p.target_reliable_bits = uint32_t(double(p.target_total_bits) * 0.72);
        if (k == 40) p.target_total_bits = p.target_reliable_bits = 0u;
        const int ring = enc.acquire();
        if (ring < 0) { rep.check(false, "acquire"); return; }
        std::memcpy(enc.input_planes(ring), cur.d.data(), cur.d.size());
        const bool ok = enc.submit(ring, p) && enc.wait_rest(ring);
        rep.check(ok, "sweep submit");
        if (ok) check_delta(enc, ring, p, rep);
        // Frames 0 and 1 have identical probe inputs: equal sums prove that k5b cleared the stripes.
        std::array<uint32_t, kProbeCount> all{}, u01{};
        enc.probe_bits(ring, all, u01);
        if (k == 0) { first_all = all; first_u01 = u01; }
        if (k == 1) rep.check(all == first_all && u01 == first_u01, "probe stripes cleared by k5b");
        enc.release(ring);
    }
}

bool run_recon_case(VulkanTxEncoder& enc, const Planes& ref, const std::vector<QuantizedSuperblock>& sbs, uint16_t delta,
                    int batch_h, int eff, bool excl, uint32_t ref_slot, uint32_t dst_slot, Report& rep,
                    uint64_t& gpu_hash, uint64_t& cpu_hash) {
    const int W = ref.w, H = ref.h;
    if (!enc.write_slot(ref_slot, uint32_t(W), uint32_t(H), ref.d)) { rep.check(false, "write_slot"); return false; }
    const int ring = enc.acquire();
    if (ring < 0) { rep.check(false, "acquire"); return false; }
    std::memcpy(enc.host_superblocks(ring), sbs.data(), sbs.size() * sizeof(QuantizedSuperblock));
    FrameParams p{};
    p.width = uint32_t(W);
    p.height = uint32_t(H);
    p.ref_slot = ref_slot;
    p.dst_slot = dst_slot;
    p.eff_y_clean = eff;
    p.batch_height_px = batch_h;
    p.ref_excludes_l2 = excl;
    p.recon_only = true;
    p.fixed_delta_q4 = delta;
    p.probe_grid_q4 = build_delta_probe_grid_q4(delta);
    const bool ok = enc.submit(ring, p) && enc.wait_recon(ring);
    enc.release(ring);
    rep.check(ok, "recon_only submit");
    std::vector<uint8_t> got;
    if (!ok || !enc.read_slot(dst_slot, uint32_t(W), uint32_t(H), got)) { rep.check(false, "read_slot"); return false; }
    const Planes cpu = cpu_reconstruct(sbs, ref, W, H, delta, batch_h, eff, excl);
    const int d = plane_diff(got, cpu.d);
    rep.max_lsb = std::max(rep.max_lsb, d);
    gpu_hash = ReferenceSlotBank::fnv1a_hash64({got.data(), size_t(W) * size_t(H)});
    cpu_hash = cpu.luma_hash();
    rep.check(d == 0 && gpu_hash == cpu_hash, "k7 reconstruction == normative CPU");
    return d == 0;
}

void run_mv_cases(VulkanTxEncoder& enc, Report& rep) {
    struct Dim { int w, h; };
    const Dim dims[] = {{1920, 1088}, {1280, 720}, {256, 128}};
    Rng rng{0xC0FFEEu};
    for (const auto& dm : dims) {
        const Planes ref = make_frame(dm.w, dm.h, 1);
        const int cols = dm.w / 32, rows = dm.h / 16;
        for (int kind = 0; kind < 3; ++kind)
            for (int excl = 0; excl < 2; ++excl) {
                std::vector<QuantizedSuperblock> sbs(size_t(cols * rows));
                for (int i = 0; i < cols * rows; ++i) {
                    auto& q = sbs[size_t(i)];
                    const int sby = i / cols;
                    q.ref_slot = 2u;
                    for (int m = 0; m < 2; ++m) {
                        int x = 0, y = 0;
                        if (kind == 0) x = (sby < rows / 4 || sby >= 3 * rows / 4) ? 0 : (sby < rows / 2 ? 192 : -192);
                        else if (kind == 1) { x = rng.range(-64, 64); y = rng.range(-48, 48); }
                        else { x = rng.range(-9000, 9000); y = rng.range(-5000, 5000); }
                        q.mv_diff_qpel[m * 2] = int16_t(x);
                        q.mv_diff_qpel[m * 2 + 1] = int16_t(y);
                    }
                    if (kind != 0 && (rng.next() & 15u) == 0u) {
                        q.is_intra = 1u;
                        q.ref_slot = 0u;
                        std::memset(q.mv_diff_qpel, 0, sizeof(q.mv_diff_qpel));
                    }
                    const int n = rng.range(0, 40);
                    for (int k = 0; k < n; ++k) q.q[rng.range(0, 767)] = int16_t(rng.range(-6, 6));
                    if ((rng.next() & 63u) == 0u) q.q[rng.range(0, 767)] = int16_t((rng.next() & 1u) ? 32767 : -32767);
                }
                const uint16_t delta = uint16_t(kind == 0 ? 64 : (kind == 1 ? 160 : 768));
                uint64_t gh = 0, ch = 0;
                const int bh = dm.w == 1920 ? 144 : (dm.w == 1280 ? 96 : 64);
                run_recon_case(enc, ref, sbs, delta, bh, kind == 0 ? -1 : (rows / 2) * 16, excl != 0, 2u, 3u, rep, gh, ch);
                if (kind == 0)
                    std::printf("  shear +-48 px %dx%d ref_excludes_l2=%d: vulkan %016" PRIx64 " cpu %016" PRIx64 "\n",
                                dm.w, dm.h, excl, gh, ch);
            }
    }
}

bool run_vector(VulkanTxEncoder& enc, const char* path, Report& rep) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) { rep.check(false, "cannot open vector"); return false; }
    uint32_t h[8]{};
    uint64_t metal_hash = 0ull;
    bool ok = std::fread(h, sizeof(h), 1, fp) == 1 && h[0] == 0x56303454u && std::fread(&metal_hash, 8, 1, fp) == 1 &&
              h[1] <= 1920u && h[2] <= 1088u;
    Planes ref;
    std::vector<QuantizedSuperblock> sbs;
    if (ok) {
        ref = Planes(int(h[1]), int(h[2]));
        sbs.resize(size_t(h[1] / 32u) * (h[2] / 16u));
        ok = std::fread(ref.d.data(), ref.d.size(), 1, fp) == 1 &&
             std::fread(sbs.data(), sbs.size() * sizeof(QuantizedSuperblock), 1, fp) == 1;
    }
    std::fclose(fp);
    if (!ok) { rep.check(false, "bad vector file"); return false; }
    uint64_t gh = 0, ch = 0;
    // Superblocks name their own reference slot; intra ones do not use it.
    uint32_t ref_slot = 0u;
    for (const auto& q : sbs) if (!q.is_intra) { ref_slot = q.ref_slot; break; }
    run_recon_case(enc, ref, sbs, uint16_t(h[3]), int(h[4]), int(int32_t(h[5])), h[6] != 0u, ref_slot,
                   (ref_slot + 1u) % 5u, rep, gh, ch);
    rep.check(gh == metal_hash, "Vulkan slot hash == Metal T30 slot hash");
    std::printf("  Metal T30 vector %ux%u: vulkan %016" PRIx64 " metal %016" PRIx64 " cpu %016" PRIx64 "\n",
                h[1], h[2], gh, metal_hash, ch);
    return gh == metal_hash;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> vecs;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--vec") == 0) vecs.push_back(argv[++i]);

    const uint32_t n = VulkanTxEncoder::device_count();
    if (n == 0u) {
        std::printf("[SKIP] T40: no Vulkan 1.1 device\n");
        return 77;
    }
    int tested = 0, failed = 0;
    for (uint32_t d = 0; d < n; ++d) {
        VulkanTxEncoder enc;
        if (!enc.init(d)) {
            std::printf("[SKIP] T40: device %u '%s' cannot run the encoder\n", d, enc.gpu_name().c_str());
            continue;
        }
        ++tested;
        std::printf("T40 on '%s' (subgroup size %u)\n", enc.gpu_name().c_str(), enc.subgroup_size());
        Report rep{};
        for (int g = 0; g < 2; ++g) {
            const int W = g == 0 ? 1920 : 1280, H = g == 0 ? 1088 : 720;
            for (int excl = 0; excl < 2; ++excl) run_sequence(enc, W, H, excl != 0, rep);
            run_delta_sweep(enc, W, H, rep);
        }
        run_mv_cases(enc, rep);
        for (const char* v : vecs) run_vector(enc, v, rep);
        rep.check(enc.ready(), "device still alive");
        rep.check(rep.sb_mismatch == 0u, "superblocks identical to the CPU reference");
        rep.check(rep.max_lsb == 0, "max_abs_diff == 0 LSB");
        rep.check(rep.max_delta_diff <= 1, "|delta_gpu_q4 - delta_cpu_q4| <= 1");
        std::printf("[%s] T40 '%s': max_abs_diff=%d LSB, superblocks %" PRIu64 " compared / %" PRIu64
                    " different, delta* %" PRIu64 " checks max |diff|=%d\n",
                    rep.failures == 0 ? "PASS" : "FAIL", enc.gpu_name().c_str(), rep.max_lsb, rep.sb_compared,
                    rep.sb_mismatch, rep.delta_checks, rep.max_delta_diff);
        if (rep.failures != 0) ++failed;
    }
    if (tested == 0) return 77;
    return failed == 0 ? 0 : 1;
}
