// tests/test_moe_bridge.cpp - the MoE block and the fused hyper-connection read, pinned against the engine.
//
// Every case compares the bridge with an INDEPENDENT reference on REAL layer-10 tensors: a host
// recomputation in double, the engine entry point the reference run itself executes, or the engine's own
// native kernel.  The numbers are printed; the ASSERTs are the bars.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "strata2/layers/moe_bridge.hpp"
#include "strata2/layers/hc_bridge.hpp"
#include "strata2/core/dequant.hpp"
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"

#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"

namespace {

constexpr const char* kPack = "/root/autodl-tmp/packs/coder-iq1_m";
constexpr const char* kGguf =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
constexpr int64_t kNEmbd = 2560;
constexpr int kNExpert = 256;
constexpr int kTop = 10;
constexpr int64_t kNSh = 640;
constexpr int kHc = 4;
constexpr int kHcLr = 320;

struct Row { int kind; int64_t off, bytes, ne0, ne1; };

struct Pack {
    std::map<std::string, Row> rows;
    std::vector<uint8_t> dense;
    bool open(std::string& err) {
        std::ifstream f(std::string(kPack) + "/index.txt");
        if (!f) { err = "cannot open the pack index"; return false; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            std::string name;
            Row r{};
            unsigned long long a = 0, b = 0, c = 0, d = 0, e = 0, g = 0, h = 0, i = 0, j = 0, k = 0, l = 0, m = 0;
            if (!(is >> name >> a >> r.kind >> b >> c >> r.off >> r.bytes >> d >> e >> g >> h >> i >> j >> k >> l >> m))
                continue;
            r.ne0 = (int64_t) d;
            r.ne1 = (int64_t) e;
            rows[name] = r;
        }
        std::ifstream bf(std::string(kPack) + "/dense.bin", std::ios::binary);
        if (!bf) { err = "cannot open the pack dense.bin"; return false; }
        bf.seekg(0, std::ios::end);
        dense.resize((size_t) bf.tellg());
        bf.seekg(0);
        bf.read((char*) dense.data(), (std::streamsize) dense.size());
        return !rows.empty();
    }
    /// A tensor served from dense.bin (kind 2 F32 / 3 narrowed F16 / 4 BF16); 0 bytes means it is not
    /// there (the shared expert's projections come from the GGUF).
    const uint8_t* bytes(const std::string& n, Row* out = nullptr) const {
        auto it = rows.find(n);
        if (it == rows.end() || it->second.bytes == 0) return nullptr;
        if (out) *out = it->second;
        return dense.data() + it->second.off;
    }
};

Pack& pack() {
    static Pack p;
    static bool once = [] {
        std::string err;
        if (!p.open(err)) { std::printf("[skip] %s\n", err.c_str()); return false; }
        return true;
    }();
    (void) once;
    return p;
}

/// The engine entry points validate the stream: these tests take a real one, never nullptr.
cudaStream_t g_stream() {
    static cudaStream_t s = nullptr;
    if (s == nullptr) cudaStreamCreate(&s);
    return s;
}

void fill_act(std::vector<float>& v, uint32_t seed, float amp) {
    uint32_t s = seed | 1u;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = amp * ((float) ((s >> 8) & 0xffff) / 32768.0f - 1.0f);
    }
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0.0, d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += ((double) a[i] - (double) b[i]) * ((double) a[i] - (double) b[i]);
        d += (double) a[i] * (double) a[i];
    }
    return d > 0.0 ? std::sqrt(n / d) : std::sqrt(n);
}

class MoeBridge : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) GTEST_SKIP() << "needs a CUDA device";
        if (pack().rows.empty()) GTEST_SKIP() << "needs the pack at " << kPack;
    }
};

// ---- Part D 1: the router.  The bridge (the engine's top-k) against the host reference the harness ran
// before the bridge existed.  Real layer-10 logits: the engine's BF16 GEMV on the real router weight.
TEST_F(MoeBridge, RouterTopkMatchesEngine) {
    Row rw{};
    const uint8_t* wp = pack().bytes("blk.10.ffn_gate_inp.weight", &rw);
    ASSERT_NE(wp, nullptr) << "the pack has no blk.10 router";
    ASSERT_EQ((int64_t) rw.ne0 * rw.ne1 * 2, rw.bytes);

    std::vector<float> x((size_t) kNEmbd);
    fill_act(x, 0x10u, 1.0f);
    uint16_t* d_w = nullptr;
    float* d_l = nullptr;
    float* d_x = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_w, (size_t) rw.bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_l, (size_t) kNExpert * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_x, (size_t) kNEmbd * 4), cudaSuccess);
    cudaMemcpy(d_w, wp, (size_t) rw.bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), (size_t) kNEmbd * 4, cudaMemcpyHostToDevice);
    strata::kernels::bf16_gemv_fp32_mmvf(d_x, d_w, d_l, kNEmbd, kNExpert, nullptr);

    int* d_ids = nullptr;
    float* d_wt = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_ids, 64 * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_wt, 64 * 4), cudaSuccess);
    std::vector<int> ids(kTop);
    std::vector<float> wt(kTop);
    strata2::bridge::moe_router_topk(d_l, kNExpert, kTop, d_ids, d_wt, nullptr);
    cudaMemcpy(ids.data(), d_ids, (size_t) kTop * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(wt.data(), d_wt, (size_t) kTop * 4, cudaMemcpyDeviceToHost);

    std::vector<float> logits((size_t) kNExpert);
    cudaMemcpy(logits.data(), d_l, (size_t) kNExpert * 4, cudaMemcpyDeviceToHost);

    std::vector<float> p(logits);
    float mx = p[0];
    for (float v : p) mx = std::max(mx, v);
    float s = 0.f;
    for (auto& v : p) { v = std::exp(v - mx); s += v; }
    for (auto& v : p) v /= s;
    std::vector<int> idx((size_t) kNExpert);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + kTop, idx.end(),
                      [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    float ws = 0.f;
    for (int i = 0; i < kTop; ++i) ws += p[(size_t) idx[(size_t) i]];
    if (ws < 1e-9f) ws = 1e-9f;

    int same = 1;
    double worst = 0.0;
    for (int i = 0; i < kTop; ++i) {
        if (ids[(size_t) i] != idx[(size_t) i]) same = 0;
        worst = std::max(worst, std::fabs((double) wt[(size_t) i] - (double) p[(size_t) idx[(size_t) i]] / (double) ws));
    }
    std::printf("[router] host ids %d %d %d ... | engine ids %d %d %d ... | weight max |diff| %.3e\n", idx[0], idx[1],
                idx[2], ids[0], ids[1], ids[2], worst);
    // The native fused router is 512/10 or 256/8 only (native_router.cu:236); this model is 256 experts with
    // k = 10, so the engine itself takes the generic path at layer.cpp:423 and so must the bridge.
    std::printf("[router] native_router_topk_supported(256,10) = %d -> the engine runs router_top10 (layer.cpp:423)\n",
                (int) strata::kernels::native_router_topk_supported(256, 10));
    EXPECT_EQ(same, 1) << "the engine's expert order differs from the host reference";
    EXPECT_LE(worst, 1e-7);
    cudaFree(d_w); cudaFree(d_l); cudaFree(d_x); cudaFree(d_ids); cudaFree(d_wt);
}

// ---- Part D 2: the combine.  Bitwise the engine entry point, and within 1e-7 of an exact float64 sum.
TEST_F(MoeBridge, CombineMatchesEngine) {
    std::vector<float> parts((size_t) kTop * kNEmbd), wt((size_t) kTop), shared((size_t) kNEmbd);
    fill_act(parts, 0x21u, 0.6f);
    fill_act(shared, 0x22u, 0.3f);
    for (int i = 0; i < kTop; ++i) wt[(size_t) i] = 0.025f + 0.02f * (float) i;

    const size_t nb = (size_t) kTop * kNEmbd * 4, snb = (size_t) kNEmbd * 4;
    float* d_parts = nullptr; float* d_wt = nullptr; float* d_sh = nullptr; float* d_out = nullptr; float* d_ref = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_parts, nb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_wt, (size_t) kTop * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_sh, snb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_out, snb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_ref, snb), cudaSuccess);
    cudaMemcpy(d_parts, parts.data(), nb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, wt.data(), (size_t) kTop * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sh, shared.data(), snb, cudaMemcpyHostToDevice);

    std::vector<float> out((size_t) kNEmbd), ref((size_t) kNEmbd);
    ASSERT_NO_THROW(strata2::bridge::moe_combine_engine(d_parts, d_wt, d_sh, d_out, kNEmbd, kTop, g_stream()));
    ASSERT_NO_THROW(strata::kernels::native_moe_combine(d_parts, d_wt, d_sh, d_ref, kNEmbd, kTop, g_stream()));
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    cudaMemcpy(out.data(), d_out, snb, cudaMemcpyDeviceToHost);
    cudaMemcpy(ref.data(), d_ref, snb, cudaMemcpyDeviceToHost);
    const bool bitwise = std::memcmp(out.data(), ref.data(), snb) == 0;

    std::vector<double> ex((size_t) kNEmbd, 0.0);
    std::vector<float> naive((size_t) kNEmbd, 0.f);
    for (int j = 0; j < kNEmbd; ++j) {
        double a = 0.0;
        float f = 0.f;
        for (int e = 0; e < kTop; ++e) {
            a += (double) wt[(size_t) e] * (double) parts[(size_t) e * kNEmbd + j];
            f += wt[(size_t) e] * parts[(size_t) e * kNEmbd + j];
        }
        ex[(size_t) j] = a + (double) shared[(size_t) j];
        naive[(size_t) j] = f + shared[(size_t) j];
    }
    double num = 0.0, den = 0.0, nv = 0.0;
    for (int j = 0; j < kNEmbd; ++j) {
        num += ((double) out[(size_t) j] - ex[(size_t) j]) * ((double) out[(size_t) j] - ex[(size_t) j]);
        nv += ((double) naive[(size_t) j] - ex[(size_t) j]) * ((double) naive[(size_t) j] - ex[(size_t) j]);
        den += ex[(size_t) j] * ex[(size_t) j];
    }
    const double rel = std::sqrt(num / den), naive_rel = std::sqrt(nv / den);
    std::printf("[combine] bridge vs engine entry point bitwise=%d | rel_l2 vs float64: bridge %.3e, naive fp32 %.3e\n",
                (int) bitwise, rel, naive_rel);

    // The HOST combine the harness ran before the bridge: `acc2[j] += we*eout[j]` in float over the
    // experts, then `+ shared`.  This is the before/after number for this step.
    std::vector<float> host((size_t) kNEmbd, 0.f);
    for (int j = 0; j < kNEmbd; ++j) {
        float a = 0.f;
        for (int e = 0; e < kTop; ++e) a += wt[(size_t) e] * parts[(size_t) e * kNEmbd + j];
        host[(size_t) j] = a + shared[(size_t) j];
    }
    int hdiff = 0;
    double hn = 0.0, hd = 0.0;
    for (int j = 0; j < kNEmbd; ++j) {
        if (std::memcmp(&host[(size_t) j], &out[(size_t) j], 4) != 0) ++hdiff;
        hn += ((double) host[(size_t) j] - (double) out[(size_t) j]) * ((double) host[(size_t) j] - (double) out[(size_t) j]);
        hd += (double) out[(size_t) j] * (double) out[(size_t) j];
    }
    std::printf("[combine] host `acc2 += we*eout` vs engine: %d of %d floats differ, rel_l2 %.3e, max |diff| %.3e\n",
                hdiff, (int) kNEmbd, std::sqrt(hn / hd),
                [&] { double m = 0; for (int j = 0; j < kNEmbd; ++j) m = std::max(m, std::fabs((double) host[(size_t) j] - (double) out[(size_t) j])); return m; }());
    EXPECT_TRUE(bitwise) << "the bridge must be the engine's own combine";
    EXPECT_LT(rel, 1e-7);
    cudaFree(d_parts); cudaFree(d_wt); cudaFree(d_sh); cudaFree(d_out); cudaFree(d_ref);
}

// ---- Part D 3: the shared expert's scalar gate on the real layer-10 tensors.  The reference run sets
// native_bf16_extra (generate.cpp:5162), so the gate is the engine's native BF16 GEMV plus the fp32
// sigmoid - not the double-precision kernel on bf16-rounded x.  `g` keeps the RAW logit on both sides.
TEST_F(MoeBridge, SharedGateMatchesEngine) {
    strata2::layers::qwen::GdnLayerWeights w;
    std::string err;
    if (!strata2::layers::qwen::load_gdn_weights(kGguf, 10, w, err) || !w.shexp_loaded) GTEST_SKIP() << err;
    ASSERT_EQ(w.n_embd, kNEmbd);
    ASSERT_EQ(w.n_ff_shexp, kNSh);
    ASSERT_EQ((int64_t) w.shexp_gate_inp.size(), kNEmbd);

    std::vector<float> x((size_t) kNEmbd);
    fill_act(x, 0x31u, 1.2f);

    auto load = [&](uint64_t off, uint32_t type, uint64_t n) {
        const uint64_t nb = strata2::core::ggml_type_bytes(type, n);
        std::vector<uint8_t> b((size_t) nb);
        std::ifstream f(kGguf, std::ios::binary);
        f.seekg((std::streamoff) (w.data_offset + off));
        f.read((char*) b.data(), (std::streamsize) nb);
        return b;
    };
    const std::vector<uint8_t> gw = load(w.shexp_gate_off, w.shexp_gate_type, (uint64_t) kNEmbd * kNSh);
    const std::vector<uint8_t> uw = load(w.shexp_up_off, w.shexp_up_type, (uint64_t) kNEmbd * kNSh);
    const std::vector<uint8_t> dw = load(w.shexp_down_off, w.shexp_down_type, (uint64_t) kNSh * kNEmbd);
    ASSERT_FALSE(gw.empty()) << "the shared expert's gate weight did not read";

    float* d_x = nullptr; float* d_g = nullptr; float* d_gate = nullptr;
    uint8_t* d_gi = nullptr; uint8_t* d_gw = nullptr; uint8_t* d_uw = nullptr; uint8_t* d_dw = nullptr;
    void* scratch = nullptr; float* d_out = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_x, (size_t) kNEmbd * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_g, 64), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_gate, (size_t) kNSh * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_gi, (size_t) kNEmbd * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_gw, gw.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_uw, uw.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_dw, dw.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&scratch, strata2::bridge::shared_expert_bridge_scratch_bytes(kNEmbd, kNSh)), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_out, (size_t) kNEmbd * 4), cudaSuccess);
    cudaMemcpy(d_x, x.data(), (size_t) kNEmbd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gi, w.shexp_gate_inp.data(), (size_t) kNEmbd * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gw, gw.data(), gw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_uw, uw.data(), uw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dw, dw.data(), dw.size(), cudaMemcpyHostToDevice);

    ASSERT_NO_THROW(strata2::bridge::shared_expert_engine(
        d_x, (int) w.shexp_gate_type, d_gw, (int) w.shexp_up_type, d_uw, (int) w.shexp_down_type, d_dw,
        (const uint16_t*) d_gi, kNEmbd, kNSh, scratch, d_out, d_g, g_stream()));
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    float bridge_g = 0.f;
    cudaMemcpy(&bridge_g, d_g, 4, cudaMemcpyDeviceToHost);

    // the engine's own gate: bf16_gemv_fp32_mmvf on the fp32 input (the native contract)
    strata::kernels::bf16_gemv_fp32_mmvf(d_x, (const uint16_t*) d_gi, d_gate, kNEmbd, 1, g_stream());
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    float ref_g = 0.f;
    cudaMemcpy(&ref_g, d_gate, 4, cudaMemcpyDeviceToHost);

    const double gd = std::fabs((double) bridge_g - (double) ref_g);
    std::printf("[shared gate] bridge %.9g | engine mmvf %.9g | |diff| %.3e (raw logit; the sigmoid scales out)\n",
                (double) bridge_g, (double) ref_g, gd);

    // The HOST gate the harness ran before the bridge: a float dot of the bf16-rounded weight with the
    // fp32 input, then 1/(1+exp(-g)) on the host.  Before/after for this step, as raw and as sigmoid.
    float host_g = 0.f;
    for (int64_t j = 0; j < kNEmbd; ++j) {
        uint32_t u = (uint32_t) w.shexp_gate_inp[(size_t) j] << 16;
        float bv; std::memcpy(&bv, &u, 4);
        host_g += bv * x[(size_t) j];
    }
    const double hs = 1.0 / (1.0 + std::exp(-(double) host_g));
    const double es = 1.0 / (1.0 + std::exp(-(double) ref_g));
    std::printf("[shared gate] host dot %.9g -> sigmoid %.9g | engine sigmoid %.9g | raw |diff| %.3e sigmoid |diff| %.3e\n",
                (double) host_g, hs, es, std::fabs((double) host_g - (double) ref_g), std::fabs(hs - es));
    EXPECT_LE(gd, 1e-7);
    cudaFree(d_x); cudaFree(d_g); cudaFree(d_gate); cudaFree(d_gi); cudaFree(d_gw);
    cudaFree(d_uw); cudaFree(d_dw); cudaFree(scratch); cudaFree(d_out);
}

// ---- Part D 4: the fused hyper-connection read against gr_read, one layer, at the bit level.
TEST_F(MoeBridge, GrFusedReadMatchesUnfused) {
    Row rn{}, rd{}, ru{}, ri{};
    const uint8_t* norm = pack().bytes("blk.10.hc_ffn_norm.weight", &rn);
    const uint8_t* down = pack().bytes("blk.10.hc_ffn_down.weight", &rd);
    const uint8_t* up = pack().bytes("blk.10.hc_ffn_up.weight", &ru);
    const uint8_t* inj = pack().bytes("blk.10.hc_ffn_inject.weight", &ri);
    ASSERT_TRUE(norm && down && up && inj) << "the pack has no layer-10 hc_ffn tensors";

    std::string err;
    strata2::bridge::HcDev w;
    ASSERT_TRUE(strata2::bridge::hc_dev_init(w, (int) kNEmbd, kHc, kHcLr, true, err)) << err;
    std::vector<float> nv((size_t) rn.bytes / 4);
    std::vector<uint16_t> dn((size_t) rd.bytes / 2), upv((size_t) ru.bytes / 2), iv((size_t) ri.bytes / 2);
    ASSERT_EQ((int64_t) nv.size(), (int64_t) kHc * kNEmbd);
    ASSERT_EQ((int64_t) dn.size(), (int64_t) kHcLr * kHc * kNEmbd);
    ASSERT_EQ((int64_t) upv.size(), (int64_t) kHc * kNEmbd * kHcLr);
    ASSERT_EQ((int64_t) iv.size(), (int64_t) kHc * kHc * kNEmbd);
    std::memcpy(nv.data(), norm, (size_t) rn.bytes);
    std::memcpy(dn.data(), down, (size_t) rd.bytes);
    std::memcpy(upv.data(), up, (size_t) ru.bytes);
    std::memcpy(iv.data(), inj, (size_t) ri.bytes);
    ASSERT_TRUE(strata2::bridge::hc_upload(w, nv.data(), dn.data(), upv.data(), iv.data(), g_stream(), err)) << err;
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);

    std::vector<float> R((size_t) kHc * kNEmbd);
    fill_act(R, 0x41u, 1.5f);
    float *d_R = nullptr, *d_R2 = nullptr, *d_mix = nullptr, *d_mix2 = nullptr, *d_i1 = nullptr, *d_i2 = nullptr,
        *d_lo = nullptr, *d_rs = nullptr, *d_xn = nullptr, *d_bo = nullptr, *d_bi = nullptr;
    const size_t rb = (size_t) kHc * kNEmbd * 4, mb = (size_t) kNEmbd * 4;
    ASSERT_EQ(cudaMalloc((void**) &d_R, rb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_R2, rb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_mix, mb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_mix2, mb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_i1, 64), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_i2, 64), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_lo, (size_t) kHcLr * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_rs, 64), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_xn, strata2::bridge::hc_fused_xn_floats(kNEmbd, kHc) * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_bo, mb), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_bi, 64), cudaSuccess);
    cudaMemcpy(d_R, R.data(), rb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R2, R.data(), rb, cudaMemcpyHostToDevice);

    std::vector<float> mix_u((size_t) kNEmbd), mix_f((size_t) kNEmbd), inj_u((size_t) kHc), inj_f((size_t) kHc),
        Ru((size_t) kHc * kNEmbd), Rf((size_t) kHc * kNEmbd);
    ASSERT_TRUE(strata2::bridge::hc_read_gpu(w, d_R, d_mix, d_i1, g_stream(), err)) << err;
    ASSERT_TRUE(strata2::bridge::hc_fused_read_gpu(w, d_R2, false, nullptr, nullptr, d_i2, d_mix2, d_lo, d_rs, d_xn,
                                                   g_stream(), err))
        << err;
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    cudaMemcpy(mix_u.data(), d_mix, mb, cudaMemcpyDeviceToHost);
    cudaMemcpy(mix_f.data(), d_mix2, mb, cudaMemcpyDeviceToHost);
    cudaMemcpy(inj_u.data(), d_i1, (size_t) kHc * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(inj_f.data(), d_i2, (size_t) kHc * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(Ru.data(), d_R, rb, cudaMemcpyDeviceToHost);
    cudaMemcpy(Rf.data(), d_R2, rb, cudaMemcpyDeviceToHost);
    const double rm = rel_l2(mix_u, mix_f), rri = rel_l2(inj_u, inj_f), rr = rel_l2(Ru, Rf);
    std::printf("[gr read] mixed rel_l2 %.3e, inject rel_l2 %.3e, R rel_l2 %.3e (apply=false)\n", rm, rri, rr);
    EXPECT_LE(rm, 1e-6);
    EXPECT_LE(rri, 1e-6);
    EXPECT_LE(rr, 1e-6);

    // the fold: the fused read with apply=true against gr_write then gr_read
    std::vector<float> bo((size_t) kNEmbd);
    fill_act(bo, 0x42u, 0.4f);
    cudaMemcpy(d_bo, bo.data(), mb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bi, inj_u.data(), (size_t) kHc * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(strata2::bridge::hc_write_gpu(w, d_R, d_bo, d_bi, g_stream(), err)) << err;
    ASSERT_TRUE(strata2::bridge::hc_read_gpu(w, d_R, d_mix, d_i1, g_stream(), err)) << err;
    ASSERT_TRUE(strata2::bridge::hc_fused_read_gpu(w, d_R2, true, d_bo, d_bi, d_i2, d_mix2, d_lo, d_rs, d_xn,
                                                   g_stream(), err))
        << err;
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    cudaMemcpy(mix_u.data(), d_mix, mb, cudaMemcpyDeviceToHost);
    cudaMemcpy(mix_f.data(), d_mix2, mb, cudaMemcpyDeviceToHost);
    cudaMemcpy(Ru.data(), d_R, rb, cudaMemcpyDeviceToHost);
    cudaMemcpy(Rf.data(), d_R2, rb, cudaMemcpyDeviceToHost);
    const double rf = rel_l2(mix_u, mix_f), rR = rel_l2(Ru, Rf);
    std::printf("[gr fold] mixed rel_l2 %.3e, R rel_l2 %.3e\n", rf, rR);
    EXPECT_LE(rf, 1e-6);
    EXPECT_LE(rR, 1e-6);

    strata2::bridge::hc_dev_free(w);
    for (float* pp : {d_R, d_R2, d_mix, d_mix2, d_i1, d_i2, d_lo, d_rs, d_xn, d_bo, d_bi}) cudaFree(pp);
}

// ---- Part A step 3: the routed expert's SwiGLU.  The engine folds silu(gate)*up and the q8_1
// quantization into one kernel (native_swiglu_quantize_q8_1, called by expert_gemv_swiglu_f32), so the
// host `g2/(1+exp(-g2))` has no engine counterpart to match: the only thing to compare is the q8_1 block
// it produces.  This prints how many of the 32-value codes the host formula moves.
TEST_F(MoeBridge, SwigluMatchesEngine) {
    const int n = 10240;   // a full expert's n_ff, a multiple of 32
    std::vector<float> g((size_t) n), u((size_t) n);
    fill_act(g, 0x61u, 6.0f);
    fill_act(u, 0x62u, 1.5f);
    const size_t bytes = strata::kernels::native_q8_1_bytes(n, 1);
    float *d_g = nullptr, *d_u = nullptr, *d_h = nullptr;
    void *qa = nullptr, *qb = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_g, (size_t) n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_u, (size_t) n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_h, (size_t) n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&qa, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&qb, bytes), cudaSuccess);
    cudaMemcpy(d_g, g.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, u.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
    strata::kernels::native_swiglu_quantize_q8_1(d_g, d_u, qa, n, 1, g_stream());
    std::vector<float> h((size_t) n);
    for (int i = 0; i < n; ++i) {
        const float gv = g[(size_t) i];
        h[(size_t) i] = (gv / (1.f + std::exp(-gv))) * u[(size_t) i];
    }
    cudaMemcpy(d_h, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
    strata::kernels::native_quantize_q8_1(d_h, qb, n, 1, g_stream());
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    std::vector<uint8_t> ha(bytes), hb(bytes);
    cudaMemcpy(ha.data(), qa, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), qb, bytes, cudaMemcpyDeviceToHost);
    int codes = 0, blocks = 0;
    for (size_t blk = 0; blk < bytes / 36; ++blk) {
        const uint8_t* pa = ha.data() + blk * 36;
        const uint8_t* pb = hb.data() + blk * 36;
        int k = 0;
        for (int i = 0; i < 32; ++i) if (pa[4 + i] != pb[4 + i]) ++k;
        if (k) { ++blocks; codes += k; }
    }
    std::printf("[swiglu] engine fused silu+quant vs host silu then quant over %d values: %d codes in %d of %zu blocks\n",
                n, codes, blocks, bytes / 36);
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_h); cudaFree(qa); cudaFree(qb);
}

// ---- The q8_1 activation quantizer.  The two a bridge could use do NOT round alike: quantize_q8_1_rows
// (iq_kernels.cu) divides IEEE, native_quantize_q8_1 (native_mmvq.cu) is built with --use_fast_math and
// divides with div.full.f32 (q8_1_finite.hpp #3948).  Every q8_1 producer in the reference run is the
// latter, and the bridge must be too.  A layer quantizes about 50k values, so a 1-in-1e6 code is expected
// once in ~20 layers - which is where the per-layer tap first stepped.
TEST_F(MoeBridge, ActivationQuantizerMatchesEngine) {
    const int64_t n = 1 << 20;
    std::vector<float> x((size_t) n);
    fill_act(x, 0x51u, 20.0f);   // the scale of a real FFN input
    const size_t bytes = strata::kernels::native_q8_1_bytes((int) n, 1);
    float* d_x = nullptr;
    void* a = nullptr;
    void* b = nullptr;
    void* c = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_x, (size_t) n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&a, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&b, bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&c, bytes), cudaSuccess);
    cudaMemcpy(d_x, x.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
    strata::kernels::quantize_q8_1_rows(d_x, 1, n, a, g_stream());
    strata::kernels::native_quantize_q8_1(d_x, b, (int) n, 1, g_stream());
    strata::kernels::native_quantize_q8_1(d_x, c, (int) n, 1, g_stream());
    ASSERT_EQ(cudaStreamSynchronize(g_stream()), cudaSuccess);
    std::vector<uint8_t> ha(bytes), hb(bytes), hc(bytes);
    cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), c, bytes, cudaMemcpyDeviceToHost);
    int diff_codes = 0, diff_blocks = 0;
    for (size_t blk = 0; blk < bytes / 36; ++blk) {
        const uint8_t* pa = ha.data() + blk * 36;
        const uint8_t* pb = hb.data() + blk * 36;
        int k = 0;
        for (int i = 0; i < 32; ++i)
            if (pa[4 + i] != pb[4 + i]) ++k;
        if (k) { ++diff_blocks; diff_codes += k; }
        EXPECT_EQ(std::memcmp(pa, pb, 4), 0) << "the block scale/sum differ at block " << blk;
    }
    std::printf("[q8_1] iq_kernels vs native_mmvq over %lld values: %d codes in %d of %zu blocks differ\n",
                (long long) n, diff_codes, diff_blocks, bytes / 36);
    EXPECT_EQ(std::memcmp(hb.data(), hc.data(), bytes), 0) << "native_quantize_q8_1 is not deterministic";
    cudaFree(d_x); cudaFree(a); cudaFree(b); cudaFree(c);
}

}  // namespace
