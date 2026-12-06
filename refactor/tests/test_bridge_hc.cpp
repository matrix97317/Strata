// tests/test_bridge_hc.cpp
// M19: the hyper-connection bridge, against the CPU reference and against the engine.
//
// `hc_bridge.cpp` routes gr_read / gr_write / lm_head_mix to the original engine's own kernels.
// A bridge is only worth having if it is measurably the same function it replaced, so every test
// here compares it to something independent:
//
//   HcReadWriteMatchesCpuReference - the bridge vs strata2::core::hc_read / hc_write, per half,
//                                    on the REAL layer-3 weights out of the shard.
//   Layer3FullHalfParity          - the same pair at layer 3, plus the gain measurement that says
//                                    whether this path can be the 21x amplifier the tap sees.
//   HcLmMixMatchesCpuReference    - hc_lm_mix_gpu vs the host build_hc_mix with a null injection.
//
// Only compiled when STRATA_BRIDGE_ENABLED is defined (tests/CMakeLists.txt registers it through
// add_strata2_test_bridge).
#include <gtest/gtest.h>

#include "strata2/core/hc_ops.hpp"
#include "strata2/layers/hc_bridge.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace strata2::core;

namespace {

const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

const int    N_EMBD = 2560;
const int    HC     = 4;
const int    HC_LR  = 320;
const int    LAYER  = 3;     // the first QSA layer: the one the tap says has a 21x gain

// ---- a minimal GGUF tensor-table reader, the same one test_m8_e2e uses (32-byte aligned data
//      section; getting the alignment wrong reads plausible garbage, so it is copied, not rewritten)
struct TInfo { std::string name; uint32_t type; uint64_t offset; uint64_t ne; uint64_t dims[4]; uint32_t n_dims; };

bool rd_str(std::ifstream& f, std::string& s) {
    uint64_t l = 0; if (!f.read((char*)&l, 8)) return false;
    s.resize((size_t)l);
    if (l && !f.read(&s[0], (std::streamsize)l)) return false;
    return true;
}
bool skip_kv(std::ifstream& f) {
    uint32_t t = 0; if (!f.read((char*)&t, 4)) return false;
    switch (t) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3:         f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s2; return rd_str(f, s2); }
        case 9: {
            uint32_t at = 0; uint64_t al = 0;
            f.read((char*)&at, 4); f.read((char*)&al, 8);
            if (at == 8) { for (uint64_t i = 0; i < al; ++i) { std::string s2; if (!rd_str(f, s2)) return false; } return true; }
            const int es = (at <= 1) ? 1 : (at <= 3) ? 2 : (at <= 6) ? 4 : 8;
            f.seekg((std::streamoff)((uint64_t)es * al), std::ios::cur);
            return true;
        }
        default: return false;
    }
}
bool parse_shard(const std::string& path, std::vector<TInfo>& out, uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4) != 0) return false;
    uint32_t ver = 0; f.read((char*)&ver, 4);
    uint64_t tc = 0, kv = 0; f.read((char*)&tc, 8); f.read((char*)&kv, 8);
    for (uint64_t i = 0; i < kv; ++i) { std::string k; if (!rd_str(f, k)) return false; if (!skip_kv(f)) return false; }
    out.assign((size_t)tc, TInfo{});
    for (size_t i = 0; i < (size_t)tc; ++i) {
        TInfo& ti = out[i];
        if (!rd_str(f, ti.name)) return false;
        f.read((char*)&ti.n_dims, 4);
        ti.ne = 1;
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) { f.read((char*)&ti.dims[d], 8); ti.ne *= ti.dims[d]; }
        f.read((char*)&ti.type, 4);
        f.read((char*)&ti.offset, 8);
    }
    const uint64_t pos = (uint64_t)f.tellg();
    data_off = (pos + 31) & ~(uint64_t)31;
    return true;
}
uint64_t off_of(const std::vector<TInfo>& ts, const std::string& name) {
    for (auto& t : ts) if (t.name == name) return t.offset;
    return 0;
}

std::vector<uint8_t> load_raw(const std::string& path, uint64_t data_off, uint64_t off, uint64_t nb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg((std::streamoff)(data_off + off));
    std::vector<uint8_t> b((size_t)nb);
    f.read((char*)b.data(), (std::streamsize)nb);
    if (!f.good()) return {};
    return b;
}

// ---- cosine / max_abs helpers ------------------------------------------------------------
double cos_of(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += (double)a[i]*b[i]; na += (double)a[i]*a[i]; nb += (double)b[i]*b[i]; }
    return d / (std::sqrt(na) * std::sqrt(nb));
}
double maxabs_of(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::fabs(a[i]-b[i]));
    return m;
}
double rel_of(const std::vector<float>& a, const std::vector<float>& b) {   // |a-b| / |b|
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double d = (double)a[i]-b[i]; num += d*d; den += (double)b[i]*b[i]; }
    return std::sqrt(num) / std::sqrt(den);
}
double l2_of(const std::vector<float>& a) {
    double s = 0; for (float v : a) s += (double)v*v; return std::sqrt(s);
}

// One half's real weights, host-side, exactly as the GGUF stores them.
struct HalfW { HcWeights w; bool ok = false; };

HalfW load_half(const std::string& path, const std::vector<TInfo>& ts, uint64_t data_off, int layer,
                const char* pre) {
    HalfW h;
    auto name = [&](const char* s) { return "blk." + std::to_string(layer) + "." + std::string(pre) + s; };
    auto pull_f32 = [&](const char* sfx, uint64_t bytes, std::vector<float>& dst) -> bool {
        auto b = load_raw(path, data_off, off_of(ts, name(sfx)), bytes);
        if (b.size() != bytes) return false;
        dst.resize((size_t)(bytes / 4));
        std::memcpy(dst.data(), b.data(), (size_t)bytes);
        return true;
    };
    auto pull_u16 = [&](const char* sfx, uint64_t bytes, std::vector<uint16_t>& dst) -> bool {
        auto b = load_raw(path, data_off, off_of(ts, name(sfx)), bytes);
        if (b.size() != bytes) return false;
        dst.resize((size_t)(bytes / 2));
        std::memcpy(dst.data(), b.data(), (size_t)bytes);
        return true;
    };
    const uint64_t hc_dim = (uint64_t)HC * N_EMBD;
    if (!pull_f32("norm.weight",   hc_dim * 4, h.w.norm))   return h;
    if (!pull_u16("down.weight",   (uint64_t)HC_LR * hc_dim * 2, h.w.down)) return h;
    if (!pull_u16("up.weight",     hc_dim * (uint64_t)HC_LR * 2, h.w.up))   return h;
    if (!pull_u16("inject.weight", (uint64_t)HC * hc_dim * 2, h.w.inject))  return h;
    h.w.hc_lr = HC_LR;
    h.ok = true;
    return h;
}

// A deterministic R with the magnitude the real residual stack has at layer 3
// (the run's own post-layer-2 stream l2s are 0.277 0.207 1.534 0.870).
std::vector<float> make_R() {
    std::vector<float> R((size_t)HC * N_EMBD);
    const double scale[HC] = {0.277, 0.207, 1.534, 0.870};
    uint32_t s = 0x12345678u;
    for (int c = 0; c < HC; ++c) {
        for (int j = 0; j < N_EMBD; ++j) {
            s = s * 1664525u + 1013904223u;
            const double u = ((s >> 8) & 0xFFFF) / 65536.0 - 0.5;   // uniform-ish, zero mean
            R[(size_t)c*N_EMBD + j] = (float)(u * scale[c] * 3.464);   // ~unit l2 per stream
        }
    }
    return R;
}

std::vector<float> make_block_out() {
    std::vector<float> b(N_EMBD);
    uint32_t s = 0x9E3779B9u;
    for (int j = 0; j < N_EMBD; ++j) {
        s = s * 1664525u + 1013904223u;
        b[(size_t)j] = (float)((((s >> 8) & 0xFFFF) / 65536.0 - 0.5) * 2.0);
    }
    return b;
}

}  // namespace

// ============================================================================================
// 1. The bridge against the CPU reference, per half, on the real layer-3 weights.
// ============================================================================================
TEST(BridgeHc, HcReadWriteMatchesCpuReference) {
    { std::ifstream probe(SHARD1, std::ios::binary); if (!probe) GTEST_SKIP() << "model shard not found"; }
    std::vector<TInfo> ts; uint64_t data_off = 0;
    ASSERT_TRUE(parse_shard(SHARD1, ts, data_off));

    HalfW attn = load_half(SHARD1, ts, data_off, LAYER, "hc_attn_");
    HalfW ffn  = load_half(SHARD1, ts, data_off, LAYER, "hc_ffn_");
    ASSERT_TRUE(attn.ok) << "hc_attn_* of layer " << LAYER << " not readable";
    ASSERT_TRUE(ffn.ok)  << "hc_ffn_* of layer "  << LAYER << " not readable";

    const std::vector<float> R0 = make_R();
    const std::vector<float> bo = make_block_out();

    cudaStream_t stream; ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    strata2::bridge::HcDev dev;
    std::string err;
    ASSERT_TRUE(strata2::bridge::hc_dev_init(dev, N_EMBD, HC, HC_LR, true, err)) << err;

    float* d_R = nullptr; float* d_mixed = nullptr; float* d_bo = nullptr; float* d_inj = nullptr;
    ASSERT_EQ(cudaMalloc((void**)&d_R,     (size_t)HC*N_EMBD*4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_mixed, (size_t)N_EMBD*4),    cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_bo,    (size_t)N_EMBD*4),    cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_inj,   (size_t)HC*4),        cudaSuccess);

    for (int half = 0; half < 2; ++half) {
        const HcWeights& w = (half == 0) ? attn.w : ffn.w;
        const char* nm = (half == 0) ? "attn" : "ffn";

        // ---- CPU reference
        HcState st; st.hc = HC; st.n_embd = N_EMBD; st.R = R0; st.inject.assign((size_t)HC, 0.f);
        std::vector<float> mixed_cpu(N_EMBD);
        hc_read(st, w, mixed_cpu.data());
        const std::vector<float> inject_cpu = st.inject;
        hc_write(st, bo.data());
        const std::vector<float> R_cpu = st.R;

        // ---- The bridge
        ASSERT_TRUE(strata2::bridge::hc_upload(dev, w.norm.data(), w.down.data(), w.up.data(),
                                               w.inject.data(), stream, err)) << err;
        ASSERT_EQ(cudaMemcpyAsync(d_R, R0.data(), (size_t)HC*N_EMBD*4, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_bo, bo.data(), (size_t)N_EMBD*4, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_TRUE(strata2::bridge::hc_read_gpu(dev, d_R, d_mixed, d_inj, stream, err)) << err;
        std::vector<float> mixed_gpu(N_EMBD), inject_gpu(HC);
        ASSERT_EQ(cudaMemcpyAsync(mixed_gpu.data(), d_mixed, (size_t)N_EMBD*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(inject_gpu.data(), d_inj, (size_t)HC*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_TRUE(strata2::bridge::hc_write_gpu(dev, d_R, d_bo, d_inj, stream, err)) << err;
        std::vector<float> R_gpu(HC*N_EMBD);
        ASSERT_EQ(cudaMemcpyAsync(R_gpu.data(), d_R, (size_t)HC*N_EMBD*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const double cm = cos_of(mixed_cpu, mixed_gpu);
        const double ci = cos_of(inject_cpu, inject_gpu);
        const double cr = cos_of(R_cpu, R_gpu);
        std::printf("  [hc %s] mixed  cosine %.9f  max_abs %.3e  rel_l2 %.3e\n",
                    nm, cm, maxabs_of(mixed_cpu, mixed_gpu), rel_of(mixed_cpu, mixed_gpu));
        std::printf("  [hc %s] inject cosine %.9f  max_abs %.3e   (cpu %.6f %.6f %.6f %.6f)\n",
                    nm, ci, maxabs_of(inject_cpu, inject_gpu),
                    inject_cpu[0], inject_cpu[1], inject_cpu[2], inject_cpu[3]);
        std::printf("  [hc %s] R      cosine %.9f  max_abs %.3e\n",
                    nm, cr, maxabs_of(R_cpu, R_gpu));
        std::fflush(stdout);

        EXPECT_GT(cm, 0.9999) << "bridge mixed disagrees with hc_read (" << nm << ")";
        EXPECT_GT(ci, 0.9999) << "bridge inject disagrees with hc_read (" << nm << ")";
        EXPECT_GT(cr, 0.9999) << "bridge write disagrees with hc_write (" << nm << ")";
    }

    cudaFree(d_R); cudaFree(d_mixed); cudaFree(d_bo); cudaFree(d_inj);
    strata2::bridge::hc_dev_free(dev);
    cudaStreamDestroy(stream);
}

// ============================================================================================
// 2. Layer 3, both halves, and the question the tap actually poses: what IS this path's gain?
//
// The tap says layer 3 turns a 2.16e-3 relative residual into a 4.54e-2 one, a factor of 21.
// A gated residual can amplify, but only through the write weight's slope.  d(w)/d(inject) is
// 2*sigmoid'(inject/hc)/hc, so with the layer-3 injections the engine reports
// (-20.04, -61.60, -29.68, -17.55) the four slopes are
//     0.5*sigmoid'(-5.011) = 3.31e-3   0.5*sigmoid'(-15.40) = 1.03e-7
//     0.5*sigmoid'(-7.420) = 2.99e-4   0.5*sigmoid'(-4.387) = 1.22e-2
// and |inject| itself moves by |xn| * rel, so the whole-path gain is bounded by
//     sum_c |block_out| * slope_c * |inject_c| / hc   ~   0.5   (below)
// This test measures that gain instead of arguing it: perturb R by 1e-3 relative -- the size of
// the error layer 3 actually inherits -- and see how much bigger the output error is.
// ============================================================================================
TEST(BridgeHc, Layer3FullHalfParity) {
    { std::ifstream probe(SHARD1, std::ios::binary); if (!probe) GTEST_SKIP() << "model shard not found"; }
    std::vector<TInfo> ts; uint64_t data_off = 0;
    ASSERT_TRUE(parse_shard(SHARD1, ts, data_off));

    HalfW attn = load_half(SHARD1, ts, data_off, LAYER, "hc_attn_");
    HalfW ffn  = load_half(SHARD1, ts, data_off, LAYER, "hc_ffn_");
    ASSERT_TRUE(attn.ok);
    ASSERT_TRUE(ffn.ok);

    const std::vector<float> R0 = make_R();
    const std::vector<float> bo = make_block_out();

    cudaStream_t stream; ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    strata2::bridge::HcDev dev;
    std::string err;
    ASSERT_TRUE(strata2::bridge::hc_dev_init(dev, N_EMBD, HC, HC_LR, true, err)) << err;
    float* d_R = nullptr; float* d_mixed = nullptr; float* d_bo = nullptr; float* d_inj = nullptr;
    ASSERT_EQ(cudaMalloc((void**)&d_R,     (size_t)HC*N_EMBD*4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_mixed, (size_t)N_EMBD*4),    cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_bo,    (size_t)N_EMBD*4),    cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_inj,   (size_t)HC*4),        cudaSuccess);

    // One whole layer-3 HC pair -- read(attn) / write / read(ffn) / write -- on a given R.
    auto pair = [&](const std::vector<float>& Rin, std::vector<float>& Rout,
                    std::vector<float>& inj_a, std::vector<float>& inj_f) {
        ASSERT_TRUE(strata2::bridge::hc_upload(dev, attn.w.norm.data(), attn.w.down.data(),
                                               attn.w.up.data(), attn.w.inject.data(), stream, err)) << err;
        ASSERT_EQ(cudaMemcpyAsync(d_R, Rin.data(), (size_t)HC*N_EMBD*4, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_bo, bo.data(), (size_t)N_EMBD*4, cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_TRUE(strata2::bridge::hc_read_gpu(dev, d_R, d_mixed, d_inj, stream, err)) << err;
        inj_a.resize(HC);
        ASSERT_EQ(cudaMemcpyAsync(inj_a.data(), d_inj, (size_t)HC*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_TRUE(strata2::bridge::hc_write_gpu(dev, d_R, d_bo, d_inj, stream, err)) << err;

        ASSERT_TRUE(strata2::bridge::hc_upload(dev, ffn.w.norm.data(), ffn.w.down.data(),
                                               ffn.w.up.data(), ffn.w.inject.data(), stream, err)) << err;
        ASSERT_TRUE(strata2::bridge::hc_read_gpu(dev, d_R, d_mixed, d_inj, stream, err)) << err;
        inj_f.resize(HC);
        ASSERT_EQ(cudaMemcpyAsync(inj_f.data(), d_inj, (size_t)HC*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_TRUE(strata2::bridge::hc_write_gpu(dev, d_R, d_bo, d_inj, stream, err)) << err;

        Rout.resize((size_t)HC*N_EMBD);
        ASSERT_EQ(cudaMemcpyAsync(Rout.data(), d_R, (size_t)HC*N_EMBD*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    };

    std::vector<float> R_base, inj_a, inj_f;
    pair(R0, R_base, inj_a, inj_f);

    // The CPU path must reach the same place through the same four calls.
    auto pair_cpu = [&](const std::vector<float>& Rin) {
        HcState st; st.hc = HC; st.n_embd = N_EMBD; st.R = Rin; st.inject.assign((size_t)HC, 0.f);
        std::vector<float> m(N_EMBD);
        hc_read(st, attn.w, m.data()); hc_write(st, bo.data());
        hc_read(st, ffn.w,  m.data()); hc_write(st, bo.data());
        return st.R;
    };
    const std::vector<float> R_cpu = pair_cpu(R0);
    const double c_pair = cos_of(R_cpu, R_base);
    std::printf("  [layer %d full half parity] CPU vs bridge cosine %.9f  max_abs %.3e\n",
                LAYER, c_pair, maxabs_of(R_cpu, R_base));
    std::fflush(stdout);
    EXPECT_GT(c_pair, 0.9999) << "the whole layer-3 HC pair disagrees with the CPU reference";

    // ---- The gain.  Perturb R by 1e-3 relative in every element and measure the output's growth.
    const double in_rel = 1e-3;
    std::vector<float> Rp = R0;
    uint32_t s = 0xDEADBEEFu;
    for (auto& v : Rp) { s = s*1664525u + 1013904223u; v += (float)(in_rel * std::fabs(v) * (((s>>8)&0xFFFF)/32768.0 - 1.0)); }
    // (|v| * uniform(-1,1) * 1e-3)  ->  a per-element 1e-3 relative perturbation, zero mean
    std::vector<float> R_pert, ia2, if2;
    pair(Rp, R_pert, ia2, if2);
    const double in_err  = rel_of(Rp, R0);          // what we actually injected
    const double out_err = rel_of(R_pert, R_base);  // what came out
    std::printf("  [layer %d gain] in rel %.3e -> out rel %.3e   GAIN %.3f\n",
                LAYER, in_err, out_err, out_err / in_err);
    std::printf("  [layer %d inject] attn %.4f %.4f %.4f %.4f   ffn %.4f %.4f %.4f %.4f\n", LAYER,
                inj_a[0], inj_a[1], inj_a[2], inj_a[3], inj_f[0], inj_f[1], inj_f[2], inj_f[3]);
    std::fflush(stdout);
    // A gated residual is bounded: the widest slope here is 0.5*sigmoid'(-4.387) = 1.22e-2 on a
    // stream whose block_out is O(1) against a stream of l2 O(0.3), so the pair cannot be the 21x.
    EXPECT_LT(out_err / in_err, 2.0)
        << "the layer-3 HC pair itself amplifies; it is the candidate after all";

    cudaFree(d_R); cudaFree(d_mixed); cudaFree(d_bo); cudaFree(d_inj);
    strata2::bridge::hc_dev_free(dev);
    cudaStreamDestroy(stream);
}

// ============================================================================================
// 3. The output mixer: hc_lm_mix_gpu against the host build_hc_mix with a null injection.
// ============================================================================================
TEST(BridgeHc, HcLmMixMatchesCpuReference) {
    { std::ifstream probe(SHARD1, std::ios::binary); if (!probe) GTEST_SKIP() << "model shard not found"; }
    std::vector<TInfo> ts; uint64_t data_off = 0;
    ASSERT_TRUE(parse_shard(SHARD1, ts, data_off));

    const uint64_t hc_dim = (uint64_t)HC * N_EMBD;
    auto get = [&](const char* n, uint64_t bytes) {
        auto b = load_raw(SHARD1, data_off, off_of(ts, n), bytes);
        EXPECT_FALSE(b.empty()) << n;
        return b;
    };
    auto bn = get("output_hc_norm.weight", hc_dim*4);
    auto bd = get("output_hc_down.weight", (uint64_t)HC_LR*hc_dim*2);
    auto bu = get("output_hc_up.weight",   hc_dim*(uint64_t)HC_LR*2);
    ASSERT_FALSE(bn.empty());
    ASSERT_FALSE(bd.empty());
    ASSERT_FALSE(bu.empty());

    HcWeights w; w.hc_lr = HC_LR;
    w.norm.resize(hc_dim);   std::memcpy(w.norm.data(),   bn.data(), bn.size());
    w.down.resize((size_t)HC_LR*hc_dim); std::memcpy(w.down.data(), bd.data(), bd.size());
    w.up.resize((size_t)hc_dim*HC_LR);   std::memcpy(w.up.data(),   bu.data(), bu.size());
    // The final mixer has no inject weight; leaving it empty is the contract hc_read honours.

    const std::vector<float> R0 = make_R();

    // CPU: hc_read with an empty inject vector computes no injection (hc_ops.cpp guards on the size).
    HcState st; st.hc = HC; st.n_embd = N_EMBD; st.R = R0; st.inject.assign((size_t)HC, 0.f);
    std::vector<float> mixed_cpu(N_EMBD);
    hc_read(st, w, mixed_cpu.data());

    cudaStream_t stream; ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    strata2::bridge::HcDev dev;
    std::string err;
    ASSERT_TRUE(strata2::bridge::hc_dev_init(dev, N_EMBD, HC, HC_LR, false, err)) << err;
    float* d_R = nullptr; float* d_mixed = nullptr;
    ASSERT_EQ(cudaMalloc((void**)&d_R,     (size_t)HC*N_EMBD*4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**)&d_mixed, (size_t)N_EMBD*4),    cudaSuccess);
    ASSERT_TRUE(strata2::bridge::hc_upload(dev, w.norm.data(), w.down.data(), w.up.data(),
                                           nullptr, stream, err)) << err;
    ASSERT_EQ(cudaMemcpyAsync(d_R, R0.data(), (size_t)HC*N_EMBD*4, cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_TRUE(strata2::bridge::hc_lm_mix_gpu(dev, d_R, d_mixed, stream, err)) << err;
    std::vector<float> mixed_gpu(N_EMBD);
    ASSERT_EQ(cudaMemcpyAsync(mixed_gpu.data(), d_mixed, (size_t)N_EMBD*4, cudaMemcpyDeviceToHost, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    const double c = cos_of(mixed_cpu, mixed_gpu);
    std::printf("  [lm_head_mix] cosine %.9f  max_abs %.3e  l2 %.6f\n",
                c, maxabs_of(mixed_cpu, mixed_gpu), l2_of(mixed_gpu));
    std::fflush(stdout);
    EXPECT_GT(c, 0.9999);

    cudaFree(d_R); cudaFree(d_mixed);
    strata2::bridge::hc_dev_free(dev);
    cudaStreamDestroy(stream);
}
