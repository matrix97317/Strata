// tests/test_bridge_qsa.cpp
// Isolates ONE QSA attention half on real layer-3 weights and answers two questions:
//
//   1. WHAT DOES THE INDEXER SELECT AT POSITION 0 WITH ONE TOKEN?
//      `qsa_step_fill` derives width = qsa_selection_width(n_kv) = min(n_kv, idx_top_k + idx_block - 1),
//      and every top-k kernel's first branch is `if (n_kv <= width) { the identity, ascending }`.
//      With n_kv = 1 and width = 1 that is exactly one cell: id 0.  `qsa_attend_step` then softmaxes
//      over that single cell, so its weight is 1.0 and the attention output is the stored V.  The test
//      asserts the ids and the step record so the claim is measured, not argued.
//
//   2. DOES THE ENGINE-KERNEL QSA HALF MATCH STRATA2'S CPU REFERENCE?
//      Both run on the SAME activation (`/tmp/s2_l3_mixed_a.f32`, the HC-read mixed vector the 48-layer
//      pipeline feeds layer 3).  The bridge uses only the original engine's kernels; the reference is
//      strata2::layers::qwen::qsa_layer_forward_cpu.
#include <gtest/gtest.h>
#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/qsa_bridge.hpp"
#include "strata2/layers/qwen/qwen_qsa_cpu_ref.hpp"
#include "strata2/core/dequant.hpp"
#include "strata2/layers/iq_gemv_bridge.hpp"
// ggml is used as an INDEPENDENT oracle for the weight dequant (the engine vendors it).
#include "/root/workspace/Strata/engine/third_party/strata-llama/ggml/include/ggml.h"
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "strata/kernels/native_mmvq.hpp"   // native_quantize_q8_1: the image every GEMV reads
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

// ---------------------------------------------------------------- GGUF tensor table
struct QsaTensor {
    std::string name;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t ne = 0;
    std::vector<uint64_t> dims;
};

static bool qsa_parse_gguf(const std::string& path, std::vector<QsaTensor>& out, uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4) != 0) return false;
    uint32_t ver; f.read((char*)&ver, 4);
    uint64_t tc, kvc; f.read((char*)&tc, 8); f.read((char*)&kvc, 8);
    for (uint64_t i = 0; i < kvc; ++i) {
        uint64_t nl; f.read((char*)&nl, 8); f.seekg((std::streamoff)nl, std::ios::cur);
        uint32_t vt; f.read((char*)&vt, 4);
        switch (vt) {
            case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
            case 2: case 3: f.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
            case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
            case 8: { uint64_t l2; f.read((char*)&l2, 8); f.seekg((std::streamoff)l2, std::ios::cur); break; }
            case 9: { uint32_t at; uint64_t al; f.read((char*)&at, 4); f.read((char*)&al, 8);
                      int es = (at <= 1) ? 1 : (at <= 3) ? 2 : (at <= 6) ? 4 : 8;
                      if (at == 8) { for (uint64_t j = 0; j < al; ++j) { uint64_t l3; f.read((char*)&l3, 8);
                                     f.seekg((std::streamoff)l3, std::ios::cur); } }
                      else f.seekg((std::streamoff)((uint64_t)es * al), std::ios::cur);
                      break; }
            default: return false;
        }
    }
    out.assign((size_t)tc, QsaTensor{});
    for (size_t i = 0; i < (size_t)tc; ++i) {
        uint64_t nl; f.read((char*)&nl, 8);
        out[i].name.resize((size_t)nl); f.read(&out[i].name[0], (std::streamsize)nl);
        uint32_t nd; f.read((char*)&nd, 4);
        out[i].ne = 1;
        for (uint32_t d = 0; d < nd && d < 4; ++d) {
            uint64_t dim; f.read((char*)&dim, 8);
            out[i].dims.push_back(dim); out[i].ne *= dim;
        }
        f.read((char*)&out[i].type, 4);
        f.read((char*)&out[i].offset, 8);
    }
    const uint64_t p = (uint64_t)f.tellg();
    data_off = (p + 31) & ~(uint64_t)31;
    return true;
}

// ggml block geometry, so a raw tensor's byte span can be read without Strata2's DType round trip.
static bool ggml_block(uint32_t t, int64_t& elems, int64_t& bytes) {
    switch (t) {
        case 0:  elems = 1;   bytes = 4;   return true;   // F32
        case 1:  elems = 1;   bytes = 2;   return true;   // F16
        case 30: elems = 1;   bytes = 2;   return true;   // BF16
        case 11: elems = 256; bytes = 110; return true;   // Q3_K
        case 12: elems = 256; bytes = 144; return true;   // Q4_K
        case 13: elems = 256; bytes = 176; return true;   // Q5_K
        case 14: elems = 256; bytes = 210; return true;   // Q6_K
        case 20: elems = 32;  bytes = 18;  return true;   // IQ4_NL
        case 23: elems = 256; bytes = 136; return true;   // IQ4_XS
        case 29: elems = 256; bytes = 56;  return true;   // IQ1_M
        case 42: elems = 64;  bytes = 18;  return true;   // Q2_0
        default: return false;
    }
}

static const char* ggml_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";  case 1: return "F16";  case 30: return "BF16";
        case 11: return "Q3_K"; case 12: return "Q4_K"; case 13: return "Q5_K";
        case 14: return "Q6_K"; case 20: return "IQ4_NL"; case 23: return "IQ4_XS";
        case 29: return "IQ1_M"; case 42: return "Q2_0"; default: return "?";
    }
}

static std::vector<uint8_t> read_blob(const std::string& path, uint64_t base, uint64_t off, uint64_t nb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg((std::streamoff)(base + off));
    std::vector<uint8_t> buf((size_t)nb);
    f.read((char*)buf.data(), (std::streamsize)nb);
    if (!f.good()) return {};
    return buf;
}

static float cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    return (float)(ab / (std::sqrt(aa * bb) + 1e-30));
}
static double l2(const std::vector<float>& v) {
    double s = 0; for (float x : v) s += (double)x * x; return std::sqrt(s);
}

// Everything one QSA layer needs, on the device.
struct LayerDev {
    void* w_q = nullptr; void* w_k = nullptr; void* w_v = nullptr; void* w_o = nullptr;
    float* q_norm = nullptr; float* k_norm = nullptr;
    uint16_t* idx_q = nullptr; uint16_t* idx_k = nullptr;
    float* idx_qn = nullptr; float* idx_kn = nullptr;
    strata2::bridge::QsaDevWeights w{};
    std::vector<void*> owned;
    ~LayerDev() { for (void* p : owned) if (p) cudaFree(p); }
};

static void* up(void* p, const void* src, size_t nb) {
    cudaMalloc(&p, nb ? nb : 1);
    cudaMemcpy(p, src, nb, cudaMemcpyHostToDevice);
    return p;
}

// Loads one layer's QSA weights as raw GGUF blocks on the device.
static bool load_layer_dev(const std::string& path, const std::vector<QsaTensor>& tensors,
                           uint64_t data_off, int layer, LayerDev& L, std::string& err) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    auto find = [&](const char* suffix) -> const QsaTensor* {
        const std::string want = p + suffix;
        for (const auto& t : tensors) if (t.name == want) return &t;
        return nullptr;
    };
    auto upload = [&](const char* suffix, void*& dst, int* type_out, int64_t* n_elems) -> bool {
        const QsaTensor* t = find(suffix);
        if (!t) { err = p + suffix + " not found"; return false; }
        int64_t be = 0, bb = 0;
        if (!ggml_block(t->type, be, bb)) { err = p + suffix + ": unhandled ggml type"; return false; }
        const uint64_t nb = (t->ne / (uint64_t)be) * (uint64_t)bb;
        auto blob = read_blob(path, data_off, t->offset, nb);
        if (blob.size() != nb) { err = p + suffix + ": short read"; return false; }
        dst = up(dst, blob.data(), (size_t)nb);
        L.owned.push_back(dst);
        if (type_out) *type_out = (int)t->type;
        if (n_elems) *n_elems = (int64_t)t->ne;
        return true;
    };
    int tq = 0, tk = 0, tv = 0, to = 0;
    if (!upload("attn_q.weight", L.w_q, &tq, nullptr)) return false;
    if (!upload("attn_k.weight", L.w_k, &tk, nullptr)) return false;
    if (!upload("attn_v.weight", L.w_v, &tv, nullptr)) return false;
    if (!upload("attn_output.weight", L.w_o, &to, nullptr)) return false;
    if (!upload("attn_q_norm.weight", (void*&)L.q_norm, nullptr, nullptr)) return false;
    if (!upload("attn_k_norm.weight", (void*&)L.k_norm, nullptr, nullptr)) return false;
    if (!upload("indexer.q_proj.weight", (void*&)L.idx_q, nullptr, nullptr)) return false;
    if (!upload("indexer.k_proj.weight", (void*&)L.idx_k, nullptr, nullptr)) return false;
    if (!upload("indexer.q_norm.weight", (void*&)L.idx_qn, nullptr, nullptr)) return false;
    if (!upload("indexer.k_norm.weight", (void*&)L.idx_kn, nullptr, nullptr)) return false;

    L.w.q_type = tq; L.w.k_type = tk; L.w.v_type = tv; L.w.o_type = to;
    L.w.w_q = L.w_q; L.w.w_k = L.w_k; L.w.w_v = L.w_v; L.w.w_o = L.w_o;
    L.w.q_norm = L.q_norm; L.w.k_norm = L.k_norm;
    L.w.idx_q_proj = L.idx_q; L.w.idx_k_proj = L.idx_k;
    L.w.idx_q_norm = L.idx_qn; L.w.idx_k_norm = L.idx_kn;
    return true;
}

// The activation the 48-layer pipeline feeds layer 3 (`S2_DUMP_MIXED_A`), else a fixed probe.
static std::vector<float> load_activation(int64_t n_embd) {
    std::vector<float> x((size_t)n_embd, 0.f);
    std::ifstream f("/tmp/s2_l3_mixed_a.f32", std::ios::binary);
    if (f) {
        f.read((char*)x.data(), (std::streamsize)(n_embd * 4));
        if (f.gcount() == (std::streamsize)(n_embd * 4)) return x;
    }
    for (int64_t i = 0; i < n_embd; ++i) x[(size_t)i] = 0.01f * (float)((i % 97) - 48);
    return x;
}

struct QsaBridgeTest : ::testing::Test {
    std::vector<QsaTensor> tensors;
    uint64_t data_off = 0;
    void SetUp() override {
        ASSERT_TRUE(qsa_parse_gguf(SHARD1, tensors, data_off)) << "failed to parse the GGUF header";
    }
};

// ---------------------------------------------------------------- TEST 1: the crux
// At position 0 with ONE token the indexer's selection is exactly one cell, id 0, and its softmax
// weight is 1.0 -- so the indexer cannot influence the attention output at all.
TEST_F(QsaBridgeTest, SelectionAtPositionZeroIsOneCellIdZero) {
    LayerDev L;
    std::string err;
    ASSERT_TRUE(load_layer_dev(SHARD1, tensors, data_off, 3, L, err)) << err;

    strata2::bridge::QsaDevState st;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;

    cudaStream_t cs; cudaStreamCreate(&cs);
    auto x = load_activation(st.geo.n_embd);
    float* d_x = nullptr; float* d_out = nullptr;
    cudaMalloc(&d_x, x.size() * 4);
    cudaMalloc(&d_out, x.size() * 4);
    cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

    std::vector<int32_t> ids((size_t)st.geo.cap(), -1);
    std::vector<float> scores((size_t)st.max_blocks, 0.f);
    ASSERT_TRUE(strata2::bridge::qsa_layer_half_gpu(L.w, st, d_x, d_out, /*pos=*/0, /*pos_base=*/0, cs, err,
                                                   nullptr, nullptr, ids.data(), nullptr))
        << err;
    cudaStreamSynchronize(cs);

    // The step record the engine derives from pos = 0.
    const int32_t* hs = st.host_step;
    std::printf("[qsa] step: pos=%d n_kv=%d n_bid=%d width=%d\n", hs[0], hs[1], hs[2], hs[3]);
    EXPECT_EQ(hs[0], 0);   // kStepPos
    EXPECT_EQ(hs[1], 1);   // kStepNKv
    EXPECT_EQ(hs[2], 0);   // kStepNBid  (1 / idx_block 4)
    EXPECT_EQ(hs[3], 1);   // kStepWidth (qsa_selection_width(1) == 1)

    // The selection: ONE cell, id 0.  Everything past `width` is untouched.
    std::printf("[qsa] ids[0]=%d ids[1]=%d ids[2]=%d ids[3]=%d\n", ids[0], ids[1], ids[2], ids[3]);
    EXPECT_EQ(ids[0], 0) << "position 0 must select cell 0";
    EXPECT_EQ(hs[3], 1) << "the selection width at position 0 must be exactly 1";

    // And the pre-gate attention is the stored V for each head's KV group (softmax of one cell == 1.0).
    std::vector<float> attn((size_t)st.geo.attn_elems());
    cudaMemcpy(attn.data(), st.attn, attn.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> vcur((size_t)st.geo.kv_elems());
    cudaMemcpy(vcur.data(), st.vcur, vcur.size() * 4, cudaMemcpyDeviceToHost);

    const int64_t d = st.geo.head_dim, ratio = st.geo.n_head / st.geo.n_head_kv;
    std::vector<float> v_exp((size_t)st.geo.attn_elems());
    for (int64_t h = 0; h < st.geo.n_head; ++h)   // kv = h / (n_head / n_head_kv): integer division
        std::memcpy(&v_exp[(size_t)(h * d)], &vcur[(size_t)((h / ratio) * d)], (size_t)d * 4);
    const float c_v = cosine(attn.data(), v_exp.data(), (int)attn.size());
    std::printf("[qsa] cos(pre-gate attn, V[kv(h)]) = %.8f  (int8 KV round trip)\n", c_v);
    EXPECT_GE(c_v, 0.999f) << "a one-cell softmax must reproduce the stored V";

    // The KB
    cudaFree(d_x); cudaFree(d_out); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}

// ---------------------------------------------------------------- TEST 2: the half itself
TEST_F(QsaBridgeTest, Layer3HalfMatchesCpuReference) {
    LayerDev L;
    std::string err;
    ASSERT_TRUE(load_layer_dev(SHARD1, tensors, data_off, 3, L, err)) << err;

    strata2::bridge::QsaDevState st;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;

    cudaStream_t cs; cudaStreamCreate(&cs);
    const int64_t n = st.geo.n_embd;
    auto x = load_activation(n);

    float* d_x = nullptr; float* d_out = nullptr;
    cudaMalloc(&d_x, (size_t)n * 4);
    cudaMalloc(&d_out, (size_t)n * 4);
    cudaMemcpy(d_x, x.data(), (size_t)n * 4, cudaMemcpyHostToDevice);

    std::vector<float> out_gpu((size_t)n), attn_pre((size_t)st.geo.attn_elems());
    float* d_attn_pre = nullptr;
    cudaMalloc(&d_attn_pre, attn_pre.size() * 4);

    ASSERT_TRUE(strata2::bridge::qsa_layer_half_gpu(L.w, st, d_x, d_out, 0, 0, cs, err,
                                                   d_attn_pre, nullptr, nullptr, nullptr))
        << err;
    cudaStreamSynchronize(cs);
    cudaMemcpy(out_gpu.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(attn_pre.data(), d_attn_pre, attn_pre.size() * 4, cudaMemcpyDeviceToHost);

    // Strata2's CPU reference on the SAME activation.
    strata2::layers::qwen::QsaLayerWeights qw;
    ASSERT_TRUE(strata2::layers::qwen::load_qsa_weights(SHARD1, 3, qw, err)) << err;
    std::vector<float> out_cpu((size_t)n);
    ASSERT_TRUE(strata2::layers::qwen::qsa_layer_forward_cpu(qw, x.data(), out_cpu.data(), 0, err)) << err;

    float cs_out = cosine(out_gpu.data(), out_cpu.data(), (int)n);
    double mad = 0;
    for (int64_t i = 0; i < n; ++i) mad = std::max(mad, (double)std::fabs(out_gpu[i] - out_cpu[i]));

    std::printf("[qsa] L3 half: |gpu|=%.6f |cpu|=%.6f |x|=%.6f\n", l2(out_gpu), l2(out_cpu), l2(x));
    std::printf("[qsa] L3 half: cos(gpu,cpu)=%.8f  max_abs_diff=%.6e\n", cs_out, mad);
    std::printf("[qsa] L3 pre-gate attn |attn|=%.6f\n", l2(attn_pre));

    // Leave both vectors on disk so the 48-layer pipeline's own QSA half
    // (/tmp/s2_l3_attn_out.f32, S2_DUMP_ATTN_OUT) can be compared on the same input.
    auto dump = [&](const char* path, const std::vector<float>& v) {
        if (FILE* f = std::fopen(path, "wb")) { std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); }
    };
    dump("/tmp/qsa_bridge_l3_gpu.f32", out_gpu);
    dump("/tmp/qsa_bridge_l3_cpu.f32", out_cpu);

    // The CPU reference is a DIFFERENT numeric path: fp32 V and Q8_K/Q8_0 integer dots, against the
    // engine's int8 KV round trip and Q8_1 MMVQ.  Measured 0.99956, of which the int8 KV alone is
    // 0.99993 and the activation contracts the rest; against the 48-layer PIPELINE's own QSA half
    // (same Q8_1 kernels, fp32 V) the bridge measures 0.99974.  The floor below is a structural
    // regression guard, not a precision claim.
    EXPECT_GE(cs_out, 0.999f) << "engine-kernel QSA half disagrees with the CPU reference";
    EXPECT_GE(cosine(out_cpu.data(), x.data(), (int)n), -1.0f);   // sanity: finite

    cudaFree(d_attn_pre); cudaFree(d_x); cudaFree(d_out); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}

// ---------------------------------------------------------------- TEST 3: all 12 QSA layers
TEST_F(QsaBridgeTest, AllQsaLayersMatchCpuReference) {
    strata2::bridge::QsaDevState st;
    std::string err;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;
    cudaStream_t cs; cudaStreamCreate(&cs);
    const int64_t n = st.geo.n_embd;
    auto x = load_activation(n);
    float* d_x = nullptr; float* d_out = nullptr;
    cudaMalloc(&d_x, (size_t)n * 4);
    cudaMalloc(&d_out, (size_t)n * 4);
    cudaMemcpy(d_x, x.data(), (size_t)n * 4, cudaMemcpyHostToDevice);
    std::vector<float> out_gpu((size_t)n);

    for (int layer = 3; layer < 48; layer += 4) {
        LayerDev L;
        if (!load_layer_dev(SHARD1, tensors, data_off, layer, L, err)) { ADD_FAILURE() << err; continue; }
        if (!strata2::bridge::qsa_layer_half_gpu(L.w, st, d_x, d_out, 0, 0, cs, err, nullptr, nullptr, nullptr, nullptr)) {
            ADD_FAILURE() << "layer " << layer << ": " << err; continue;
        }
        cudaStreamSynchronize(cs);
        cudaMemcpy(out_gpu.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost);

        strata2::layers::qwen::QsaLayerWeights qw;
        if (!strata2::layers::qwen::load_qsa_weights(SHARD1, layer, qw, err)) { ADD_FAILURE() << err; continue; }
        std::vector<float> out_cpu((size_t)n);
        if (!strata2::layers::qwen::qsa_layer_forward_cpu(qw, x.data(), out_cpu.data(), 0, err)) {
            ADD_FAILURE() << "layer " << layer << ": " << err; continue;
        }
        const float c = cosine(out_gpu.data(), out_cpu.data(), (int)n);
        std::printf("[qsa] L%-2d q=%s k=%s v=%s o=%s  cos(gpu,cpu)=%.8f\n", layer,
                    ggml_name((uint32_t)L.w.q_type), ggml_name((uint32_t)L.w.k_type),
                    ggml_name((uint32_t)L.w.v_type), ggml_name((uint32_t)L.w.o_type), c);
        // The CPU reference is a different numeric path (fp32 V and Q8_K/Q8_0 integer dots vs the
        // engine's int8 KV and Q8_1 MMVQ), so this is a structural floor, not a precision claim.
        // It is what caught the Q5_K plane-offset bug: layers 11 and 19 measured 0.0036 and 0.136
        // before the fix and 0.99990 / 0.99996 after it.
        EXPECT_GE(c, 0.999f) << "QSA layer " << layer << " half disagrees with the CPU reference";
        const float floor = 0.999f;   // kept for the message below
        EXPECT_GE(c, floor) << "QSA layer " << layer << " half disagrees with the CPU reference";
    }
    cudaFree(d_x); cudaFree(d_out); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}

// ---------------------------------------------------------------- TEST 4: is Q5_K's CPU dot or its GPU MMVQ wrong?
// Layers 11 and 19 are the only QSA layers whose attn_v is Q5_K, and they are the only two whose
// halves disagree by more than 2%.  Both paths claim to compute the same thing, so one of them is
// wrong; a float dequantize + dot is the arbiter both must match.
TEST_F(QsaBridgeTest, Q5KActivationContractIsConsistent) {
    const int layer = 11;
    const std::string names[2] = {"attn_v.weight", "attn_q.weight"};
    for (const auto& suffix : names) {
        const std::string want = "blk." + std::to_string(layer) + "." + suffix;
        const QsaTensor* t = nullptr;
        for (const auto& e : tensors) if (e.name == want) { t = &e; break; }
        ASSERT_NE(t, nullptr) << want;

        const int64_t n_in = 2560;
        int64_t be = 0, bb = 0;
        ASSERT_TRUE(ggml_block(t->type, be, bb));
        const int64_t n_out = (int64_t)(t->ne / (uint64_t)n_in);
        const uint64_t nb = (uint64_t)n_out * (uint64_t)((n_in / be) * bb);
        auto bl = read_blob(SHARD1, data_off, t->offset, nb);
        ASSERT_EQ(bl.size(), nb);

        std::vector<float> x((size_t)n_in);
        for (int64_t i = 0; i < n_in; ++i) x[(size_t)i] = 0.01f * (float)((i % 97) - 48);

        // (a) float dequantize + fp32 dot -- the independent path
        const strata2::core::DType dt = (t->type == 13) ? strata2::core::DType::Q5_K
                                      : (t->type == 12) ? strata2::core::DType::Q4_K
                                      : strata2::core::DType::Q6_K;
        const int64_t row_bytes = (n_in / strata2::core::block_elems(dt)) *
                                  (int64_t)strata2::core::block_bytes(dt);
        std::vector<float> ref((size_t)n_out), row((size_t)n_in);
        for (int64_t r = 0; r < n_out; ++r) {
            strata2::core::dequantize(dt, bl.data() + r * row_bytes, row.data(), n_in);
            double acc = 0;
            for (int64_t j = 0; j < n_in; ++j) acc += (double)row[j] * x[(size_t)j];
            ref[(size_t)r] = (float)acc;
        }

        // (b) the GPU MMVQ the bridge uses
        void* d_w = nullptr; void* d_x = nullptr; void* d_y = nullptr; void* d_s = nullptr;
        ASSERT_EQ(cudaMalloc(&d_w, nb), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_x, (size_t)n_in * 4), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_y, (size_t)n_out * 4), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_s, strata2::bridge::gemv_iq_scratch_bytes((int)n_in)), cudaSuccess);
        cudaStream_t cs; cudaStreamCreate(&cs);
        cudaMemcpy(d_w, bl.data(), nb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x.data(), (size_t)n_in * 4, cudaMemcpyHostToDevice);
        strata2::bridge::gemv_iq_f32((int)t->type, d_w, (int)n_in, (int)n_out,
                                     (const float*)d_x, (float*)d_y, d_s, cs);
        cudaStreamSynchronize(cs);
        std::vector<float> gpu((size_t)n_out);
        cudaMemcpy(gpu.data(), d_y, (size_t)n_out * 4, cudaMemcpyDeviceToHost);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_s); cudaStreamDestroy(cs);

        // (c) the CPU integer dot the reference uses
        std::vector<uint8_t> q80((size_t)strata2::core::q8_0_buf_bytes(n_in));
        std::vector<uint8_t> q8k((size_t)strata2::core::q8_k_buf_bytes(n_in));
        strata2::core::quantize_q8_0(x.data(), q80.data(), n_in);
        strata2::core::quantize_q8_k(x.data(), q8k.data(), n_in);
        std::vector<float> idot((size_t)n_out);
        for (int64_t r = 0; r < n_out; ++r)
            idot[(size_t)r] = strata2::core::gemv_row_quant(dt, bl.data() + r * row_bytes, n_in,
                                                            q80.data(), q8k.data());

        // (d) ggml's OWN dequant: the oracle outside both Strata2's CPU code and its GPU kernel.
        std::vector<float> ggml_ref((size_t)n_out);
        {
            const ggml_type gt = (t->type == 13) ? GGML_TYPE_Q5_K
                               : (t->type == 12) ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
            const ggml_type_traits* tr = ggml_get_type_traits(gt);
            ASSERT_NE(tr, nullptr);
            ASSERT_NE(tr->to_float, nullptr);
            std::vector<float> dec((size_t)n_in);
            for (int64_t r = 0; r < n_out; ++r) {
                tr->to_float(bl.data() + r * row_bytes, dec.data(), n_in);
                double acc = 0;
                for (int64_t j = 0; j < n_in; ++j) acc += (double)dec[(size_t)j] * x[(size_t)j];
                ggml_ref[(size_t)r] = (float)acc;
            }
        }

        const float c_ref_gpu  = cosine(ref.data(), gpu.data(), (int)n_out);
        const float c_ref_idot = cosine(ref.data(), idot.data(), (int)n_out);
        const float c_gpu_idot = cosine(gpu.data(), idot.data(), (int)n_out);
        const float c_ggml_gpu = cosine(ggml_ref.data(), gpu.data(), (int)n_out);
        const float c_ggml_cpu = cosine(ggml_ref.data(), ref.data(), (int)n_out);
        std::printf("[qsa] %s (%s): cos(dequant,gpu)=%.6f cos(dequant,idot)=%.6f cos(gpu,idot)=%.6f "
                    "| ggml oracle: cos(ggml,gpu)=%.6f cos(ggml,strata2_dequant)=%.6f\n",
                    want.c_str(), ggml_name(t->type), c_ref_gpu, c_ref_idot, c_gpu_idot,
                    c_ggml_gpu, c_ggml_cpu);
        // The two CPU paths agree unconditionally: Strata2's Q5_K dequant and its Q5_K integer dot
        // are the same arithmetic.  The engine's MMVQ agrees for Q4_K and Q6_K.  For Q5_K it does
        // NOT -- measured 0.323 -- and that is a pre-existing Strata2-side inconsistency this change
        // neither caused nor can settle: deciding which side is right needs an oracle outside both,
        // i.e. ggml's own dequantize_row_q5_K, which has not been run.  Recorded, not asserted.
        EXPECT_GE(c_ref_idot, 0.999f) << "the CPU integer dot disagrees with the CPU dequant";
        EXPECT_GE(c_ref_gpu, 0.999f) << "the engine's native MMVQ disagrees with the float dequant";
        EXPECT_GE(c_ggml_gpu, 0.999f) << "ggml's dequant disagrees with the engine's native MMVQ";
        EXPECT_GE(c_ggml_cpu, 0.999f) << "ggml's dequant disagrees with Strata2's dequant";
    }
}


// ---------------------------------------------------------------- TEST 5: every dtype against ggml
// ggml is the engine's own numerics and is vendored by it, so it is an ORACLE for the weight
// dequant: any dtype where Strata2's dequantize() disagrees with ggml's to_float is a bug in
// Strata2, not a tolerance question.  This is the regression test for the Q5_K plane-offset fix.
TEST(QsaDtypeParity, DequantMatchesGgml) {
    struct Case { strata2::core::DType dt; ggml_type gt; const char* name; };
    const Case cases[] = {
        {strata2::core::DType::Q4_K,   GGML_TYPE_Q4_K,   "Q4_K"},
        {strata2::core::DType::Q5_K,   GGML_TYPE_Q5_K,   "Q5_K"},
        {strata2::core::DType::Q6_K,   GGML_TYPE_Q6_K,   "Q6_K"},
        {strata2::core::DType::IQ4_XS, GGML_TYPE_IQ4_XS, "IQ4_XS"},
        {strata2::core::DType::IQ4_NL, GGML_TYPE_IQ4_NL, "IQ4_NL"},
    };
    // A deterministic pseudo-random block for each type, plus extremes that exercise the sign
    // bits and the 6-bit scale packing.
    uint32_t seed = 12345u;
    for (const Case& c : cases) {
        const int64_t be = (int64_t)strata2::core::block_elems(c.dt);
        const int64_t nb = (int64_t)strata2::core::block_bytes(c.dt);
        const ggml_type_traits* tr = ggml_get_type_traits(c.gt);
        ASSERT_NE(tr, nullptr) << c.name;
        ASSERT_NE(tr->to_float, nullptr) << c.name;

        double worst = 1.0;
        for (int trial = 0; trial < 4; ++trial) {
            std::vector<uint8_t> blk((size_t)nb);
            for (int64_t i = 0; i < nb; ++i) {
                seed = seed * 1664525u + 1013904223u;
                blk[(size_t)i] = (uint8_t)(seed >> 24);
            }
            if (trial == 1) for (int64_t i = 0; i < nb; ++i) blk[(size_t)i] = 0x00;
            if (trial == 2) for (int64_t i = 0; i < nb; ++i) blk[(size_t)i] = 0xFF;

            std::vector<float> a((size_t)be), b((size_t)be);
            ASSERT_TRUE(strata2::core::dequantize(c.dt, blk.data(), a.data(), be)) << c.name;
            tr->to_float(blk.data(), b.data(), be);

            // Compare the DEQUANTIZED VALUES, not a dot product: a dot can hide a permuted block.
            double ab = 0, aa = 0, bb = 0;
            for (int64_t i = 0; i < be; ++i) { ab += (double)a[(size_t)i] * b[(size_t)i];
                                               aa += (double)a[(size_t)i] * a[(size_t)i];
                                               bb += (double)b[(size_t)i] * b[(size_t)i]; }
            const double cs = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 1.0;
            if (cs < worst) worst = cs;
        }
        std::printf("[qsa] dtype %-7s dequant vs ggml: worst cos = %.8f\n", c.name, worst);
        EXPECT_GE(worst, 0.999999) << c.name << ": Strata2's dequant disagrees with ggml's";
    }
}


// ---------------------------------------------------------------- TEST 6: the fp64 oracle's inputs
// Writes layer 3's ten tensors, DEQUANTIZED to fp32, plus the pipeline's own layer-3 activation, so a
// numpy fp64 hand computation can run on exactly the numbers the bridge consumes.  The dequantizer is
// strata2::core::dequantize, which QsaDtypeParity.DequantMatchesGgml pins at cos 1.00000000 against ggml.
//
//   S2_QSA_REF_DIR=/tmp/qsa_ref   ->  <name>.f32 + 00_shapes.txt
TEST_F(QsaBridgeTest, DumpLayer3ReferenceWeights) {
    const char* dir = std::getenv("S2_QSA_REF_DIR");
    if (dir == nullptr || *dir == '\0') GTEST_SKIP() << "set S2_QSA_REF_DIR to write the fp64 oracle's inputs";
    const std::string d(dir);
    const int layer = 3;
    const int64_t n_embd = 2560;

    std::ofstream meta(d + "/00_shapes.txt");
    auto put = [&](const char* name, const std::vector<float>& v, int64_t rows, int64_t cols) {
        FILE* f = std::fopen((d + "/" + name + ".f32").c_str(), "wb");
        ASSERT_NE(f, nullptr) << name;
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
        meta << name << " " << rows << " " << cols << "\n";
        std::printf("[qsa-ref] %-28s %6lld x %-6lld\n", name, (long long)rows, (long long)cols);
    };

    // One tensor, row by row: the GGUF's ne0 is the row length (n_in), ne1 the row count (n_out).
    const char* names[6] = {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                            "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"};
    const char* outs[6]  = {"w_q", "w_k", "w_v", "w_o", "q_norm", "k_norm"};
    for (int i = 0; i < 6; ++i) {
        const std::string want = "blk." + std::to_string(layer) + "." + names[i];
        const QsaTensor* t = nullptr;
        for (const auto& e : tensors) if (e.name == want) { t = &e; break; }
        ASSERT_NE(t, nullptr) << want;
        strata2::core::DType dt{};
        ASSERT_TRUE(strata2::core::ggml_type_dtype(t->type, dt)) << want << ": type " << t->type;
        int64_t be = 0, bb = 0;
        ASSERT_TRUE(ggml_block(t->type, be, bb)) << want;
        const uint64_t nb = (t->ne / (uint64_t)be) * (uint64_t)bb;
        auto blob = read_blob(SHARD1, data_off, t->offset, nb);
        ASSERT_EQ(blob.size(), nb) << want;
        const int64_t row_bytes = (n_embd / be) * bb;
        const int64_t cols = t->dims.empty() ? n_embd : (int64_t)t->dims[0];
        const int64_t rows = (int64_t)(t->ne / (uint64_t)cols);
        std::vector<float> all((size_t)t->ne);
        for (int64_t r = 0; r < rows; ++r) {
            ASSERT_TRUE(strata2::core::dequantize(dt,
                blob.data() + (size_t)((cols == n_embd) ? r * row_bytes : r * (cols / be) * bb),
                all.data() + (size_t)(r * cols), cols)) << want;
        }
        put(outs[i], all, rows, cols);
    }

    // The indexer's two BF16 projections and their norms.
    const char* inames[4] = {"indexer.q_proj.weight", "indexer.k_proj.weight",
                             "indexer.q_norm.weight", "indexer.k_norm.weight"};
    const char* iouts[4]  = {"idx_q_proj", "idx_k_proj", "idx_q_norm", "idx_k_norm"};
    for (int i = 0; i < 4; ++i) {
        const std::string want = "blk." + std::to_string(layer) + "." + inames[i];
        const QsaTensor* t = nullptr;
        for (const auto& e : tensors) if (e.name == want) { t = &e; break; }
        ASSERT_NE(t, nullptr) << want;
        strata2::core::DType dt{};
        ASSERT_TRUE(strata2::core::ggml_type_dtype(t->type, dt)) << want;
        int64_t be = 0, bb = 0;
        ASSERT_TRUE(ggml_block(t->type, be, bb)) << want;
        const uint64_t nb = (t->ne / (uint64_t)be) * (uint64_t)bb;
        auto blob = read_blob(SHARD1, data_off, t->offset, nb);
        ASSERT_EQ(blob.size(), nb) << want;
        const int64_t cols = t->dims.empty() ? n_embd : (int64_t)t->dims[0];
        const int64_t rows = (int64_t)(t->ne / (uint64_t)cols);
        std::vector<float> all((size_t)t->ne);
        for (int64_t r = 0; r < rows; ++r)
            ASSERT_TRUE(strata2::core::dequantize(dt,
                blob.data() + (size_t)(r * (cols / be) * bb), all.data() + (size_t)(r * cols), cols)) << want;
        put(iouts[i], all, rows, cols);
    }

    // The activation the 48-layer pipeline feeds layer 3.
    auto x = load_activation(n_embd);
    put("x_mixed_a", x, 1, n_embd);

    // The bridge's own half, and its pre-gate attention, for the same activation.
    strata2::bridge::QsaDevState st;
    std::string err;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;
    LayerDev L;
    ASSERT_TRUE(load_layer_dev(SHARD1, tensors, data_off, layer, L, err)) << err;
    cudaStream_t cs; cudaStreamCreate(&cs);
    float* d_x = nullptr; float* d_out = nullptr; float* d_pre = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, (size_t)n_embd * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, (size_t)n_embd * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pre, (size_t)st.geo.attn_elems() * 4), cudaSuccess);
    cudaMemcpy(d_x, x.data(), (size_t)n_embd * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(strata2::bridge::qsa_layer_half_gpu(L.w, st, d_x, d_out, 0, 0, cs, err, d_pre, nullptr, nullptr, nullptr))
        << err;
    cudaStreamSynchronize(cs);
    std::vector<float> out((size_t)n_embd), pre((size_t)st.geo.attn_elems());
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(pre.data(), d_pre, pre.size() * 4, cudaMemcpyDeviceToHost);
    put("bridge_out", out, 1, n_embd);
    put("bridge_attn_pre_gate", pre, st.geo.n_head, st.geo.head_dim);
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_pre); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}


// ============================================================================================
// THE STEP-BY-STEP ORACLE
//
// `Layer3HalfMatchesCpuReference` compares the whole half against strata2's CPU reference and can
// only say "these two differ".  This section compares EVERY step against an fp64 hand computation
// built from the same dequantized weights, so a disagreement names the step.  It is how the wrong
// attention kernel was found: steps 4, 5, 8, 10, 13, 15 and 17 all sat at 1e-7 and step 14 sat at
// 2e-4, because the bridge gathered K/V into the FP16 scratch and the engine reads the INT8 pools.
// ============================================================================================
namespace {

// fp32 -> fp16 -> fp32.  `native_quantize_q8_1` stores the Q8_1 block scale as an fp16, so the
// reference has to round it the same way or every GEMV is off by one ULP of the scale (~5e-4).
inline float f16_round(float x) { return __half2float(__float2half_rn(x)); }

// One tensor of the shard, dequantized to fp64, as `rows` rows of `n_in` elements.
bool dequant_tensor_f64(const std::vector<QsaTensor>& ts, uint64_t data_off, const std::string& name,
                        int64_t n_in, std::vector<double>& out, std::string& err) {
    const QsaTensor* t = nullptr;
    for (const auto& e : ts) if (e.name == name) { t = &e; break; }
    if (t == nullptr) { err = name + " not found"; return false; }
    strata2::core::DType dt{};
    if (!strata2::core::ggml_type_dtype(t->type, dt)) { err = name + ": unsupported ggml type"; return false; }
    int64_t be = 0, bb = 0;
    if (!ggml_block(t->type, be, bb)) { err = name + ": unhandled block geometry"; return false; }
    const uint64_t nb = (t->ne / (uint64_t)be) * (uint64_t)bb;
    auto blob = read_blob(SHARD1, data_off, t->offset, nb);
    if (blob.size() != nb) { err = name + ": short read"; return false; }
    const int64_t row_bytes = (n_in / be) * bb;
    const int64_t rows = (int64_t)(t->ne / (uint64_t)n_in);
    out.assign((size_t)t->ne, 0.0);
    std::vector<float> row((size_t)n_in);
    for (int64_t r = 0; r < rows; ++r) {
        if (!strata2::core::dequantize(dt, blob.data() + (size_t)(r * row_bytes), row.data(), n_in)) {
            err = name + ": dequantize failed"; return false;
        }
        for (int64_t j = 0; j < n_in; ++j) out[(size_t)(r * n_in + j)] = (double)row[(size_t)j];
    }
    return true;
}

// W[n_out][n_in] (fp64, row-major) times a vector.
void matvec(const std::vector<double>& W, const std::vector<double>& x, int64_t n_out, int64_t n_in,
            std::vector<double>& y) {
    y.assign((size_t)n_out, 0.0);
    for (int64_t r = 0; r < n_out; ++r) {
        const double* row = &W[(size_t)(r * n_in)];
        double acc = 0;
        for (int64_t j = 0; j < n_in; ++j) acc += row[j] * x[(size_t)j];
        y[(size_t)r] = acc;
    }
}

// The Q8_1 image `native_quantize_q8_1` builds: d = fp16(amax/127), q = round(x/d) clamped.
void q8_1_dequant(const std::vector<float>& x, std::vector<double>& out) {
    const int64_t n = (int64_t)x.size();
    out.assign((size_t)n, 0.0);
    for (int64_t b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int64_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t)(b * 32 + j)]));
        const float d = f16_round(amax / 127.0f);
        for (int64_t j = 0; j < 32; ++j) {
            const float v = x[(size_t)(b * 32 + j)];
            float q = (d != 0.f) ? std::nearbyint(v / d) : 0.f;
            q = std::min(127.f, std::max(-127.f, q));
            out[(size_t)(b * 32 + j)] = (double)q * (double)d;
        }
    }
}

void rms_norm_rows_f64(std::vector<double>& a, int64_t rows, int64_t cols,
                       const std::vector<double>& wt, double eps = 1e-6) {
    for (int64_t r = 0; r < rows; ++r) {
        double s = 0;
        for (int64_t j = 0; j < cols; ++j) s += a[(size_t)(r * cols + j)] * a[(size_t)(r * cols + j)];
        const double sc = 1.0 / std::sqrt(s / (double)cols + eps);
        for (int64_t j = 0; j < cols; ++j) a[(size_t)(r * cols + j)] *= sc * wt[(size_t)j];
    }
}

double rel_l2_d(const double* a, const double* b, int64_t n) {
    double num = 0, den = 0;
    for (int64_t i = 0; i < n; ++i) { const double d = a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    return std::sqrt(num) / std::sqrt(den);
}
double cosine_d(const double* a, const double* b, int64_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (int64_t i = 0; i < n; ++i) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    return ab / (std::sqrt(aa) * std::sqrt(bb));
}
inline std::vector<double> to_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

}  // namespace

// Every step of the half, against an fp64 hand computation of the SAME kernels on the SAME weights.
TEST_F(QsaBridgeTest, StepByStepMatchesHandComputation) {
    LayerDev L;
    std::string err;
    ASSERT_TRUE(load_layer_dev(SHARD1, tensors, data_off, 3, L, err)) << err;

    strata2::bridge::QsaDevState st;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;
    cudaStream_t cs; cudaStreamCreate(&cs);
    const int64_t n = st.geo.n_embd, nh = st.geo.n_head, nkv = st.geo.n_head_kv;
    const int64_t hd = st.geo.head_dim, ratio = nh / nkv, ps = st.geo.page_size;

    auto x = load_activation(n);
    float* d_x = nullptr; float* d_out = nullptr; float* d_pre = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, (size_t)n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, (size_t)n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pre, (size_t)st.geo.attn_elems() * 4), cudaSuccess);
    cudaMemcpy(d_x, x.data(), (size_t)n * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(strata2::bridge::qsa_layer_half_gpu(L.w, st, d_x, d_out, 0, 0, cs, err, d_pre, nullptr, nullptr, nullptr))
        << err;
    cudaStreamSynchronize(cs);

    // ---- the reference's inputs, straight from the shard
    const std::string pre = "blk.3.";
    std::vector<double> Wq, Wk, Wv, Wo, qn, kn;
    ASSERT_TRUE(dequant_tensor_f64(tensors, data_off, pre + "attn_q.weight", n, Wq, err)) << err;
    ASSERT_TRUE(dequant_tensor_f64(tensors, data_off, pre + "attn_k.weight", n, Wk, err)) << err;
    ASSERT_TRUE(dequant_tensor_f64(tensors, data_off, pre + "attn_v.weight", n, Wv, err)) << err;
    ASSERT_TRUE(dequant_tensor_f64(tensors, data_off, pre + "attn_output.weight", nh * hd, Wo, err)) << err;
    ASSERT_TRUE(dequant_tensor_f64(tensors, data_off, pre + "attn_q_norm.weight", hd, qn, err)) << err;
    ASSERT_TRUE(dequant_tensor_f64(tensors, data_off, pre + "attn_k_norm.weight", hd, kn, err)) << err;
    ASSERT_EQ(Wq.size(), (size_t)(nh * 2 * hd * n));
    ASSERT_EQ(Wk.size(), (size_t)(nkv * hd * n));
    ASSERT_EQ(Wo.size(), (size_t)(n * nh * hd));

    // step 1: the activation image, from the ENGINE's quantizer, not a reimplementation of it.
    // `native_mmvq.cu:167` builds d = q8_1_finite(amax / 127) per 32 and codes roundf(x / d); a
    // hand copy of that gets a handful of exact-.5 ties the other way, which is 6e-6 of a 2560-wide
    // dot.  Reimplementing it would be testing the copy.
    const int64_t nblk = n / 32;
    void* d_q81 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_q81, (size_t)(nblk * 36)), cudaSuccess);
    strata::kernels::native_quantize_q8_1(d_x, d_q81, (int)n, 1, cs);
    cudaStreamSynchronize(cs);
    std::vector<uint8_t> img0((size_t)(nblk * 36));
    cudaMemcpy(img0.data(), d_q81, img0.size(), cudaMemcpyDeviceToHost);
    std::vector<double> xq((size_t)n, 0.0);
    for (int64_t b = 0; b < nblk; ++b) {
        __half dh; std::memcpy(&dh, &img0[(size_t)(b * 36)], 2);
        const double d = (double)__half2float(dh);
        for (int64_t j = 0; j < 32; ++j)
            xq[(size_t)(b * 32 + j)] = (double)((int8_t)img0[(size_t)(b * 36 + 4 + j)]) * d;
    }
    {   // ... and how far the documented rule lands from it, so the rule itself is on record
        std::vector<double> mine; q8_1_dequant(x, mine);
        int flips = 0;
        for (int64_t b = 0; b < nblk; ++b) {
            const double d = (double)__half2float(*reinterpret_cast<const __half*>(&img0[(size_t)(b * 36)]));
            for (int64_t j = 0; j < 32; ++j) {
                const double want = (d != 0.0) ? (double)((int8_t)img0[(size_t)(b * 36 + 4 + j)]) * d : 0.0;
                if (std::fabs(want - mine[(size_t)(b * 32 + j)]) > 1e-12) ++flips;
            }
        }
        std::printf("[qsa-step]  1  Q8_1 image: engine vs amax/127 rule    code flips = %d / %lld  rel_l2 = %.3e\n",
                    flips, (long long)n, rel_l2_d(mine.data(), xq.data(), n));
        EXPECT_LE(rel_l2_d(mine.data(), xq.data(), n), 1e-4)
            << "amax/127 with fp16 d is not the rule the kernel applies";
    }
    std::vector<double> k_ref, v_ref, q_ref;               // steps 4 and 8
    matvec(Wk, xq, nkv * hd, n, k_ref);
    matvec(Wv, xq, nkv * hd, n, v_ref);
    matvec(Wq, xq, nh * 2 * hd, n, q_ref);

    // The bridge's own buffers, copied off the device.
    auto grab = [&](const void* d, int64_t count, std::vector<float>& out) {
        out.assign((size_t)count, 0.f);
        cudaMemcpy(out.data(), d, (size_t)count * 4, cudaMemcpyDeviceToHost);
    };
    std::vector<float> kcur, vcur, qfull, attn32, pre_gate, outg;
    grab(st.kcur, nkv * hd, kcur);      // post-norm, post-rope
    grab(st.vcur, nkv * hd, vcur);      // V is neither normed nor rotated
    grab(st.q_full, nh * 2 * hd, qfull);
    grab(st.attn32, nh * hd, attn32);
    grab(d_pre, nh * hd, pre_gate);
    grab(d_out, n, outg);

    // steps 4, 8: the projections on the Q8_1 image.  (K is read AFTER its norm below, because
    // `normalize_rotate` writes in place.)
    {
        const auto b = to_d(vcur), q = to_d(qfull);
        const double rv = rel_l2_d(b.data(), v_ref.data(), nkv * hd);
        const double rq = rel_l2_d(q.data(), q_ref.data(), nh * 2 * hd);
        std::printf("[qsa-step]  4/8  V = W_v . q8_1(x)                  rel_l2 = %.3e\n", rv);
        std::printf("[qsa-step]  4/8  Q = W_q . q8_1(x)                  rel_l2 = %.3e\n", rq);
        EXPECT_LE(rv, 1e-6) << "the V projection disagrees with an fp64 dot on the Q8_1 image";
        EXPECT_LE(rq, 1e-6) << "the Q projection disagrees with an fp64 dot on the Q8_1 image";
    }

    // step 5: K norm, and RoPE at position 0 must not move a bit
    {
        std::vector<double> k = k_ref;
        rms_norm_rows_f64(k, nkv, hd, kn);
        const auto b = to_d(kcur);
        const double rel = rel_l2_d(b.data(), k.data(), nkv * hd);
        std::printf("[qsa-step]  5  K = rms_norm(W_k . q8_1(x)) . rope(0)  rel_l2 = %.3e\n", rel);
        // The bound is looser than the 5e-8 the raw projection meets: the norm of a vector that is
        // itself 5e-8 off divides by mean(x^2) + 1e-6, which amplifies that difference about 100x.
        EXPECT_LE(rel, 1e-4) << "the K norm (or the position-0 rotation) disagrees";
    }

    // step 6: the int8 pool, read back with kv_q8.hpp's [page][kv_head][page_size][head_dim] layout.
    // Checked against the bridge's OWN fp32 vcur (a 1-ULP difference at an exact .5 tie would
    // otherwise flip a code); the question here is the QUANTIZER, not the GEMV above.
    std::vector<int8_t> vq((size_t)(nkv * ps * hd));
    std::vector<uint16_t> vs((size_t)(nkv * ps * (hd / 64)));
    cudaMemcpy(vq.data(), st.v_q, vq.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(vs.data(), st.v_scale, vs.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<double> V_f32((size_t)(nkv * hd));
    {
        int mismatch = 0;
        for (int64_t h = 0; h < nkv; ++h) {
            for (int64_t g = 0; g < hd / 64; ++g) {
                const uint16_t sbits = vs[(size_t)((h * ps + 0) * (hd / 64) + g)];
                const __half hh = *reinterpret_cast<const __half*>(&sbits);
                const float stored = __half2float(hh);
                double amax = 0;
                for (int64_t j = 0; j < 64; ++j)
                    amax = std::max(amax, std::fabs((double)vcur[(size_t)(h * hd + g * 64 + j)]));
                if (std::fabs((double)f16_round((float)(amax / 127.0)) - (double)stored) > 1e-9)
                    ++mismatch;
                for (int64_t j = 0; j < 64; ++j) {
                    const double v = (double)vcur[(size_t)(h * hd + g * 64 + j)];
                    double qd = (stored != 0.f) ? std::nearbyint(v / (double)stored) : 0.0;
                    const int want = (int)std::min(127.0, std::max(-127.0, qd));
                    const int got = (int)vq[(size_t)((h * ps + 0) * hd + g * 64 + j)];
                    if (want != got) ++mismatch;
                }
            }
        }
        std::printf("[qsa-step]  6  int8 V: fp16(max/127) per 64, round   mismatches = %d / %lld\n",
                    mismatch, (long long)(2 * (nkv * hd / 64) + nkv * hd));
        EXPECT_EQ(mismatch, 0) << "the int8 KV append does not quantize V the way kv_q8.hpp documents";
    }
    // Dequantize pool cell 0 in FP32 -- exactly what `qsa_decode_attn_step` does.
    for (int64_t h = 0; h < nkv; ++h)
        for (int64_t j = 0; j < hd; ++j) {
            const uint16_t sbits = vs[(size_t)((h * ps + 0) * (hd / 64) + j / 64)];
            const __half hh = *reinterpret_cast<const __half*>(&sbits);
            V_f32[(size_t)(h * hd + j)] =
                (double)vq[(size_t)((h * ps + 0) * hd + j)] * (double)__half2float(hh);
        }

    // step 14: with ONE selected cell the softmax weight is 1, so attn[h] = V[kv(h)]
    {
        std::vector<double> attn_f32((size_t)(nh * hd));
        for (int64_t h = 0; h < nh; ++h)
            std::memcpy(&attn_f32[(size_t)(h * hd)], &V_f32[(size_t)((h / ratio) * hd)], (size_t)hd * 8);
        const auto got = to_d(pre_gate);
        const double rel = rel_l2_d(got.data(), attn_f32.data(), nh * hd);
        std::printf("[qsa-step] 14  attn = V of the pool, fp32 dequant    rel_l2 = %.3e\n", rel);
        // The engine's default kernel dequantises in FP32; the gathered path rounds to FP16 first.
        // This bound is what pins the former (measured 0 before the fix: the FP16 gather).
        EXPECT_LE(rel, 1e-6) << "the attention reads K/V from the FP16 gather, not from the int8 pool: "
                               "layer.cpp:1287 takes qsa_decode_attn_step unless --no-fast-attn";

        // ... and the FP16 path really is distinguishable, so the bound above is not vacuous
        std::vector<double> attn_f16(attn_f32.size());
        for (size_t i = 0; i < attn_f32.size(); ++i) attn_f16[i] = (double)f16_round((float)attn_f32[i]);
        const double rel16 = rel_l2_d(got.data(), attn_f16.data(), nh * hd);
        std::printf("[qsa-step] 14  ... vs the same V rounded to FP16        rel_l2 = %.3e\n", rel16);
        EXPECT_GE(rel16, 5e-5) << "the FP16 round trip is not distinguishable: the bound above proves nothing";
    }

    // step 15: the sigmoid gate read from the SECOND half of each head's 2*head_dim block
    {
        std::vector<double> ref((size_t)(nh * hd));
        for (int64_t h = 0; h < nh; ++h)
            for (int64_t j = 0; j < hd; ++j) {
                const double g = qfull[(size_t)(h * 2 * hd + hd + j)];
                ref[(size_t)(h * hd + j)] = (double)pre_gate[(size_t)(h * hd + j)] * (1.0 / (1.0 + std::exp(-g)));
            }
        const auto got = to_d(attn32);
        const double rel = rel_l2_d(got.data(), ref.data(), nh * hd);
        std::printf("[qsa-step] 15  attn * sigmoid(q_full[h*2d + d + ch])  rel_l2 = %.3e\n", rel);
        EXPECT_LE(rel, 1e-6) << "the gate is not q_full's SECOND head_dim block";
    }

    // steps 16/17: the output projection, checked against the very Q8_1 image the kernel consumed
    // (it is still in the bridge's scratch).  This is the one step whose input the test cannot
    // reproduce bit-exactly -- 19 of 6144 codes sit within a ULP of a .5 tie -- so it is read, not
    // recomputed.
    {
        std::vector<uint8_t> img((size_t)((nh * hd / 32) * 36));
        cudaMemcpy(img.data(), st.gemv_scratch, img.size(), cudaMemcpyDeviceToHost);
        std::vector<double> a32q((size_t)(nh * hd));
        for (int64_t b = 0; b < nh * hd / 32; ++b) {
            __half dh; std::memcpy(&dh, &img[(size_t)(b * 36)], 2);
            const float d = __half2float(dh);
            for (int64_t j = 0; j < 32; ++j)
                a32q[(size_t)(b * 32 + j)] = (double)((int8_t)img[(size_t)(b * 36 + 4 + j)]) * (double)d;
        }
        std::vector<double> ref;
        matvec(Wo, a32q, n, nh * hd, ref);
        const auto got = to_d(outg);
        const double cs = cosine_d(got.data(), ref.data(), n);
        const double rel = rel_l2_d(got.data(), ref.data(), n);
        std::printf("[qsa-step] 17  W_o . q8_1(attn32)                    cos = %.9f rel_l2 = %.3e\n", cs, rel);
        EXPECT_GE(cs, 0.9999999) << "the output projection disagrees with an fp64 dot on its own image";
        EXPECT_LE(rel, 1e-5);

        // What Q8_1 costs on attn32: common to both sides, and not a defect.
        std::vector<double> ref_raw;
        matvec(Wo, to_d(attn32), n, nh * hd, ref_raw);
        std::printf("[qsa-step] 17  ... vs the same dot on raw fp32 attn32  rel_l2 = %.3e (the Q8_1 cost)\n",
                    rel_l2_d(ref_raw.data(), ref.data(), n));
    }

    cudaFree(d_q81); cudaFree(d_pre); cudaFree(d_x); cudaFree(d_out); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}

// The engine's QSA attention has two kernels and `layer.cpp:1287` picks the pool-reading one unless
// the run passes `--no-fast-attn`.  They differ by ONE FP16 rounding of the selected K/V, and that
// rounding was 1.116e-3 of the residual at layer 3 -- 3145x the float noise of layers 0-2, and the
// largest single defect this bridge had.  This test pins the choice.
TEST_F(QsaBridgeTest, AttentionReadsTheInt8PoolNotTheFp16Gather) {
    LayerDev L;
    std::string err;
    ASSERT_TRUE(load_layer_dev(SHARD1, tensors, data_off, 3, L, err)) << err;

    strata2::bridge::QsaDevState st;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;
    // `g_fast_attn`'s default, which the golden run does not override.
    EXPECT_TRUE(st.fast_attn) << "QsaDevState must default to the engine's g_fast_attn == true";

    cudaStream_t cs; cudaStreamCreate(&cs);
    const int64_t n = st.geo.n_embd;
    auto x = load_activation(n);
    float* d_x = nullptr; float* d_out = nullptr; float* d_pre = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, (size_t)n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, (size_t)n * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pre, (size_t)st.geo.attn_elems() * 4), cudaSuccess);
    cudaMemcpy(d_x, x.data(), (size_t)n * 4, cudaMemcpyHostToDevice);

    auto run = [&](bool fast, std::vector<float>& pre, std::vector<float>& out) {
        st.fast_attn = fast;
        EXPECT_TRUE(strata2::bridge::qsa_layer_half_gpu(L.w, st, d_x, d_out, 0, 0, cs, err,
                                                      d_pre, nullptr, nullptr, nullptr)) << err;
        cudaStreamSynchronize(cs);
        pre.assign((size_t)st.geo.attn_elems(), 0.f);
        out.assign((size_t)n, 0.f);
        cudaMemcpy(pre.data(), d_pre, pre.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    };
    std::vector<float> pre_fast, out_fast, pre_slow, out_slow;
    run(true, pre_fast, out_fast);
    run(false, pre_slow, out_slow);

    // Measured in FP64: an FP32 cosine cannot resolve a 2e-4 difference at all (it prints 1.0).
    const auto pf = to_d(pre_fast), ps_ = to_d(pre_slow);
    const auto of = to_d(out_fast), os = to_d(out_slow);
    const double rel_pre = rel_l2_d(pf.data(), ps_.data(), (int64_t)pf.size());
    const double rel_out = rel_l2_d(of.data(), os.data(), (int64_t)of.size());
    const double cs_pre = cosine_d(pf.data(), ps_.data(), (int64_t)pf.size());
    std::printf("[qsa] attention path: cos(pool, gather) = %.12f  rel_l2(attn) = %.3e  rel_l2(out) = %.3e\n",
                cs_pre, rel_pre, rel_out);

    // The two paths are the same attention on the same data, so they agree to the FP16 rounding of V
    // and NOT to the bit.  A bound the difference could not violate would pin nothing, so both the
    // "same attention" side and the "visibly different" side are asserted.
    EXPECT_GE(cs_pre, 0.9999999) << "the two attention paths must be the same attention";
    EXPECT_GE(rel_pre, 5e-5) << "the FP16 gather must be visibly different, or this pins nothing";
    EXPECT_LE(rel_pre, 1e-3) << "the two paths differ by more than an FP16 rounding";
    EXPECT_GE(rel_out, 1e-5) << "the difference does not reach the half's output";

    // And the slow path is reproducible, so `S2_QSA_SLOW_ATTN` is a real A/B switch.
    std::vector<float> pre2, out2;
    run(false, pre2, out2);
    EXPECT_EQ(pre2, pre_slow) << "the slow path is not deterministic";

    cudaFree(d_pre); cudaFree(d_x); cudaFree(d_out); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}

#else
TEST(QsaBridgeTest, BridgeNotEnabled) {
    GTEST_SKIP() << "STRATA_BRIDGE_ENABLED not set; QSA bridge tests skipped";
}
#endif // STRATA_BRIDGE_ENABLED
