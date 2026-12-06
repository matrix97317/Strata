// tests/test_moe_input.cpp
// The MoE INPUT CONVENTION, pinned to the engine's own arithmetic, and the PLE n-gram hash.
//
// WHAT IS BEING PINNED, AND WHERE IT COMES FROM IN THE ENGINE
//
//   `gr_read` turns the residual's four HC streams into one vector and hands it back as
//   `bb.mixed` (engine/src/core/layer.cpp:1560-1593).  The only normalization in that path is
//   inside the kernel, on the per-stream input, with `hc_ffn_norm.weight` and `RMS_EPS` = 1e-6
//   (layer.cpp:54, 1571/1587).  `moe_route` is then called with `bb.mixed` itself (layer.cpp:1594)
//   and `project_bf16` is fed that same pointer (layer.cpp:407/417) - no normalization, no second
//   RMSNorm, no BF16 round on the activation when the native projections are on.  `ffn_norm.weight`
//   does not exist in this pack at all: `grep -cE '^blk\.[0-9]+\.ffn_norm\.'` on the tensor table
//   returns 0.  A host reference that re-normalizes `mixed` with `hc_ffn_norm` - which
//   `moe_forward_cpu` used to do behind `g_moe_no_second_norm` - is therefore measuring a different
//   model, and the difference is large enough to see (test 1 prints it).
//
//   THE TEST IS NOT VACUOUS BY CONSTRUCTION: it computes the two rejected conventions on the same
//   input and asserts they are FAR from the engine's answer, so an assertion that passed for
//   anything would fail here.
#include <gtest/gtest.h>

#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/iq_gemv_bridge.hpp"
#include "strata2/layers/ngram_bridge.hpp"
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

namespace {

// bf16 -> f32 is exact (a widen), so this is a read, not a conversion.
double bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((i >> 16) | 64u);
    const uint32_t r = (i + 0x7FFFu + ((i >> 16) & 1u)) >> 16;
    return (uint16_t) r;
}

// A deterministic, non-degenerate stand-in for `mixed`.  It is NOT a random vector: the HC read's
// output is a mean over four streams of a gated, normalized quantity, so neighbouring entries are
// correlated and the magnitude sits near 0.5.  A pure i.i.d. vector would make the rejected
// conventions look different for the wrong reason (it would inflate the norm's effect), so the
// shape matters: this one is smooth with a slow drift and a per-entry jitter.
std::vector<float> mixed_like(int64_t n, float amp) {
    std::vector<float> v((size_t) n);
    uint32_t s = 0x9E3779B9u;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) ((s >> 8) & 0xFFFF) / 65535.0f - 0.5f;      // [-0.5, 0.5)
        v[(size_t) i] = amp * (0.6f * std::sin(0.021f * (float) i) + 0.8f * u);
    }
    return v;
}

// Relative L2 between the engine's answer and a candidate convention computed in fp64.
double rel_l2_f32_vs_f64(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1e30 : 0.0);
}

// W[ne, ni] (BF16 rows) . x[ni] in fp64.  Row-major, one pass per row, accumulated in double: the
// engine's own kernel accumulates in float, so the comparison is engine-float vs reference-double
// and a match at 1e-6 says the ARITHMETIC is the same up to the documented accumulation order.
std::vector<double> dot_bf16_rows_f64(const uint16_t* W, int64_t ne, int64_t ni,
                                      const std::vector<double>& x) {
    std::vector<double> out((size_t) ne, 0.0);
    for (int64_t r = 0; r < ne; ++r) {
        const uint16_t* row = W + (size_t) r * (size_t) ni;
        double acc = 0.0;
        for (int64_t j = 0; j < ni; ++j) acc += bf16_to_f64(row[j]) * x[(size_t) j];
        out[(size_t) r] = acc;
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// 1. The router's activation is `mixed` AS IS: not re-normalized, not rounded to BF16.
// ---------------------------------------------------------------------------------------------------
TEST(MoeInput, RouterInputMatchesEngineConvention) {
    strata2::layers::qwen::GdnLayerWeights w;
    std::string err;
    const int LAYER = 10;
    if (!strata2::layers::qwen::load_gdn_weights(SHARD1, LAYER, w, err)) {
        GTEST_SKIP() << "no pack on this machine: " << err;
    }
    ASSERT_GT(w.router_n_expert, 0);
    ASSERT_GT(w.router_n_embd, 0);
    const int64_t ni = w.router_n_embd, ne = w.router_n_expert;

    const std::vector<float> mixed = mixed_like(ni, 0.5f);

    // The engine's answer: the same bridge call the pipeline makes (test_m8_e2e.cpp:~665).
    cudaStream_t st = nullptr;
    uint16_t* d_w = nullptr; float* d_x = nullptr; float* d_y = nullptr;
    ASSERT_EQ(cudaMalloc((void**) &d_w, (size_t) ni * (size_t) ne * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_x, (size_t) ni * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc((void**) &d_y, (size_t) ne * 4), cudaSuccess);
    cudaMemcpyAsync(d_w, w.ffn_gate_inp.data(), (size_t) ni * (size_t) ne * 2,
                    cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_x, mixed.data(), (size_t) ni * 4, cudaMemcpyHostToDevice, st);
    strata2::bridge::gemv_bf16_f32(d_w, d_x, d_y, (int) ni, (int) ne, st);
    std::vector<float> got((size_t) ne);
    cudaMemcpyAsync(got.data(), d_y, (size_t) ne * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);

    // (a) the convention: x = mixed, unchanged, in FP32.
    std::vector<double> xd((size_t) ni);
    for (int64_t j = 0; j < ni; ++j) xd[(size_t) j] = (double) mixed[(size_t) j];
    const std::vector<double> ref_raw = dot_bf16_rows_f64(w.ffn_gate_inp.data(), ne, ni, xd);

    // (b) REJECTED: a second RMSNorm with hc_ffn_norm, eps 1e-6, gamma folded (1+w) - the convention
    //     `moe_forward_cpu` used before this test existed, and the one a reader of the paper's
    //     `x_norm` name would guess.
    std::vector<double> xn = xd;
    {
        double ms = 0.0;
        for (int64_t j = 0; j < ni; ++j) ms += xd[(size_t) j] * xd[(size_t) j];
        ms /= (double) ni;
        const double scale = 1.0 / std::sqrt(ms + 1e-6);
        const int64_t nwl = w.hc_norm_dim > 0 && w.hc_norm_dim < ni ? w.hc_norm_dim : ni;
        for (int64_t j = 0; j < ni; ++j) {
            const double g = (j < nwl && (size_t) j < w.hc_ffn_norm.size())
                                 ? 1.0 + (double) w.hc_ffn_norm[(size_t) j] : 0.0;  // zeroed tail, as the old code
            xn[(size_t) j] = xd[(size_t) j] * scale * g;
        }
    }
    const std::vector<double> ref_norm = dot_bf16_rows_f64(w.ffn_gate_inp.data(), ne, ni, xn);

    // (c) REJECTED: the legacy non-native path, which rounds the activation to BF16 first
    //     (layer.cpp:407 `f32_to_bf16_bulk`, then `bf16_gemv_split` at layer.cpp:108).
    std::vector<double> xb((size_t) ni);
    for (int64_t j = 0; j < ni; ++j) xb[(size_t) j] = bf16_to_f64(f32_to_bf16_bits(mixed[(size_t) j]));
    const std::vector<double> ref_bf16 = dot_bf16_rows_f64(w.ffn_gate_inp.data(), ne, ni, xb);

    const double d_raw  = rel_l2_f32_vs_f64(got, ref_raw);
    const double d_norm = rel_l2_f32_vs_f64(got, ref_norm);
    const double d_bf16 = rel_l2_f32_vs_f64(got, ref_bf16);
    std::printf("  L%d router convention: rel_l2 vs engine = raw(mixed) %.3e | +RMSNorm(hc_ffn_norm) "
                "%.3e | bf16(mixed) %.3e\n", LAYER, d_raw, d_norm, d_bf16);

    EXPECT_LT(d_raw, 1e-6) << "the router is fed `mixed` unchanged (layer.cpp:1594/417)";
    // The separation is what makes the assertion above mean something.  Measured on layer-10
    // weights: the norm is ~4-5 orders out, the BF16 round is ~1e-4 out, and the accepted
    // convention is at the accumulation-order floor.
    EXPECT_GT(d_norm, 1e-3) << "the rejected second norm must be visibly wrong, not marginally wrong";
    EXPECT_GT(d_bf16, 1e-5) << "the rejected BF16 activation must be visibly wrong";
}

// ---------------------------------------------------------------------------------------------------
// 2. `moe_forward_cpu` does not read `hc_ffn_norm` at all.  Proven by corrupting it.
// ---------------------------------------------------------------------------------------------------
TEST(MoeInput, MoeForwardAppliesNoSecondNorm) {
    strata2::layers::qwen::GdnLayerWeights w;
    std::string err;
    const int LAYER = 10;
    if (!strata2::layers::qwen::load_gdn_weights(SHARD1, LAYER, w, err)) {
        GTEST_SKIP() << "no pack on this machine: " << err;
    }
    ASSERT_GT(w.hc_ffn_norm.size(), 0u);

    const int64_t n_embd = w.n_embd > 0 ? w.n_embd : 2560;
    const int64_t k_top  = w.k_top  > 0 ? w.k_top  : 10;
    const std::vector<float> mixed = mixed_like(n_embd, 0.5f);
    std::vector<float> out_a((size_t) n_embd), out_b((size_t) n_embd);
    std::vector<int> ids_a((size_t) k_top), ids_b((size_t) k_top);

    strata2::layers::qwen::gdn_ssm_states_reset();
    ASSERT_TRUE(strata2::layers::qwen::gdn_layer_forward_cpu(w, mixed.data(), out_a.data(),
                                                             ids_a.data(), err)) << err;

    // Corrupt the norm's gamma so that any use of it is impossible to miss: the old code fed it
    // straight into an RMSNorm, so a 1e3 gamma would move every element of the output by ~1e3.
    strata2::layers::qwen::GdnLayerWeights w2 = w;
    for (auto& g : w2.hc_ffn_norm) g = 1.0e3f;
    strata2::layers::qwen::gdn_ssm_states_reset();
    if (!strata2::layers::qwen::gdn_layer_forward_cpu(w2, mixed.data(), out_b.data(),
                                                      ids_b.data(), err)) {
        FAIL() << "forward with a corrupted hc_ffn_norm failed: " << err;
    }

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < out_a.size(); ++i) {
        const double d = (double) out_a[i] - (double) out_b[i];
        num += d * d;
        den += (double) out_a[i] * (double) out_a[i];
    }
    const double rel = std::sqrt(num / den);
    std::printf("  L%d MoE output with hc_ffn_norm scaled to 1e3: rel_l2 %.3e (routing ids %s)\n",
                LAYER, rel, ids_a == ids_b ? "unchanged" : "CHANGED");
    EXPECT_EQ(rel, 0.0) << "moe_forward_cpu must not read hc_ffn_norm: the HC read already "
                           "normalized, and the engine feeds `mixed` straight to the router";
    EXPECT_TRUE(ids_a == ids_b);
}

// ---------------------------------------------------------------------------------------------------
// 3. The PLE n-gram hash tracks the token's ACTUAL history.
//    The harness used to call its own copy with `prev2 = {-1, -1}` for every token, so a second
//    token in a sequence was hashed as if it were the first: the bigram and trigram heads then read
//    rows for a context the model never saw.  The engine's `ngram_rows` is now the only hash, and
//    it is fed the real predecessors.
// ---------------------------------------------------------------------------------------------------
TEST(PleHash, TracksActualTokenHistory) {
    const int32_t TOKEN_NULL = -1;
    const int32_t EOS = 248044;

    auto rows = [&](int32_t tok, int32_t p_old, int32_t p_new) {
        int32_t tokens[1] = {tok};
        int32_t prev[2] = {p_old, p_new};      // OLDEST FIRST
        uint32_t out[16] = {0};
        strata2::bridge::ple_ngram_rows(tokens, prev, 1, out);
        return std::vector<uint32_t>(out, out + 16);
    };

    const std::vector<uint32_t> first     = rows(11, TOKEN_NULL, TOKEN_NULL);
    const std::vector<uint32_t> after_7   = rows(11, TOKEN_NULL, 7);
    const std::vector<uint32_t> after_7b  = rows(11, TOKEN_NULL, 8);
    const std::vector<uint32_t> twice_7   = rows(11, 7, 7);
    const std::vector<uint32_t> twice_8   = rows(11, 8, 8);
    const std::vector<uint32_t> with_0    = rows(11, TOKEN_NULL, 0);

    // The defect the fix removes: a token's own history must change its row indices.
    EXPECT_NE(first, after_7) << "the bigram/trigram heads must see the predecessor";
    EXPECT_NE(with_0, first)  << "token id 0 is a REAL token, not the null";
    // [t0, t1] and [t0, t0] are different histories and must hash differently - this is the case a
    // hardcoded predecessor produces by accident.
    EXPECT_NE(twice_7, twice_8);
    EXPECT_NE(rows(11, 7, 7), rows(11, 8, 8));

    // THE CUT PROPAGATES FROM THE NEWEST PREDECESSOR TO THE OLDEST, which is the direction that is
    // easy to get backwards.  A null or an EOS at the NEWEST position discards the older one too:
    EXPECT_EQ(rows(11, 7, TOKEN_NULL), first)   << "a null youngest predecessor must discard the older one";
    EXPECT_EQ(rows(11, 8, TOKEN_NULL), first);
    EXPECT_EQ(rows(11, 7, EOS), rows(11, EOS, EOS)) << "an EOS youngest predecessor cuts the older one";
    // ... but not the other way round: an EOS at the OLDEST position leaves the newer one alone, so
    // the bigram heads (0..7) are still the [11, 7] bigram while only the trigram heads (8..15) move.
    {
        const std::vector<uint32_t> a = rows(11, EOS, 7), b = rows(11, 7, 7);
        for (int h = 0; h < 8; ++h) EXPECT_EQ(a[(size_t) h], b[(size_t) h]) << "bigram head " << h;
        bool trigram_differs = false;
        for (int h = 8; h < 16; ++h) trigram_differs = trigram_differs || a[(size_t) h] != b[(size_t) h];
        EXPECT_TRUE(trigram_differs) << "an EOS among the predecessors must reach the trigram heads";
        // `after_7` is the same context as `rows(11, EOS, 7)`: both are {11, 7, EOS}.
        EXPECT_EQ(a, after_7);
    }

    // Every head's index is in that head's own range: [offset, offset + vocab).  Head 0's range is
    // [0, 20000003) and head 1's starts at 20000003, so a row that ignores the offset fails here.
    const uint64_t VOCAB[16] = {20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
                                20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
                                20000153, 20000159, 20000161, 20000171};
    const uint64_t OFFSET[16] = {0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228,
                                 140000297, 160000374, 180000455, 200000548, 220000655, 240000802,
                                 260000955, 280001114, 300001275};
    for (const auto* r : {&first, &after_7, &twice_7, &with_0}) {
        for (int h = 0; h < 16; ++h) {
            EXPECT_GE((uint64_t) (*r)[(size_t) h], OFFSET[h]);
            EXPECT_LT((uint64_t) (*r)[(size_t) h], OFFSET[h] + VOCAB[h]) << "head " << h;
        }
    }

}

#endif  // STRATA_BRIDGE_ENABLED
