// tests/test_m2_layer_forward.cpp
// M2: test single-layer GDN MoE forward pass on actual model weights.
#include <gtest/gtest.h>
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"
#include "strata2/core/dequant.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
#include <iostream>

using namespace strata2::layers::qwen;
using namespace strata2::core;

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

static float l2_norm(const float* v, int64_t n) {
    float s = 0.f;
    for (int64_t i = 0; i < n; ++i) s += v[i]*v[i];
    return std::sqrt(s);
}

TEST(M2LayerForward, LoadWeights) {
    GdnLayerWeights w;
    std::string err;
    bool ok = load_gdn_weights(SHARD1, 0, w, err);
    ASSERT_TRUE(ok) << "load_gdn_weights failed: " << err;
    EXPECT_GT(w.hc_norm_dim, 0);
    EXPECT_GT(w.router_n_expert, 0);
    EXPECT_GT(w.router_n_embd, 0);
    EXPECT_GT(w.n_embd, 0);
    EXPECT_GT(w.n_ff, 0);
    std::cout << "  n_embd=" << w.n_embd << " n_ff=" << w.n_ff
              << " n_expert=" << w.router_n_expert
              << " norm_dim=" << w.hc_norm_dim << "\n";
}

TEST(M2LayerForward, ForwardPassNumerical) {
    GdnLayerWeights w;
    std::string err;
    ASSERT_TRUE(load_gdn_weights(SHARD1, 0, w, err)) << err;

    const int64_t n_embd = w.n_embd;

    // Fixed-seed deterministic input in [-1,1] normalized to unit L2 norm.
    std::vector<float> input(n_embd);
    uint32_t seed = 42;
    for (int64_t i = 0; i < n_embd; ++i) {
        seed = seed * 1664525u + 1013904223u;
        input[i] = (float)(int32_t)seed / (float)0x7FFFFFFF;
    }
    float in_norm = l2_norm(input.data(), n_embd);
    for (int64_t i = 0; i < n_embd; ++i) input[i] /= in_norm;

    std::vector<float> output1(n_embd, 0.f);
    std::vector<float> output2(n_embd, 0.f);
    std::vector<int>   top_ids(w.k_top);

    // First call
    ASSERT_TRUE(gdn_layer_forward_cpu(w, input.data(), output1.data(),
                                      top_ids.data(), err)) << err;

    float out_l2 = l2_norm(output1.data(), n_embd);

    // Output should differ from input (MoE applied)
    float diff = 0.f;
    for (int64_t i = 0; i < n_embd; ++i)
        diff += (output1[i]-input[i])*(output1[i]-input[i]);
    EXPECT_GT(std::sqrt(diff), 1e-6f) << "output identical to input";

    // L2 norm should be finite and positive
    EXPECT_TRUE(std::isfinite(out_l2));
    EXPECT_GT(out_l2, 0.f);

    // Second call: determinism
    ASSERT_TRUE(gdn_layer_forward_cpu(w, input.data(), output2.data(),
                                      nullptr, err)) << err;
    for (int64_t i = 0; i < n_embd; ++i)
        EXPECT_FLOAT_EQ(output1[i], output2[i]) << "non-deterministic at i=" << i;

    // Print key numbers
    std::cout << "  output L2 norm = " << out_l2 << "\n";
    std::cout << "  top-" << w.k_top << " expert IDs: ";
    for (int i = 0; i < w.k_top; ++i) std::cout << top_ids[i] << " ";
    std::cout << "\n";
    std::cout << "  first 4 output values: "
              << output1[0] << " " << output1[1] << " "
              << output1[2] << " " << output1[3] << "\n";
}
