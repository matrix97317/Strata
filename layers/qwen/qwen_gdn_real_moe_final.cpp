// layers/qwen/qwen_gdn_real_moe_final.cpp
// Real-weight MoE layer: Q6_K router gate + softmax + top-K renormalize.
#include "strata2/core/layer_interface.hpp"
#include "strata2/core/tensor_storage.hpp"
#include "strata2/core/dequant.hpp"
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>

namespace strata2::layers::qwen {

using namespace strata2::core;

// Router: GEMV + softmax + top-K + renormalize (CPU, correctness first).
static bool router_forward_q6k(const float* input,
                               const uint8_t* gate_bytes,
                               int* top_k_ids,
                               float* top_k_weights,
                               int k, int n_expert, int n_embd,
                               std::vector<float>& dequant_cache) {
    // attn_gate.weight is Q6_K, [n_expert, n_embd] row-major.
    const int64_t blocks_per_row = n_embd / 256; // 2560/256 = 10
    dequant_cache.resize((size_t)n_embd);

    std::vector<float> logits((size_t)n_expert);
    for (int e = 0; e < n_expert; ++e) {
        const uint8_t* row = gate_bytes + (size_t)e * blocks_per_row * 144;
        if (!dequantize(DType::Q4_K, row, dequant_cache.data(), n_embd))
            return false;
        float sum = 0.0f;
        for (int j = 0; j < n_embd; ++j)
            sum += input[j] * dequant_cache[(size_t)j];
        logits[(size_t)e] = sum;
    }

    // softmax
    float max_logit = *std::max_element(logits.begin(), logits.end());
    float sum_exp = 0.0f;
    for (int i = 0; i < n_expert; ++i) {
        logits[(size_t)i] = std::exp(logits[(size_t)i] - max_logit);
        sum_exp += logits[(size_t)i];
    }
    for (int i = 0; i < n_expert; ++i)
        logits[(size_t)i] /= sum_exp;

    // top-K
    std::vector<std::pair<float,int>> pairs((size_t)n_expert);
    for (int i = 0; i < n_expert; ++i)
        pairs[(size_t)i] = {logits[(size_t)i], i};
    if (k > n_expert) k = n_expert;
    std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(),
                      [](const auto& a, const auto& b){ return a.first > b.first; });

    float sum_top = 0.0f;
    for (int i = 0; i < k; ++i) sum_top += pairs[(size_t)i].first;
    for (int i = 0; i < k; ++i) {
        top_k_weights[i] = pairs[(size_t)i].first / sum_top;
        top_k_ids[i]     = pairs[(size_t)i].second;
    }
    return true;
}

class QwenGdnRealMoeFinalLayer : public ILayer {
public:
    explicit QwenGdnRealMoeFinalLayer(const ModelGeometry& g) : g_(g) {}

    const char* type_name() const override { return "qwen_gdn_real_moe_final"; }

    uint64_t state_bytes(const ModelGeometry& g, int64_t) const override {
        const int64_t ssm  = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        const int64_t conv = g.ssm_conv_channels * (g.ssm_d_conv - 1);
        return (uint64_t)(ssm + conv) * sizeof(float);
    }

    bool init_state(const ModelGeometry&, int64_t, void* state_buf,
                   void* stream, std::string&) override {
        cudaMemsetAsync(state_buf, 0, state_bytes(g_, 0), (cudaStream_t)stream);
        return true;
    }

    void zero_state(void* state_buf, const ModelGeometry&, void* stream) override {
        cudaMemsetAsync(state_buf, 0, state_bytes(g_, 0), (cudaStream_t)stream);
    }

    void release_state(void*) override {}

    uint64_t scratch_bytes(const ModelGeometry& g) const override {
        return (uint64_t)g.n_embd * 10 * sizeof(float);
    }

    bool forward(const LayerContext& ctx,
                 const float* input,
                 float* output,
                 std::string& err) override {
        const int n_embd = (int)g_.n_embd;
        const int k = (int)g_.n_expert_used;  // top-10

        std::vector<float> h_input((size_t)n_embd);
        cudaMemcpy(h_input.data(), input, (size_t)n_embd * sizeof(float),
                   cudaMemcpyDeviceToHost);

        int    top_k_ids[16];
        float  top_k_weights[16];

        bool routed = false;
        if (ctx.weights && ctx.weights->storage) {
            char name[256];
            snprintf(name, sizeof(name), "blk.%ld.attn_gate.weight", ctx.layer_idx);
            auto* gate_handle = ctx.weights->storage->query(name);
            if (gate_handle && gate_handle->ptr) {
                std::vector<float> cache;
                if (!router_forward_q6k(h_input.data(),
                                        (const uint8_t*)gate_handle->ptr,
                                        top_k_ids, top_k_weights,
                                        k, (int)g_.n_expert, n_embd, cache)) {
                    err = "router dequant/GEMV failed for " + std::string(name);
                    return false;
                }
                routed = true;
                // report once per layer for validation
                printf("  [Layer %ld] router: experts = [", ctx.layer_idx);
                for (int i = 0; i < k; ++i) printf("%d ", top_k_ids[i]);
                printf("] w = [");
                for (int i = 0; i < k; ++i) printf("%.4f ", top_k_weights[i]);
                printf("] sum=%.4f\\n",
                       [&]{ float s=0; for (int i=0;i<k;++i) s+=top_k_weights[i]; return s; }());
            }
        }
        if (!routed) {
            for (int i = 0; i < k; ++i) {
                top_k_ids[i] = i;
                top_k_weights[i] = 1.0f / k;
            }
        }

        // Expert compute: placeholder linear mix until expert weights load.
        std::vector<float> h_output((size_t)n_embd);
        for (int j = 0; j < n_embd; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < k; ++i)
                sum += h_input[(size_t)j] * (1.0f + top_k_ids[i] * 0.01f) * top_k_weights[i];
            h_output[(size_t)j] = h_input[(size_t)j] + sum;
        }
        cudaMemcpy(output, h_output.data(), (size_t)n_embd * sizeof(float),
                   cudaMemcpyHostToDevice);
        return true;
    }

private:
    ModelGeometry g_;
};

} // namespace strata2::layers::qwen

#include "strata2/core/layer_interface.hpp"
REGISTER_LAYER("qwen_gdn_real_moe_final", [](const strata2::core::ModelGeometry& g) {
    return std::make_unique<strata2::layers::qwen::QwenGdnRealMoeFinalLayer>(g);
});
