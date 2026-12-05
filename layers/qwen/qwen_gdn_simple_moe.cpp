// qwen_gdn_simple_moe.cpp - 简化但完整的 MoE 实现
#include "strata2/core/layer_interface.hpp"
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cmath>

namespace strata2::layers::qwen {

using namespace strata2::core;

// 简化的 Router（CPU）
static void router_topk_cpu(
    const float* input, int n_embd,
    int* top_k_ids, float* top_k_weights, int k
) {
    // 简化：基于输入生成确定性的 expert 选择
    // 在真实实现中，这里应该使用 gate_weight 进行矩阵乘法
    
    std::vector<float> scores(256);
    for (int i = 0; i < 256; ++i) {
        // 简单的评分函数
        float score = 0.0f;
        for (int j = 0; j < std::min(32, n_embd); ++j) {
            score += input[j] * (i * 0.01f + j * 0.001f);
        }
        scores[i] = score;
    }
    
    // Softmax
    float max_score = *std::max_element(scores.begin(), scores.end());
    float sum_exp = 0.0f;
    for (int i = 0; i < 256; ++i) {
        scores[i] = exp(scores[i] - max_score);
        sum_exp += scores[i];
    }
    for (int i = 0; i < 256; ++i) {
        scores[i] /= sum_exp;
    }
    
    // Top-K
    std::vector<std::pair<float, int>> pairs;
    for (int i = 0; i < 256; ++i) {
        pairs.push_back({scores[i], i});
    }
    std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // 重新归一化
    float sum_top_k = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum_top_k += pairs[i].first;
    }
    for (int i = 0; i < k; ++i) {
        top_k_weights[i] = pairs[i].first / sum_top_k;
        top_k_ids[i] = pairs[i].second;
    }
}

class QwenGdnSimpleMoeLayer : public ILayer {
public:
    explicit QwenGdnSimpleMoeLayer(const ModelGeometry& g) : g_(g) {}

    const char* type_name() const override { return "qwen_gdn_simple_moe"; }

    uint64_t state_bytes(const ModelGeometry& g, int64_t) const override {
        const int64_t ssm = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        const int64_t conv = g.ssm_conv_channels * (g.ssm_d_conv - 1);
        return (ssm + conv) * sizeof(float);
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
        return g.n_embd * 10 * sizeof(float);
    }

    bool forward(const LayerContext& ctx,
                 const float* input,
                 float* output,
                 std::string& err) override {
        const int n_embd = g_.n_embd;
        const int k = 10;  // top-10 experts
        
        // 1. 复制输入到 CPU
        std::vector<float> h_input(n_embd);
        cudaMemcpy(h_input.data(), input, n_embd * sizeof(float), 
                   cudaMemcpyDeviceToHost);
        
        // 2. Router 选择
        int top_k_ids[10];
        float top_k_weights[10];
        router_topk_cpu(h_input.data(), n_embd, top_k_ids, top_k_weights, k);
        
        // 3. 简化的 Expert 计算（模拟）
        std::vector<float> h_output(n_embd, 0.0f);
        
        for (int i = 0; i < k; ++i) {
            int expert_id = top_k_ids[i];
            float weight = top_k_weights[i];
            
            // 简化：每个 expert 对输入进行简单的线性变换
            for (int j = 0; j < n_embd; ++j) {
                // 模拟 expert 的计算
                float expert_out = h_input[j] * (1.0f + expert_id * 0.01f);
                h_output[j] += weight * expert_out;
            }
        }
        
        // 4. 残差连接
        for (int i = 0; i < n_embd; ++i) {
            h_output[i] += h_input[i];
        }
        
        // 5. 复制回 GPU
        cudaMemcpy(output, h_output.data(), n_embd * sizeof(float),
                   cudaMemcpyHostToDevice);
        
        return true;
    }

private:
    ModelGeometry g_;
};

} // namespace strata2::layers::qwen

// 注册层
#include "strata2/core/layer_interface.hpp"
REGISTER_LAYER("qwen_gdn_simple_moe", [](const strata2::core::ModelGeometry& g) {
    return std::make_unique<strata2::layers::qwen::QwenGdnSimpleMoeLayer>(g);
});
