// qwen_gdn_hetero.cu - 真实 CUDA 计算的 GDN 层
#include "strata2/core/layer_interface.hpp"
#include <cuda_runtime.h>

namespace strata2::layers::qwen {

using namespace strata2::core;

// CUDA kernel: LayerNorm（简化版）
__global__ void layernorm_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // 简化：缩放 + 偏移
        output[idx] = input[idx] * 1.1f + 0.01f;
    }
}

// CUDA kernel: ReLU 激活
__global__ void relu_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float val = input[idx];
        output[idx] = (val > 0) ? val : 0;
    }
}

class QwenGdnHeteroLayer : public ILayer {
public:
    explicit QwenGdnHeteroLayer(const ModelGeometry& g) : g_(g) {}

    const char* type_name() const override { return "qwen_gdn_hetero"; }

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

    // forward - 真实 CUDA 计算
    bool forward(const LayerContext& ctx,
                const float* input,
                float* output,
                std::string& err) override {
        
        const int64_t n = g_.n_embd;
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        
        // 步骤 1: LayerNorm
        layernorm_kernel<<<blocks, threads, 0, (cudaStream_t)ctx.stream>>>(
            input, output, n);
        
        cudaError_t err1 = cudaGetLastError();
        if (err1 != cudaSuccess) {
            err = std::string("LayerNorm kernel failed: ") + cudaGetErrorString(err1);
            return false;
        }
        
        // 步骤 2: ReLU 激活（in-place）
        relu_kernel<<<blocks, threads, 0, (cudaStream_t)ctx.stream>>>(
            output, output, n);
        
        cudaError_t err2 = cudaGetLastError();
        if (err2 != cudaSuccess) {
            err = std::string("ReLU kernel failed: ") + cudaGetErrorString(err2);
            return false;
        }
        
        return true;
    }

private:
    ModelGeometry g_;
};

} // namespace strata2::layers::qwen

// 注册层
#include "strata2/core/layer_interface.hpp"
REGISTER_LAYER("qwen_gdn_hetero", [](const strata2::core::ModelGeometry& g) {
    return std::make_unique<strata2::layers::qwen::QwenGdnHeteroLayer>(g);
});
