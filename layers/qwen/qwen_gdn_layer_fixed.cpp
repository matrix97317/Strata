// 修复版：使用 CUDA 而不是 CPU 循环
#include "strata2/core/layer_interface.hpp"
#include <cuda_runtime.h>

namespace strata2::layers::qwen {

using namespace strata2::core;

class QwenGdnLayer : public ILayer {
public:
    explicit QwenGdnLayer(const ModelGeometry& g) : g_(g) {}

    const char* type_name() const override { return "qwen_gdn"; }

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
        // 修复：使用 cudaMemcpy 而不是 CPU 循环
        const int64_t n = g_.n_embd;
        const int64_t b = ctx.batch_size;
        const size_t bytes = b * n * sizeof(float);
        
        cudaError_t cuda_err = cudaMemcpyAsync(
            output, input, bytes,
            cudaMemcpyDeviceToDevice,
            (cudaStream_t)ctx.stream
        );
        
        if (cuda_err != cudaSuccess) {
            err = std::string("cudaMemcpy failed: ") + cudaGetErrorString(cuda_err);
            return false;
        }
        
        return true;
    }

private:
    ModelGeometry g_;
};

} // namespace strata2::layers::qwen

#include "strata2/core/layer_interface.hpp"
REGISTER_LAYER("qwen_gdn", [](const strata2::core::ModelGeometry& g) {
    return std::make_unique<strata2::layers::qwen::QwenGdnLayer>(g);
});
