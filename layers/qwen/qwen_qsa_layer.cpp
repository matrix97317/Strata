// layers/qwen/qwen_qsa_layer.cpp
#include <cuda_runtime.h>
// Qwen QSA (Query-State Attention) 全注意力层 — ILayer stub
#include "strata2/core/layer_interface.hpp"
#include <cstring>
#include <cmath>

namespace strata2::layers::qwen {

using namespace strata2::core;

struct QsaState {
    float*  kv_cache  = nullptr;  // [max_tokens, n_head_kv*2, head_dim]
    int64_t filled    = 0;
    int64_t max_tokens = 0;
    int64_t kv_stride = 0;
};

class QwenQsaLayer : public ILayer {
public:
    explicit QwenQsaLayer(const ModelGeometry& g) : g_(g) {}

    const char* type_name() const override { return "qwen_qsa"; }

    uint64_t state_bytes(const ModelGeometry& g, int64_t max_tokens) const override {
        const int64_t kv_floats = max_tokens * g.n_head_kv * 2 * g.head_dim;
        return sizeof(QsaState) + (uint64_t)kv_floats * sizeof(float);
    }

    bool init_state(const ModelGeometry& g, int64_t max_tokens,
                    void* state_buf, void* /*stream*/,
                    std::string& /*err*/) override {
        const int64_t kv_stride = g.n_head_kv * 2 * g.head_dim;
        const int64_t kv_floats = max_tokens * kv_stride;
        auto* s = reinterpret_cast<QsaState*>(state_buf);
        s->kv_cache  = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(state_buf) + sizeof(QsaState));
        s->filled     = 0;
        s->max_tokens = max_tokens;
        s->kv_stride  = kv_stride;
        memset(s->kv_cache, 0, (size_t)kv_floats * sizeof(float));
        return true;
    }

    void zero_state(void* state_buf, const ModelGeometry& /*g*/,
                    void* /*stream*/) override {
        auto* s = reinterpret_cast<QsaState*>(state_buf);
        s->filled = 0;
        if (s->kv_cache)
            memset(s->kv_cache, 0,
                   (size_t)(s->max_tokens * s->kv_stride) * sizeof(float));
    }

    void release_state(void* /*state_buf*/) override {}

    uint64_t scratch_bytes(const ModelGeometry& g) const override {
        // Q projection + softmax scores
        return (uint64_t)(g.n_head * g.head_dim * 2 + g.n_head * g.idx_top_k)
               * sizeof(float);
    }

    // Stub: identity passthrough for TDD
    bool forward(const LayerContext& ctx,
                 const float* input,
                 float* output,
                 std::string& /*err*/) override {
        const int64_t n = g_.n_embd;
        const int64_t b = ctx.batch_size;
        cudaMemcpyAsync(output, input, b * n * sizeof(float), cudaMemcpyDeviceToDevice, (cudaStream_t)ctx.stream);
        return true;
    }

private:
    ModelGeometry g_;
};

} // namespace strata2::layers::qwen

#include "strata2/core/layer_interface.hpp"
namespace {
REGISTER_LAYER("qwen_qsa", [](const strata2::core::ModelGeometry& g) {
    return std::make_unique<strata2::layers::qwen::QwenQsaLayer>(g);
});
}
