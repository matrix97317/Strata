// layers/strata_bridge/strata_bridge_layer.cpp
// Stub bridge layer - passthrough until full Strata bridge is wired.
#include "strata2/layers/strata_bridge_layer.hpp"
#include <cuda_runtime.h>
#include <cstring>

namespace strata2::layers::bridge {

using namespace strata2::core;

// GeometryAdapter stubs
strata::core::ModelGeometry* GeometryAdapter::to_strata(const ModelGeometry&) {
    return nullptr;
}
void GeometryAdapter::free(strata::core::ModelGeometry* /*sg*/) {
}

// StrataBridgedGdnLayer
StrataBridgedGdnLayer::StrataBridgedGdnLayer(const ModelGeometry& g)
    : geometry_(g) {}

StrataBridgedGdnLayer::~StrataBridgedGdnLayer() {}

uint64_t StrataBridgedGdnLayer::state_bytes(const ModelGeometry& g, int64_t) const {
    return (uint64_t)(g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size
                    + g.ssm_conv_channels * (g.ssm_d_conv - 1)) * sizeof(float);
}

bool StrataBridgedGdnLayer::init_state(const ModelGeometry& g, int64_t,
                                       void* buf, void* stream, std::string&) {
    cudaMemsetAsync(buf, 0, state_bytes(g, 0), (cudaStream_t)stream);
    return true;
}

void StrataBridgedGdnLayer::zero_state(void* buf, const ModelGeometry& g, void* stream) {
    cudaMemsetAsync(buf, 0, state_bytes(g, 0), (cudaStream_t)stream);
}

void StrataBridgedGdnLayer::release_state(void*) {}

uint64_t StrataBridgedGdnLayer::scratch_bytes(const ModelGeometry& g) const {
    return (uint64_t)(g.n_embd * 10) * sizeof(float);
}

bool StrataBridgedGdnLayer::forward(const LayerContext& ctx,
                                    const float* input, float* output,
                                    std::string&) {
    cudaMemcpyAsync(output, input, (size_t)geometry_.n_embd * sizeof(float),
                    cudaMemcpyDeviceToDevice, (cudaStream_t)ctx.stream);
    return true;
}

// StrataBridgedQsaLayer
StrataBridgedQsaLayer::StrataBridgedQsaLayer(const ModelGeometry& g)
    : geometry_(g) {}

StrataBridgedQsaLayer::~StrataBridgedQsaLayer() {}

uint64_t StrataBridgedQsaLayer::state_bytes(const ModelGeometry& g,
                                            int64_t max_tokens) const {
    return (uint64_t)(2 * g.n_head_kv * max_tokens * g.head_dim) * sizeof(float);
}

bool StrataBridgedQsaLayer::init_state(const ModelGeometry& g, int64_t max_tokens,
                                       void* buf, void* stream, std::string&) {
    cudaMemsetAsync(buf, 0, state_bytes(g, max_tokens), (cudaStream_t)stream);
    return true;
}

void StrataBridgedQsaLayer::zero_state(void* buf, const ModelGeometry& g,
                                       void* stream) {
    cudaMemsetAsync(buf, 0, state_bytes(g, 2048), (cudaStream_t)stream);
}

void StrataBridgedQsaLayer::release_state(void*) {}

uint64_t StrataBridgedQsaLayer::scratch_bytes(const ModelGeometry& g) const {
    return (uint64_t)(g.n_embd * 10) * sizeof(float);
}

bool StrataBridgedQsaLayer::forward(const LayerContext& ctx,
                                    const float* input, float* output,
                                    std::string&) {
    cudaMemcpyAsync(output, input, (size_t)geometry_.n_embd * sizeof(float),
                    cudaMemcpyDeviceToDevice, (cudaStream_t)ctx.stream);
    return true;
}

} // namespace strata2::layers::bridge
