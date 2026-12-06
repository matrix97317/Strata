// layers/strata_bridge/strata_bridge_layer.hpp - 桥接层接口（修复版）
#pragma once
#include "strata2/core/layer_interface.hpp"

// 前向声明
namespace strata::core {
    class WeightTable;
    struct ModelGeometry;
}

namespace strata2::layers::bridge {

using namespace strata2::core;

// 适配器：把我们的 ModelGeometry 转换为原始 Strata 的
class GeometryAdapter {
public:
    static strata::core::ModelGeometry* to_strata(const ModelGeometry& g);
    static void free(strata::core::ModelGeometry* sg);
};

// 桥接 GDN 层：调用原始 Strata 的 gdn_layer()
class StrataBridgedGdnLayer : public ILayer {
public:
    explicit StrataBridgedGdnLayer(const ModelGeometry& g);
    ~StrataBridgedGdnLayer() override;

    const char* type_name() const override { return "strata_bridged_gdn"; }

    uint64_t state_bytes(const ModelGeometry& g, int64_t max_tokens) const override;
    bool init_state(const ModelGeometry& g, int64_t max_tokens,
                   void* state_buf, void* stream, std::string& err) override;
    void zero_state(void* state_buf, const ModelGeometry& g, void* stream) override;
    void release_state(void* state_buf) override;
    uint64_t scratch_bytes(const ModelGeometry& g) const override;

    bool forward(const LayerContext& ctx,
                const float* input,
                float* output,
                std::string& err) override;

private:
    ModelGeometry geometry_;
};

// 桥接 QSA 层：调用原始 Strata 的 qsa_layer()
class StrataBridgedQsaLayer : public ILayer {
public:
    explicit StrataBridgedQsaLayer(const ModelGeometry& g);
    ~StrataBridgedQsaLayer() override;

    const char* type_name() const override { return "strata_bridged_qsa"; }

    uint64_t state_bytes(const ModelGeometry& g, int64_t max_tokens) const override;
    bool init_state(const ModelGeometry& g, int64_t max_tokens,
                   void* state_buf, void* stream, std::string& err) override;
    void zero_state(void* state_buf, const ModelGeometry& g, void* stream) override;
    void release_state(void* state_buf) override;
    uint64_t scratch_bytes(const ModelGeometry& g) const override;

    bool forward(const LayerContext& ctx,
                const float* input,
                float* output,
                std::string& err) override;

private:
    ModelGeometry geometry_;
};

} // namespace strata2::layers::bridge
