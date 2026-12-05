// tests/test_layer_interface.cpp — TDD: LayerRegistry + ILayer
#include <gtest/gtest.h>
#include "strata2/core/layer_interface.hpp"

using namespace strata2::core;

// ----- 测试用 stub 层 -----
class StubLayer : public ILayer {
public:
    explicit StubLayer(const ModelGeometry& g) : g_(g) {}
    const char* type_name() const override { return "stub"; }

    bool forward(const LayerContext& ctx,
                 const float* input, float* output,
                 std::string& /*err*/) override {
        for (int64_t i = 0; i < g_.n_embd * ctx.batch_size; ++i)
            output[i] = input[i] * 2.0f;  // detectable transform
        return true;
    }

    uint64_t state_bytes(const ModelGeometry& /*g*/,
                         int64_t /*max*/) const override { return 0; }
    bool init_state(const ModelGeometry&, int64_t, void*, void*,
                    std::string&) override { return true; }
    void zero_state(void*, const ModelGeometry&, void*) override {}
    void release_state(void*) override {}
    uint64_t scratch_bytes(const ModelGeometry&) const override { return 0; }
private:
    ModelGeometry g_;
};

TEST(LayerRegistryTest, RegisterAndCreate) {
    LayerRegistry::instance().register_layer("stub_test",
        [](const ModelGeometry& g) {
            return std::make_unique<StubLayer>(g);
        });

    ModelGeometry g;
    auto layer = LayerRegistry::instance().create("stub_test", g);
    ASSERT_NE(layer, nullptr);
    EXPECT_STREQ(layer->type_name(), "stub");
}

TEST(LayerRegistryTest, UnknownTypeReturnsNull) {
    ModelGeometry g;
    auto layer = LayerRegistry::instance().create("does_not_exist_xyz", g);
    EXPECT_EQ(layer, nullptr);
}

TEST(LayerRegistryTest, HasType) {
    LayerRegistry::instance().register_layer("has_type_test",
        [](const ModelGeometry& g) {
            return std::make_unique<StubLayer>(g);
        });
    EXPECT_TRUE(LayerRegistry::instance().has("has_type_test"));
    EXPECT_FALSE(LayerRegistry::instance().has("no_such_layer_abc"));
}

TEST(LayerRegistryTest, QwenGdnRegistered) {
    // qwen_gdn is registered by qwen_gdn_layer.cpp static init
    EXPECT_TRUE(LayerRegistry::instance().has("qwen_gdn"));
}

TEST(LayerRegistryTest, QwenQsaRegistered) {
    EXPECT_TRUE(LayerRegistry::instance().has("qwen_qsa"));
}

TEST(LayerInterfaceTest, ForwardPassthrough) {
    ModelGeometry g;
    g.n_embd = 16;  // small for test
    // re-derive dependent fields
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads
                         + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim     = g.ssm_state_size * g.ssm_v_heads;

    LayerRegistry::instance().register_layer("passthrough_test",
        [](const ModelGeometry& g) {
            return std::make_unique<StubLayer>(g);
        });

    auto layer = LayerRegistry::instance().create("passthrough_test", g);
    ASSERT_NE(layer, nullptr);

    std::vector<float> in(16, 1.0f);
    std::vector<float> out(16, 0.0f);
    LayerContext ctx;
    ctx.geometry  = &g;
    ctx.layer_idx = 0;
    ctx.batch_size = 1;

    std::string err;
    bool ok = layer->forward(ctx, in.data(), out.data(), err);
    EXPECT_TRUE(ok) << err;
    for (int i = 0; i < 16; ++i)
        EXPECT_FLOAT_EQ(out[i], 2.0f);  // stub doubles input
}
