// tests/test_qwen_layers.cpp — TDD: Qwen GDN + QSA 层集成测试
#include <gtest/gtest.h>
#include "strata2/core/layer_interface.hpp"
#include "strata2/core/geometry.hpp"
#include <vector>
#include <cmath>
#include <cstring>
#include <cmath>

using namespace strata2::core;

// 小尺寸 Qwen 兼容几何（用于快速测试）
static ModelGeometry small_qwen_geometry() {
    ModelGeometry g;
    g.n_embd        = 64;
    g.n_layers      = 4;
    g.qsa_interval  = 4;
    g.n_expert      = 16;
    g.n_expert_used = 2;
    g.n_ff          = 32;
    g.n_ff_shexp    = 32;
    g.n_head        = 4;
    g.n_head_kv     = 1;
    g.head_dim      = 16;
    g.n_rot         = 8;
    g.ssm_state_size    = 8;
    g.ssm_k_heads       = 4;
    g.ssm_v_heads       = 8;
    g.ssm_d_conv        = 4;
    g.ssm_conv_channels = 2 * 8 * 4 + 8 * 8;  // 128
    g.ssm_value_dim     = 8 * 8;               // 64
    g.hc    = 2;
    g.hc_lr = 16;
    g.idx_q_heads = 1;
    g.idx_key_dim = 8;
    g.idx_top_k   = 32;
    return g;
}

class QwenLayerTest : public ::testing::Test {
protected:
    void SetUp() override {
        g = small_qwen_geometry();
        std::string err;
        ASSERT_TRUE(g.validate(err)) << "geometry invalid: " << err;
    }
    ModelGeometry g;
};

// ----- GDN layer -----
TEST_F(QwenLayerTest, GdnLayerRegistered) {
    EXPECT_TRUE(LayerRegistry::instance().has("qwen_gdn"));
}

TEST_F(QwenLayerTest, GdnLayerCreate) {
    auto layer = LayerRegistry::instance().create("qwen_gdn", g);
    ASSERT_NE(layer, nullptr);
    EXPECT_STREQ(layer->type_name(), "qwen_gdn");
}

TEST_F(QwenLayerTest, GdnStateBytesNonZero) {
    auto layer = LayerRegistry::instance().create("qwen_gdn", g);
    ASSERT_NE(layer, nullptr);
    uint64_t sb = layer->state_bytes(g, 1024);
    EXPECT_GT(sb, 0u);
}

TEST_F(QwenLayerTest, GdnInitAndZeroState) {
    auto layer = LayerRegistry::instance().create("qwen_gdn", g);
    ASSERT_NE(layer, nullptr);
    uint64_t sb = layer->state_bytes(g, 1024);
    std::vector<uint8_t> state_buf(sb, 0xAB);
    std::string err;
    EXPECT_TRUE(layer->init_state(g, 1024, state_buf.data(), nullptr, err)) << err;
    // zero_state should not crash
    layer->zero_state(state_buf.data(), g, nullptr);
}

TEST_F(QwenLayerTest, GdnForwardShapePassthrough) {
    auto layer = LayerRegistry::instance().create("qwen_gdn", g);
    ASSERT_NE(layer, nullptr);

    std::vector<float> in(g.n_embd, 1.0f);
    std::vector<float> out(g.n_embd, 0.0f);

    LayerContext ctx;
    ctx.geometry   = &g;
    ctx.layer_idx  = 0;
    ctx.batch_size = 1;

    std::string err;
    EXPECT_TRUE(layer->forward(ctx, in.data(), out.data(), err)) << err;
    // stub: output must be finite
    for (int i = 0; i < g.n_embd; ++i)
        EXPECT_TRUE(std::isfinite(out[i])) << "output[" << i << "] is not finite";
}

TEST_F(QwenLayerTest, GdnForwardBatch) {
    auto layer = LayerRegistry::instance().create("qwen_gdn", g);
    ASSERT_NE(layer, nullptr);
    const int batch = 4;
    std::vector<float> in(g.n_embd * batch, 0.5f);
    std::vector<float> out(g.n_embd * batch, 0.0f);

    LayerContext ctx;
    ctx.geometry   = &g;
    ctx.layer_idx  = 0;
    ctx.batch_size = batch;

    std::string err;
    EXPECT_TRUE(layer->forward(ctx, in.data(), out.data(), err)) << err;
}

// ----- QSA layer -----
TEST_F(QwenLayerTest, QsaLayerRegistered) {
    EXPECT_TRUE(LayerRegistry::instance().has("qwen_qsa"));
}

TEST_F(QwenLayerTest, QsaLayerCreate) {
    auto layer = LayerRegistry::instance().create("qwen_qsa", g);
    ASSERT_NE(layer, nullptr);
    EXPECT_STREQ(layer->type_name(), "qwen_qsa");
}

TEST_F(QwenLayerTest, QsaStateBytesScalesWithTokens) {
    auto layer = LayerRegistry::instance().create("qwen_qsa", g);
    ASSERT_NE(layer, nullptr);
    uint64_t sb1 = layer->state_bytes(g, 512);
    uint64_t sb2 = layer->state_bytes(g, 2048);
    EXPECT_GT(sb2, sb1);
}

TEST_F(QwenLayerTest, QsaForwardShapePassthrough) {
    auto layer = LayerRegistry::instance().create("qwen_qsa", g);
    ASSERT_NE(layer, nullptr);
    std::vector<float> in(g.n_embd, 2.0f);
    std::vector<float> out(g.n_embd, 0.0f);

    LayerContext ctx;
    ctx.geometry   = &g;
    ctx.layer_idx  = 3;   // qsa_interval-1 → QSA layer
    ctx.batch_size = 1;

    std::string err;
    EXPECT_TRUE(layer->forward(ctx, in.data(), out.data(), err)) << err;
    for (int i = 0; i < g.n_embd; ++i)
        EXPECT_TRUE(std::isfinite(out[i]));
}

// ----- 48-layer Qwen3.8-Flash-Next 配置 -----
TEST(QwenFullGeometryTest, FlashNextLayerSequence) {
    ModelGeometry g;  // defaults = Flash-Next
    std::string err;
    ASSERT_TRUE(g.validate(err)) << err;

    // 验证层序列：0,1,2 是 GDN，3 是 QSA，依此类推
    int gdn_count = 0, qsa_count = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (g.is_qsa_layer(l)) qsa_count++;
        else gdn_count++;
    }
    EXPECT_EQ(gdn_count, g.n_gdn_layers());
    EXPECT_EQ(qsa_count, g.n_qsa_layers());
    EXPECT_EQ(gdn_count + qsa_count, (int)g.n_layers);
}

TEST(QwenFullGeometryTest, Qwen36Style) {
    ModelGeometry g;
    g.n_expert      = 256;
    g.n_expert_used = 8;
    g.idx_q_heads   = 0;
    g.hc            = 0;
    g.hc_lr         = 0;
    std::string err;
    ASSERT_TRUE(g.validate(err)) << err;

    // 仍然可以创建 GDN 和 QSA 层（架构复用）
    auto gdn = LayerRegistry::instance().create("qwen_gdn", g);
    auto qsa = LayerRegistry::instance().create("qwen_qsa", g);
    EXPECT_NE(gdn, nullptr);
    EXPECT_NE(qsa, nullptr);
}
