// tests/test_model_runner.cpp — TDD: ModelRunner 端到端集成
#include <gtest/gtest.h>
#include "strata2/core/model_runner.hpp"
#include "strata2/core/geometry.hpp"

using namespace strata2::core;

// 小尺寸配置用于快速测试
static ModelConfig small_config() {
    ModelConfig cfg;
    cfg.arch = "qwen4exp";
    cfg.geometry.n_embd        = 64;
    cfg.geometry.n_layers      = 4;
    cfg.geometry.qsa_interval  = 4;
    cfg.geometry.n_expert      = 16;
    cfg.geometry.n_expert_used = 2;
    cfg.geometry.n_ff          = 32;
    cfg.geometry.n_ff_shexp    = 32;
    cfg.geometry.n_head        = 4;
    cfg.geometry.n_head_kv     = 1;
    cfg.geometry.head_dim      = 16;
    cfg.geometry.ssm_state_size    = 8;
    cfg.geometry.ssm_k_heads       = 4;
    cfg.geometry.ssm_v_heads       = 8;
    cfg.geometry.ssm_d_conv        = 4;
    cfg.geometry.ssm_conv_channels = 2 * 8 * 4 + 8 * 8;
    cfg.geometry.ssm_value_dim     = 8 * 8;
    cfg.geometry.hc        = 2;
    cfg.geometry.hc_lr     = 16;
    cfg.geometry.idx_q_heads = 1;
    cfg.geometry.idx_key_dim = 8;
    cfg.geometry.idx_top_k   = 32;

    cfg.storage.vram_budget_bytes   = 128ull << 20;  // 128 MiB
    cfg.storage.pinned_budget_bytes = 64ull << 20;
    cfg.scheduler.cpu_workers = 4;
    cfg.scheduler.pcie_fraction = 0.3f;
    cfg.max_tokens  = 2048;
    cfg.batch_size  = 1;
    return cfg;
}

class ModelRunnerTest : public ::testing::Test {
protected:
    void SetUp() override {
        cfg = small_config();
    }
    ModelConfig cfg;
};

TEST_F(ModelRunnerTest, ConstructAndLoad) {
    ModelRunner runner(cfg);
    EXPECT_FALSE(runner.loaded());
    std::string err;
    EXPECT_TRUE(runner.load(err)) << err;
    EXPECT_TRUE(runner.loaded());
}

TEST_F(ModelRunnerTest, UnloadAfterLoad) {
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;
    runner.unload();
    EXPECT_FALSE(runner.loaded());
}

TEST_F(ModelRunnerTest, GeometryAccessible) {
    ModelRunner runner(cfg);
    const auto& g = runner.geometry();
    EXPECT_EQ(g.n_embd, 64);
    EXPECT_EQ(g.n_layers, 4);
}

TEST_F(ModelRunnerTest, StorageCreated) {
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;
    EXPECT_NE(runner.storage(), nullptr);
}

TEST_F(ModelRunnerTest, SchedulerCreated) {
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;
    EXPECT_NE(runner.scheduler(), nullptr);
}

TEST_F(ModelRunnerTest, LayersCreatedFromGeometry) {
    // cfg 没有显式 layer_types，应按 qsa_interval 自动生成
    // 4 层，qsa_interval=4，layer 3 是 QSA，0,1,2 是 GDN
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;
    EXPECT_TRUE(runner.loaded());
}

TEST_F(ModelRunnerTest, ForwardOneStubSucceeds) {
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;

    int32_t token = 1234;
    std::vector<float> logits(cfg.geometry.n_vocab, 0.0f);
    // forward_one 当前是 stub，应返回 true
    EXPECT_TRUE(runner.forward_one(&token, 1, logits.data(), err)) << err;
}

TEST_F(ModelRunnerTest, InvalidGeometryRejected) {
    cfg.geometry.n_embd = 0;  // 非法
    ModelRunner runner(cfg);
    std::string err;
    EXPECT_FALSE(runner.load(err));
    EXPECT_FALSE(err.empty());
}
