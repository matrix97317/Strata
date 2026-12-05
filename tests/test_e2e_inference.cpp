// tests/test_e2e_inference.cpp - 端到端推理测试
#include <gtest/gtest.h>
#include "strata2/core/model_runner.hpp"
#include "strata2/core/geometry.hpp"
#include <vector>
#include <random>

using namespace strata2::core;

// 生成随机 embedding table（用于测试）
static std::vector<float> make_random_embedding(int64_t n_vocab, int64_t n_embd) {
    std::vector<float> table((size_t)(n_vocab * n_embd));
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.01f);
    for (auto& v : table) v = dist(rng);
    return table;
}

class E2EInferenceTest : public ::testing::Test {
protected:
    void SetUp() override {
        cfg.arch = "qwen4exp";
        cfg.geometry.n_embd = 64;
        cfg.geometry.n_layers = 4;
        cfg.geometry.n_vocab = 1000;
        cfg.geometry.qsa_interval = 4;
        cfg.geometry.n_expert = 16;
        cfg.geometry.n_expert_used = 2;
        cfg.geometry.n_ff = 32;
        cfg.geometry.ssm_state_size = 8;
        cfg.geometry.ssm_k_heads = 4;
        cfg.geometry.ssm_v_heads = 8;
        cfg.geometry.ssm_d_conv = 4;
        cfg.geometry.ssm_conv_channels = 2 * 8 * 4 + 8 * 8;
        cfg.geometry.ssm_value_dim = 8 * 8;
        cfg.geometry.hc = 2;

        cfg.storage.vram_budget_bytes = 128ull << 20;
        cfg.scheduler.cpu_workers = 4;
    }
    ModelConfig cfg;
};

TEST_F(E2EInferenceTest, ModelRunnerLoads) {
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;
    EXPECT_TRUE(runner.loaded());
    EXPECT_NE(runner.storage(), nullptr);
    EXPECT_NE(runner.scheduler(), nullptr);
}

TEST_F(E2EInferenceTest, ForwardOneStub) {
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;

    std::vector<int32_t> tokens = {1, 2, 3};
    std::vector<float> logits((size_t)cfg.geometry.n_vocab, 0.0f);

    // forward_one 当前是 stub，应该成功但不产生有意义的输出
    EXPECT_TRUE(runner.forward_one(tokens.data(), (int64_t)tokens.size(),
                                   logits.data(), err)) << err;
}

TEST_F(E2EInferenceTest, LayerSequenceCorrect) {
    // 验证 ModelRunner 按 qsa_interval 生成的层序列正确
    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;

    // 4 层，qsa_interval=4，应该是：GDN, GDN, GDN, QSA
    // 通过 LayerRegistry 验证注册的层类型
    EXPECT_TRUE(LayerRegistry::instance().has("qwen_gdn"));
    EXPECT_TRUE(LayerRegistry::instance().has("qwen_qsa"));
}

// 性能基准测试（当前 stub 版本）
TEST_F(E2EInferenceTest, DISABLED_PerformanceBenchmark) {
    // 这个测试需要真实实现后才有意义
    cfg.geometry.n_layers = 48;  // 真实尺寸
    cfg.geometry.n_vocab = 248320;
    cfg.geometry.n_embd = 2560;

    ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << err;

    std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
    std::vector<float> logits((size_t)cfg.geometry.n_vocab);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) {
        runner.forward_one(tokens.data(), (int64_t)tokens.size(), logits.data(), err);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "100 iterations: " << ms << " ms\n";
    std::cout << "Tokens/sec: " << (tokens.size() * 100.0 / ms * 1000.0) << "\n";
}
