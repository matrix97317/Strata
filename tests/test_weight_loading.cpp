// tests/test_weight_loading.cpp - 权重加载测试
#include <gtest/gtest.h>
#include "strata2/core/weight_loader.hpp"
#include "strata2/core/tensor_storage.hpp"
#include "strata2/core/geometry.hpp"
#include <fstream>

using namespace strata2::core;

class WeightLoadingTest : public ::testing::Test {
protected:
    void SetUp() override {
        model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

        // 检查文件是否存在
        std::ifstream f(model_path);
        if (!f.good()) {
            GTEST_SKIP() << "Model file not found: " << model_path;
        }

        // 创建 storage
        StorageConfig cfg;
        cfg.vram_budget_bytes = 20ull << 30;  // 20 GB
        cfg.pinned_budget_bytes = 50ull << 30; // 35 GB
        storage = make_tensor_storage(cfg);

        // 读取 geometry
        read_geometry_from_gguf(model_path, geom, err_msg);
    }

    std::string model_path;
    std::unique_ptr<ITensorStorage> storage;
    ModelGeometry geom;
    std::string err_msg;
};

TEST_F(WeightLoadingTest, LoadWeightsFromGGUF) {
    std::string err;
    ASSERT_TRUE(load_weights_from_gguf(model_path, storage.get(), geom, err)) << err;

    // 验证一些关键权重已加载
    // embedding weight: [n_vocab, n_embd]
    const auto* emb = storage->query("token_embd.weight");
    EXPECT_NE(emb, nullptr) << "Embedding weight not found";
    if (emb) {
        EXPECT_GT(emb->bytes, 0u);
        EXPECT_NE(emb->ptr, nullptr);
    }
}

TEST_F(WeightLoadingTest, StorageAllocationReasonable) {
    std::string err;
    ASSERT_TRUE(load_weights_from_gguf(model_path, storage.get(), geom, err)) << err;

    // 检查内存分配是否合理
    uint64_t vram_bytes = storage->bytes_at(TensorLocation::VRAM);
    uint64_t pinned_bytes = storage->bytes_at(TensorLocation::PinnedRAM);
    uint64_t paged_bytes = storage->bytes_at(TensorLocation::PagedRAM);

    // VRAM 应该有一些权重（至少 embedding）
    EXPECT_GT(vram_bytes, 0u);

    // 总内存使用应该合理（不超过模型大小）
    uint64_t total_bytes = vram_bytes + pinned_bytes + paged_bytes;
    EXPECT_LT(total_bytes, 60ull << 30); // 应该 < 60 GB（模型是 55GB）

    std::cout << "Memory usage:\n";
    std::cout << "  VRAM:   " << (vram_bytes >> 30) << " GB\n";
    std::cout << "  Pinned: " << (pinned_bytes >> 30) << " GB\n";
    std::cout << "  Paged:  " << (paged_bytes >> 30) << " GB\n";
    std::cout << "  Total:  " << (total_bytes >> 30) << " GB\n";
}

TEST_F(WeightLoadingTest, TensorCountReasonable) {
    std::string err;
    ASSERT_TRUE(load_weights_from_gguf(model_path, storage.get(), geom, err)) << err;

    // 检查加载的 tensor 数量
    size_t vram_count = storage->count_at(TensorLocation::VRAM);
    size_t pinned_count = storage->count_at(TensorLocation::PinnedRAM);
    size_t paged_count = storage->count_at(TensorLocation::PagedRAM);
    size_t total_count = vram_count + pinned_count + paged_count;

    // Qwen3.8-Flash-Next 应该有很多 tensors（48 layers × 多个权重）
    EXPECT_GT(total_count, 100u);
    EXPECT_LT(total_count, 2000u); // 不应该超过 2000 个

    std::cout << "Tensor counts:\n";
    std::cout << "  VRAM:   " << vram_count << "\n";
    std::cout << "  Pinned: " << pinned_count << "\n";
    std::cout << "  Paged:  " << paged_count << "\n";
    std::cout << "  Total:  " << total_count << "\n";
}

TEST_F(WeightLoadingTest, DISABLED_LoadBothShards) {
    // 这个测试需要支持 split shards 的完整实现
    // 当前只加载第一个 shard，第二个 shard 需要单独处理

    std::string shard1 = model_path;
    std::string shard2 = shard1;
    shard2.replace(shard2.find("00001"), 5, "00002");

    std::string err;
    ASSERT_TRUE(load_weights_from_gguf(shard1, storage.get(), geom, err)) << err;

    // TODO: 实现 split shard 支持，加载第二个 shard 的权重
    // load_weights_from_gguf(shard2, storage.get(), geom, err);
}
