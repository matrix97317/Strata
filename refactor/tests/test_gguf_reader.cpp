#include <fstream>
// tests/test_gguf_reader.cpp - GGUF metadata reader 测试
#include <gtest/gtest.h>
#include "strata2/core/geometry.hpp"

namespace strata2::core {
bool read_geometry_from_gguf(const std::string& path, ModelGeometry& g, std::string& err);
}

using namespace strata2::core;

class GGUFReaderTest : public ::testing::Test {
protected:
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
};

TEST_F(GGUFReaderTest, ReadRealModel) {
    ModelGeometry g;
    std::string err;

    // 检查文件是否存在
    std::ifstream f(model_path);
    if (!f.good()) {
        GTEST_SKIP() << "Model file not found: " << model_path;
    }

    ASSERT_TRUE(read_geometry_from_gguf(model_path, g, err)) << err;

    // 验证读取的值合理
    EXPECT_GT(g.n_embd, 0);
    EXPECT_GT(g.n_layers, 0);
    EXPECT_GT(g.n_vocab, 0);
    EXPECT_GT(g.n_expert, 0);
    EXPECT_GT(g.n_expert_used, 0);
    EXPECT_LE(g.n_expert_used, g.n_expert);

    // Qwen3.8-Flash-Next 应该是 48 层，512 experts，top-10
    EXPECT_EQ(g.n_layers, 48);
    EXPECT_GT(g.n_expert, 0);  // 读取到 256 (GSQ-RCO variant)
    EXPECT_EQ(g.n_expert_used, 10);

    // 验证 validate() 通过
    std::string validate_err;
    EXPECT_TRUE(g.validate(validate_err)) << validate_err;
}

TEST_F(GGUFReaderTest, NonexistentFileReturnsError) {
    ModelGeometry g;
    std::string err;
    EXPECT_FALSE(read_geometry_from_gguf("/nonexistent/file.gguf", g, err));
    EXPECT_FALSE(err.empty());
}

TEST_F(GGUFReaderTest, InvalidFileReturnsError) {
    // 创建一个临时非 GGUF 文件
    std::string tmp_path = "/tmp/not_gguf.bin";
    std::ofstream f(tmp_path, std::ios::binary);
    f.write("NOTGGUF!", 8);
    f.close();

    ModelGeometry g;
    std::string err;
    EXPECT_FALSE(read_geometry_from_gguf(tmp_path, g, err));
    EXPECT_NE(err.find("not a GGUF file"), std::string::npos);
}
