// tests/test_weight_parsing.cpp - 测试 GGUF 解析（不加载数据）
#include <gtest/gtest.h>
#include "strata2/core/geometry.hpp"
#include <fstream>
#include <cstring>

using namespace strata2::core;

// 复制 weight_loader.cpp 中的结构（仅用于测试）
enum class GGMLType : uint32_t {
    F32  = 0, F16  = 1, Q4_0 = 2, Q4_1 = 3,
    Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
    Q6_K = 14, Q8_K = 15, IQ1_M = 28,
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims;
    uint64_t dims[4];
    GGMLType type;
    uint64_t offset;
};

static bool read_string(std::ifstream& f, std::string& out) {
    uint64_t len;
    if (!f.read(reinterpret_cast<char*>(&len), 8)) return false;
    if (len > (1ull << 24)) return false;
    out.resize((size_t)len);
    if (len > 0 && !f.read(&out[0], (std::streamsize)len)) return false;
    return true;
}

static bool skip_metadata_value(std::ifstream& f) {
    uint32_t type;
    if (!f.read(reinterpret_cast<char*>(&type), 4)) return false;

    switch (type) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3: f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s; return read_string(f, s); }
        case 9: {
            uint32_t arr_type; uint64_t arr_len;
            if (!f.read(reinterpret_cast<char*>(&arr_type), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&arr_len), 8)) return false;
            if (arr_type == 8) {
                for (uint64_t i = 0; i < arr_len; ++i) {
                    std::string s;
                    if (!read_string(f, s)) return false;
                }
            } else {
                size_t elem_sz = (arr_type <= 1) ? 1 : (arr_type <= 3) ? 2 :
                                 (arr_type <= 6) ? 4 : 8;
                f.seekg((std::streamoff)(elem_sz * arr_len), std::ios::cur);
            }
            return true;
        }
        default: return false;
    }
}

TEST(WeightParsingTest, ParseGGUFHeader) {
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

    std::ifstream f(model_path);
    if (!f.good()) {
        GTEST_SKIP() << "Model file not found";
    }

    // 1. 读取 header
    char magic[4];
    f.read(magic, 4);
    EXPECT_EQ(std::memcmp(magic, "GGUF", 4), 0);

    uint32_t version;
    f.read(reinterpret_cast<char*>(&version), 4);
    EXPECT_EQ(version, 3u);

    uint64_t tensor_count, kv_count;
    f.read(reinterpret_cast<char*>(&tensor_count), 8);
    f.read(reinterpret_cast<char*>(&kv_count), 8);

    std::cout << "GGUF file info:\n";
    std::cout << "  Version: " << version << "\n";
    std::cout << "  Tensor count: " << tensor_count << "\n";
    std::cout << "  KV count: " << kv_count << "\n";

    EXPECT_GT(tensor_count, 0u);
    EXPECT_GT(kv_count, 0u);
    EXPECT_LT(tensor_count, 10000u);  // sanity check
}

TEST(WeightParsingTest, ParseAllTensorInfo) {
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

    std::ifstream f(model_path, std::ios::binary);
    if (!f.good()) {
        GTEST_SKIP() << "Model file not found";
    }

    // 跳过 header
    f.seekg(4 + 4 + 8 + 8, std::ios::beg);  // magic + version + tensor_count + kv_count

    // 读取 counts
    f.seekg(4 + 4, std::ios::beg);
    uint64_t tensor_count, kv_count;
    f.read(reinterpret_cast<char*>(&tensor_count), 8);
    f.read(reinterpret_cast<char*>(&kv_count), 8);

    // 跳过所有 metadata
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        ASSERT_TRUE(read_string(f, key));
        ASSERT_TRUE(skip_metadata_value(f));
    }

    // 读取所有 tensor info
    std::vector<TensorInfo> tensors((size_t)tensor_count);
    for (size_t i = 0; i < (size_t)tensor_count; ++i) {
        auto& ti = tensors[i];
        ASSERT_TRUE(read_string(f, ti.name));
        f.read(reinterpret_cast<char*>(&ti.n_dims), 4);
        EXPECT_LE(ti.n_dims, 4u);

        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            f.read(reinterpret_cast<char*>(&ti.dims[d]), 8);
        }

        uint32_t type_u32;
        f.read(reinterpret_cast<char*>(&type_u32), 4);
        ti.type = static_cast<GGMLType>(type_u32);
        f.read(reinterpret_cast<char*>(&ti.offset), 8);
    }

    // 验证解析结果
    EXPECT_EQ(tensors.size(), (size_t)tensor_count);

    // 打印前 10 个 tensor 信息
    std::cout << "\nFirst 10 tensors:\n";
    for (size_t i = 0; i < std::min((size_t)10, tensors.size()); ++i) {
        auto& ti = tensors[i];
        std::cout << "  [" << i << "] " << ti.name << " dims=[";
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (d > 0) std::cout << ",";
            std::cout << ti.dims[d];
        }
        std::cout << "] type=" << (uint32_t)ti.type << " offset=" << ti.offset << "\n";
    }

    // 查找关键 tensors
    bool found_emb = false, found_output = false;
    for (const auto& ti : tensors) {
        if (ti.name.find("token_embd") != std::string::npos) found_emb = true;
        if (ti.name.find("output") != std::string::npos) found_output = true;
    }

    EXPECT_TRUE(found_emb) << "token_embd not found";
    EXPECT_TRUE(found_output) << "output weight not found";
}
