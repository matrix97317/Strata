// tests/test_dequant.cpp
// Task 1: verify F16, Q6_K, IQ1_M dequant using real shard data where available.
#include <gtest/gtest.h>
#include "strata2/core/dequant.hpp"
#include <fstream>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <cmath>

using namespace strata2::core;

static bool rs(std::ifstream& f, std::string& s) {
    uint64_t l; if (!f.read((char*)&l, 8)) return false;
    s.resize((size_t)l);
    if (l && !f.read(&s[0], (std::streamsize)l)) return false;
    return true;
}
static bool skip_val(std::ifstream& f) {
    uint32_t t; if (!f.read((char*)&t, 4)) return false;
    switch (t) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3:         f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s; return rs(f, s); }
        case 9: {
            uint32_t at; uint64_t al;
            if (!f.read((char*)&at, 4)) return false;
            if (!f.read((char*)&al, 8)) return false;
            if (at == 8) {
                for (uint64_t i = 0; i < al; ++i) {
                    std::string s; if (!rs(f, s)) return false;
                }
                return true;
            }
            int es = (at<=1)?1:(at<=3)?2:(at<=6)?4:8;
            f.seekg((std::streamoff)((uint64_t)es * al), std::ios::cur);
            return true;
        }
        default: return false;
    }
}
struct TI { std::string name; uint32_t type; uint64_t offset; uint64_t ne; };
static bool parse_shard(const std::string& path,
                        std::vector<TI>& tensors, uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4)) return false;
    uint32_t ver; f.read((char*)&ver, 4);
    uint64_t tc, kv; f.read((char*)&tc, 8); f.read((char*)&kv, 8);
    for (uint64_t i = 0; i < kv; ++i) {
        std::string k; if (!rs(f, k)) return false;
        if (!skip_val(f)) return false;
    }
    tensors.resize((size_t)tc);
    for (size_t i = 0; i < (size_t)tc; ++i) {
        if (!rs(f, tensors[i].name)) return false;
        uint32_t nd; f.read((char*)&nd, 4);
        uint64_t dims[4]={1,1,1,1};
        for (uint32_t d=0; d<nd&&d<4; ++d) f.read((char*)&dims[d], 8);
        tensors[i].ne = dims[0];
        for (uint32_t d=1; d<nd&&d<4; ++d) tensors[i].ne *= dims[d];
        f.read((char*)&tensors[i].type, 4);
        f.read((char*)&tensors[i].offset, 8);
    }
    uint64_t pos = (uint64_t)f.tellg();
    data_off = (pos + 31) & ~(uint64_t)31;
    return true;
}

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
static const char* SHARD2 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf";

class DequantTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::ifstream f(SHARD1);
        if (!f.good()) GTEST_SKIP() << "Model shard 1 not found";
    }
};

TEST_F(DequantTest, BlockSizesCorrect) {
    EXPECT_EQ(block_bytes(DType::F16),   2u);
    EXPECT_EQ(block_bytes(DType::Q6_K),  210u);
    EXPECT_EQ(block_bytes(DType::IQ1_M), 56u);
    EXPECT_EQ(block_elems(DType::F16),   1);
    EXPECT_EQ(block_elems(DType::Q6_K),  256);
    EXPECT_EQ(block_elems(DType::IQ1_M), 256);
}

TEST_F(DequantTest, F16DequantSynthetic) {
    // Encode known values as fp16 and dequantize.
    // 1.0f = 0x3c00, -0.5f = 0xb800, 0.0f = 0x0000
    std::vector<uint8_t> raw;
    float expected[] = {1.0f, -0.5f, 0.0f, 2.0f};
    uint16_t codes[] = {0x3c00, 0xb800, 0x0000, 0x4000};
    for (auto c : codes) {
        raw.push_back(c & 0xff);
        raw.push_back(c >> 8);
    }
    std::vector<float> out(4);
    ASSERT_TRUE(dequantize(DType::F16, raw.data(), out.data(), 4));
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(out[i], expected[i], 1e-4f) << "mismatch at " << i;
    printf("[test_dequant] F16 synthetic: %.4f %.4f %.4f %.4f\n",
           out[0], out[1], out[2], out[3]);
}

TEST_F(DequantTest, Q6KSyntheticBlock) {
    // All ql=0 -> q=(0|(0<<4))-32=-32; d=fp16(1.0)=0x3c00; sc[*]=1
    // Expected: d*sc*q = 1.0*1*(-32) = -32.0
    std::vector<uint8_t> block(210, 0);
    block[208] = 0x00; block[209] = 0x3c;  // d = fp16(1.0)
    for (int i = 192; i < 208; ++i) block[i] = 1; // scales = 1
    std::vector<float> out(256);
    ASSERT_TRUE(dequantize(DType::Q6_K, block.data(), out.data(), 256));
    for (int i = 0; i < 256; ++i) {
        EXPECT_FALSE(std::isnan(out[i])) << "NaN at " << i;
        EXPECT_FLOAT_EQ(out[i], -32.0f) << "wrong value at " << i;
    }
    printf("[test_dequant] Q6_K synthetic block[0]= %.2f (expected -32.0)\n", out[0]);
}

TEST_F(DequantTest, IQ1MSyntheticBlock) {
    // Synthetic IQ1_M block: all-zero bytes. scales[] all zero -> d = fp16(0) = 0,
    // so every output is 0 * ... = 0. Verify structure: 256 finite values, no NaN.
    std::vector<uint8_t> block(56, 0);
    std::vector<float> out(256);
    ASSERT_TRUE(dequantize(DType::IQ1_M, block.data(), out.data(), 256));
    for (int i = 0; i < 256; ++i) {
        EXPECT_FALSE(std::isnan(out[i]));
        EXPECT_FLOAT_EQ(out[i], 0.0f) << "zero scale must give zero value at " << i;
    }

    // Second block: set the fp16 scale nibbles so d = fp16(1.0) = 0x3C00.
    // sc[0] top 4 bits = 0x3, sc[1] top 4 bits = 0xC, sc[2] = 0x0, sc[3] = 0x0
    // per the packing: (sc[0]>>12) | ((sc[1]>>8)&0xf0) | ((sc[2]>>4)&0xf00) | (sc[3]&0xf000)
    // sc16[0]>>12 must = 0x3, sc16[1]>>8 &0xf0 must = 0xC0, sc16[2]>>4 &0xf00 = 0, sc16[3]&0xf000=0
    // => sc16[0] = 0x3000, sc16[1] = 0xC000
    std::vector<uint8_t> b2(56, 0);
    b2[48] = 0x00; b2[49] = 0x30;  // sc16[0] = 0x3000
    b2[50] = 0x00; b2[51] = 0xC0;  // sc16[1] = 0xC000
    std::vector<float> out2(256);
    ASSERT_TRUE(dequantize(DType::IQ1_M, b2.data(), out2.data(), 256));
    bool any_nonzero = false;
    for (int i = 0; i < 256; ++i) {
        EXPECT_FALSE(std::isnan(out2[i]));
        if (out2[i] != 0.0f) any_nonzero = true;
    }
    // With d=1.0 and qs=0, idx=0: grid[0] values are all 0xff (i.e. -1 bytes),
    // so output should be dl * (grid + delta) with nonzero values.
    printf("[test_dequant] IQ1_M d=1.0 block first 8: ");
    for (int i = 0; i < 8; ++i) printf("%.4f ", out2[i]);
    printf("\n");
    EXPECT_TRUE(any_nonzero) << "d=1.0 block should produce nonzero values";
}

// Real-model check: find any Q4_K tensor (type 12) and dequantize one block.
TEST_F(DequantTest, Q4KRealTensorFromShard) {
    std::vector<TI> tensors; uint64_t data_off;
    ASSERT_TRUE(parse_shard(SHARD1, tensors, data_off));
    const TI* t = nullptr;
    for (const auto& ti : tensors)
        if (ti.type == 12) { t = &ti; break; }
    ASSERT_NE(t, nullptr) << "No Q4_K tensor in shard 1";

    std::vector<uint8_t> raw(144);
    std::ifstream f(SHARD1, std::ios::binary);
    f.seekg((std::streamoff)(data_off + t->offset));
    f.read((char*)raw.data(), 144);
    ASSERT_TRUE(f.good());

    std::vector<float> out(256);
    ASSERT_TRUE(dequantize(DType::Q4_K, raw.data(), out.data(), 256));
    bool any_nan = false;
    for (int i = 0; i < 256; ++i) if (std::isnan(out[i])) { any_nan = true; break; }
    EXPECT_FALSE(any_nan);
    printf("[test_dequant] Q4_K real (%s) first 8: ", t->name.c_str());
    for (int i = 0; i < 8; ++i) printf("%.4f ", out[i]);
    printf("\n");
}
