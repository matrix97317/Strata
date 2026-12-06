// tests/test_m2_dequant.cpp
// M2: test BF16, IQ3_XXS, IQ4_NL dequantization.
#include <gtest/gtest.h>
#include "strata2/core/dequant.hpp"
#include <cstring>
#include <cmath>
#include <vector>

using namespace strata2::core;

// ------------------------------------------------------------------ BF16
TEST(M2Dequant, BF16KnownValues) {
    // 0x3F80 = 1.0 in BF16
    uint16_t v1 = 0x3F80;
    float r; uint32_t f = (uint32_t)v1 << 16; std::memcpy(&r, &f, 4);
    EXPECT_FLOAT_EQ(r, 1.0f);

    // 0xC000 = -2.0 in BF16
    uint16_t v2 = 0xC000;
    uint32_t f2 = (uint32_t)v2 << 16; float r2; std::memcpy(&r2, &f2, 4);
    EXPECT_FLOAT_EQ(r2, -2.0f);

    // 0x0000 = 0.0
    uint16_t v3 = 0x0000;
    uint32_t f3 = (uint32_t)v3 << 16; float r3; std::memcpy(&r3, &f3, 4);
    EXPECT_FLOAT_EQ(r3, 0.0f);

    // Test dequantize(DType::BF16, ...)
    uint16_t block[4] = {0x3F80, 0xC000, 0x4000, 0x0000};
    float out[4];
    EXPECT_TRUE(dequantize(DType::BF16, block, out, 4));
    EXPECT_FLOAT_EQ(out[0],  1.0f);
    EXPECT_FLOAT_EQ(out[1], -2.0f);
    EXPECT_FLOAT_EQ(out[2],  2.0f);
    EXPECT_FLOAT_EQ(out[3],  0.0f);
}

TEST(M2Dequant, BF16BlockBytes) {
    EXPECT_EQ(block_bytes(DType::BF16), 2u);
    EXPECT_EQ(block_elems(DType::BF16), 1);
}

// ------------------------------------------------------------------ IQ3_XXS
TEST(M2Dequant, IQ3XXSBlockSize) {
    EXPECT_EQ(block_bytes(DType::IQ3_XXS), 98u);
    EXPECT_EQ(block_elems(DType::IQ3_XXS), 256);
}

TEST(M2Dequant, IQ3XXSFiniteOutput) {
    // Create a minimal valid IQ3_XXS block: fp16 d=1.0, all grid idx 0, scale=1
    std::vector<uint8_t> block(98, 0);
    // fp16 1.0 = 0x3C00
    block[0] = 0x00; block[1] = 0x3C; // d = 1.0 fp16 LE
    // qs[64]: all 0 (grid index 0 = 0x04040404)
    // scales_signs[32]: aux32 = 0x10000000 means scale nibble=1, signs=0
    for (int i = 0; i < 8; ++i) {
        block[2+64 + i*4 + 3] = 0x10; // scale nibble = 1 (bits 28-31)
    }
    std::vector<float> out(256);
    EXPECT_TRUE(dequantize(DType::IQ3_XXS, block.data(), out.data(), 256));
    for (float v : out) {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_GE(std::fabs(v), 0.f);
    }
}

// ------------------------------------------------------------------ IQ4_NL
TEST(M2Dequant, IQ4NLBlockSize) {
    EXPECT_EQ(block_bytes(DType::IQ4_NL), 18u);
    EXPECT_EQ(block_elems(DType::IQ4_NL), 32);
}

TEST(M2Dequant, IQ4NLKnownValues) {
    // block: fp16 d=1.0, qs[16] all 0x00 (low nibble=0 -> kvalues_iq4nl[0]=-127)
    std::vector<uint8_t> block(18, 0);
    block[0] = 0x00; block[1] = 0x3C; // d = 1.0 fp16 LE
    // qs all 0 -> low nibble 0, high nibble 0, both map to -127
    std::vector<float> out(32);
    EXPECT_TRUE(dequantize(DType::IQ4_NL, block.data(), out.data(), 32));
    for (float v : out) EXPECT_FLOAT_EQ(v, -127.f);

    // qs all 0xFF -> low nibble 15, high nibble 15, both map to 113
    std::fill(block.begin()+2, block.end(), 0xFF);
    EXPECT_TRUE(dequantize(DType::IQ4_NL, block.data(), out.data(), 32));
    for (float v : out) EXPECT_FLOAT_EQ(v, 113.f);
}

TEST(M2Dequant, IQ4NLFiniteOutput) {
    std::vector<uint8_t> block(18, 0);
    block[0] = 0x00; block[1] = 0x3C;
    for (int i=2;i<18;i++) block[i] = (uint8_t)(i*17);
    std::vector<float> out(32);
    EXPECT_TRUE(dequantize(DType::IQ4_NL, block.data(), out.data(), 32));
    for (float v : out) EXPECT_TRUE(std::isfinite(v));
}
