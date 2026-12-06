// tests/test_geometry.cpp  — TDD: ModelGeometry 验证
#include <gtest/gtest.h>
#include "strata2/core/geometry.hpp"

using namespace strata2::core;

TEST(GeometryTest, DefaultIsValid) {
    ModelGeometry g;
    std::string err;
    EXPECT_TRUE(g.validate(err)) << err;
}

TEST(GeometryTest, DerivedValues) {
    ModelGeometry g;
    EXPECT_EQ(g.hc_dim(), g.hc * g.n_embd);
    EXPECT_EQ(g.n_qsa_layers(), g.n_layers / g.qsa_interval);
    EXPECT_EQ(g.n_gdn_layers(), g.n_layers - g.n_qsa_layers());
}

TEST(GeometryTest, QsaLayerPattern) {
    ModelGeometry g;
    // layers 3,7,11,...,47 are QSA (interval=4, 0-indexed: 3,7,...)
    EXPECT_FALSE(g.is_qsa_layer(0));
    EXPECT_FALSE(g.is_qsa_layer(1));
    EXPECT_FALSE(g.is_qsa_layer(2));
    EXPECT_TRUE(g.is_qsa_layer(3));
    EXPECT_FALSE(g.is_qsa_layer(4));
    EXPECT_TRUE(g.is_qsa_layer(7));
    EXPECT_TRUE(g.is_qsa_layer(47));
}

TEST(GeometryTest, InvalidNEmbd) {
    ModelGeometry g;
    g.n_embd = 0;
    std::string err;
    EXPECT_FALSE(g.validate(err));
    EXPECT_FALSE(err.empty());
}

TEST(GeometryTest, InvalidExpertUsed) {
    ModelGeometry g;
    g.n_expert_used = g.n_expert + 1;
    std::string err;
    EXPECT_FALSE(g.validate(err));
}

TEST(GeometryTest, InvalidDerivedSsmConv) {
    ModelGeometry g;
    g.ssm_conv_channels = 9999; // wrong
    std::string err;
    EXPECT_FALSE(g.validate(err));
}

TEST(GeometryTest, Qwen36Style) {
    // Qwen3.6-35B-A3B style: 256 experts top-8, no indexer, no hyper-conn
    ModelGeometry g;
    g.n_expert      = 256;
    g.n_expert_used = 8;
    g.idx_q_heads   = 0;   // no indexer
    g.hc            = 0;   // no hyper-connection
    g.hc_lr         = 0;
    std::string err;
    EXPECT_TRUE(g.validate(err)) << err;
    EXPECT_FALSE(g.has_indexer());
    EXPECT_FALSE(g.has_hyper_conn());
}
