// tests/test_compute_pipeline.cpp — TDD: ComputePipeline stage 执行和重叠
#include <gtest/gtest.h>
#include "strata2/core/compute_pipeline.hpp"
#include <cuda_runtime.h>
#include <vector>
#include <cstring>

using namespace strata2::core;

class ComputePipelineTest : public ::testing::Test {
protected:
    void SetUp() override {
        cudaMalloc(&dev_in,  buf_bytes);
        cudaMalloc(&dev_out, buf_bytes);
        // fill input with 1.0f
        std::vector<float> h(n, 1.0f);
        cudaMemcpy(dev_in, h.data(), buf_bytes, cudaMemcpyHostToDevice);
    }
    void TearDown() override {
        cudaFree(dev_in);
        cudaFree(dev_out);
    }
    static constexpr int n         = 256;
    static constexpr size_t buf_bytes = n * sizeof(float);
    void* dev_in  = nullptr;
    void* dev_out = nullptr;
};

TEST_F(ComputePipelineTest, EmptyPipelineSucceeds) {
    ComputePipeline p;
    std::string err;
    EXPECT_TRUE(p.run(dev_in, dev_out, err)) << err;
}

TEST_F(ComputePipelineTest, SingleStageRuns) {
    bool ran = false;
    ComputePipeline p;
    p.add({
        .name         = "copy",
        .fn           = [&ran](void* in, void* out, void* stream) {
            cudaMemcpyAsync(out, in, buf_bytes, cudaMemcpyDeviceToDevice,
                            (cudaStream_t)stream);
            ran = true;
        },
        .input_bytes  = buf_bytes,
        .output_bytes = buf_bytes,
        .can_overlap_prev = false
    });
    std::string err;
    EXPECT_TRUE(p.run(dev_in, dev_out, err)) << err;
    EXPECT_TRUE(ran);

    std::vector<float> h(n);
    cudaMemcpy(h.data(), dev_out, buf_bytes, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) EXPECT_FLOAT_EQ(h[i], 1.0f);
}

TEST_F(ComputePipelineTest, TwoStagesPipeline) {
    // stage1: multiply by 2; stage2: multiply by 3
    // result should be 1 * 2 * 3 = 6 (using CPU-side kernel for simplicity)
    void* dev_mid = nullptr;
    cudaMalloc(&dev_mid, buf_bytes);

    ComputePipeline p;
    p.add({
        .name = "mul2",
        .fn   = [](void* in, void* out, void* stream) {
            std::vector<float> h(256);
            cudaMemcpy(h.data(), in, 256*4, cudaMemcpyDeviceToHost);
            for (auto& v : h) v *= 2.0f;
            cudaMemcpy(out, h.data(), 256*4, cudaMemcpyHostToDevice);
        },
        .input_bytes  = buf_bytes,
        .output_bytes = buf_bytes,
        .can_overlap_prev = false
    });
    p.add({
        .name = "mul3",
        .fn   = [](void* in, void* out, void* stream) {
            std::vector<float> h(256);
            cudaMemcpy(h.data(), in, 256*4, cudaMemcpyDeviceToHost);
            for (auto& v : h) v *= 3.0f;
            cudaMemcpy(out, h.data(), 256*4, cudaMemcpyHostToDevice);
        },
        .input_bytes  = buf_bytes,
        .output_bytes = buf_bytes,
        .can_overlap_prev = false
    });

    std::string err;
    EXPECT_TRUE(p.run(dev_in, dev_out, err)) << err;

    std::vector<float> h(n);
    cudaMemcpy(h.data(), dev_out, buf_bytes, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) EXPECT_FLOAT_EQ(h[i], 6.0f);

    cudaFree(dev_mid);
}

TEST_F(ComputePipelineTest, StageCountCorrect) {
    ComputePipeline p;
    EXPECT_EQ(p.stage_count(), 0);
    p.add({.name="a", .fn=[](void*,void*,void*){},
           .input_bytes=4, .output_bytes=4});
    EXPECT_EQ(p.stage_count(), 1);
    p.add({.name="b", .fn=[](void*,void*,void*){},
           .input_bytes=4, .output_bytes=4});
    EXPECT_EQ(p.stage_count(), 2);
    p.clear();
    EXPECT_EQ(p.stage_count(), 0);
}

TEST_F(ComputePipelineTest, ProfileRecorded) {
    ComputePipeline p({.profile = true});
    p.add({.name="stage_a", .fn=[](void* in, void* out, void* s){
        cudaMemcpyAsync(out, in, buf_bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)s);
    }, .input_bytes=buf_bytes, .output_bytes=buf_bytes});

    std::string err;
    p.run(dev_in, dev_out, err);
    auto& prof = p.last_profile();
    EXPECT_EQ(prof.stage_names.size(), 1u);
    EXPECT_EQ(prof.stage_names[0], "stage_a");
    EXPECT_GE(prof.total_ms, 0.0);
}
