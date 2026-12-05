// tests/test_bridge_gemv.cpp
// Validates the iq_gemv_bridge GPU path against the CPU dequant+dot reference.
// Tests:
//   1. gemv_iq_f32 on blk.0.attn_gate.weight (Q4_K, type=12, 2560->6144)
//   2. gemv_iq_f32 on blk.0.attn_qkv.weight  (Q6_K, type=14, 2560->10240)
//   3. cosine_sim >= 0.9999 (GPU and CPU differ only by float accumulation order)
#include <gtest/gtest.h>
#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/iq_gemv_bridge.hpp"
#include "strata2/core/dequant.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>
#include <numeric>

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

// ---- Minimal GGUF parser (tensor table only)
struct GgufTensor { std::string name; uint32_t type; uint64_t offset; uint64_t ne; };
static bool parse_gguf_tensors(const std::string& path,
                               std::vector<GgufTensor>& out,
                               uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4)) return false;
    uint32_t ver; f.read((char*)&ver, 4);
    uint64_t tc, kvc; f.read((char*)&tc, 8); f.read((char*)&kvc, 8);
    // skip KV
    for (uint64_t i = 0; i < kvc; ++i) {
        uint64_t nl; f.read((char*)&nl, 8); f.seekg((std::streamoff)nl, std::ios::cur);
        uint32_t vt; f.read((char*)&vt, 4);
        switch (vt) {
            case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
            case 2: case 3: f.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
            case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
            case 8: { uint64_t l2; f.read((char*)&l2, 8); f.seekg((std::streamoff)l2, std::ios::cur); break; }
            case 9: { uint32_t at; uint64_t al; f.read((char*)&at, 4); f.read((char*)&al, 8);
                      int es = (at<=1)?1:(at<=3)?2:(at<=6)?4:8;
                      if (at==8) { for (uint64_t j=0;j<al;++j) { uint64_t l3; f.read((char*)&l3,8); f.seekg((std::streamoff)l3,std::ios::cur); } }
                      else f.seekg((std::streamoff)((uint64_t)es*al), std::ios::cur);
                      break; }
        }
    }
    out.resize((size_t)tc);
    for (size_t i = 0; i < (size_t)tc; ++i) {
        uint64_t nl; f.read((char*)&nl, 8);
        out[i].name.resize((size_t)nl); f.read(&out[i].name[0], (std::streamsize)nl);
        uint32_t nd; f.read((char*)&nd, 4);
        out[i].ne = 1;
        for (uint32_t d = 0; d < nd && d < 4; ++d) {
            uint64_t dim; f.read((char*)&dim, 8); out[i].ne *= dim;
        }
        f.read((char*)&out[i].type, 4);
        f.read((char*)&out[i].offset, 8);
    }
    uint64_t pos = (uint64_t)f.tellg();
    data_off = (pos + 31) & ~(uint64_t)31;
    return true;
}
static std::vector<uint8_t> load_raw(const std::string& path, uint64_t base, uint64_t off, uint64_t nb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg((std::streamoff)(base + off));
    std::vector<uint8_t> buf(nb);
    f.read((char*)buf.data(), (std::streamsize)nb);
    if (!f.good()) return {};
    return buf;
}

// ---- CPU reference: dequant row-by-row then dot product
static std::vector<float> cpu_gemv(const uint8_t* W, strata2::core::DType dt,
                                   int64_t n_out, int64_t n_in,
                                   const std::vector<float>& x) {
    const int64_t rb = (int64_t)strata2::core::block_bytes(dt) *
                       (n_in / strata2::core::block_elems(dt));
    std::vector<float> out(n_out);
    std::vector<float> row(n_in);
    for (int64_t r = 0; r < n_out; ++r) {
        strata2::core::dequantize(dt, W + r * rb, row.data(), n_in);
        float acc = 0.f;
        for (int64_t j = 0; j < n_in; ++j) acc += row[j] * x[j];
        out[r] = acc;
    }
    return out;
}

// ---- cosine similarity
static float cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
        ab += (double)a[i]*b[i];
        aa += (double)a[i]*a[i];
        bb += (double)b[i]*b[i];
    }
    return (float)(ab / (std::sqrt(aa * bb) + 1e-30));
}

// ---- GGUF type -> strata2 DType
static strata2::core::DType ggml_to_dtype(uint32_t t) {
    switch (t) {
        case 12: return strata2::core::DType::Q4_K;
        case 13: return strata2::core::DType::Q5_K;
        case 14: return strata2::core::DType::Q6_K;
        default: return strata2::core::DType::Q6_K; // fallback
    }
}

struct GemvBridgeTest : ::testing::Test {
    std::vector<GgufTensor> tensors;
    uint64_t data_off = 0;
    void SetUp() override {
        ASSERT_TRUE(parse_gguf_tensors(SHARD1, tensors, data_off))
            << "failed to parse GGUF header";
    }
};

static void run_one(const std::string& tname,
                    const std::vector<GgufTensor>& tensors, uint64_t data_off,
                    float cos_thresh) {
    const GgufTensor* ti = nullptr;
    for (auto& t : tensors) if (t.name == tname) { ti = &t; break; }
    ASSERT_NE(ti, nullptr) << "tensor not found: " << tname;

    const int n_in = 2560;
    const int64_t n_out = (int64_t)(ti->ne / n_in);
    ASSERT_GT(n_out, 0);

    // bytes per row in GGUF
    const strata2::core::DType dt = ggml_to_dtype(ti->type);
    const int64_t rb = (int64_t)strata2::core::block_bytes(dt) *
                       (n_in / strata2::core::block_elems(dt));
    const uint64_t total_bytes = (uint64_t)n_out * (uint64_t)rb;

    auto Whost = load_raw(SHARD1, data_off, ti->offset, total_bytes);
    ASSERT_EQ(Whost.size(), total_bytes) << "short read for " << tname;

    // Random activation vector
    std::vector<float> x(n_in);
    for (int i = 0; i < n_in; ++i) x[i] = 0.01f * (float)(i % 97 - 48);

    // CPU reference
    std::vector<float> y_cpu = cpu_gemv(Whost.data(), dt, n_out, n_in, x);

    // GPU path
    void* d_W = nullptr; void* d_x = nullptr;
    void* d_y = nullptr; void* d_scratch = nullptr;
    ASSERT_EQ(cudaMalloc(&d_W,     total_bytes),    cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_x,     (size_t)n_in*4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_y,     (size_t)n_out*4),cudaSuccess);
    const std::size_t scr_sz = strata2::bridge::gemv_iq_scratch_bytes(n_in);
    ASSERT_EQ(cudaMalloc(&d_scratch, scr_sz),       cudaSuccess);

    cudaStream_t s; cudaStreamCreate(&s);
    cudaMemcpy(d_W, Whost.data(), total_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), (size_t)n_in*4, cudaMemcpyHostToDevice);

    strata2::bridge::gemv_iq_f32(
        (int)ti->type, d_W, n_in, (int)n_out,
        (const float*)d_x, (float*)d_y, d_scratch, s);

    cudaStreamSynchronize(s);

    std::vector<float> y_gpu(n_out);
    cudaMemcpy(y_gpu.data(), d_y, (size_t)n_out*4, cudaMemcpyDeviceToHost);

    cudaFree(d_W); cudaFree(d_x); cudaFree(d_y); cudaFree(d_scratch);
    cudaStreamDestroy(s);

    // Argmax
    int am_cpu = (int)(std::max_element(y_cpu.begin(), y_cpu.end()) - y_cpu.begin());
    int am_gpu = (int)(std::max_element(y_gpu.begin(), y_gpu.end()) - y_gpu.begin());
    float cs = cosine(y_cpu.data(), y_gpu.data(), (int)n_out);

    std::printf("[bridge] %s  n_out=%lld  type=%u  cos=%.6f  argmax cpu=%d gpu=%d\n",
                tname.c_str(), (long long)n_out, ti->type, cs, am_cpu, am_gpu);
    fflush(stdout);

    EXPECT_GE(cs, cos_thresh) << tname << ": GPU/CPU cosine below threshold";
    EXPECT_EQ(am_cpu, am_gpu)  << tname << ": argmax mismatch";
}

TEST_F(GemvBridgeTest, Q4K_AttnGate) {
    run_one("blk.0.attn_gate.weight", tensors, data_off, 0.9999f);
}
TEST_F(GemvBridgeTest, Q6K_AttnQKV) {
    run_one("blk.0.attn_qkv.weight", tensors, data_off, 0.9999f);
}
#else
TEST(GemvBridgeTest, BridgeNotEnabled) {
    GTEST_SKIP() << "STRATA_BRIDGE_ENABLED not set; bridge tests skipped";
}
#endif // STRATA_BRIDGE_ENABLED
