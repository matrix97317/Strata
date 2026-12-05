// tests/test_m1_integration.cpp
// M1 milestone: load only the tensors needed for embedding + layer-0 router.
// Reads token_embd.weight and blk.0.attn_gate.weight directly from GGUF,
// bypassing the full weight loader to avoid OOM.
#include <gtest/gtest.h>
#include "strata2/core/dequant.hpp"
#include "strata2/core/geometry.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace strata2::core;

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

// Minimal GGUF parser (same as test_dequant)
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
            f.read((char*)&at, 4); f.read((char*)&al, 8);
            if (at == 8) {
                for (uint64_t i=0;i<al;++i) { std::string s; if(!rs(f,s)) return false; }
                return true;
            }
            int es=(at<=1)?1:(at<=3)?2:(at<=6)?4:8;
            f.seekg((std::streamoff)((uint64_t)es*al), std::ios::cur);
            return true;
        }
        default: return false;
    }
}
struct TI { std::string name; uint32_t type; uint64_t offset; uint64_t ne; };
static bool parse_shard(const std::string& path, std::vector<TI>& tensors,
                        uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4)) return false;
    uint32_t ver; f.read((char*)&ver, 4);
    uint64_t tc, kv; f.read((char*)&tc, 8); f.read((char*)&kv, 8);
    for (uint64_t i=0;i<kv;++i) {
        std::string k; if(!rs(f,k)) return false;
        if(!skip_val(f)) return false;
    }
    tensors.resize((size_t)tc);
    for (size_t i=0;i<(size_t)tc;++i) {
        if(!rs(f, tensors[i].name)) return false;
        uint32_t nd; f.read((char*)&nd, 4);
        uint64_t dims[4]={1,1,1,1};
        for (uint32_t d=0;d<nd&&d<4;++d) f.read((char*)&dims[d], 8);
        tensors[i].ne = dims[0];
        for (uint32_t d=1;d<nd&&d<4;++d) tensors[i].ne *= dims[d];
        f.read((char*)&tensors[i].type, 4);
        f.read((char*)&tensors[i].offset, 8);
    }
    uint64_t pos = (uint64_t)f.tellg();
    data_off = (pos+31)&~(uint64_t)31;
    return true;
}

// IQ4_XS: 136 bytes/block, 256 elems/block
static const int8_t iq4cb[16] = {
    -127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113
};
static inline uint16_t rl16(const uint8_t* p) {
    return (uint16_t)(p[0]|((uint16_t)p[1]<<8));
}
static inline float u16f32(uint16_t h) {
    uint32_t sign=(uint32_t)(h>>15)&1u, exp=(h>>10)&0x1Fu, man=h&0x3FFu, f;
    if(!exp){if(!man)f=sign<<31; else{exp=127-15+1;while(!(man&0x400u)){man<<=1;--exp;}man&=0x3FFu;f=(sign<<31)|(exp<<23)|(man<<13);}}
    else if(exp==31)f=(sign<<31)|0x7F800000u|(man<<13);
    else f=(sign<<31)|((exp-15+127)<<23)|(man<<13);
    float out; std::memcpy(&out,&f,4); return out;
}
static void dq_iq4xs(const uint8_t* b, float* y) {
    float d=u16f32(rl16(b));
    uint16_t sh=rl16(b+2); const uint8_t* sl=b+4; const uint8_t* qs=b+8;
    for(int ib=0;ib<8;++ib){
        int ls=((sl[ib/2]>>(4*(ib%2)))&0x0F)|(((sh>>(2*ib))&3)<<4);
        float dl=d*(float)(ls-32);
        for(int j=0;j<16;++j){y[j]=dl*(float)iq4cb[qs[j]&0x0F];y[j+16]=dl*(float)iq4cb[qs[j]>>4];}
        y+=32; qs+=16;
    }
}
static void dq_iq4xs_row(const uint8_t* src, float* dst, int64_t n) {
    for(int64_t i=0;i<n/256;++i) dq_iq4xs(src+i*136, dst+i*256);
}

// Read a named tensor from a GGUF file into a heap buffer.
// Returns empty vector on failure.
static std::vector<uint8_t> load_tensor(const std::string& path, const TI& ti,
                                        uint64_t data_off, uint64_t nbytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg((std::streamoff)(data_off + ti.offset));
    std::vector<uint8_t> buf(nbytes);
    f.read((char*)buf.data(), (std::streamsize)nbytes);
    if (!f.good()) return {};
    return buf;
}

class M1IntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::ifstream f(SHARD1);
        if (!f.good()) GTEST_SKIP() << "Model shard 1 not found";
        ASSERT_TRUE(parse_shard(SHARD1, tensors_, data_off_));
        // Known geometry for Qwen3.8B
        geom_.n_embd        = 2560;
        geom_.n_vocab       = 248320;
        geom_.n_expert      = 256;
        geom_.n_expert_used = 10;
        geom_.n_layers      = 48;
    }
    std::vector<TI> tensors_;
    uint64_t data_off_ = 0;
    ModelGeometry geom_;

    const TI* find(const std::string& name) const {
        for (const auto& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
};

// Task 2: embedding non-zero for token_id=1
TEST_F(M1IntegrationTest, EmbeddingNonZero) {
    const TI* emb = find("token_embd.weight");
    ASSERT_NE(emb, nullptr) << "token_embd.weight not in shard 1";

    const int64_t n_embd = geom_.n_embd;
    // IQ4_XS row size
    uint64_t row_bytes_iq4xs = (uint64_t)(n_embd/256)*136;
    uint64_t row_bytes_f16   = (uint64_t)n_embd*2;

    uint64_t row_bytes;
    bool is_iq4xs;
    if (emb->type == 23) { row_bytes = row_bytes_iq4xs; is_iq4xs = true; }
    else                 { row_bytes = row_bytes_f16;   is_iq4xs = false; }

    // Load only 2 rows (tok=0 and tok=1) = 2*row_bytes
    const int32_t tok = 1;
    std::vector<uint8_t> raw = load_tensor(SHARD1, *emb, data_off_,
                                            (tok+1) * row_bytes);
    ASSERT_FALSE(raw.empty()) << "Failed to read embedding rows";

    std::vector<float> emb_row((size_t)n_embd);
    const uint8_t* row_ptr = raw.data() + (uint64_t)tok * row_bytes;
    if (is_iq4xs) {
        dq_iq4xs_row(row_ptr, emb_row.data(), n_embd);
    } else {
        ASSERT_TRUE(dequantize(DType::F16, row_ptr, emb_row.data(), n_embd));
    }

    int non_zero = 0;
    for (int64_t i = 0; i < n_embd; ++i) {
        ASSERT_FALSE(std::isnan(emb_row[i])) << "NaN at element " << i;
        ASSERT_FALSE(std::isinf(emb_row[i])) << "Inf at element " << i;
        if (emb_row[i] != 0.0f) ++non_zero;
    }
    EXPECT_GT(non_zero, n_embd/2) << "Most embedding values are zero";

    printf("[M1] token_id=1 embedding (type=%u), first 8: ", emb->type);
    for (int i=0;i<8;++i) printf("%.5f ", emb_row[i]);
    printf("\n");
}

// Task 3+4: router on layer 0
TEST_F(M1IntegrationTest, RouterLayer0ValidExperts) {
    const TI* emb  = find("token_embd.weight");
    const TI* gate = find("blk.0.attn_gate.weight");
    if (!emb)  GTEST_SKIP() << "token_embd.weight not in shard 1";
    if (!gate) GTEST_SKIP() << "blk.0.attn_gate.weight not in shard 1";
    EXPECT_EQ(gate->type, 12u) << "Expected Q4_K (type 12) for attn_gate.weight";

    const int64_t n_embd   = geom_.n_embd;
    const int     n_expert = (int)geom_.n_expert;
    const int     k        = (int)geom_.n_expert_used;

    // Load embedding row for token 1
    uint64_t emb_row_bytes = (emb->type == 23) ?
        (uint64_t)(n_embd/256)*136 : (uint64_t)n_embd*2;
    const int32_t tok = 1;
    auto emb_raw = load_tensor(SHARD1, *emb, data_off_, (tok+1)*emb_row_bytes);
    ASSERT_FALSE(emb_raw.empty());
    std::vector<float> input((size_t)n_embd);
    const uint8_t* rp = emb_raw.data() + (uint64_t)tok * emb_row_bytes;
    if (emb->type == 23) dq_iq4xs_row(rp, input.data(), n_embd);
    else ASSERT_TRUE(dequantize(DType::F16, rp, input.data(), n_embd));

    // Load full attn_gate.weight: [n_expert, n_embd] in Q6_K
    uint64_t gate_bytes = (uint64_t)n_expert * (n_embd/256) * 144;
    auto gate_raw = load_tensor(SHARD1, *gate, data_off_, gate_bytes);
    ASSERT_FALSE(gate_raw.empty()) << "Failed to load attn_gate.weight";

    // Compute GEMV: logits[e] = dot(input, gate_row[e])
    const int64_t bpr = n_embd/256; // blocks per row
    std::vector<float> gate_row((size_t)n_embd);
    std::vector<float> logits((size_t)n_expert);
    for (int e = 0; e < n_expert; ++e) {
        const uint8_t* row = gate_raw.data() + (uint64_t)e * bpr * 144;
        ASSERT_TRUE(dequantize(DType::Q4_K, row, gate_row.data(), n_embd));
        float dot = 0.0f;
        for (int64_t j=0;j<n_embd;++j) dot += input[(size_t)j]*gate_row[(size_t)j];
        logits[(size_t)e] = dot;
    }

    // softmax
    float maxl = *std::max_element(logits.begin(), logits.end());
    float sumexp = 0.0f;
    for (int i=0;i<n_expert;++i) { logits[(size_t)i]=std::exp(logits[(size_t)i]-maxl); sumexp+=logits[(size_t)i]; }
    for (int i=0;i<n_expert;++i) logits[(size_t)i]/=sumexp;

    // top-K + renormalize
    std::vector<std::pair<float,int>> pairs((size_t)n_expert);
    for (int i=0;i<n_expert;++i) pairs[(size_t)i]={logits[(size_t)i],i};
    std::partial_sort(pairs.begin(), pairs.begin()+k, pairs.end(),
                      [](const auto& a, const auto& b){ return a.first>b.first; });
    float sum_top=0.0f;
    for (int i=0;i<k;++i) sum_top+=pairs[(size_t)i].first;

    printf("[M1] router layer0 experts: [");
    float wsum=0.0f;
    for (int i=0;i<k;++i) {
        int eid=pairs[(size_t)i].second;
        float w=pairs[(size_t)i].first/sum_top;
        printf("%d(%.3f) ", eid, w); wsum+=w;
        EXPECT_GE(eid, 0); EXPECT_LT(eid, n_expert);
        EXPECT_GT(w, 0.0f);
    }
    printf("] sum=%.4f\n", wsum);
    EXPECT_NEAR(wsum, 1.0f, 0.01f);
}
