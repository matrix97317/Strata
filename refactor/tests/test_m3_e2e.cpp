// tests/test_m3_e2e.cpp
// M3: end-to-end test: embedding -> HC -> MoE FFN x 2 layers -> lm_head -> logits.
#include <gtest/gtest.h>
#include "strata2/core/hc_ops.hpp"
#include "strata2/core/dequant.hpp"
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <iostream>

using namespace strata2::core;
using namespace strata2::layers::qwen;

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

// IQ4_XS (type 23) dequant helpers
static const int8_t iq4_cb[16] = {
    -127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113
};
static inline uint16_t rl16b(const uint8_t* p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}
static inline float u16f32b(uint16_t h) {
    uint32_t sign=(uint32_t)(h>>15)&1u, exp=(h>>10)&0x1Fu, man=h&0x3FFu, f;
    if (exp==0){if(!man){f=sign<<31;}else{exp=127-15+1;while(!(man&0x400u)){man<<=1;--exp;}man&=0x3FFu;f=(sign<<31)|(exp<<23)|(man<<13);}}
    else if(exp==31){f=(sign<<31)|0x7F800000u|(man<<13);}
    else{f=(sign<<31)|((exp-15+127)<<23)|(man<<13);}
    float v; std::memcpy(&v,&f,4); return v;
}
static void dq_iq4xs(const uint8_t* block, float* out) {
    const float d = u16f32b(rl16b(block));
    const uint16_t sh = rl16b(block+2);
    const uint8_t* sl = block+4;
    const uint8_t* qs = block+8;
    float* y = out;
    for (int ib=0; ib<8; ++ib) {
        const int ls = ((sl[ib/2]>>(4*(ib%2)))&0x0F)|(((sh>>(2*ib))&3)<<4);
        const float dl = d*(float)(ls-32);
        for (int j=0; j<16; ++j) {
            y[j+0]  = dl*(float)iq4_cb[qs[j]&0x0F];
            y[j+16] = dl*(float)iq4_cb[qs[j]>>4];
        }
        y+=32; qs+=16;
    }
}
static void dequant_iq4xs_row(const uint8_t* src, float* dst, int64_t n_embd) {
    const int64_t nb = n_embd/256;
    for (int64_t b=0; b<nb; ++b) dq_iq4xs(src+b*136, dst+b*256);
}

// GGUF minimal parser
struct TInfo {
    std::string name;
    uint32_t    type;
    uint64_t    offset;
    uint64_t    ne;
    uint64_t    dims[4];
    uint32_t    n_dims;
};
static bool rs(std::ifstream& f, std::string& s) {
    uint64_t l; if (!f.read((char*)&l,8)) return false;
    s.resize((size_t)l);
    if (l && !f.read(&s[0],(std::streamsize)l)) return false;
    return true;
}
static bool skip_kv(std::ifstream& f) {
    uint32_t t; if (!f.read((char*)&t,4)) return false;
    switch(t){
        case 0:case 1:case 7: f.seekg(1,std::ios::cur); return true;
        case 2:case 3:        f.seekg(2,std::ios::cur); return true;
        case 4:case 5:case 6: f.seekg(4,std::ios::cur); return true;
        case 10:case 11:case 12: f.seekg(8,std::ios::cur); return true;
        case 8:{ std::string s2; return rs(f,s2); }
        case 9:{
            uint32_t at; uint64_t al;
            f.read((char*)&at,4); f.read((char*)&al,8);
            if(at==8){for(uint64_t i=0;i<al;++i){std::string s2;if(!rs(f,s2))return false;}return true;}
            int es=(at<=1)?1:(at<=3)?2:(at<=6)?4:8;
            f.seekg((std::streamoff)((uint64_t)es*al),std::ios::cur);
            return true;
        }
        default: return false;
    }
}
static bool parse_shard(const std::string& path, std::vector<TInfo>& tensors,
                        uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m,4);
    if (std::memcmp(m,"GGUF",4)) return false;
    uint32_t ver; f.read((char*)&ver,4);
    uint64_t tc,kv; f.read((char*)&tc,8); f.read((char*)&kv,8);
    for (uint64_t i=0;i<kv;++i){ std::string k; if(!rs(f,k)) return false; if(!skip_kv(f)) return false; }
    tensors.resize((size_t)tc);
    for (size_t i=0;i<(size_t)tc;++i){
        TInfo& ti=tensors[i];
        if(!rs(f,ti.name)) return false;
        f.read((char*)&ti.n_dims,4);
        ti.ne=1;
        for(uint32_t d=0;d<ti.n_dims&&d<4;++d){ f.read((char*)&ti.dims[d],8); ti.ne*=ti.dims[d]; }
        f.read((char*)&ti.type,4);
        f.read((char*)&ti.offset,8);
    }
    uint64_t pos=(uint64_t)f.tellg();
    data_off=(pos+31)&~(uint64_t)31;
    return true;
}
static std::vector<uint8_t> load_tensor_raw(const std::string& path,
                                             uint64_t data_off, uint64_t off,
                                             uint64_t nbytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg((std::streamoff)(data_off+off));
    std::vector<uint8_t> buf(nbytes);
    f.read((char*)buf.data(),(std::streamsize)nbytes);
    if (!f.good()) return {};
    return buf;
}

// HC weight loader for one layer
struct HcWeightsRaw { HcWeights attn, ffn; };
static bool load_hc_weights_layer(const std::string& path, int layer,
                                   const std::vector<TInfo>& tensors, uint64_t data_off,
                                   HcWeightsRaw& out, int hc_lr, std::string& err) {
    std::string pfx = "blk." + std::to_string(layer) + ".";
    struct W { const char* sfx; bool attn; int kind; };
    W wanted[] = {
        {"hc_attn_norm.weight",true,0},{"hc_attn_down.weight",true,1},
        {"hc_attn_up.weight",true,2},{"hc_attn_inject.weight",true,3},
        {"hc_ffn_norm.weight",false,0},{"hc_ffn_down.weight",false,1},
        {"hc_ffn_up.weight",false,2},{"hc_ffn_inject.weight",false,3},
    };
    for (auto& w : wanted) {
        std::string key = pfx + w.sfx;
        bool found = false;
        for (auto& ti : tensors) {
            if (ti.name != key) continue;
            found = true;
            uint64_t nbytes = ti.ne * ((w.kind==0) ? 4u : 2u);
            auto buf = load_tensor_raw(path, data_off, ti.offset, nbytes);
            if (buf.empty()) { err="load failed: "+key; return false; }
            HcWeights& hw = w.attn ? out.attn : out.ffn;
            hw.hc_lr = hc_lr;
            if (w.kind==0){ hw.norm.resize(ti.ne); std::memcpy(hw.norm.data(),buf.data(),nbytes); }
            else if(w.kind==1){ hw.down.resize(ti.ne); std::memcpy(hw.down.data(),buf.data(),nbytes); }
            else if(w.kind==2){ hw.up.resize(ti.ne); std::memcpy(hw.up.data(),buf.data(),nbytes); }
            else { hw.inject.resize(ti.ne); std::memcpy(hw.inject.data(),buf.data(),nbytes); }
            break;
        }
        if (!found) { err="not found: "+key; return false; }
    }
    return true;
}

// lm_head HC projection: R[hc,n_embd] -> final_hidden[n_embd]
static inline float bf16f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float v; std::memcpy(&v,&u,4); return v; }
static void hc_lm_project(const HcState& st,
                           const std::vector<float>& out_norm,
                           const std::vector<uint16_t>& hc_down,
                           const std::vector<uint16_t>& hc_up,
                           int hc_lr, std::vector<float>& final_hidden) {
    const int n_embd=st.n_embd, hc=st.hc, hc_dim=hc*n_embd;
    std::vector<float> xn(hc_dim);
    for (int s=0;s<hc;++s){
        const float* r=st.R.data()+(size_t)s*n_embd;
        const float* ww=out_norm.data()+(size_t)s*n_embd;
        float* x=xn.data()+(size_t)s*n_embd;
        float sum=0.f; for(int j=0;j<n_embd;++j) sum+=r[j]*r[j];
        float sc=1.f/std::sqrt(sum/(float)n_embd+1e-6f);
        for(int j=0;j<n_embd;++j) x[j]=r[j]*sc*ww[j];
    }
    // lo = silu((down @ xn) / hc)   -- /hc is INSIDE the silu (gr.hpp contract)
    std::vector<float> lo(hc_lr);
    const float inv_hc_lm = 1.f / (float)hc;
    for(int i=0;i<hc_lr;++i){
        float acc=0.f; const uint16_t* row=hc_down.data()+(size_t)i*hc_dim;
        for(int j=0;j<hc_dim;++j) acc+=bf16f(row[j])*xn[j];
        float x=acc*inv_hc_lm;
        lo[i]=x/(1.f+std::exp(-x));
    }
    // gate = up @ lo   [hc_dim]
    std::vector<float> gate_lm(hc_dim);
    for(int i=0;i<hc_dim;++i){
        float acc=0.f; const uint16_t* row=hc_up.data()+(size_t)i*hc_lr;
        for(int j=0;j<hc_lr;++j) acc+=bf16f(row[j])*lo[j];
        gate_lm[i]=acc;
    }
    // final_hidden = mean_s( xn[s] * sigmoid(gate[s]) )
    final_hidden.assign(n_embd,0.f);
    for(int s=0;s<hc;++s){
        const float* xn_s   = xn.data()    + (size_t)s*n_embd;
        const float* gate_s = gate_lm.data()+ (size_t)s*n_embd;
        for(int j=0;j<n_embd;++j)
            final_hidden[j]+=xn_s[j]*(1.f/(1.f+std::exp(-gate_s[j])));
    }
    for(int j=0;j<n_embd;++j) final_hidden[j]*=inv_hc_lm;
}
static float l2n(const float* v, int64_t n){ float s=0.f; for(int64_t i=0;i<n;++i) s+=v[i]*v[i]; return std::sqrt(s); }

TEST(M3E2E, HcOpsSmoke) {
    const int hc=4, n_embd=8, hc_dim=32, hc_lr=4;
    HcWeights w;
    w.hc_lr = hc_lr;
    w.norm.assign(hc_dim, 1.f);
    w.down.assign(hc_lr*hc_dim, 0x3F80);
    w.up.assign(hc_dim*hc_lr,   0x3F80);
    w.inject.assign(hc_dim, 0);
    HcState st;
    std::vector<float> emb(n_embd, 1.f);
    hc_init(st, emb.data(), hc, n_embd);
    EXPECT_EQ((int)st.R.size(), hc*n_embd);
    std::vector<float> mixed(n_embd);
    hc_read(st, w, mixed.data());
    for (int j=0;j<n_embd;++j) EXPECT_TRUE(std::isfinite(mixed[j])) << "j="<<j;
    hc_write(st, mixed.data());
    bool changed=false;
    for (int j=0;j<n_embd;++j) if (st.R[j] != emb[j]) { changed=true; break; }
    EXPECT_TRUE(changed);
}

TEST(M3E2E, FullPipelineTwoLayers) {
    { std::ifstream probe(SHARD1,std::ios::binary); if(!probe) GTEST_SKIP()<<"model shard not found"; }
    std::string err;
    std::vector<TInfo> tensors;
    uint64_t data_off=0;
    ASSERT_TRUE(parse_shard(SHARD1,tensors,data_off))<<"parse_shard failed";

    const int n_embd=2560, hc=4, hc_lr=320, hc_dim=hc*n_embd, n_vocab=248320;
    static const uint64_t IQ4XS_ROW=1360u; // (2560/256)*136

    // 1. Load token 1 embedding
    std::vector<float> embed(n_embd);
    for (auto& ti : tensors) {
        if (ti.name=="token_embd.weight") {
            auto buf=load_tensor_raw(SHARD1,data_off,ti.offset+IQ4XS_ROW,IQ4XS_ROW);
            ASSERT_FALSE(buf.empty())<<"embed load failed";
            dequant_iq4xs_row(buf.data(),embed.data(),n_embd);
            break;
        }
    }
    float el2=l2n(embed.data(),n_embd);
    ASSERT_GT(el2,0.f)<<"embedding all-zero";
    std::cout<<"  embed l2="<<el2<<"  embed[0..3]="<<embed[0]<<" "<<embed[1]<<" "<<embed[2]<<" "<<embed[3]<<"\n";

    // 2. Init HC state
    HcState hcst;
    hc_init(hcst,embed.data(),hc,n_embd);

    // 3. Two layers: attn passthrough + MoE FFN
    for (int layer=0;layer<2;++layer) {
        HcWeightsRaw hcw;
        ASSERT_TRUE(load_hc_weights_layer(SHARD1,layer,tensors,data_off,hcw,hc_lr,err))
            <<"layer "<<layer<<" hc load: "<<err;

        GdnLayerWeights gdnw;
        ASSERT_TRUE(load_gdn_weights(SHARD1,layer,gdnw,err))
            <<"layer "<<layer<<" gdn load: "<<err;

        // attn half: passthrough
        std::vector<float> mixed_a(n_embd);
        hc_read(hcst,hcw.attn,mixed_a.data());
        hc_write(hcst,mixed_a.data());

        // ffn half: MoE
        std::vector<float> mixed_f(n_embd);
        hc_read(hcst,hcw.ffn,mixed_f.data());
        std::vector<float> ffn_out(n_embd);
        ASSERT_TRUE(gdn_layer_forward_cpu(gdnw,mixed_f.data(),ffn_out.data(),nullptr,err))
            <<"layer "<<layer<<" gdn: "<<err;
        std::vector<float> delta(n_embd);
        for(int j=0;j<n_embd;++j) delta[j]=ffn_out[j]-mixed_f[j];
        hc_write(hcst,delta.data());

        float r0l2=l2n(hcst.R.data(),n_embd);
        std::cout<<"  layer "<<layer<<" R[0] l2="<<r0l2<<"\n";
        EXPECT_TRUE(std::isfinite(r0l2))<<"R[0] non-finite after layer "<<layer;
        EXPECT_GT(r0l2,1e-9f);
    }

    // 4. Output HC projection
    std::vector<float> out_norm;
    std::vector<uint16_t> out_down, out_up;
    for (auto& ti : tensors) {
        if (ti.name=="output_hc_norm.weight") {
            auto buf=load_tensor_raw(SHARD1,data_off,ti.offset,ti.ne*4);
            ASSERT_FALSE(buf.empty()); out_norm.resize(ti.ne); std::memcpy(out_norm.data(),buf.data(),ti.ne*4);
        } else if (ti.name=="output_hc_down.weight") {
            auto buf=load_tensor_raw(SHARD1,data_off,ti.offset,ti.ne*2);
            ASSERT_FALSE(buf.empty()); out_down.resize(ti.ne); std::memcpy(out_down.data(),buf.data(),ti.ne*2);
        } else if (ti.name=="output_hc_up.weight") {
            auto buf=load_tensor_raw(SHARD1,data_off,ti.offset,ti.ne*2);
            ASSERT_FALSE(buf.empty()); out_up.resize(ti.ne); std::memcpy(out_up.data(),buf.data(),ti.ne*2);
        }
    }
    ASSERT_FALSE(out_norm.empty())<<"output_hc_norm missing";
    ASSERT_FALSE(out_down.empty())<<"output_hc_down missing";
    ASSERT_FALSE(out_up.empty())<<"output_hc_up missing";
    std::vector<float> final_hidden;
    hc_lm_project(hcst,out_norm,out_down,out_up,hc_lr,final_hidden);
    float fhl2=l2n(final_hidden.data(),n_embd);
    std::cout<<"  final_hidden l2="<<fhl2<<"\n";
    EXPECT_TRUE(std::isfinite(fhl2)); EXPECT_GT(fhl2,1e-9f);

    // 5. GEMV against output.weight (Q6_K, type 14)
    // Q6_K: 210 bytes/block, 256 elems/block -> row = (2560/256)*210 = 2100 bytes
    static const uint64_t Q6K_ROW=2100u;
    uint64_t out_w_off=0; bool found_outw=false;
    for (auto& ti : tensors) if (ti.name=="output.weight") { out_w_off=ti.offset; found_outw=true; }
    ASSERT_TRUE(found_outw)<<"output.weight not found";
    std::cout<<"  loading output.weight Q6_K (~497 MB)...\n";
    uint64_t total_outw=(uint64_t)n_vocab*Q6K_ROW;
    auto outw=load_tensor_raw(SHARD1,data_off,out_w_off,total_outw);
    ASSERT_FALSE(outw.empty())<<"output.weight load failed";

    std::vector<float> logits(n_vocab);
    std::vector<float> rowf(2560);
    for (int64_t i=0;i<n_vocab;++i) {
        const uint8_t* rp=outw.data()+(uint64_t)i*Q6K_ROW;
        ASSERT_TRUE(dequantize(DType::Q6_K,rp,rowf.data(),2560))<<"dequant row "<<i;
        float acc=0.f;
        for (int j=0;j<n_embd;++j) acc+=rowf[j]*final_hidden[j];
        logits[i]=acc;
    }

    // 6. Validate
    int argmax=(int)(std::max_element(logits.begin(),logits.end())-logits.begin());
    float logit_max=logits[argmax];
    float ll2=l2n(logits.data(),n_vocab);
    bool all_fin=true;
    for(int i=0;i<n_vocab;++i) if(!std::isfinite(logits[i])){all_fin=false;break;}
    std::vector<int> idx(n_vocab); std::iota(idx.begin(),idx.end(),0);
    std::partial_sort(idx.begin(),idx.begin()+5,idx.end(),[&](int a,int b){return logits[a]>logits[b];});

    std::cout<<"=== test_m3_e2e ===\n";
    std::cout<<"layers run: 2 (of 48)\n";
    std::cout<<"argmax logit: token_id="<<argmax<<"  logit="<<logit_max<<"\n";
    std::cout<<"top-5 tokens: "<<idx[0]<<" "<<idx[1]<<" "<<idx[2]<<" "<<idx[3]<<" "<<idx[4]<<"\n";
    std::cout<<"logits l2="<<ll2<<"\n";
    std::cout<<"["<<(all_fin?"OK":"FAIL")<<"] all logits finite\n";
    std::cout<<"["<<(logit_max>0.f?"OK":"FAIL")<<"] logit max > 0\n";
    std::cout<<"["<<(ll2>=0.1f&&ll2<=1e6f?"OK":"FAIL")<<"] output L2 norm in [0.1, 1e6]\n";

    EXPECT_TRUE(all_fin)<<"some logits NaN/Inf";
    EXPECT_TRUE(std::isfinite(logit_max));
    EXPECT_GT(logit_max,0.f);
    EXPECT_GE(ll2,0.1f);
    EXPECT_LE(ll2,1e6f);
}
