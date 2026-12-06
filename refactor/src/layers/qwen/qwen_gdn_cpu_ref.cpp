// src/layers/qwen/qwen_gdn_cpu_ref.cpp
// CPU reference forward for one GDN layer: SSM + MoE FFN.
// SSM op sequence from engine/src/core/layer.cpp gdn_layer():
//   qkv GEMV -> depthwise conv1d(k=4)+SiLU -> L2-norm q,k / sqrt(S) ->
//   alpha/beta BF16 GEMV -> dt=softplus(beta)+dt_bias; gate=sigmoid(alpha.dt+ssm_a)+dt ->
//   recurrence (DeltaNet: decay+outer+readout) ->
//   z GEMV (attn_gate) -> y = rms_norm(o)*ssm_norm*sigmoid(z) -> ssm_out GEMV.
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"
#include <iostream>
#include "strata2/core/cpu_ops.hpp"
#include "strata2/core/gguf_table.hpp"
#include <fstream>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <cmath>
#include <map>

namespace strata2::layers::qwen {

// Set to false to skip the shared expert (for isolation testing).
bool g_shexp_enabled = true;
// Set to true to feed the shared expert the RAW input instead of x_norm.
bool g_shexp_raw_input = false;

// f32 <-> bf16 bit helpers. bf16_from_f32 is round-to-nearest-even, the same
// conversion the engine runs (bf16_bits.hpp) before every BF16 projection.
static inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t i; std::memcpy(&i, &f, 4);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t)(i >> 16);
}
static inline float bf16_to_f32_bits(uint16_t h) {
    uint32_t u = (uint32_t)h << 16; float v; std::memcpy(&v, &u, 4); return v;
}


// ------------------------------------------------------------------ GGUF parse
static bool rs2(std::ifstream& f, std::string& s) {
    uint64_t l; if (!f.read((char*)&l, 8)) return false;
    s.resize((size_t)l);
    if (l && !f.read(&s[0], (std::streamsize)l)) return false;
    return true;
}
static bool skip_val2(std::ifstream& f) {
    uint32_t t; if (!f.read((char*)&t, 4)) return false;
    switch (t) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3:         f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s2; return rs2(f, s2); }
        case 9: {
            uint32_t at; uint64_t al;
            f.read((char*)&at, 4); f.read((char*)&al, 8);
            if (at == 8) {
                for (uint64_t i=0;i<al;++i){std::string s2;if(!rs2(f,s2))return false;}
                return true;
            }
            int es=(at<=1)?1:(at<=3)?2:(at<=6)?4:8;
            f.seekg((std::streamoff)((uint64_t)es*al),std::ios::cur);
            return true;
        }
        default: return false;
    }
}
struct TI2 {
    std::string name; uint32_t type; uint64_t offset; uint64_t ne;
    uint64_t dims[4]; uint32_t n_dims;
};
// The GGUF header is immutable for the life of the process, so it is parsed ONCE and shared
// (gguf_table.hpp).  This used to re-open the shard and walk its whole metadata -- including a
// 248k-entry tokenizer array -- on every one of the 48 per-layer `load_gdn_weights` calls.
// S2_GGUF_TABLE_CACHE=0 re-parses every time: the A/B arm for that change.
static bool parse_shard2(const std::string& path, std::vector<TI2>& tensors,
                         uint64_t& data_off, std::string& err) {
    const strata2::core::GgufTable& t = strata2::core::gguf_table_cached(path);
    if (!t.ok) { err = t.err; return false; }
    tensors.resize(t.tensors.size());
    for (size_t i = 0; i < t.tensors.size(); ++i) {
        const strata2::core::GgufEnt& src = t.tensors[i];
        TI2& dst = tensors[i];
        dst.name = src.name; dst.type = src.type; dst.offset = src.offset; dst.ne = src.ne;
        dst.n_dims = src.n_dims;
        for (int d = 0; d < 4; ++d) dst.dims[d] = src.dims[d];
    }
    data_off = t.data_off;
    return true;
}

// ONE TABLE, in strata2::core.  This was a second copy of the block widths with no Q8_0 case --
// `blk.47.ffn_down_shexp.weight` IS Q8_0, so it was read at 2 B/elem instead of 1.0625, a span 88%
// longer than the tensor.  0 means "this build cannot read that type"; gemv_quant refuses it.
static uint64_t tensor_bytes_for_type(uint32_t t, uint64_t ne) {
    return strata2::core::ggml_type_bytes(t, ne);
}
static bool gguf_type_supported(uint32_t t) {
    int64_t be = 0, bb = 0;
    return strata2::core::ggml_type_blocks(t, be, bb);
}
static strata2::core::DType gguf_to_dtype(uint32_t t) {
    using strata2::core::DType;
    DType d;
    // Every caller has already been through gguf_type_supported, so the fallback is unreachable for
    // a type that reached a GEMV; F32 is this tree's readable default rather than a quantized guess.
    if (!strata2::core::ggml_type_dtype(t, d)) return DType::F32;
    return d;
}
static std::vector<uint8_t> load_raw(const std::string& path, uint64_t data_off,
                                     uint64_t off, uint64_t nb, std::string& err) {
    std::vector<uint8_t> buf(nb);   // one pread, on a descriptor kept open for the shard
    if (!strata2::core::gguf_read_at(path, data_off + off, buf.data(), nb, err)) return {};
    return buf;
}

static bool gemv_quant(const uint8_t* W, uint32_t type,
                       int64_t n_out, int64_t n_in,
                       const float* x, float* out, std::string& err) {
    using namespace strata2::core;
    if(!gguf_type_supported(type)){err="unsupported type "+std::to_string(type);return false;}
    DType dt=gguf_to_dtype(type);
    const int64_t be=block_elems(dt);
    const int64_t bb=(int64_t)block_bytes(dt);
    const int64_t row_bytes=(n_in/be)*bb;
    if (has_quant_dot(dt)) {
        std::vector<uint8_t> q80((size_t)q8_0_buf_bytes(n_in));
        std::vector<uint8_t> q8k((size_t)q8_k_buf_bytes(n_in));
        quantize_q8_0(x, q80.data(), n_in);
        quantize_q8_k(x, q8k.data(), n_in);
        for(int64_t r=0;r<n_out;++r)
            out[r]=gemv_row_quant(dt,W+r*row_bytes,n_in,q80.data(),q8k.data());
        return true;
    }
    std::vector<float> row(n_in);
    for(int64_t r=0;r<n_out;++r){
        if(!dequantize(dt,W+r*row_bytes,row.data(),n_in)){err="dq row "+std::to_string(r);return false;}
        float acc=0.f;
        for(int64_t j=0;j<n_in;++j) acc+=row[j]*x[j];
        out[r]=acc;
    }
    return true;
}

// ------------------------------------------------------------------ weight loading
bool load_gdn_weights(const std::string& gguf_path, int layer_idx,
                      GdnLayerWeights& out, std::string& err) {
    std::vector<TI2> tensors; uint64_t data_off;
    if(!parse_shard2(gguf_path,tensors,data_off,err)) return false;
    out.gguf_path=gguf_path; out.data_offset=data_off;
    out.layer_idx=layer_idx;
    const std::string p="blk."+std::to_string(layer_idx)+".";
    const TI2 *t_up=nullptr,*t_gate=nullptr,*t_down=nullptr;
    const TI2 *t_router=nullptr,*t_norm=nullptr;
    const TI2 *t_qkv=nullptr,*t_agate=nullptr,*t_sout=nullptr;
    const TI2 *t_conv=nullptr,*t_snorm=nullptr,*t_dt=nullptr;
    const TI2 *t_a=nullptr,*t_alpha=nullptr,*t_beta=nullptr,*t_anorm=nullptr;
    for(const auto& ti:tensors){
        const std::string& n=ti.name;
        if(n==p+"ffn_up_exps.weight")        t_up=&ti;
        else if(n==p+"ffn_gate_exps.weight") t_gate=&ti;
        else if(n==p+"ffn_down_exps.weight") t_down=&ti;
        else if(n==p+"ffn_gate_inp.weight")  t_router=&ti;
        else if(n==p+"hc_ffn_norm.weight")   t_norm=&ti;
        else if(n==p+"attn_qkv.weight")      t_qkv=&ti;
        else if(n==p+"attn_gate.weight")     t_agate=&ti;
        else if(n==p+"ssm_out.weight")       t_sout=&ti;
        else if(n==p+"ssm_conv1d.weight")    t_conv=&ti;
        else if(n==p+"ssm_norm.weight")      t_snorm=&ti;
        else if(n==p+"ssm_dt.bias")          t_dt=&ti;
        else if(n==p+"ssm_a")                t_a=&ti;
        else if(n==p+"ssm_alpha.weight")     t_alpha=&ti;
        else if(n==p+"ssm_beta.weight")      t_beta=&ti;
        else if(n==p+"hc_attn_norm.weight")  t_anorm=&ti;
    }
    // shared expert
    const TI2 *t_shgate=nullptr,*t_shup=nullptr,*t_shdown=nullptr,*t_shginp=nullptr;
    for(const auto& ti:tensors){
        const std::string& n=ti.name;
        if     (n==p+"ffn_gate_shexp.weight")     t_shgate=&ti;
        else if(n==p+"ffn_up_shexp.weight")       t_shup=&ti;
        else if(n==p+"ffn_down_shexp.weight")     t_shdown=&ti;
        else if(n==p+"ffn_gate_inp_shexp.weight") t_shginp=&ti;
    }
    if(!t_up||!t_gate||!t_down)
        {err="expert tensors missing layer "+std::to_string(layer_idx);return false;}
    if(!t_router||!t_norm)
        {err="router/norm missing layer "+std::to_string(layer_idx);return false;}
    // SSM tensors absent in QSA layers -- skip gracefully
    const bool have_ssm = t_qkv && t_agate && t_sout && t_conv && t_snorm
                       && t_dt && t_a && t_alpha && t_beta && t_anorm;

    out.n_embd  =(int64_t)t_up->dims[0];
    out.n_ff    =(int64_t)t_up->dims[1];
    out.n_expert=(int64_t)t_up->dims[2];
    out.up_exps_off  =t_up->offset;   out.up_exps_type  =t_up->type;
    out.gate_exps_off=t_gate->offset;  out.gate_exps_type=t_gate->type;
    out.down_exps_off=t_down->offset;  out.down_exps_type=t_down->type;
    out.k_top=10;

    if(t_router->type!=30){err="router expected BF16";return false;}
    {
        uint64_t nb=tensor_bytes_for_type(t_router->type,t_router->ne);
        auto buf=load_raw(gguf_path,data_off,t_router->offset,nb,err);
        if(buf.empty()) return false;
        out.ffn_gate_inp.resize(t_router->ne);
        std::memcpy(out.ffn_gate_inp.data(),buf.data(),nb);
        out.router_n_expert=(int64_t)t_router->dims[1];
        out.router_n_embd  =(int64_t)t_router->dims[0];
    }
    if(t_norm->type!=0){err="hc_ffn_norm expected F32";return false;}
    {
        auto buf=load_raw(gguf_path,data_off,t_norm->offset,t_norm->ne*4,err);
        if(buf.empty()) return false;
        out.hc_ffn_norm.resize(t_norm->ne);
        std::memcpy(out.hc_ffn_norm.data(),buf.data(),t_norm->ne*4);
        out.hc_norm_dim=(int64_t)t_norm->ne;
    }

    // SSM tensors (skipped for QSA layers)
    SsmWeights& s=out.ssm;
    s.n_embd=out.n_embd; s.C=10240; s.V=48; s.K=16; s.S=128; s.V_dim=6144;
    if(have_ssm){
    auto lf32=[&](const TI2* ti,std::vector<float>& dst,const char* what)->bool{
        if(ti->type!=0){err=std::string(what)+" expected F32";return false;}
        auto buf=load_raw(gguf_path,data_off,ti->offset,ti->ne*4,err);
        if(buf.empty()) return false;
        dst.resize(ti->ne); std::memcpy(dst.data(),buf.data(),ti->ne*4); return true;
    };
    if(!lf32(t_a,  s.ssm_a,      "ssm_a"))      return false;
    if(!lf32(t_dt, s.ssm_dt_bias,"ssm_dt.bias")) return false;
    if(!lf32(t_snorm,s.ssm_norm, "ssm_norm"))   return false;
    if(!lf32(t_anorm,s.hc_attn_norm,"hc_attn_norm")) return false;
    if(!lf32(t_conv,s.ssm_conv1d,"ssm_conv1d")) return false;
    auto lbf16=[&](const TI2* ti,std::vector<uint16_t>& dst,const char* what)->bool{
        if(ti->type!=30){err=std::string(what)+" expected BF16";return false;}
        auto buf=load_raw(gguf_path,data_off,ti->offset,ti->ne*2,err);
        if(buf.empty()) return false;
        dst.resize(ti->ne); std::memcpy(dst.data(),buf.data(),ti->ne*2); return true;
    };
    if(!lbf16(t_alpha,s.ssm_alpha,"ssm_alpha")) return false;
    if(!lbf16(t_beta, s.ssm_beta, "ssm_beta"))  return false;
        s.qkv_off=t_qkv->offset;   s.qkv_type=t_qkv->type;   s.qkv_rows=(int64_t)t_qkv->dims[1];
    s.gate_off=t_agate->offset; s.gate_type=t_agate->type; s.gate_rows=(int64_t)t_agate->dims[1];
    s.out_off=t_sout->offset;   s.out_type=t_sout->type;   s.out_rows=(int64_t)t_sout->dims[1];
    s.loaded=true;
    } // have_ssm

    // ---- THE SHARED EXPERT: EVERY LAYER HAS ONE, QSA LAYERS INCLUDED.
    //
    // This block used to sit inside `if(have_ssm)`, and `have_ssm` is false for the twelve QSA
    // layers because they carry no `attn_qkv`/`ssm_*` tensors at all.  The result was that
    // `shexp_loaded` stayed false for exactly the layers this loader was extended to serve, and the
    // FFN half - which reads `w.shexp_loaded` before it will touch a shared expert - silently ran a
    // 256-expert mixture with the shared expert dropped.  Nothing faulted and no offset looked
    // wrong; the router ids were identical, the double-norm was identical, and the layer was simply
    // missing a term.  Loading a tensor must not depend on a *different* family of tensors being
    // present, so this is unconditional and checked on its own terms.
    if(!t_shgate || !t_shup || !t_shdown || !t_shginp){
        err="shared expert tensors missing layer "+std::to_string(layer_idx);
        return false;
    }
    out.shexp_gate_off=t_shgate->offset;  out.shexp_gate_type=t_shgate->type;
    out.shexp_up_off  =t_shup->offset;    out.shexp_up_type  =t_shup->type;
    out.shexp_down_off=t_shdown->offset;  out.shexp_down_type=t_shdown->type;
    out.n_ff_shexp=(int64_t)t_shgate->dims[1]; // 640
    // ffn_gate_inp_shexp is BF16 [n_embd]
    if(t_shginp->type!=30){err="ffn_gate_inp_shexp expected BF16";return false;}
    {
        auto ginp_buf=load_raw(gguf_path,data_off,t_shginp->offset,t_shginp->ne*2,err);
        if(ginp_buf.empty()) return false;
        out.shexp_gate_inp.resize(t_shginp->ne);
        std::memcpy(out.shexp_gate_inp.data(),ginp_buf.data(),t_shginp->ne*2);
    }
    out.shexp_loaded=true;
    return true;
}

// ------------------------------------------------------------------ per-layer SSM state
struct GdnSsmState {
    std::vector<float> state;      // [V * S * S]
    std::vector<float> conv_state; // [C * (k-1)] = [10240*3]
    bool initialised=false;
};
// Map layer_idx -> state.  For the reference path one token at a time.
static std::map<int, GdnSsmState> g_ssm_states;
SsmDebugDump* g_ssm_debug = nullptr;
bool g_ssm_use_f32_act = false;

// ------------------------------------------------------------------ SSM forward
// mixed: HC-read output [n_embd]. y_out: ssm_out projection result [n_embd].
static bool ssm_forward_cpu(const GdnLayerWeights& w,
                            const float* mixed, float* y_out, std::string& err) {
    using namespace strata2::core;
    const SsmWeights& s=w.ssm;
    const int64_t n_embd=s.n_embd, C=s.C, V=s.V, K=s.K, S=s.S, V_dim=s.V_dim;
    const int64_t qk=S*K;  // 2048

    GdnSsmState& st=g_ssm_states[w.layer_idx];
    if(!st.initialised){
        st.state.assign((size_t)V*S*S,0.f);
        st.conv_state.assign((size_t)C*3,0.f);
        st.initialised=true;
    }

    // 1. qkv = W_qkv @ mixed  -> [C=10240]
    std::vector<float> qkv(s.qkv_rows);
    {
        uint64_t nb=tensor_bytes_for_type(s.qkv_type,(uint64_t)n_embd*s.qkv_rows);
        auto Wbuf=load_raw(w.gguf_path,w.data_offset,s.qkv_off,nb,err);
        if(Wbuf.empty()) return false;
        if(!gemv_quant(Wbuf.data(),s.qkv_type,s.qkv_rows,n_embd,mixed,qkv.data(),err)) return false;
    }

    if(g_ssm_debug) g_ssm_debug->qkv=qkv;
    // 2. depthwise conv1d k=4 + SiLU
    // GGUF dims [4, 10240]: innermost dim (fastest) = 4 (taps), outer = 10240 (channels)
    // so weight[channel c, tap k] = ssm_conv1d[k + c*4]
    std::vector<float> h(C);
    for(int64_t c=0;c<C;++c){
        // history: [oldest, ..., prev, new]
        float x0=st.conv_state[c*3+0],x1=st.conv_state[c*3+1],x2=st.conv_state[c*3+2];
        float x3=qkv[c];
        float acc = s.ssm_conv1d[c*4+0]*x0 + s.ssm_conv1d[c*4+1]*x1
                  + s.ssm_conv1d[c*4+2]*x2 + s.ssm_conv1d[c*4+3]*x3;
        h[c]=acc/(1.f+std::exp(-acc));  // SiLU
        // shift history
        st.conv_state[c*3+0]=x1; st.conv_state[c*3+1]=x2; st.conv_state[c*3+2]=x3;
    }

    if(g_ssm_debug) g_ssm_debug->post_conv=h;
    // 3. L2-norm q and k per head (K heads x S each).
    // gdn_l2_norm: x /= sqrt(sum(x^2) + eps) over each row of S elements.
    //
    // THE 1/sqrt(S) IS *NOT* APPLIED HERE, AND THAT IS THE ENGINE'S CONTRACT, not a simplification.
    // engine/src/core/layer.cpp gdn_layer() scales q in place only on the LEGACY path:
    //     if (!native_gdn_enabled()) scale_inplace(b.h, qk, 1/sqrt(S), stream);
    // and comments "the legacy recurrence consumes prescaled Q; pinned CUDA applies it after the
    // readout dot.  Keep the scale at that backend-specific boundary to preserve rounding order."
    // `--native` turns `native_gdn_enabled()` on, so the prescale is SKIPPED and
    // `gdn_step_norm_kernel` multiplies the completed readout by rsqrtf(S) instead
    // (engine/src/kernels/cuda/fused_gdn.cu, `oc = (...) * rsqrtf((float) S)`).
    // This reference computes the engine's order; the older one prescaled q and was therefore a
    // reference for a path this build never takes.
    for(int64_t r=0;r<K;++r){
        for(int g2=0;g2<2;++g2){
            float* row=h.data()+(size_t)g2*qk+(size_t)r*S;
            double sum=0.0;
            for(int64_t j=0;j<S;++j) sum+=(double)row[j]*row[j];
            float sc=(float)(1.0/std::sqrt(sum+1e-6));
            for(int64_t j=0;j<S;++j) row[j]*=sc;
        }
    }
    const float sq=1.f/std::sqrt((float)S);   // applied to the readout, below

    if(g_ssm_debug) g_ssm_debug->post_norm=h;
    // 4. alpha = W_alpha @ mixed [V], beta = sigmoid(W_beta @ mixed) [V].
    //    gate[h] = softplus(alpha[h] + dt_bias[h]) * ssm_a[h]
    //    ssm_a < 0 so exp(gate) is in (0,1) — decay factor.
    auto bf16f=[](uint16_t b){uint32_t u=(uint32_t)b<<16;float v;std::memcpy(&v,&u,4);return v;};
    std::vector<float> alpha(V), beta_v(V);
    for(int64_t i=0;i<V;++i){
        float a=0.f,b=0.f;
        const uint16_t* ra=s.ssm_alpha.data()+(size_t)i*n_embd;
        const uint16_t* rb=s.ssm_beta.data() +(size_t)i*n_embd;
        for(int64_t j=0;j<n_embd;++j){
            const float mj = g_ssm_use_f32_act ? mixed[j] : bf16_to_f32_bits(f32_to_bf16_bits(mixed[j]));
            a+=bf16f(ra[j])*mj; b+=bf16f(rb[j])*mj;
        }
        alpha[i]=a;
        beta_v[i]=1.f/(1.f+std::exp(-b));   // sigmoid(W_beta @ x)
    }
    std::vector<float> gate_v(V);
    for(int64_t i=0;i<V;++i){
        float raw=alpha[i]+s.ssm_dt_bias[i];
        float sp=(float)std::log1p(std::exp((double)raw));   // softplus
        gate_v[i]=sp*s.ssm_a[i];
    }

    // 5. Delta-net recurrence (gdn_step).
    //    State Sh[S×S] stored row-major: Sh[r*S+j].
    //    sk[j]  = sum_r Sh[r*S+j] * k[r]      (Sh.T @ k)
    //    d[j]   = (v[j] - sk[j]) * beta_h      (delta, write-strength gated)
    //    Sh    += outer(k, d)                   (rank-1 update)
    //    o[j]   = sum_r Sh[r*S+j] * q[r]       (Sh.T @ q, NOT v)
    //    decay  = exp(gate_v[h])
    const float* q_ptr=h.data();
    const float* k_ptr=h.data()+qk;
    const float* v_ptr=h.data()+2*qk;
    std::vector<float> o(V_dim,0.f);
    std::vector<float> sk_buf(S), d_buf(S);
    for(int64_t i=0;i<V;++i){
        const int64_t qh_i=i%K;
        const float* qi=q_ptr+qh_i*S;
        const float* ki=k_ptr+qh_i*S;
        const float* vi=v_ptr+i*S;
        float* Si=st.state.data()+(size_t)i*S*S;
        float* oi=o.data()+i*S;
        float dec=std::exp(gate_v[i]);
        for(int64_t a2=0;a2<S*S;++a2) Si[a2]*=dec;
        // sk = Sh.T @ k
        for(int64_t j=0;j<S;++j){
            float acc=0.f;
            for(int64_t r=0;r<S;++r) acc+=Si[r*S+j]*ki[r];
            sk_buf[j]=acc;
        }
        // d = (v - sk) * beta
        float bh=beta_v[i];
        for(int64_t j=0;j<S;++j) d_buf[j]=(vi[j]-sk_buf[j])*bh;
        // Sh += outer(k, d)
        for(int64_t r=0;r<S;++r){ float kr=ki[r]; for(int64_t j=0;j<S;++j) Si[r*S+j]+=kr*d_buf[j]; }
        // o = Sh.T @ q, then the 1/sqrt(S) the engine puts here rather than on q
        for(int64_t j=0;j<S;++j){
            float acc=0.f;
            for(int64_t r=0;r<S;++r) acc+=Si[r*S+j]*qi[r];
            oi[j]=acc*sq;
        }
    }

    if(g_ssm_debug) g_ssm_debug->post_step_o=o;
    // 6. z = W_gate @ mixed  -> [V_dim=6144]
    std::vector<float> z(V_dim);
    {
        uint64_t nb=tensor_bytes_for_type(s.gate_type,(uint64_t)n_embd*s.gate_rows);
        auto Wbuf=load_raw(w.gguf_path,w.data_offset,s.gate_off,nb,err);
        if(Wbuf.empty()) return false;
        if(!gemv_quant(Wbuf.data(),s.gate_type,s.gate_rows,n_embd,mixed,z.data(),err)) return false;
    }

    if(g_ssm_debug) g_ssm_debug->z=z;
    // 7. y = rms_norm_per_head(o) * ssm_norm * sigmoid(z)
    std::vector<float> y(V_dim);
    for(int64_t i=0;i<V;++i){
        const float* oi=o.data()+i*S;
        float* yi=y.data()+i*S;
        double sum2=0.0;
        for(int64_t j=0;j<S;++j) sum2+=(double)oi[j]*oi[j];
        float sc=(float)(1.0/std::sqrt(sum2/(double)S+1e-6));
        for(int64_t j=0;j<S;++j){
            float sig=1.f/(1.f+std::exp(-z[i*S+j]));
            yi[j]=oi[j]*sc*s.ssm_norm[j]*sig;
        }
    }

    if(g_ssm_debug) g_ssm_debug->y=y;
    // 8. ssm_out = W_out @ y  -> [n_embd]
    {
        uint64_t nb=tensor_bytes_for_type(s.out_type,(uint64_t)V_dim*s.out_rows);
        auto Wbuf=load_raw(w.gguf_path,w.data_offset,s.out_off,nb,err);
        if(Wbuf.empty()) return false;
        if(!gemv_quant(Wbuf.data(),s.out_type,s.out_rows,V_dim,y.data(),y_out,err)) return false;
    }
    return true;
}

// ------------------------------------------------------------------ MoE forward
static bool moe_forward_cpu(const GdnLayerWeights& w,
                            const float* input, float* output,
                            int* top_expert_ids, std::string& err) {
    using namespace strata2::core;
    const int64_t n_embd=w.n_embd, n_ff=w.n_ff;
    const int64_t n_expert=w.router_n_expert, k_top=w.k_top;

    // NO SECOND NORM.  `input` is the HC read's `mixed`, and the engine feeds exactly that to the
    // router: `gr_read` normalizes each residual stream on the way IN with `hc_ffn_norm.weight`
    // (layer.cpp:1560-1593, RMS_EPS 1e-6), returns `mixed`, and `moe_route(..., bb.mixed, ...)`
    // (layer.cpp:1594) hands it to `project_bf16` unchanged (layer.cpp:407/417).  `ffn_norm.weight`
    // is not in the pack at all, so there is no second norm to apply - and applying `hc_ffn_norm`
    // here a second time moved the layer-10 router logits by ~7e-3 relative.  `x_norm` keeps its name
    // because every projection below consumes it; it is a copy, not a normalization.
    std::vector<float> x_norm(n_embd);
    std::memcpy(x_norm.data(),input,(size_t)n_embd*sizeof(float));

    // Engine contract (layer.cpp moe_route): the router weight is BF16, so the
    // activation is cast to BF16 before the projection, not kept as f32.
    std::vector<uint16_t> x_bf16(n_embd);
    for (int64_t j=0;j<n_embd;++j) x_bf16[j]=f32_to_bf16_bits(x_norm[j]);
    std::vector<float> logits(n_expert);
    for(int64_t r=0;r<n_expert;++r){
        const uint16_t* row=w.ffn_gate_inp.data()+(size_t)r*w.router_n_embd;
        float acc=0.f;
        for(int64_t j=0;j<w.router_n_embd;++j)
            acc+=bf16_to_f32_bits(row[j])*bf16_to_f32_bits(x_bf16[j]);
        logits[r]=acc;
    }

    std::vector<float> probs(logits.begin(),logits.end());
    softmax_cpu(probs.data(),n_expert);

    std::vector<int> idx(n_expert);
    std::iota(idx.begin(),idx.end(),0);
    std::partial_sort(idx.begin(),idx.begin()+k_top,idx.end(),
                      [&](int a,int b){return probs[a]>probs[b];});
    if(top_expert_ids)
        for(int i=0;i<k_top;++i) top_expert_ids[i]=idx[i];


    auto dt_up  =gguf_to_dtype(w.up_exps_type);
    auto dt_gate=gguf_to_dtype(w.gate_exps_type);
    auto dt_down=gguf_to_dtype(w.down_exps_type);
    const int64_t urb=(int64_t)(block_bytes(dt_up)   *(n_embd/block_elems(dt_up)));
    const int64_t grb=(int64_t)(block_bytes(dt_gate)*(n_embd/block_elems(dt_gate)));
    const int64_t drb=(int64_t)(block_bytes(dt_down)*(n_ff  /block_elems(dt_down)));
    const int64_t ueb=n_ff*urb, geb=n_ff*grb, deb=n_embd*drb;

    std::vector<float> acc(n_embd,0.f);
    std::vector<float> up_row(n_embd),gate_row(n_embd),h(n_ff),down_rf(n_ff);
    std::vector<uint8_t> eu(ueb),eg(geb),ed(deb);
    // Engine path: the up/gate projections consume a Q8 image of x_norm, the
    // down projection a Q8 image of h. Quantise once per expert (same as the
    // engine's per-projection activation quantize).
    const bool up_q    = has_quant_dot(dt_up);
    const bool gate_q  = has_quant_dot(dt_gate);
    const bool down_q  = has_quant_dot(dt_down);
    std::vector<uint8_t> xq80, xq8k;
    if (up_q || gate_q) {
        xq80.resize((size_t)strata2::core::q8_0_buf_bytes(n_embd));
        xq8k.resize((size_t)strata2::core::q8_k_buf_bytes(n_embd));
        strata2::core::quantize_q8_0(x_norm.data(), xq80.data(), n_embd);
        strata2::core::quantize_q8_k(x_norm.data(), xq8k.data(), n_embd);
    }
    std::vector<uint8_t> hq80, hq8k;
    if (down_q) {
        hq80.resize((size_t)strata2::core::q8_0_buf_bytes(n_ff));
        hq8k.resize((size_t)strata2::core::q8_k_buf_bytes(n_ff));
    }

    std::ifstream f(w.gguf_path,std::ios::binary);
    if(!f){err="reopen "+w.gguf_path;return false;}

    // renormalise top-k weights so they sum to 1
    float wsum=0.f;
    for(int ki=0;ki<k_top;++ki) wsum+=probs[idx[ki]];
    if(wsum<1e-9f) wsum=1e-9f;
    const float winv=1.f/wsum;

    for(int ki=0;ki<k_top;++ki){
        int e=idx[ki]; float we=probs[e]*winv;
        f.seekg((std::streamoff)(w.data_offset+w.up_exps_off  +(uint64_t)e*ueb)); f.read((char*)eu.data(),(std::streamsize)ueb); if(!f.good()){err="up expert "+std::to_string(e);return false;}
        f.seekg((std::streamoff)(w.data_offset+w.gate_exps_off+(uint64_t)e*geb)); f.read((char*)eg.data(),(std::streamsize)geb); if(!f.good()){err="gate expert "+std::to_string(e);return false;}
        f.seekg((std::streamoff)(w.data_offset+w.down_exps_off+(uint64_t)e*deb)); f.read((char*)ed.data(),(std::streamsize)deb); if(!f.good()){err="down expert "+std::to_string(e);return false;}
        for(int64_t r=0;r<n_ff;++r){
            float du,dg;
            if (up_q)   du=strata2::core::gemv_row_quant(dt_up,  eu.data()+r*urb,  n_embd, xq80.data(), xq8k.data());
            else       {if(!dequantize(dt_up,  eu.data()+r*urb,up_row.data(),n_embd)){err="dq up";return false;}
                        du=0.f; for(int64_t j=0;j<n_embd;++j) du+=up_row[j]*x_norm[j];}
            if (gate_q) dg=strata2::core::gemv_row_quant(dt_gate,eg.data()+r*grb,  n_embd, xq80.data(), xq8k.data());
            else       {if(!dequantize(dt_gate,eg.data()+r*grb,gate_row.data(),n_embd)){err="dq gate";return false;}
                        dg=0.f; for(int64_t j=0;j<n_embd;++j) dg+=gate_row[j]*x_norm[j];}
            h[r]=(dg/(1.f+std::exp(-dg)))*du;
        }
        // quantise h AFTER fill
        if (down_q) {
            strata2::core::quantize_q8_0(h.data(), hq80.data(), n_ff);
            strata2::core::quantize_q8_k(h.data(), hq8k.data(), n_ff);
        }
        if (down_q) {
            for(int64_t r=0;r<n_embd;++r)
                acc[r]+=we*strata2::core::gemv_row_quant(dt_down, ed.data()+r*drb, n_ff, hq80.data(), hq8k.data());
        } else {
        for(int64_t r=0;r<n_embd;++r){
            if(!dequantize(dt_down,ed.data()+r*drb,down_rf.data(),n_ff)){err="dq down";return false;}
            float dot=0.f;
            for(int64_t j=0;j<n_ff;++j) dot+=down_rf[j]*h[j];
            acc[r]+=we*dot;
        }
        }
    }
    for(int64_t i=0;i<n_embd;++i) output[i]=input[i]+acc[i];

    // ---- shared expert (always-active, added plainly to routed sum)
    // h = silu(gate_shexp @ x_norm) * (up_shexp @ x_norm)
    // h = down_shexp @ h
    // g = sigmoid(ffn_gate_inp_shexp · x_norm)  (scalar, BF16 [n_embd])
    // output += h * g
    if(g_shexp_enabled && w.shexp_loaded && w.n_ff_shexp > 0){
        const int64_t n_sh = w.n_ff_shexp; // 640
        const float* sh_in = g_shexp_raw_input ? input : x_norm.data();
        // gate_shexp @ x_norm -> sh_gate [n_sh]
        std::vector<float> sh_gate(n_sh), sh_up(n_sh);
        {
            uint64_t nb=tensor_bytes_for_type(w.shexp_gate_type,(uint64_t)n_embd*n_sh);
            auto Wbuf=load_raw(w.gguf_path,w.data_offset,w.shexp_gate_off,nb,err);
            if(Wbuf.empty()) return false;
            if(!gemv_quant(Wbuf.data(),w.shexp_gate_type,n_sh,n_embd,sh_in,sh_gate.data(),err)) return false;
        }
        // up_shexp @ x_norm -> sh_up [n_sh]
        {
            uint64_t nb=tensor_bytes_for_type(w.shexp_up_type,(uint64_t)n_embd*n_sh);
            auto Wbuf=load_raw(w.gguf_path,w.data_offset,w.shexp_up_off,nb,err);
            if(Wbuf.empty()) return false;
            if(!gemv_quant(Wbuf.data(),w.shexp_up_type,n_sh,n_embd,sh_in,sh_up.data(),err)) return false;
        }
        // h = silu(sh_gate) * sh_up
        std::vector<float> sh_h(n_sh);
        for(int64_t i=0;i<n_sh;++i){
            float g=sh_gate[i];
            sh_h[i]=(g/(1.f+std::exp(-g)))*sh_up[i];
        }
        // down_shexp @ sh_h -> sh_out [n_embd]
        std::vector<float> sh_out(n_embd);
        {
            uint64_t nb=tensor_bytes_for_type(w.shexp_down_type,(uint64_t)n_sh*n_embd);
            auto Wbuf=load_raw(w.gguf_path,w.data_offset,w.shexp_down_off,nb,err);
            if(Wbuf.empty()) return false;
            if(!gemv_quant(Wbuf.data(),w.shexp_down_type,n_embd,n_sh,sh_h.data(),sh_out.data(),err)) return false;
        }
        // scalar gate: g = sigmoid(ffn_gate_inp_shexp . x_norm)
        auto bf16f2=[](uint16_t b2){uint32_t u=(uint32_t)b2<<16;float v;std::memcpy(&v,&u,4);return v;};
        float scalar_g=0.f;
        for(int64_t j=0;j<n_embd;++j) scalar_g+=bf16f2(w.shexp_gate_inp[j])*sh_in[j];
        scalar_g=1.f/(1.f+std::exp(-scalar_g));
        // add to output
        for(int64_t i=0;i<n_embd;++i) output[i]+=sh_out[i]*scalar_g;
    }
    return true;
}

// ------------------------------------------------------------------ public entry
bool gdn_layer_forward_cpu(const GdnLayerWeights& w,
                           const float* input, float* output,
                           float* ssm_out_proj,
                           int* top_expert_ids, std::string& err) {
    // SSM half uses attn HC-read (mixed from hc_attn)
    if(w.ssm.loaded && ssm_out_proj){
        if(!ssm_forward_cpu(w,input,ssm_out_proj,err)) return false;
    } else if(ssm_out_proj){
        for(int64_t i=0;i<w.n_embd;++i) ssm_out_proj[i]=0.f;
    }
    // MoE half
    if(!moe_forward_cpu(w,input,output,top_expert_ids,err)) return false;
    return true;
}

// Legacy 4-arg overload for existing M3 test.
bool gdn_layer_forward_cpu(const GdnLayerWeights& w,
                           const float* input, float* output,
                           int* top_expert_ids, std::string& err) {
    return moe_forward_cpu(w,input,output,top_expert_ids,err);
}

void gdn_ssm_states_reset() { g_ssm_states.clear(); }

} // namespace strata2::layers::qwen
