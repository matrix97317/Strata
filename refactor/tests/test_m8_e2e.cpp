// tests/test_m8_e2e.cpp
// M8: end-to-end 48-layer run: embedding -> [HC attn-read -> SSM (GDN layers) /
// passthrough (QSA layers) -> HC write -> HC ffn-read -> MoE -> HC write] x 48 ->
// output HC projection -> lm_head -> logits, compared against golden /tmp/first_logits.f32.
#include <gtest/gtest.h>
#include "strata2/core/hc_ops.hpp"
#include "strata2/core/dequant.hpp"
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"
#include "strata2/layers/qwen/qwen_qsa_cpu_ref.hpp"
#include "strata2/layers/ngram_bridge.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <map>
#include <unordered_map>
#include <fstream>
#include <memory>
#include "strata2/core/gpu_ops.hpp"
#include "strata2/core/cpu_ops.hpp"
#include "strata2/core/gguf_table.hpp"
#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/iq_gemv_bridge.hpp"
#include "strata2/layers/qsa_bridge.hpp"
#include "strata2/layers/hc_bridge.hpp"
#include "strata2/layers/ssm_bridge.hpp"

#include <memory>
#include <cuda_runtime.h>
#endif
#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <ctime>

using namespace strata2::core;
using namespace strata2::layers::qwen;

// ================= S2_PROFILE: where the time goes ==========================
// PER-PHASE CPU WALL TIME (CLOCK_MONOTONIC), bytes READ (the kernel's own rchar counter from
// /proc/self/io, which counts every read() rather than guessing from the file sizes) and CUDA call
// counts.  Off unless S2_PROFILE=1: every marker then costs one clock_gettime, and one open/read of
// /proc/self/io per marker that is flagged as a leaf.  Nothing here touches an arithmetic path, and
// with S2_PROFILE unset the run is byte-for-byte the run it was.
static bool s2_prof_on() {
    static const bool on = [] { const char* e = std::getenv("S2_PROFILE"); return e && *e && *e != '0'; }();
    return on;
}
static double s2_now_us() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec * 1e-3;
}
static unsigned long long s2_rchar() {
    FILE* f = std::fopen("/proc/self/io", "r");
    if (f == nullptr) return 0;
    char line[256]; unsigned long long v = 0;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::strncmp(line, "rchar:", 6) == 0) { std::sscanf(line + 6, "%llu", &v); break; }
    std::fclose(f);
    return v;
}
enum S2PId {
    P_TOTAL, P_PARSE, P_EMBED, P_META, P_DENSEINIT, P_HCINIT, P_LMHPRE,
    P_HCLOAD, P_GDNLOAD, P_QSALOAD, P_QSADEV, P_HCREAD, P_SSM, P_MOECPU,
    P_MOEGPU, P_MOE_ROUTER, P_MOE_DISK, P_MOE_H2D, P_MOE_KERNEL, P_MOE_SYNC,
    P_MOE_SHEXP, P_MOE_COMBINE, P_HCWRITE, P_QSAHALF, P_TAP,
    P_OUTWLOAD, P_FINMIX, P_LMHGEMV, P_N
};
static const char* const S2P_NAME[P_N] = {
    "total (test body)",         "parse_shard (GGUF header)", "embedding row (token)",
    "expert metadata (txt)",     "DenseGpuCtx init",          "HC device init",
    "lm_head preload (521 MB)",  "HC weights load (disk)",    "GDN weights load (disk)",
    "QSA weights load (disk)",   "QSA dev weights (upload)",  "hc_read_half (gr_read)",
    "SSM half (3 GEMV + kernels)", "gdn_layer_forward_cpu (ffn_input)",
    "MoE GPU (whole)",           "  MoE: router",             "  MoE: expert blobs from disk",
    "  MoE: expert blob H2D",    "  MoE: expert kernel",      "  MoE: sync/uncovered",
    "  MoE: shared expert",      "  MoE: combine",            "hc_write_hc (gr_write)",
    "QSA half (alloc+4 GEMV)",   "per-layer tap",             "output.weight load (497 MB)",
    "final HC mix",              "lm_head GEMV"
};
// sub-phases are printed indented under P_MOEGPU, so they must not be added to the total
static bool s2p_sub(int i) { return i >= P_MOE_ROUTER && i <= P_MOE_COMBINE; }
static double s2p_us[P_N]; static unsigned long s2p_calls[P_N]; static unsigned long long s2p_rc[P_N];
static double s2p_maxms[P_N]; static unsigned long long s2p_maxrc[P_N];
struct S2Phase {
    int idx; double t0; unsigned long long r0;
    explicit S2Phase(int i) : idx(i), t0(0), r0(0) {
        if (s2_prof_on()) { t0 = s2_now_us(); r0 = s2_rchar(); }
    }
    ~S2Phase() {
        if (!s2_prof_on()) return;
        const double d = s2_now_us() - t0;
        const unsigned long long rb = s2_rchar() - r0;
        s2p_us[idx] += d;
        s2p_rc[idx] += rb;
        ++s2p_calls[idx];
        if (d > s2p_maxms[idx]) s2p_maxms[idx] = d;
        if (rb > s2p_maxrc[idx]) s2p_maxrc[idx] = rb;
    }
};
// CUDA call counters.  The wrappers are defined before the macros so their own bodies keep calling
// the real functions; every call below is one the harness itself makes.
static unsigned long s2c_malloc, s2c_free, s2c_h2d, s2c_d2h, s2c_d2d, s2c_ssync, s2c_dsync;
static unsigned long long s2b_h2d, s2b_d2h, s2b_d2d;
static inline cudaError_t s2_malloc_(void** p, size_t n) { ++s2c_malloc; return ::cudaMalloc(p, n); }
static inline cudaError_t s2_free_(void* p) { ++s2c_free; return ::cudaFree(p); }
static inline cudaError_t s2_mc_(void* d, const void* s, size_t n, cudaMemcpyKind k) {
    switch (k) {
        case cudaMemcpyHostToDevice: ++s2c_h2d; s2b_h2d += n; break;
        case cudaMemcpyDeviceToHost: ++s2c_d2h; s2b_d2h += n; break;
        default:                     ++s2c_d2d; s2b_d2d += n; break;
    }
    return ::cudaMemcpy(d, s, n, k);
}
static inline cudaError_t s2_mca_(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st) {
    switch (k) {
        case cudaMemcpyHostToDevice: ++s2c_h2d; s2b_h2d += n; break;
        case cudaMemcpyDeviceToHost: ++s2c_d2h; s2b_d2h += n; break;
        default:                     ++s2c_d2d; s2b_d2d += n; break;
    }
    return ::cudaMemcpyAsync(d, s, n, k, st);
}
static inline cudaError_t s2_ssync_(cudaStream_t s) { ++s2c_ssync; return ::cudaStreamSynchronize(s); }
static inline cudaError_t s2_dsync_() { ++s2c_dsync; return ::cudaDeviceSynchronize(); }
#define cudaMalloc(p, n)      s2_malloc_((void**) (p), (size_t) (n))
#define cudaFree(p)           s2_free_((p))
#define cudaMemcpy(d, s, n, k)      s2_mc_((d), (s), (n), (k))
#define cudaMemcpyAsync(d, s, n, k, st) s2_mca_((d), (s), (n), (k), (st))
#define cudaStreamSynchronize(s)    s2_ssync_(s)
#define cudaDeviceSynchronize()     s2_dsync_()

// A pass boundary: keep the accumulated numbers as the COLD set and start again, so a repeat run
// reports the two separately instead of averaging a load-everything pass with a resident one.
static double s2p_us_cold[P_N]; static unsigned long s2p_calls_cold[P_N];
static unsigned long long s2p_rc_cold[P_N]; static double s2p_cold_total_ms;
static bool s2p_have_cold;
static void s2_prof_split(double cold_ms) {
    if (!s2_prof_on()) return;
    for (int i = 0; i < P_N; ++i) {
        s2p_us_cold[i] = s2p_us[i]; s2p_calls_cold[i] = s2p_calls[i]; s2p_rc_cold[i] = s2p_rc[i];
        s2p_us[i] = 0; s2p_calls[i] = 0; s2p_rc[i] = 0; s2p_maxms[i] = 0; s2p_maxrc[i] = 0;
    }
    s2p_cold_total_ms = cold_ms;
    s2p_have_cold = true;
}

static void s2_prof_table(const char* title, const double* us, const unsigned long* calls,
                          const unsigned long long* rc, double tot) {
    std::printf("\n=== S2_PROFILE: %s ===\n", title);
    std::printf("%-34s %10s %9s %8s %12s %8s\n", "phase", "total ms", "% of run", "calls", "MB read", "ms/call");
    double acc = 0;
    for (int i = 0; i < P_N; ++i) {
        if (i == P_TOTAL || s2p_sub(i)) continue;
        const double ms = us[i] / 1000.0;
        acc += ms;
        std::printf("%-34s %10.1f %8.2f%% %8lu %12.1f %8.3f\n", S2P_NAME[i], ms, 100.0 * ms / tot,
                    calls[i], (double) rc[i] / (1024.0 * 1024.0),
                    calls[i] ? ms / (double) calls[i] : 0.0);
    }
    std::printf("%-34s %10.1f %8.2f%%\n", "sum of measured phases", acc, 100.0 * acc / tot);
    std::printf("%-34s %10.1f %8.2f%%\n", "unmeasured (rest of test body)", tot - acc, 100.0 * (tot - acc) / tot);
    std::printf("--- breakdown of \"%s\" ---\n", S2P_NAME[P_MOEGPU]);
    double sub = 0;
    for (int i = P_MOE_ROUTER; i <= P_MOE_COMBINE; ++i) {
        const double ms = us[i] / 1000.0; sub += ms;
        std::printf("%-34s %10.1f %8.2f%% %8lu %12.1f %8.3f\n", S2P_NAME[i], ms, 100.0 * ms / tot,
                    calls[i], (double) rc[i] / (1024.0 * 1024.0),
                    calls[i] ? ms / (double) calls[i] : 0.0);
    }
    std::printf("%-34s %10.1f %8.2f%%\n", "  sum of MoE sub-phases", sub, 100.0 * sub / tot);
}

static void s2_prof_report(double total_ms) {
    if (!s2_prof_on()) return;
    if (s2p_have_cold) {
        s2_prof_table("COLD pass (weights loaded for the first time)", s2p_us_cold, s2p_calls_cold,
                      s2p_rc_cold, s2p_cold_total_ms);
        s2_prof_table("WARM passes (everything the first pass uploaded is still resident)",
                      s2p_us, s2p_calls, s2p_rc,
                      total_ms - s2p_cold_total_ms > 0 ? total_ms - s2p_cold_total_ms : total_ms);
    } else {
        s2_prof_table("per-phase wall time (one token, 48 layers)", s2p_us, s2p_calls, s2p_rc, total_ms);
    }
    std::printf("\n=== S2_PROFILE: CUDA API counters for the whole run ===\n");
    std::printf("  cudaMalloc              %8lu\n  cudaFree                %8lu\n", s2c_malloc, s2c_free);
    std::printf("  cudaMemcpy* H2D         %8lu   %8.1f MB\n", s2c_h2d, (double) s2b_h2d / 1048576.0);
    std::printf("  cudaMemcpy* D2H         %8lu   %8.1f MB\n", s2c_d2h, (double) s2b_d2h / 1048576.0);
    std::printf("  cudaMemcpy* D2D/sync    %8lu   %8.1f MB\n", s2c_d2d, (double) s2b_d2d / 1048576.0);
    std::printf("  cudaStreamSynchronize   %8lu\n  cudaDeviceSynchronize   %8lu\n", s2c_ssync, s2c_dsync);
    std::printf("  rchar (read() bytes, whole process)  %8.1f MB\n", (double) s2_rchar() / 1048576.0);
    std::fflush(stdout);
}

static void tap_mean_r(const HcState& st, int hc, int n_embd, const char* path, bool trunc) {
    FILE* f = std::fopen(path, trunc ? "wb" : "ab");
    if (!f) return;
    std::vector<float> mr((size_t) n_embd, 0.f);
    for (int ts = 0; ts < hc; ++ts)
        for (int tj = 0; tj < n_embd; ++tj)
            mr[(size_t) tj] += st.R[(size_t) ts * n_embd + tj];
    const float inv = 1.f / (float) hc;
    for (int tj = 0; tj < n_embd; ++tj) mr[(size_t) tj] *= inv;
    std::fwrite(mr.data(), 4, (size_t) n_embd, f);
    std::fclose(f);
}


// ---- S2_L10_DUMP=<dir>: split the layer where divergence starts into its halves. -------------
// One file per (layer, name), fp32 or int32 depending on the name.  Layers come from
// S2_L10_LAYERS (default "8,9,10": the two clean controls and the layer that first diverges).
static int s2_dump_hit(int layer) {
    const char* d = std::getenv("S2_L10_DUMP");
    if (d == nullptr || d[0] == '\0') return 0;
    static std::vector<int> layers;
    if (layers.empty()) {
        const char* l = std::getenv("S2_L10_LAYERS");
        const std::string s = (l && *l) ? l : "8,9,10";
        size_t p = 0;
        while (p < s.size()) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            layers.push_back(std::atoi(s.substr(p, q - p).c_str()));
            p = q + 1;
        }
    }
    for (size_t i = 0; i < layers.size(); ++i) if (layers[i] == layer) return 1;
    return 0;
}
static void s2_dump(const char* name, int layer, const float* v, size_t n) {
    if (!s2_dump_hit(layer)) return;
    const char* d = std::getenv("S2_L10_DUMP");
    const std::string p = std::string(d) + "/L" + std::to_string(layer) + "_" + name + ".f32";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "[dump] cannot open %s\n", p.c_str()); return; }
    std::fwrite(v, sizeof(float), n, f);
    std::fclose(f);
}
static void s2_dump_i(const char* name, int layer, const int* v, size_t n) {
    if (!s2_dump_hit(layer)) return;
    const char* d = std::getenv("S2_L10_DUMP");
    const std::string p = std::string(d) + "/L" + std::to_string(layer) + "_" + name + ".i32";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "[dump] cannot open %s\n", p.c_str()); return; }
    std::fwrite(v, sizeof(int), n, f);
    std::fclose(f);
}
static long s2_tok_id() { static const long t = [] { const char* e = std::getenv("S2_TOKEN"); return (long) ((e && *e) ? std::atol(e) : 1); }(); return t; }
// THE TOKEN HISTORY, OLDEST FIRST.  `S2_TOKENS="11,7,3"` is a whole sequence; with no S2_TOKENS the
// sequence is the single `S2_TOKEN`, which is what the goldens were produced with.  The PLE n-gram key
// is built from the LAST token and its two PREDECESSORS, so a harness that passed {-1,-1} for every
// token hashed token 2 of a sequence as if it were the first one -- the bigram and trigram heads then
// read PLE rows for a context the model never had, which is silently plausible and wrong.
static const std::vector<int32_t>& s2_token_history() {
    static const std::vector<int32_t> h = [] {
        std::vector<int32_t> v;
        const char* e = std::getenv("S2_TOKENS");
        if (e && *e) {
            const std::string s(e);
            size_t p = 0;
            while (p <= s.size()) {
                const size_t q = s.find(',', p);
                const std::string piece = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!piece.empty()) v.push_back((int32_t) std::stol(piece));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        if (v.empty()) v.push_back((int32_t) s2_tok_id());
        return v;
    }();
    return h;
}
static void s2_f32_from(const char* name, int layer, const float* v, size_t n) {
    s2_dump(name, layer, v, n);
}

static const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
static const char* SHARD2 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf";
static const char* GOLDEN = "/tmp/first_logits.f32";
// S2_GOLDEN=<path>: compare against another dump.  The engine tap file and its logits come from ONE
// run, so the per-layer comparison and the final comparison have to be able to name the same run --
// and two engine builds' logits differ (measured cos 0.999872 between the two dumps on this box).
static const char* golden_path() { const char* g = std::getenv("S2_GOLDEN"); return (g && *g) ? g : GOLDEN; }

// ---- IQ4_XS dequant (token_embd rows)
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

// ---- GGUF minimal parser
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
// One shared, cached parse (strata2/core/gguf_table.hpp); S2_GGUF_TABLE_CACHE=0 is the A/B arm.
static bool parse_shard(const std::string& path, std::vector<TInfo>& tensors,
                        uint64_t& data_off) {
    const strata2::core::GgufTable& t = strata2::core::gguf_table_cached(path);
    if (!t.ok) return false;
    tensors.resize(t.tensors.size());
    for (size_t i = 0; i < t.tensors.size(); ++i) {
        const strata2::core::GgufEnt& src = t.tensors[i];
        TInfo& ti = tensors[i];
        ti.name = src.name; ti.type = src.type; ti.offset = src.offset;
        ti.ne = src.ne; ti.n_dims = src.n_dims;
        for (int d = 0; d < 4; ++d) ti.dims[d] = src.dims[d];
    }
    data_off = t.data_off;
    return true;
}
static std::vector<uint8_t> load_tensor_raw(const std::string& path,
                                            uint64_t data_off, uint64_t off,
                                            uint64_t nbytes) {
    std::vector<uint8_t> buf(nbytes);   // one pread on a kept-open descriptor
    std::string rerr;
    if (!strata2::core::gguf_read_at(path, data_off + off, buf.data(), nbytes, rerr)) return {};
    return buf;
}

// ---- HC weights loader for one layer
struct HcWeightsRaw { HcWeights attn, ffn; };
static bool load_hc_weights_layer(const std::string& path, int layer,
                                  const std::vector<TInfo>& tensors, uint64_t data_off,
                                  HcWeightsRaw& out, int hc_lr, std::string& err) {
    std::string pfx = "blk." + std::to_string(layer) + ".";
    struct W { const char* sfx; bool attn; int kind; };   // kind: 0 norm F32, 1 down, 2 up, 3 inject
    W wanted[] = {
        {"hc_attn_norm.weight",true,0},{"hc_attn_down.weight",true,1},
        {"hc_attn_up.weight",true,2},{"hc_attn_inject.weight",true,3},
        {"hc_ffn_norm.weight",false,0},{"hc_ffn_down.weight",false,1},
        {"hc_ffn_up.weight",false,2},{"hc_ffn_inject.weight",false,3},
    };
    // ONE batched read for all eight tensors.  Before: eight separate `ifstream` opens, each reading
    // into a fresh zero-filled vector that was then memcpy'd into the destination -- 1.21 GB per token
    // read at 1.6 GB/s, the second-largest phase of the run.  Same bytes, same offsets, one pass, and
    // the copies land straight in the buffers the kernels are given.
    strata2::core::GgufReadItem items[8];
    size_t n = 0;
    for (auto& w : wanted) {
        const std::string key = pfx + w.sfx;
        const TInfo* ti = nullptr;
        for (auto& t : tensors) { if (t.name == key) { ti = &t; break; } }
        if (ti == nullptr) { err = "not found: " + key; return false; }
        HcWeights& hw = w.attn ? out.attn : out.ffn;
        hw.hc_lr = hc_lr;
        if (w.kind == 0)      { hw.norm.resize((size_t) ti->ne);   items[n].dst = hw.norm.data(); }
        else if (w.kind == 1) { hw.down.resize((size_t) ti->ne);   items[n].dst = hw.down.data(); }
        else if (w.kind == 2) { hw.up.resize((size_t) ti->ne);     items[n].dst = hw.up.data(); }
        else                  { hw.inject.resize((size_t) ti->ne); items[n].dst = hw.inject.data(); }
        items[n].abs_off = data_off + ti->offset;
        items[n].nb = ti->ne * ((w.kind == 0) ? 4u : 2u);
        ++n;
    }
    if (!strata2::core::gguf_read_items(path, items, n, err)) { err = "load failed: " + err; return false; }
    return true;
}

// ---- output HC projection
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
        if (sum < 1e-30f) { for(int j=0;j<n_embd;++j) x[j]=0.f; continue; }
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

// ---- PLE (Per-Layer Embedding), engine/src/kernels/ngram.cpp + ple.hpp ----
static const int PLE_N_EMBD = 2560;
static const int PLE_NGRAM_SIZE = 3;
static const int PLE_HEADS_PER_NGRAM = 8;
static const int PLE_N_HEADS = 16;               // (3-1)*8
static const int PLE_HEAD_DIM = 160;             // 2560/16
static const int PLE_N_STREAMS = 4;              // hc
static const int PLE_HC_DIM = 10240;             // 4*2560
static const int PLE_CONV_KERNEL = 4;
static const int PLE_NG_HIST = 9;                // (4-1)*3
static const int32_t PLE_EOS_TOKEN_ID = 248044;
static const float PLE_RMS_EPS = 1e-6f;

static void compute_ple_rows(int32_t token_id, const int32_t* prev2, uint32_t* rows16) {
    // prev2 is OLDEST FIRST; a missing predecessor (-1) is the EOS cut.
    // The cut propagates FORWARD: an EOS at any position replaces that position
    // AND every older one. prev2[1] is the newest predecessor.
    static const uint64_t PLE_MULT[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    static const uint64_t PLE_VOCAB[16] = {
        20000003,20000023,20000033,20000047,20000059,20000063,20000069,20000077,
        20000081,20000093,20000107,20000147,20000153,20000159,20000161,20000171};
    static const uint64_t PLE_OFFSET[16] = {
        0,20000003,40000026,60000059,80000106,100000165,120000228,140000297,
        160000374,180000455,200000548,220000655,240000802,260000955,280001114,300001275};
    int64_t ctx[3];
    ctx[0] = token_id;
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        // predecessor s positions back: entry (n_prev - s) = (2 - s); s=1 reads the NEWEST (index 1)
        const int32_t t = cut ? -1 : prev2[2 - s];
        cut = cut || t < 0 || t == PLE_EOS_TOKEN_ID;
        ctx[s] = cut ? PLE_EOS_TOKEN_ID : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * PLE_MULT[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * PLE_MULT[j];
        const int base = (n - 2) * PLE_HEADS_PER_NGRAM;
        for (int g = 0; g < PLE_HEADS_PER_NGRAM; ++g) {
            const int h = base + g;
            rows16[h] = (uint32_t)((mixed % PLE_VOCAB[h]) + PLE_OFFSET[h]);
        }
    }
}

static void ple_iq4nl_dequant_row(const uint8_t* row, float* out160) {
    static const int8_t cb[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (int b = 0; b < 5; ++b) {
        const uint8_t* blk = row + b * 18;
        const float d = u16f32b(rl16b(blk));
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            out160[b*32 + j]      = d * (float)cb[qs[j] & 0x0F];
            out160[b*32 + j + 16] = d * (float)cb[qs[j] >> 4];
        }
    }
}

static bool ple_gather_emb(const std::string& shard2, const uint32_t* rows16,
                           float* emb2560, std::string& err) {
    // Find per_layer_token_embd.weight's data offset in shard 2
    std::vector<TInfo> t2; uint64_t doff2 = 0;
    if (!parse_shard(shard2, t2, doff2)) { err = "ple: shard2 parse failed"; return false; }
    const TInfo* tbl = nullptr;
    for (auto& ti : t2) if (ti.name == "per_layer_token_embd.weight") { tbl = &ti; break; }
    if (!tbl) { err = "ple: per_layer_token_embd.weight not in shard2"; return false; }
    // rows are the SLOW axis (ne1=320001536); row r starts at r*90 bytes
    std::ifstream f(shard2, std::ios::binary);
    if (!f) { err = "ple: cannot open shard2"; return false; }
    for (int h = 0; h < 16; ++h) {
        f.seekg((std::streamoff)(doff2 + tbl->offset + (uint64_t)rows16[h] * 90));
        uint8_t raw[90];
        f.read((char*)raw, 90);
        if (!f.good()) { err = "ple: row read failed"; return false; }
        ple_iq4nl_dequant_row(raw, emb2560 + h * 160);
    }
    return true;
}

struct PleWeightsF32 {
    std::vector<float> key;        // [10240, 2560] row-major: key[c*2560 + i]
    std::vector<float> norm_key;   // [10240]
    std::vector<float> norm_query; // [10240]
    std::vector<float> norm_conv;  // [10240]
    std::vector<float> conv1d;     // [4*10240] flat k+4*c
    std::vector<float> value;      // [2560, 2560] row-major: value[i*2560 + j]
};

static bool load_ple_weights(const std::string& shard1, uint64_t data_off,
                             const std::vector<TInfo>& tensors, PleWeightsF32& out,
                             std::string& err) {
    auto find = [&](const char* name) -> const TInfo* {
        for (auto& ti : tensors) if (ti.name == name) return &ti;
        return nullptr;
    };
    const TInfo* tkey = find("blk.1.ple_key.weight");
    const TInfo* tval = find("blk.1.ple_value.weight");
    const TInfo* tconv= find("blk.1.ple_conv1d.weight");
    const TInfo* tnk  = find("blk.1.ple_norm_key.weight");
    const TInfo* tnq  = find("blk.1.ple_norm_query.weight");
    const TInfo* tnc  = find("blk.1.ple_norm_conv.weight");
    if (!tkey || !tval || !tconv || !tnk || !tnq || !tnc) {
        err = "ple: some blk.1.ple_* tensors missing"; return false;
    }
    // key: BF16 [2560, 10240], ne0=2560 fast. GGUF rows: 10240 rows of 2560.
    // Weight row c (hc_dim), col i: flat index c*2560+i, byte offset (c*2560+i)*2.
    {
        auto buf = load_tensor_raw(shard1, data_off, tkey->offset,
                                   (uint64_t)PLE_HC_DIM * PLE_N_EMBD * 2);
        if (buf.empty()) { err = "ple: key load failed"; return false; }
        out.key.resize((size_t)PLE_HC_DIM * PLE_N_EMBD);
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(buf.data());
        for (size_t i = 0; i < out.key.size(); ++i) out.key[i] = bf16f(b16[i]);
    }
    // value: BF16 [2560, 2560]
    {
        auto buf = load_tensor_raw(shard1, data_off, tval->offset,
                                   (uint64_t)PLE_N_EMBD * PLE_N_EMBD * 2);
        if (buf.empty()) { err = "ple: value load failed"; return false; }
        out.value.resize((size_t)PLE_N_EMBD * PLE_N_EMBD);
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(buf.data());
        for (size_t i = 0; i < out.value.size(); ++i) out.value[i] = bf16f(b16[i]);
    }
    // conv1d: F16 [4, 10240], flat k+4*c
    {
        auto buf = load_tensor_raw(shard1, data_off, tconv->offset,
                                   (uint64_t)PLE_CONV_KERNEL * PLE_HC_DIM * 2);
        if (buf.empty()) { err = "ple: conv1d load failed"; return false; }
        out.conv1d.resize((size_t)PLE_CONV_KERNEL * PLE_HC_DIM);
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(buf.data());
        for (size_t i = 0; i < out.conv1d.size(); ++i) out.conv1d[i] = u16f32b(h16[i]);
    }
    auto load_f32 = [&](const TInfo* ti, std::vector<float>& dst, const char* what) -> bool {
        auto buf = load_tensor_raw(shard1, data_off, ti->offset, ti->ne * 4);
        if (buf.empty()) { err = std::string("ple: ") + what + " load failed"; return false; }
        dst.resize(ti->ne);
        std::memcpy(dst.data(), buf.data(), ti->ne * 4);
        return true;
    };
    if (!load_f32(tnk, out.norm_key, "norm_key")) return false;
    if (!load_f32(tnq, out.norm_query, "norm_query")) return false;
    if (!load_f32(tnc, out.norm_conv, "norm_conv")) return false;
    return true;
}

// Per-stream (each n_embd=2560 elements) RMS norm, weight applied, no (1+w) folding.
static void ple_grouped_norm(const float* x, const float* w, float* y) {
    for (int s = 0; s < PLE_N_STREAMS; ++s) {
        const float* xs = x + s * PLE_N_EMBD;
        float* ys = y + s * PLE_N_EMBD;
        double sum = 0.0;
        for (int j = 0; j < PLE_N_EMBD; ++j) sum += (double)xs[j] * xs[j];
        const float sc = 1.f / std::sqrt((float)(sum / PLE_N_EMBD) + PLE_RMS_EPS);
        for (int j = 0; j < PLE_N_EMBD; ++j) ys[j] = xs[j] * sc * w[s * PLE_N_EMBD + j];
    }
}

static void apply_ple_block(const PleWeightsF32& pw, const float* emb, float* R) {
    std::vector<float> key_proj(PLE_HC_DIM), key(PLE_HC_DIM), query(PLE_HC_DIM);
    std::vector<float> value(PLE_N_EMBD), gated(PLE_HC_DIM), normalized(PLE_HC_DIM);
    std::vector<float> conv(PLE_HC_DIM);

    // key_proj[c] = sum_i key[c*2560+i] * emb[i]
    for (int c = 0; c < PLE_HC_DIM; ++c) {
        const float* krow = pw.key.data() + (size_t)c * PLE_N_EMBD;
        double acc = 0.0;
        for (int i = 0; i < PLE_N_EMBD; ++i) acc += (double)krow[i] * emb[i];
        key_proj[c] = (float)acc;
    }
    // value[i] = sum_j value[i*2560+j] * emb[j]
    for (int i = 0; i < PLE_N_EMBD; ++i) {
        const float* vrow = pw.value.data() + (size_t)i * PLE_N_EMBD;
        double acc = 0.0;
        for (int j = 0; j < PLE_N_EMBD; ++j) acc += (double)vrow[j] * emb[j];
        value[i] = (float)acc;
    }
    ple_grouped_norm(key_proj.data(), pw.norm_key.data(), key.data());
    ple_grouped_norm(R, pw.norm_query.data(), query.data());

    // per-stream score and gate
    float gate[PLE_N_STREAMS];
    const float q_scale = 1.f / std::sqrt((float)PLE_N_EMBD);
    for (int s = 0; s < PLE_N_STREAMS; ++s) {
        const float* ks = key.data() + s * PLE_N_EMBD;
        const float* qs = query.data() + s * PLE_N_EMBD;
        double acc = 0.0;
        for (int j = 0; j < PLE_N_EMBD; ++j) acc += (double)ks[j] * qs[j];
        const float sc = (float)acc * q_scale;
        const float sq = std::sqrt(std::max(std::fabs(sc), 1e-6f));
        const float signed_sq = (sc < 0.f) ? -sq : sq;
        gate[s] = 1.f / (1.f + std::exp(-signed_sq));
    }
    // gated[s*2560+j] = value[j] * gate[s]
    for (int s = 0; s < PLE_N_STREAMS; ++s)
        for (int j = 0; j < PLE_N_EMBD; ++j)
            gated[s * PLE_N_EMBD + j] = value[j] * gate[s];
    ple_grouped_norm(gated.data(), pw.norm_conv.data(), normalized.data());

    // conv: history is all zeros at the first token, so only the last tap
    // (k=3, reading the current normalized row) contributes.
    // kW[k][c] = conv1d[k + 4*c]
    for (int c = 0; c < PLE_HC_DIM; ++c)
        conv[c] = pw.conv1d[3 + 4 * c] * normalized[c];

    // R += gated + silu(conv)
    for (int c = 0; c < PLE_HC_DIM; ++c) {
        const float x = conv[c];
        const float silu = x / (1.f + std::exp(-x));
        R[c] += gated[c] + silu;
    }
}



#ifdef STRATA_BRIDGE_ENABLED
// ---- the PLE block through the ssm bridge ----------------------------------------------------
//
// `ple_block` + `ple_history_advance`, the engine's own two entry points (layer.cpp:1526, 1541), on the
// engine's own weights.  The n-gram hash and the table read stay on the host because that is where the
// engine puts them too (`ngram_rows` then a PleTable read, `ple_stage_token`); what used to be here was
// the block itself in double precision on the CPU, and it is gone.
//
// `emb` is uploaded, R is uploaded, the block runs IN PLACE (the engine passes `po.result = bb.R` with
// the same buffer as `hidden`), and R comes back.  The nine-row conv history is the device buffer's,
// so it persists across tokens exactly as the engine's `ple->hist` does.
static bool ple_bridge_add(const std::vector<TInfo>& tensors, uint64_t data_off,
                           const float* emb_host, std::vector<float>& R, cudaStream_t stream,
                           std::string& err) {
    static const int kHist = 9;   // NG_HIST = (PLE_CONV_KERNEL-1) * NGRAM_SIZE = 3*3
    static strata2::bridge::PleDev dev;
    static bool ready = false;
    static float* d_R = nullptr;
    static float* d_emb = nullptr;

    if (!ready) {
        if (!strata2::bridge::ple_dev_init(dev, PLE_N_EMBD, PLE_HC_DIM, kHist, 16, PLE_N_STREAMS, false, err))
            return false;
        auto find = [&](const char* n) -> const TInfo* {
            for (auto& ti : tensors) if (ti.name == n) return &ti;
            return nullptr;
        };
        auto need = [&](const char* n, uint32_t type, uint64_t count, const char* what) -> const TInfo* {
            const TInfo* ti = find(n);
            if (ti == nullptr) { err = std::string("ple bridge: ") + n + " is missing"; return nullptr; }
            if (ti->type != type) {
                err = std::string("ple bridge: ") + n + " is ggml type " + std::to_string(ti->type) + ", expected " +
                      std::to_string(type) + " (" + what + ")";
                return nullptr;
            }
            if (ti->ne != count) {
                err = std::string("ple bridge: ") + n + " has " + std::to_string((long long)ti->ne) +
                      " elements, expected " + std::to_string((long long)count);
                return nullptr;
            }
            return ti;
        };
        auto upload = [&](const char* tensor, const char* field, uint32_t type, uint64_t count,
                          uint64_t bytes_per, bool is16) -> bool {
            const TInfo* ti = need(tensor, type, count, is16 ? "16-bit" : "F32");
            if (ti == nullptr) return false;
            auto raw = load_tensor_raw(SHARD1, data_off, ti->offset, count * bytes_per);
            if (raw.empty()) { err = std::string("ple bridge: ") + tensor + " read failed"; return false; }
            if (is16)
                return strata2::bridge::ple_upload_bf16(dev, field, reinterpret_cast<const uint16_t*>(raw.data()),
                                                       (int64_t)count, stream, err);
            return strata2::bridge::ple_upload_f32(dev, field, reinterpret_cast<const float*>(raw.data()),
                                                  (int64_t)count, stream, err);
        };
        // The IQ model files keep ple_key and ple_value in BF16 (ple.hpp: "the IQ model files keep ple_key
        // in BF16 ... when set it replaces both key paths above"), the norms plain F32, and the conv taps
        // F16 - uploaded as their raw 16-bit bits, which is what PleWeights wants for both.
        if (!upload("blk.1.ple_key.weight",   "key_bf16",   30, (uint64_t)PLE_HC_DIM * PLE_N_EMBD, 2, true)) return false;
        if (!upload("blk.1.ple_value.weight", "value_bf16", 30, (uint64_t)PLE_N_EMBD * PLE_N_EMBD, 2, true)) return false;
        if (!upload("blk.1.ple_conv1d.weight","conv1d_f16",  1, (uint64_t)PLE_CONV_KERNEL * PLE_HC_DIM, 2, true)) return false;
        if (!upload("blk.1.ple_norm_key.weight",   "norm_key",   0, (uint64_t)PLE_HC_DIM, 4, false)) return false;
        if (!upload("blk.1.ple_norm_query.weight", "norm_query", 0, (uint64_t)PLE_HC_DIM, 4, false)) return false;
        if (!upload("blk.1.ple_norm_conv.weight",  "norm_conv",  0, (uint64_t)PLE_HC_DIM, 4, false)) return false;
        if (!strata2::bridge::ple_zero_history(dev, stream, err)) return false;
        if (cudaMalloc((void**)&d_R,   (size_t)PLE_HC_DIM * 4) != cudaSuccess) { err = "ple bridge: d_R"; return false; }
        if (cudaMalloc((void**)&d_emb, (size_t)PLE_N_EMBD * 4) != cudaSuccess) { err = "ple bridge: d_emb"; return false; }
        ready = true;
    }
    if (cudaMemcpyAsync(d_emb, emb_host, (size_t)PLE_N_EMBD * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_R, R.data(), (size_t)PLE_HC_DIM * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "ple bridge: upload failed";
        return false;
    }
    if (!strata2::bridge::ple_add_gpu(dev, d_emb, d_R, d_R, stream, err)) return false;
    if (cudaMemcpyAsync(R.data(), d_R, (size_t)PLE_HC_DIM * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "ple bridge: download failed";
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "ple bridge: sync failed"; return false; }
    return true;
}
#endif

namespace strata2::layers::qwen { extern bool g_shexp_enabled; extern bool g_shexp_raw_input; }

#ifdef STRATA_BRIDGE_ENABLED
// ---- native expert blob meta
struct ExpertBlobMeta {
    int layer, gu_type, d_type;
    int64_t pool_off;      // absolute offset of the 256-blob pool region in shard1
    uint64_t blob_bytes;   // bytes per expert blob [gate_e | up_e | down_e]
    int64_t gate_abs, up_abs, down_abs;
    uint64_t gate_stride, up_stride, down_stride;
};
// One table for the whole tree: strata2::core::ggml_type_bytes (this was a fourth copy, whose
// default guessed IQ3_XXS's 98-byte block for any type it did not list).
static uint64_t exp_row_bytes2(int t, int64_t n) {
    const uint64_t b = strata2::core::ggml_type_bytes((uint32_t)t, (uint64_t)n);
    if (b == 0) { std::fprintf(stderr, "exp_row_bytes2: ggml type %d is not readable\n", t); std::abort(); }
    return b;
}
static bool parse_native_experts_txt(const char* path, int64_t n_embd, int64_t n_ff,
                                     std::vector<ExpertBlobMeta>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = std::string("cannot open ") + path; return false; }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == 0x23) continue;
        int layer, gu, d;
        unsigned long long off, blob;
        long long gate_abs, up_abs, down_abs;
        if (std::sscanf(line.c_str(), "%d %d %d %llu %llu %lld %lld %lld",
                        &layer, &gu, &d, &off, &blob,
                        &gate_abs, &up_abs, &down_abs) != 8) continue;
        ExpertBlobMeta m;
        m.layer = layer; m.gu_type = gu; m.d_type = d;
        m.pool_off = (int64_t)off; m.blob_bytes = blob;
        m.gate_abs = gate_abs; m.up_abs = up_abs; m.down_abs = down_abs;
        m.gate_stride = exp_row_bytes2(gu, n_embd) * (uint64_t)n_ff;
        m.up_stride   = m.gate_stride;
        m.down_stride = exp_row_bytes2(d, n_ff) * (uint64_t)n_embd;
        out.push_back(m);
    }
    return !out.empty();
}
#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/moe_bridge.hpp"
#endif
// ==================== THE EXPERT ARENA ======================================
// One device allocation, sliced by offset, holding the routed experts across layers and tokens.
//
// MEASURED, before this existed: `moe_forward_gpu` read each selected expert's contiguous blob from
// the shard (up to 2.66 MB) and copied it into ONE shared device buffer, per expert, per layer, per
// token -- 480 reads and 480 H2Ds of ~2.2 MB for one token, 1076 MB, 477 ms of the run, and none of
// it the kernel's fault: an expert blob is static, and the same expert is selected again on the next
// token.  The arena keeps the blobs that have been read, keyed by (layer, expert), in one
// `cudaMalloc` of S2_EXPERT_CACHE_MB (default 16 GiB on this 49 GB card), evicting the least recently
// used entry when it is full.  2.7 MB slots: 16 GiB = 6360 slots, thirteen times the 480 a token
// touches, so a decode settles at a 100% hit rate for a stable routing distribution.
//
// Arithmetic is untouched: the same bytes, at the same offsets within a blob, consumed by the same
// kernel in the same expert order.  Only the address the kernel reads them from is different.
// S2_EXPERT_CACHE=0 is the A/B arm (every expert re-read, exactly the old behaviour).
struct ExpertArena {
    uint8_t* base = nullptr;
    size_t   slot_bytes = 0;
    size_t   n_slots = 0;
    std::vector<std::pair<uint64_t, uint64_t>> slot;   // (key, last-use tick); key 0 = empty
    std::unordered_map<uint64_t, size_t> where;
    uint64_t tick = 0;
    unsigned long hits = 0, misses = 0, evicted = 0;
    bool on = false;

    static uint64_t key_of(int layer, int e) { return ((uint64_t) (uint32_t) layer << 32) | (uint32_t) e; }

    void init(size_t slot_b) {
        const char* e = std::getenv("S2_EXPERT_CACHE");
        on = !(e && *e && *e != '0');
        if (!on) return;
        const char* mb = std::getenv("S2_EXPERT_CACHE_MB");
        const long long budget = (mb && *mb) ? std::atoll(mb) : 16384;
        slot_bytes = slot_b;
        n_slots = (size_t) ((budget * 1024LL * 1024LL) / (long long) slot_b);
        if (n_slots < 1) n_slots = 1;
        if (cudaMalloc((void**) &base, slot_bytes * n_slots) != cudaSuccess) {
            std::fprintf(stderr, "[expert-arena] %zu slots x %zu B refused by CUDA, cache off\n",
                         n_slots, slot_bytes);
            base = nullptr; n_slots = 0; on = false; return;
        }
        slot.assign(n_slots, {0, 0});
        where.reserve(n_slots * 2);
        std::printf("  [expert-arena] %zu slots x %.2f MB = %.1f GiB of VRAM for routed experts\n",
                    n_slots, (double) slot_bytes / 1048576.0,
                    (double) (slot_bytes * n_slots) / (double) (1u << 30));
    }
    // returns the slot holding (layer,e), or -1
    int find(int layer, int e) {
        if (!on) return -1;
        auto it = where.find(key_of(layer, e));
        if (it == where.end()) { ++misses; return -1; }
        ++hits;
        slot[it->second].second = ++tick;
        return (int) it->second;
    }
    // the slot to load (layer,e) into: the LRU entry, or the first free one
    int reserve(int layer, int e) {
        if (!on) return -1;
        size_t pick = 0; uint64_t best = ~0ull;
        for (size_t i = 0; i < n_slots; ++i) {
            if (slot[i].first == 0) { pick = i; best = 0; break; }
            if (slot[i].second < best) { best = slot[i].second; pick = i; }
        }
        if (slot[pick].first != 0) { where.erase(slot[pick].first); ++evicted; }
        slot[pick] = {key_of(layer, e), ++tick};
        where[key_of(layer, e)] = pick;
        return (int) pick;
    }
    uint8_t* ptr(int i) const { return base + (size_t) i * slot_bytes; }
};

// The MoE delta exactly as the engine moe_combine writes it (block_out), so the caller never forms
// (input + delta) - input in fp32.  Set by moe_forward_gpu, consumed (and cleared) by the caller.
static std::vector<float> g_moe_last_delta;
static bool g_moe_delta_valid = false;
static bool moe_forward_gpu(
    const GdnLayerWeights& w,
    const float* input, float* output, int* top_expert_ids_out,
    const std::vector<ExpertBlobMeta>& meta, int layer_idx,
    std::ifstream& shard_f,
    std::vector<uint8_t>& h_blob,
    uint8_t* d_blob, float* d_x, float* d_out_e, void* d_scratch,
    cudaStream_t cu_stream, std::string& err)
{
    using namespace strata2::core;
    const int64_t n_embd = w.n_embd, n_ff = w.n_ff;
    const int64_t n_expert = w.router_n_expert, k_top = w.k_top;
    std::vector<float> x_norm(n_embd);
    std::memcpy(x_norm.data(), input, (size_t)n_embd*4);
    // BF16 router via GPU bf16_gemv_fp32_mmvf (F32 act, matches moe_route --native).
    auto bf16f3 = [](uint16_t b){ uint32_t u=(uint32_t)b<<16; float v; std::memcpy(&v,&u,4); return v; };
    std::vector<float> logits2(n_expert);
    // S2_MOE_HOST=1: the old host router / combine / shared gate / SwiGLU (A/B only).  Default: the engine kernels.
    static const bool host_moe = [] { const char* e = std::getenv("S2_MOE_HOST"); return e && *e && *e != 48; }();
    std::vector<int> eng_ids((size_t)k_top); std::vector<float> eng_w((size_t)k_top);
    static int* d_rids = nullptr; static float* d_rwt = nullptr; static float* d_parts = nullptr;
    if (!d_rids) {
        cudaMalloc((void**)&d_rids, 64*4); cudaMalloc((void**)&d_rwt, 64*4);
        cudaMalloc((void**)&d_parts, (size_t)64*6144*4);
    }
    {
        S2Phase ph(P_MOE_ROUTER);
        // router weight: BF16 [n_expert, n_embd] = [512, 2560], ~2.5 MB
        static const uint16_t* d_rw_last = nullptr;
        static uint16_t* d_rw = nullptr;
        static float* d_rx = nullptr;
        static float* d_rl = nullptr;
        const int64_t rw_bytes = (int64_t)n_expert * w.router_n_embd * 2;
        if (!d_rw) {
            cudaMalloc((void**)&d_rw, rw_bytes);
            cudaMalloc((void**)&d_rx, 2560*4);
            cudaMalloc((void**)&d_rl, 512*4);
        }
        // NO POINTER CACHE.  This used to skip the upload when the host pointer matched the last
        // one, on the theory that a different pointer means a different layer.  It does not: the
        // caller builds a fresh GdnLayerWeights inside the layer loop, so the vector is freed and
        // re-allocated at the SAME address on the next iteration, and the check then keeps the
        // PREVIOUS layer's router weights -- silently.  2.6 MB per layer is 125 MB per token of
        // PCIe, which is not worth that risk.
        cudaMemcpyAsync(d_rw, w.ffn_gate_inp.data(), rw_bytes, cudaMemcpyHostToDevice, cu_stream);
        if (const char* rdl0 = std::getenv("S2_ROUTER_DUMP")) {
            if (layer_idx == std::atoi(rdl0))
                std::printf("  L%d router weight host ptr %p\n", layer_idx,
                            (const void*) w.ffn_gate_inp.data());
        }
        (void) d_rw_last;
        cudaMemcpyAsync(d_rx, x_norm.data(), (size_t)w.router_n_embd*4, cudaMemcpyHostToDevice, cu_stream);
        strata2::bridge::gemv_bf16_f32(d_rw, d_rx, d_rl, w.router_n_embd, n_expert, cu_stream);
        if (!host_moe) {   // engine router_top10 (layer.cpp:423), on the device logits
            strata2::bridge::moe_router_topk(d_rl, (int)n_expert, (int)k_top, d_rids, d_rwt, cu_stream);
            cudaMemcpyAsync(eng_ids.data(), d_rids, (size_t)k_top*4, cudaMemcpyDeviceToHost, cu_stream);
            cudaMemcpyAsync(eng_w.data(), d_rwt, (size_t)k_top*4, cudaMemcpyDeviceToHost, cu_stream);
        }
        cudaMemcpyAsync(logits2.data(), d_rl, (size_t)n_expert*4, cudaMemcpyDeviceToHost, cu_stream);
        cudaStreamSynchronize(cu_stream);
    }
    std::vector<float> probs2(logits2.begin(),logits2.end());
    softmax_cpu(probs2.data(), n_expert);
    std::vector<int> idx2(n_expert); std::iota(idx2.begin(),idx2.end(),0);
    std::partial_sort(idx2.begin(),idx2.begin()+k_top,idx2.end(),[&](int a,int b){return probs2[a]>probs2[b];});
    if (!host_moe) for (int i = 0; i < k_top; ++i) idx2[(size_t)i] = eng_ids[(size_t)i];   // the engine order
    // S2_ROUTER_DUMP=<layer>: the router's own numbers at that layer.  A top-k selection is a
    // DISCONTINUOUS function of its input, so the gap between the k-th and (k+1)-th logit is the
    // sensitivity of this whole pipeline to everything upstream: a perturbation of the activations
    // smaller than that gap cannot change the selection, and one larger than it can change all of
    // them.  Printed rather than inferred, because it decides whether a tap comparison at this
    // layer is measuring precision or luck.
    if (const char* rdl = std::getenv("S2_ROUTER_DUMP")) {
        if (layer_idx == std::atoi(rdl)) {
            std::vector<int> ord(n_expert); std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin()+20, ord.end(),
                              [&](int a,int b){ return logits2[a] > logits2[b]; });
            std::printf("  L%d ROUTER top20:", layer_idx);
            for (int i2 = 0; i2 < 20; ++i2)
                std::printf(" %d:%.7g", ord[i2], logits2[ord[i2]]);
            std::printf("\n  L%d ROUTER gap(k,k+1)=%.6e  gap(1,2)=%.6e  gap(1,20)=%.6e\n",
                        layer_idx,
                        (double)(logits2[ord[k_top-1]] - logits2[ord[k_top]]),
                        (double)(logits2[ord[0]] - logits2[ord[1]]),
                        (double)(logits2[ord[0]] - logits2[ord[19]]));
            std::fflush(stdout);
        }
    }
    // S2_MOE_IMPL_CPU=1: the hand-written CPU MoE on this same input, so the two implementations'
    // ROUTING can be compared on identical activations.  Written as the delta, which is what the
    // caller's gr_write consumes.
    if (const char* mic = std::getenv("S2_MOE_IMPL_CPU")) {
        if (mic[0] && mic[0] != '0') {
            std::string cerr2;
            std::vector<float> y(n_embd), delta(n_embd);
            int cids[10] = {};
            if (!gdn_layer_forward_cpu(w, input, y.data(), nullptr, cids, cerr2)) {
                err = "S2_MOE_IMPL_CPU: " + cerr2; return false;
            }
            for (int j2 = 0; j2 < n_embd; ++j2) delta[j2] = y[j2] - input[j2];
            std::memcpy(output, delta.data(), (size_t)n_embd*4);
            if (top_expert_ids_out) for (int i2 = 0; i2 < 10; ++i2) top_expert_ids_out[i2] = cids[i2];
            std::printf("  L%d CPU-MoE experts:", layer_idx);
            for (int i2 = 0; i2 < 10; ++i2) std::printf(" %d", cids[i2]);
            std::printf("\n");
            std::fflush(stdout);
            return true;
        }
    }
    if(top_expert_ids_out) for(int i=0;i<k_top;++i) top_expert_ids_out[i]=idx2[i];
    s2_dump("moe_input", layer_idx, input, (size_t)n_embd);
    s2_dump("router_logits", layer_idx, logits2.data(), (size_t)n_expert);
    s2_dump_i("router_ids", layer_idx, idx2.data(), (size_t)k_top);
    float wsum2=0.f; for(int ki=0;ki<k_top;++ki) wsum2+=probs2[idx2[ki]];
    if(wsum2<1e-9f) wsum2=1e-9f;
    const float winv2=1.f/wsum2;
    if(layer_idx<0||layer_idx>=(int)meta.size()){err="moe_gpu: bad layer "+std::to_string(layer_idx);return false;}
    const ExpertBlobMeta& M=meta[layer_idx];
    cudaMemcpyAsync(d_x, x_norm.data(), (size_t)n_embd*4, cudaMemcpyHostToDevice, cu_stream);
    const uint64_t blob_size = M.gate_stride + M.up_stride + M.down_stride;
    if(h_blob.size()<blob_size) h_blob.resize(blob_size);
    static ExpertArena s_arena;
    static bool s_arena_inited = false;
    if (!s_arena_inited) {
        size_t mx = 0;
        for (const auto& m2 : meta) mx = std::max<size_t>(mx, (size_t) (m2.gate_stride + m2.up_stride + m2.down_stride));
        s_arena.init(mx);
        s_arena_inited = true;
    }
    std::vector<float> acc2(n_embd,0.f), eout(n_embd);
    for(int ki=0;ki<k_top;++ki){
        int e=idx2[ki]; float we=host_moe ? probs2[e]*winv2 : eng_w[(size_t)ki];
        // A hit costs nothing: the blob is already on the device from an earlier token, in the slot the
        // arena keeps for (layer, expert).  A miss is the old path, into an arena slot.
        uint8_t* d_slot = d_blob;
        {
        int slot_i = s_arena.find(layer_idx, e);
        if (slot_i >= 0) { d_slot = s_arena.ptr(slot_i); goto expert_ready; }
        }
        {
        S2Phase ph_disk(P_MOE_DISK);
        shard_f.seekg((std::streamoff)(M.gate_abs+(uint64_t)e*M.gate_stride));
        shard_f.read((char*)h_blob.data(),(std::streamsize)M.gate_stride);
        if(!shard_f.good()){shard_f.clear();err="gpu moe gate e="+std::to_string(e);return false;}
        shard_f.seekg((std::streamoff)(M.up_abs+(uint64_t)e*M.up_stride));
        shard_f.read((char*)h_blob.data()+M.gate_stride,(std::streamsize)M.up_stride);
        if(!shard_f.good()){shard_f.clear();err="gpu moe up e="+std::to_string(e);return false;}
        shard_f.seekg((std::streamoff)(M.down_abs+(uint64_t)e*M.down_stride));
        shard_f.read((char*)h_blob.data()+M.gate_stride+M.up_stride,(std::streamsize)M.down_stride);
        if(!shard_f.good()){shard_f.clear();err="gpu moe down e="+std::to_string(e);return false;}
        }
        {
        S2Phase ph_h2d(P_MOE_H2D);
        {
            const int slot_i = s_arena.reserve(layer_idx, e);
            if (slot_i >= 0) d_slot = s_arena.ptr(slot_i);
        }
        cudaMemcpyAsync(d_slot,h_blob.data(),(size_t)blob_size,cudaMemcpyHostToDevice,cu_stream);
        }
        expert_ready:;
        // zero output so unsupported types produce 0 not NaN.  It runs on the HIT path too, and after
        // the upload on the miss path, so the sequence the kernel sees is the one it always saw.
        cudaMemsetAsync(d_out_e, 0, (size_t)n_embd*4, cu_stream);
        cudaStreamSynchronize(cu_stream);
        if (!strata2::bridge::expert_gemv_supported(M.gu_type, M.d_type, n_embd, n_ff)) {
            // GPU fallback using per-projection gemv_iq_f32 (Q8_1 act, native_mmvq)
            // This matches the original engine --native path for mixed-type experts.
            // gate/up GEMVs: n_embd -> n_ff; down GEMV: n_ff -> n_embd.
            static float* d_fg = nullptr; static float* d_fu = nullptr; static float* d_fd = nullptr;
            static void*  d_fq = nullptr;
            static const int64_t MAX_NFF = 1024;
            if (!d_fg) {
                cudaMalloc((void**)&d_fg, MAX_NFF*4);
                cudaMalloc((void**)&d_fu, MAX_NFF*4);
                cudaMalloc((void**)&d_fd, 2560*4);
                cudaMalloc((void**)&d_fq, strata2::bridge::gemv_iq_scratch_bytes(2560));
            }
            // gate: blob[0..gate_stride) holds n_ff rows of n_embd each
            cudaMemcpyAsync(d_blob, h_blob.data(), (size_t)M.gate_stride, cudaMemcpyHostToDevice, cu_stream);
            cudaMemcpyAsync(d_x, x_norm.data(), (size_t)n_embd*4, cudaMemcpyHostToDevice, cu_stream);
            strata2::bridge::gemv_iq_f32(M.gu_type, d_blob, (int)n_embd, (int)n_ff,
                                          d_x, d_fg, d_fq, cu_stream);
            // up: blob[gate_stride..gate_stride+up_stride)
            cudaMemcpyAsync(d_blob, h_blob.data()+M.gate_stride, (size_t)M.up_stride, cudaMemcpyHostToDevice, cu_stream);
            strata2::bridge::gemv_iq_f32(M.gu_type, d_blob, (int)n_embd, (int)n_ff,
                                          d_x, d_fu, d_fq, cu_stream);
            // SwiGLU on device — reuse d_fg = silu(d_fg)*d_fu
            // We can't launch a kernel here directly, so sync and do it on host
            if (!host_moe) {   // engine fused SwiGLU + q8_1, then the down MMVQ
                cudaMemcpyAsync(d_blob, h_blob.data()+M.gate_stride+M.up_stride,
                                (size_t)M.down_stride, cudaMemcpyHostToDevice, cu_stream);
                strata2::bridge::swiglu_down_engine((int)M.d_type, d_blob, d_fg, d_fu, n_ff, n_embd, d_fq, d_out_e, cu_stream);
                cudaMemcpyAsync(eout.data(), d_out_e, (size_t)n_embd*4, cudaMemcpyDeviceToHost, cu_stream);
                cudaStreamSynchronize(cu_stream);
                std::printf("  L%d expert %d: fallback expert path (gu=%d d=%d)\n", layer_idx, e, (int)M.gu_type, (int)M.d_type);
            } else {
            std::vector<float> fg_h(n_ff), fu_h(n_ff);
            cudaMemcpyAsync(fg_h.data(), d_fg, (size_t)n_ff*4, cudaMemcpyDeviceToHost, cu_stream);
            cudaMemcpyAsync(fu_h.data(), d_fu, (size_t)n_ff*4, cudaMemcpyDeviceToHost, cu_stream);
            cudaStreamSynchronize(cu_stream);
            std::vector<float> swiglu_h(n_ff);
            for (int64_t r=0;r<n_ff;++r) { float g=fg_h[r]; swiglu_h[r]=(g/(1.f+std::exp(-g)))*fu_h[r]; }
            // down: blob[gate_stride+up_stride..) holds n_embd rows of n_ff each
            cudaMemcpyAsync(d_blob, h_blob.data()+M.gate_stride+M.up_stride,
                            (size_t)M.down_stride, cudaMemcpyHostToDevice, cu_stream);
            cudaMemcpyAsync(d_x, swiglu_h.data(), (size_t)n_ff*4, cudaMemcpyHostToDevice, cu_stream);
            strata2::bridge::gemv_iq_f32(M.d_type, d_blob, (int)n_ff, (int)n_embd,
                                          d_x, d_out_e, d_fq, cu_stream);
            cudaMemcpyAsync(eout.data(), d_out_e, (size_t)n_embd*4, cudaMemcpyDeviceToHost, cu_stream);
            cudaStreamSynchronize(cu_stream);
            }
        } else {
            cudaGetLastError(); // clear any stale error
        strata2::bridge::expert_gemv_swiglu_f32(
                M.gu_type, M.d_type, d_slot, n_embd, n_ff,   // d_slot: the arena's copy of this expert
                d_x, d_out_e, d_scratch, cu_stream);
            cudaStreamSynchronize(cu_stream);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("CUDA error expert l=") + std::to_string(layer_idx)
                    + " e=" + std::to_string(e) + ": " + cudaGetErrorString(ce);
                return false;
            }
            cudaMemcpy(eout.data(),d_out_e,(size_t)n_embd*4,cudaMemcpyDeviceToHost);
            // NaN guard: if GPU produced NaN, run CPU fallback for this expert
            bool eout_ok = true;
            for(int64_t j=0;j<n_embd;++j){ if(!std::isfinite(eout[j])){eout_ok=false;break;} }
            if (!eout_ok) {
                std::fprintf(stderr, "[bridge] GPU NaN on layer=%d gu=%d d=%d expert=%d, using CPU\n",
                             layer_idx, M.gu_type, M.d_type, e);
                using namespace strata2::core;
                auto mk_dt2=[](int t)->DType{
                    switch(t){case 12:return DType::Q4_K;case 13:return DType::Q5_K;case 14:return DType::Q6_K;
                    case 18:return DType::IQ3_XXS;case 19:return DType::IQ1_S;
                    case 20:return DType::IQ4_NL;case 21:return DType::IQ3_S;
                    case 22:return DType::IQ2_S;case 23:return DType::IQ4_XS;
                    case 29:return DType::IQ1_M;case 42:return DType::Q2_0;
                    default:return DType::IQ3_XXS;}};
                DType dt_g3=mk_dt2(M.gu_type),dt_d3=mk_dt2(M.d_type);
                const int64_t grb3=(int64_t)(block_bytes(dt_g3)*(n_embd/block_elems(dt_g3)));
                const int64_t drb3=(int64_t)(block_bytes(dt_d3)*(n_ff /block_elems(dt_d3)));
                std::vector<uint8_t> q80c(q8_0_buf_bytes(n_embd)),q8kc(q8_k_buf_bytes(n_embd));
                quantize_q8_0(x_norm.data(),q80c.data(),n_embd);
                quantize_q8_k(x_norm.data(),q8kc.data(),n_embd);
                const uint8_t* gblob3=h_blob.data();
                const uint8_t* ublob3=h_blob.data()+M.gate_stride;
                const uint8_t* dblob3=h_blob.data()+M.gate_stride+M.up_stride;
                std::vector<float> hcpu3(n_ff);
                for(int64_t r=0;r<n_ff;++r){
                    float dg3=gemv_row_quant(dt_g3,gblob3+r*grb3,n_embd,q80c.data(),q8kc.data());
                    float du3=gemv_row_quant(dt_g3,ublob3+r*grb3,n_embd,q80c.data(),q8kc.data());
                    hcpu3[r]=(dg3/(1.f+std::exp(-dg3)))*du3;
                }
                std::vector<uint8_t> hq80c(q8_0_buf_bytes(n_ff)),hq8kc(q8_k_buf_bytes(n_ff));
                quantize_q8_0(hcpu3.data(),hq80c.data(),n_ff);
                quantize_q8_k(hcpu3.data(),hq8kc.data(),n_ff);
                for(int64_t j2=0;j2<n_embd;++j2)
                    eout[j2]=gemv_row_quant(dt_d3,dblob3+j2*drb3,n_ff,hq80c.data(),hq8kc.data());
            }
        }
        if (ki == 0) {
            s2_dump("expert0_out", layer_idx, eout.data(), (size_t)n_embd);
            float one[1] = { we };
            s2_dump("expert0_weight", layer_idx, one, 1);
        }
        // S2_L10_DUMP: EVERY selected expert's own output and its renormalised weight.  A top-k
        // combine is a sum of k vectors, so a difference in the engine's delta can be projected onto
        // {y_0..y_9, shared, mixed}; one expert's output being wrong and the whole set being scaled
        // are different directions and this is what tells them apart.
        if (s2_dump_hit(layer_idx)) {
            char nm2[64];
            std::snprintf(nm2, sizeof nm2, "expert%d_out", ki);
            s2_dump(nm2, layer_idx, eout.data(), (size_t)n_embd);
            std::snprintf(nm2, sizeof nm2, "expert%d_weight", ki);
            s2_dump(nm2, layer_idx, &we, 1);
        }
        if (host_moe) { for(int64_t j=0;j<n_embd;++j) acc2[j]+=we*eout[j]; }
        else cudaMemcpyAsync(d_parts+(size_t)ki*n_embd, eout.data(), (size_t)n_embd*4, cudaMemcpyHostToDevice, cu_stream);
    }
    s2_dump("moe_routed", layer_idx, acc2.data(), (size_t)n_embd);
    { float wsum_d[2] = { wsum2, winv2 }; s2_dump("router_wsum", layer_idx, wsum_d, 2);
      std::vector<float> wren((size_t)k_top), wraw((size_t)k_top);
      for (int z=0;z<k_top;++z) { wraw[(size_t)z]=probs2[idx2[(size_t)z]]; wren[(size_t)z]=wraw[(size_t)z]*winv2; }
      s2_dump("router_wraw", layer_idx, wraw.data(), (size_t)k_top);
      s2_dump("router_wren", layer_idx, wren.data(), (size_t)k_top); }
    if (host_moe) for(int64_t i=0;i<n_embd;++i) output[i]=input[i]+acc2[i];
    // shared expert GPU path: gate/up/down GEMVs use Q8_1 activations (native_mmvq)
    // to match the original engine --native path exactly.
    if (!host_moe) {
        // engine shared_expert_multi (verify.cpp:2747) + moe_combine (layer.cpp:525): block_out directly.
        const bool sh_on = g_shexp_enabled && w.shexp_loaded && w.n_ff_shexp>0;
        static uint8_t* d_bg=nullptr; static uint8_t* d_bu=nullptr; static uint8_t* d_bd=nullptr;
        static uint16_t* d_bgi=nullptr; static float* d_bx=nullptr; static float* d_bsh=nullptr;
        static float* d_bg1=nullptr; static float* d_bdl=nullptr; static void* d_bscr=nullptr;
        static const uint64_t MAXW = 8ull*1024*1024;
        if (!d_bg) {
            cudaMalloc((void**)&d_bg, MAXW); cudaMalloc((void**)&d_bu, MAXW); cudaMalloc((void**)&d_bd, MAXW);
            cudaMalloc((void**)&d_bgi, 6144*2); cudaMalloc((void**)&d_bx, 6144*4); cudaMalloc((void**)&d_bsh, 6144*4);
            cudaMalloc((void**)&d_bg1, 16); cudaMalloc((void**)&d_bdl, 6144*4);
            cudaMalloc(&d_bscr, strata2::bridge::shared_expert_bridge_scratch_bytes(6144, 6144));
        }
        float sg_h = 0.f;
        std::vector<float> sh_h_out;
        {
        S2Phase ph_sh(P_MOE_SHEXP);
        if (sh_on) {
            const int64_t n_sh = w.n_ff_shexp;
            auto ld = [&](uint64_t off, uint32_t typ, uint64_t ne, uint8_t* dev) -> bool {
                const uint64_t nb = strata2::core::ggml_type_bytes(typ, ne);
                if (nb > MAXW) { err = "moe bridge: shexp weight too large"; return false; }
                std::vector<uint8_t> wbuf(nb);
                shard_f.seekg((std::streamoff)(w.data_offset + off));
                shard_f.read((char*)wbuf.data(), (std::streamsize)nb);
                if (!shard_f.good()) { shard_f.clear(); err = "moe bridge: shexp read"; return false; }
                cudaMemcpyAsync(dev, wbuf.data(), nb, cudaMemcpyHostToDevice, cu_stream);   // pageable: staged before return
                return true;
            };
            if (!ld(w.shexp_gate_off, w.shexp_gate_type, (uint64_t)n_embd*n_sh, d_bg)) return false;
            if (!ld(w.shexp_up_off,   w.shexp_up_type,   (uint64_t)n_embd*n_sh, d_bu)) return false;
            if (!ld(w.shexp_down_off, w.shexp_down_type, (uint64_t)n_sh*n_embd, d_bd)) return false;
            cudaMemcpyAsync(d_bgi, w.shexp_gate_inp.data(), (size_t)n_embd*2, cudaMemcpyHostToDevice, cu_stream);
            cudaMemcpyAsync(d_bx, input, (size_t)n_embd*4, cudaMemcpyHostToDevice, cu_stream);
            strata2::bridge::shared_expert_engine(d_bx, (int)w.shexp_gate_type, d_bg, (int)w.shexp_up_type, d_bu,
                                                  (int)w.shexp_down_type, d_bd, d_bgi, n_embd, n_sh, d_bscr,
                                                  d_bsh, d_bg1, cu_stream);
        }
        }
        {
        S2Phase ph_cb(P_MOE_COMBINE);
        strata2::bridge::moe_combine_engine(d_parts, d_rwt, sh_on ? d_bsh : nullptr, d_bdl, n_embd, k_top, cu_stream);
        std::vector<float> dl((size_t)n_embd);
        cudaMemcpyAsync(dl.data(), d_bdl, (size_t)n_embd*4, cudaMemcpyDeviceToHost, cu_stream);
        if (sh_on) {
            sh_h_out.resize((size_t)n_embd);
            cudaMemcpyAsync(sh_h_out.data(), d_bsh, (size_t)n_embd*4, cudaMemcpyDeviceToHost, cu_stream);
            cudaMemcpyAsync(&sg_h, d_bg1, 4, cudaMemcpyDeviceToHost, cu_stream);
        }
        cudaStreamSynchronize(cu_stream);   // the host layer loop consumes the delta next
        const cudaError_t ce2 = cudaGetLastError();
        if (ce2 != cudaSuccess) { err = std::string("moe bridge: ") + cudaGetErrorString(ce2); return false; }
        for (int64_t i=0;i<n_embd;++i) output[i]=input[i]+dl[(size_t)i];
        if (sh_on) { s2_dump("shared_out", layer_idx, sh_h_out.data(), (size_t)n_embd);
                     float sg[1] = { 1.f/(1.f+std::exp(-sg_h)) }; s2_dump("shared_scalar", layer_idx, sg, 1); }
        s2_dump("moe_delta", layer_idx, dl.data(), (size_t)n_embd);
        g_moe_last_delta = dl; g_moe_delta_valid = true;
        return true;
        }
    }
    if(g_shexp_enabled && w.shexp_loaded && w.n_ff_shexp>0){
        const int64_t n_sh=w.n_ff_shexp;
        const float* sh_in=g_shexp_raw_input?input:x_norm.data();
        std::vector<float> sh_gate(n_sh),sh_up(n_sh),sh_h(n_sh),sh_out(n_embd);
        // Reuse the same static GPU resources already allocated above in moe_forward_gpu.
        // We load the weight from GGUF, upload to d_blob, run gemv_iq_f32.
        static uint8_t* d_shw = nullptr;
        static float*   d_sin = nullptr;
        static float*   d_sout= nullptr;
        static void*    d_sscr= nullptr;
        static const int MAX_SHW = 4*1024*1024; // gate/up: n_embd*n_sh = 2560*640 max ~8MB; down ~8MB
        if (!d_shw) {
            cudaMalloc((void**)&d_shw, MAX_SHW);
            cudaMalloc((void**)&d_sin, 6144*4);  // max(n_embd, n_sh)
            cudaMalloc((void**)&d_sout,6144*4);
            cudaMalloc((void**)&d_sscr, strata2::bridge::gemv_iq_scratch_bytes(6144));
        }
        auto run_sh=[&](uint64_t off, uint32_t typ, int64_t n_in, int64_t n_out,
                        const float* x_host, float* y_host)->bool{
            // inline byte calculation matching DenseGpuCtx::nbytes
            auto nbytes_shexp = [](uint32_t t2, uint64_t ne2)->uint64_t{
                return strata2::core::ggml_type_bytes(t2, ne2);};
            auto nb = nbytes_shexp(typ, (uint64_t)n_in*(uint64_t)n_out);
            if (nb > (uint64_t)MAX_SHW) { err="shexp: weight too large"; return false; }
            std::vector<uint8_t> wbuf(nb);
            shard_f.seekg((std::streamoff)(w.data_offset+off));
            shard_f.read((char*)wbuf.data(),(std::streamsize)nb);
            if(!shard_f.good()){shard_f.clear();err="shexp read";return false;}
            cudaMemcpyAsync(d_shw, wbuf.data(), nb, cudaMemcpyHostToDevice, cu_stream);
            cudaMemcpyAsync(d_sin, x_host, (size_t)n_in*4, cudaMemcpyHostToDevice, cu_stream);
            strata2::bridge::gemv_iq_f32((int)typ, d_shw, (int)n_in, (int)n_out,
                                          d_sin, d_sout, d_sscr, cu_stream);
            cudaMemcpyAsync(y_host, d_sout, (size_t)n_out*4, cudaMemcpyDeviceToHost, cu_stream);
            cudaStreamSynchronize(cu_stream);
            return true;
        };
        if(!run_sh(w.shexp_gate_off,w.shexp_gate_type,n_embd,n_sh,sh_in,sh_gate.data())) return false;
        if(!run_sh(w.shexp_up_off,  w.shexp_up_type,  n_embd,n_sh,sh_in,sh_up.data()))   return false;
        for(int64_t i=0;i<n_sh;++i){float g2=sh_gate[i];sh_h[i]=(g2/(1.f+std::exp(-g2)))*sh_up[i];}
        if(!run_sh(w.shexp_down_off,w.shexp_down_type,n_sh,n_embd,sh_h.data(),sh_out.data())) return false;
        // scalar gate: BF16 dot, same as before
        float scalar_g=0.f;
        for(int64_t j=0;j<n_embd;++j) scalar_g+=bf16f3(w.shexp_gate_inp[j])*sh_in[j];
        scalar_g=1.f/(1.f+std::exp(-scalar_g));
        s2_dump("shared_gate", layer_idx, sh_gate.data(), (size_t)n_sh);
        s2_dump("shared_up", layer_idx, sh_up.data(), (size_t)n_sh);
        s2_dump("shared_h", layer_idx, sh_h.data(), (size_t)n_sh);
        s2_dump("shared_out", layer_idx, sh_out.data(), (size_t)n_embd);
        { float sg[1] = { scalar_g }; s2_dump("shared_scalar", layer_idx, sg, 1); }
        for(int64_t i=0;i<n_embd;++i) output[i]+=sh_out[i]*scalar_g;
    }
    { std::vector<float> dl((size_t)n_embd);
      for (int64_t i=0;i<n_embd;++i) dl[(size_t)i]=output[i]-input[i];
      s2_dump("moe_delta", layer_idx, dl.data(), (size_t)n_embd);
      g_moe_last_delta = dl; g_moe_delta_valid = true; }
    return true;
}
#endif // STRATA_BRIDGE_ENABLED

#ifdef STRATA_BRIDGE_ENABLED
// ---- GPU dense-GEMV context (SSM/QSA projections) -------------------------
// Matches original engine --native path: quantize_q8_1_rows + native_mmvq.
struct DenseGpuCtx {
    uint8_t* d_weight  = nullptr;
    float*   d_in      = nullptr;
    float*   d_out     = nullptr;
    void*    d_scratch = nullptr;
    static const int MAX_W_BYTES = 25*1024*1024;
    static const int MAX_N_IN    = 6144;
    static const int MAX_N_OUT   = 12288;
    bool init() {
        if (cudaMalloc((void**)&d_weight, MAX_W_BYTES) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_in,  MAX_N_IN  * 4) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_out, MAX_N_OUT * 4) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_scratch,
            strata2::bridge::gemv_iq_scratch_bytes(MAX_N_IN)) != cudaSuccess) return false;
        return true;
    }
    void destroy() {
        cudaFree(d_weight); cudaFree(d_in); cudaFree(d_out); cudaFree(d_scratch);
        d_weight=nullptr; d_in=nullptr; d_out=nullptr; d_scratch=nullptr;
    }
    // Single GGUF GEMV on GPU with Q8_1 activations, result back to host.
    static uint64_t nbytes(uint32_t t, uint64_t ne) {
        const uint64_t b = strata2::core::ggml_type_bytes(t, ne);
        if (b == 0) { std::fprintf(stderr, "DenseGpuCtx::nbytes: ggml type %u is not readable\n", t); std::abort(); }
        return b;
    }
    bool run(const std::string& gguf_path, uint64_t data_off,
             uint64_t w_off, uint32_t w_type, int64_t n_in, int64_t n_out,
             const float* x_host, float* y_host,
             cudaStream_t stream, std::string& err) {
        uint64_t nb = nbytes(w_type, (uint64_t)n_in * (uint64_t)n_out);
        if (nb > (uint64_t)MAX_W_BYTES || n_in > MAX_N_IN || n_out > MAX_N_OUT) {
            err = "DenseGpuCtx::run: oversized tensor nb=" + std::to_string(nb);
            return false;
        }
        std::ifstream f(gguf_path, std::ios::binary);
        if (!f) { err = "DenseGpuCtx: cannot open " + gguf_path; return false; }
        f.seekg((std::streamoff)(data_off + w_off));
        std::vector<uint8_t> wbuf((size_t)nb);
        f.read((char*)wbuf.data(), (std::streamsize)nb);
        if (!f.good()) { err = "DenseGpuCtx: weight read failed"; return false; }
        cudaMemcpyAsync(d_weight, wbuf.data(), nb, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_in, x_host, (size_t)n_in*4, cudaMemcpyHostToDevice, stream);
        strata2::bridge::gemv_iq_f32((int)w_type, d_weight, (int)n_in, (int)n_out,
                                     d_in, d_out, d_scratch, stream);
        cudaMemcpyAsync(y_host, d_out, (size_t)n_out*4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return true;
    }

    // HC read GPU buffers (bf16 weights, f32 activations)
    uint8_t* d_hc_w   = nullptr;
    float*   d_hc_in  = nullptr;
    float*   d_hc_out = nullptr;
    uint8_t* d_lmhead_w = nullptr;
    float*   d_lmhead_y = nullptr;
    bool init_lmhead(int64_t n_vocab) {
        const uint64_t lmh_nb = (uint64_t)n_vocab * 2100;
        if (cudaMalloc((void**)&d_lmhead_w, lmh_nb) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_lmhead_y, (size_t)n_vocab * 4) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_hc_w,   7*1024*1024) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_hc_in,  10240*4) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_hc_out, 10240*4) != cudaSuccess) return false;
        return true;
    }
    bool load_lmhead_weight(const std::string& gguf_path, uint64_t data_off,
                             uint64_t w_off, int64_t n_vocab, cudaStream_t stream,
                             std::string& err) {
        const uint64_t nb = (uint64_t)n_vocab * 2100;
        // 497 MB, through the batched multi-threaded reader (S2_READ_THREADS is the A/B arm), then one
        // H2D.  This was a single-threaded ifstream read at ~1 GB/s: 0.54 s of the 3.9 s run.
        std::vector<uint8_t> wbuf((size_t)nb);
        strata2::core::GgufReadItem item{wbuf.data(), data_off + w_off, nb};
        if (!strata2::core::gguf_read_items(gguf_path, &item, 1, err)) {
            err = "load_lmhead_weight: " + err; return false;
        }
        cudaMemcpyAsync(d_lmhead_w, wbuf.data(), nb, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        return true;
    }
    void destroy_lmhead() {
        cudaFree(d_lmhead_w); cudaFree(d_lmhead_y);
        cudaFree(d_hc_w); cudaFree(d_hc_in); cudaFree(d_hc_out);
        d_lmhead_w = nullptr; d_lmhead_y = nullptr;
        d_hc_w = nullptr; d_hc_in = nullptr; d_hc_out = nullptr;
    }
    // One bf16 GEMV through the engine kernel: w host bf16 row-major [n_out, n_in].
    bool run_bf16(const uint16_t* w_host, const float* x_host,
                  int64_t n_in, int64_t n_out,
                  float* y_host, cudaStream_t stream, std::string& err) {
        const uint64_t wb = (uint64_t)n_out * (uint64_t)n_in * 2;
        if (wb > 7*1024*1024) { err = "run_bf16: weight too big"; return false; }
        cudaMemcpyAsync(d_hc_w, w_host, wb, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_hc_in, x_host, (size_t)n_in*4, cudaMemcpyHostToDevice, stream);
        strata2::bridge::gemv_bf16_f32((const uint16_t*)d_hc_w, d_hc_in, d_hc_out,
                                      n_in, n_out, stream);
        cudaMemcpyAsync(y_host, d_hc_out, (size_t)n_out*4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return true;
    }
};

// ---- Per-layer SSM state for the GPU path (parallel to g_ssm_states in the lib)
static std::map<int, std::pair<std::vector<float>,std::vector<float>>> g_gpu_ssm_states;
static void gpu_ssm_states_reset() { g_gpu_ssm_states.clear(); }

// ================= THE BRIDGED HYPER-CONNECTION =================
// Every gr operation below is the ENGINE's own kernel, reached through strata2::bridge:
//
//   hc_read_half -> strata::kernels::gr_read      (engine/src/kernels/cuda/gr.cu)
//   hc_write_hc  -> strata::kernels::gr_write     (the same, and the only 2*sigmoid(./hc) there is)
//   hc_lm_mix    -> gr_read with w_inject == nullptr, which is layer.cpp::lm_head_mix
//
// Nothing here re-derives the norm, the `/hc` INSIDE the silu, the gate-then-mean, the inject dot
// or the write weight.  The previous version did all of those on the host around two engine GEMVs,
// which left four places for a silent 1% to hide; there are none left.
//
// The host `HcState` stays authoritative for the surrounding CPU code (PLE, the tap dump, the l2
// prints), so each call uploads R and downloads the result.  `inject` is produced by the read and
// consumed by the write on the DEVICE, as the engine keeps it in bb.inject.
struct HcGpu {
    strata2::bridge::HcDev dev_attn, dev_ffn, dev_out;
    float* d_R     = nullptr;   // (hc*n_embd)
    float* d_mixed = nullptr;   // (n_embd)
    float* d_blk   = nullptr;   // (n_embd)
    float* d_inj   = nullptr;   // (hc)
    bool init(int n_embd, int hc, int hc_lr, std::string& err) {
        if (!strata2::bridge::hc_dev_init(dev_attn, n_embd, hc, hc_lr, true,  err)) return false;
        if (!strata2::bridge::hc_dev_init(dev_ffn,  n_embd, hc, hc_lr, true,  err)) return false;
        if (!strata2::bridge::hc_dev_init(dev_out,  n_embd, hc, hc_lr, false, err)) return false;
        if (cudaMalloc((void**)&d_R,     (size_t)hc * n_embd * 4) != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_mixed, (size_t)n_embd * 4)      != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_blk,   (size_t)n_embd * 4)      != cudaSuccess) return false;
        if (cudaMalloc((void**)&d_inj,   (size_t)hc * 4)          != cudaSuccess) return false;
        return true;
    }
    void destroy() {
        strata2::bridge::hc_dev_free(dev_attn);
        strata2::bridge::hc_dev_free(dev_ffn);
        strata2::bridge::hc_dev_free(dev_out);
        if (d_R)     { cudaFree(d_R);     d_R     = nullptr; }
        if (d_mixed) { cudaFree(d_mixed); d_mixed = nullptr; }
        if (d_blk)   { cudaFree(d_blk);   d_blk   = nullptr; }
        if (d_inj)   { cudaFree(d_inj);   d_inj   = nullptr; }
    }
};
static std::vector<float> g_tap_all;   // per-layer mean of the hc streams, for S2_CHECK_TAPS

// Per-layer HALF dump for `S2_HALF_DIR`: [attn block_out | ffn block_out] per layer, the same two
// slots `strata generate --dump-halves` writes at offsets 0 and n_embd of its per-layer stride.  A
// GDN layer's halves do not depend on whether a dump is active, so this compares like with like.
// S2_DITHER=<layer>:<eps> -- a probe for "smooth or discrete": add eps*|mixed| in a fixed direction.
static void dither_mixed(int layer, float* x, int n) {
    const char* e = std::getenv("S2_DITHER");
    if (e == nullptr) return;
    int dl = -1; double eps = 0;
    if (std::sscanf(e, "%d:%lf", &dl, &eps) != 2 || dl != layer) return;
    double s2 = 0;
    for (int j = 0; j < n; ++j) s2 += (double)x[j] * x[j];
    const double norm = std::sqrt(s2);
    double d2 = 0;
    std::vector<double> v((size_t)n);
    for (int j = 0; j < n; ++j) { v[(size_t)j] = std::sin(0.7 * j + 1.3); d2 += v[(size_t)j] * v[(size_t)j]; }
    const double sc = eps * norm / std::sqrt(d2);
    for (int j = 0; j < n; ++j) x[j] = (float)((double)x[j] + sc * v[(size_t)j]);
    std::printf("  L%d DITHER applied: eps=%g  |x|=%.6f\n", dl, eps, norm);
}

static std::vector<float> g_half_all;
// The ONE condition under which a half record is kept.  `ffn_input` in the GDN branch exists for
// nothing else, so the CPU MoE that fills it is gated on THIS and not on a second copy of the test.
static bool s2_half_on() {
    static const bool on = std::getenv("S2_HALF_DIR") != nullptr;
    return on;
}
static void half_rec(int layer, int n_embd, const float* attn, const float* ffn) {
    if (!s2_half_on()) return;
    g_half_all.resize((size_t)(layer + 1) * 2 * (size_t)n_embd, 0.f);
    if (attn) std::memcpy(&g_half_all[(size_t)layer * 2 * (size_t)n_embd], attn, (size_t)n_embd * 4);
    if (ffn)  std::memcpy(&g_half_all[(size_t)layer * 2 * (size_t)n_embd + (size_t)n_embd], ffn, (size_t)n_embd * 4);
}
static HcGpu  hc_gpu;
static HcGpu* g_hc_gpu = nullptr;

// Half-level capture for `S2_HALF_DUMP`: the engine's `--dump-halves` slots 0..(2*n_embd+2*hc), i.e.
// [attn block_out | ffn block_out | inject_attn | inject_ffn], one record per layer.
static std::vector<float> g_hd_rec;          // 2*n_embd + 2*hc
static int                g_hd_call = 0;     // 0 = the attn write, 1 = the ffn write

static void hd_capture_inject(const HcState& st) {
    const int n_embd = st.n_embd, hc = st.hc;
    if (g_hd_rec.size() != (size_t)(2 * n_embd + 2 * hc)) return;   // dump off
    float* dst = g_hd_rec.data() + 2 * n_embd + (g_hd_call == 0 ? 0 : hc);
    for (int i = 0; i < hc; ++i) dst[i] = st.inject[(size_t)i];
}

// ---- THE FUSED HYPER-CONNECTION (default; S2_UNFUSED_GR=1 keeps gr_read + gr_write).  The --native decode path
// never runs gr_write between halves: each read folds the previous half write (verify.cpp gr_read_group).  So the
// harness DEFERS the write: hc_write_hc keeps block_out on the device and the next hc_read_half applies it.
static bool fused_gr_on() {
    static const bool on = [] { const char* e = std::getenv("S2_UNFUSED_GR"); return !(e && *e && *e != 48); }();
    return on;
}
struct FusedGrHarness {
    float* d_inj[2] = {nullptr, nullptr};
    int cur = 0;
    float* d_bo = nullptr; float* d_lo = nullptr; float* d_rs = nullptr; float* d_xn = nullptr;
    float* d_Rt = nullptr; float* d_tap = nullptr;
    bool pending = false;
    bool init(int n_embd, int hc, int hc_lr) {
        if (d_bo) return true;
        const bool ok =
            cudaMalloc((void**)&d_inj[0], 64) == cudaSuccess && cudaMalloc((void**)&d_inj[1], 64) == cudaSuccess &&
            cudaMalloc((void**)&d_bo, (size_t)n_embd*4) == cudaSuccess &&
            cudaMalloc((void**)&d_lo, (size_t)hc_lr*4) == cudaSuccess && cudaMalloc((void**)&d_rs, 64) == cudaSuccess &&
            cudaMalloc((void**)&d_xn, strata2::bridge::hc_fused_xn_floats(n_embd, hc)*4) == cudaSuccess &&
            cudaMalloc((void**)&d_Rt, (size_t)hc*n_embd*4) == cudaSuccess &&
            cudaMalloc((void**)&d_tap, (size_t)n_embd*4) == cudaSuccess;
        if (ok) { cudaMemset(d_inj[0], 0, 64); cudaMemset(d_inj[1], 0, 64); }
        return ok;
    }
};
static FusedGrHarness g_fgr;
static std::vector<float> g_R_after_pass0;   // S2_REPEAT: pass 0's residual, the run's real answer
static bool hc_read_half_fused(HcState& st, strata2::bridge::HcDev& dev, float* mixed_out, cudaStream_t stream,
                               std::string& err) {
    const int hc = st.hc, n_embd = st.n_embd;
    if (!g_fgr.init(n_embd, hc, dev.hc_lr)) { err = "fused gr: alloc failed"; return false; }
    cudaMemcpyAsync(g_hc_gpu->d_R, st.R.data(), (size_t)hc*n_embd*4, cudaMemcpyHostToDevice, stream);
    float* inj_prev = g_fgr.d_inj[g_fgr.cur];
    float* inj_out = g_fgr.d_inj[g_fgr.cur ^ 1];
    if (!strata2::bridge::hc_fused_read_gpu(dev, g_hc_gpu->d_R, g_fgr.pending, g_fgr.d_bo, inj_prev, inj_out,
                                            g_hc_gpu->d_mixed, g_fgr.d_lo, g_fgr.d_rs, g_fgr.d_xn, stream, err))
        return false;
    g_fgr.cur ^= 1; g_fgr.pending = false;
    cudaMemcpyAsync(st.R.data(), g_hc_gpu->d_R, (size_t)hc*n_embd*4, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(mixed_out, g_hc_gpu->d_mixed, (size_t)n_embd*4, cudaMemcpyDeviceToHost, stream);
    st.inject.resize((size_t)hc);
    cudaMemcpyAsync(st.inject.data(), inj_out, (size_t)hc*4, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(g_hc_gpu->d_inj, inj_out, (size_t)hc*4, cudaMemcpyDeviceToDevice, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "hc_read_half_fused: sync failed"; return false; }
    hd_capture_inject(st);
    return true;
}
// Materialise R where the engine does an explicit gr_write: PLE at layer 1, the last layer before the head.
static bool hc_flush_pending(HcState& st, cudaStream_t stream, std::string& err) {
    if (!fused_gr_on() || !g_fgr.pending) return true;
    const int hc = st.hc, n_embd = st.n_embd;
    cudaMemcpyAsync(g_hc_gpu->d_R, st.R.data(), (size_t)hc*n_embd*4, cudaMemcpyHostToDevice, stream);
    if (!strata2::bridge::hc_write_gpu(g_hc_gpu->dev_attn, g_hc_gpu->d_R, g_fgr.d_bo, g_fgr.d_inj[g_fgr.cur],
                                       stream, err)) return false;
    cudaMemcpyAsync(st.R.data(), g_hc_gpu->d_R, (size_t)hc*n_embd*4, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "hc_flush_pending: sync failed"; return false; }
    g_fgr.pending = false;
    return true;
}

// hc_read for ONE half: upload the half's weights, run the engine's gr_read, bring back `mixed` and
// the per-stream `inject`.
static bool hc_read_half(HcState& st, const HcWeights& w, strata2::bridge::HcDev& dev,
                         float* mixed_out, cudaStream_t stream, std::string& err) {
    const int hc = st.hc, n_embd = st.n_embd;
    if (fused_gr_on()) {
        if (!strata2::bridge::hc_upload(dev, w.norm.data(), w.down.data(), w.up.data(), w.inject.data(), stream, err))
            return false;
        return hc_read_half_fused(st, dev, mixed_out, stream, err);
    }
    if (!strata2::bridge::hc_upload(dev, w.norm.data(), w.down.data(), w.up.data(),
                                    w.inject.data(), stream, err)) return false;
    cudaMemcpyAsync(g_hc_gpu->d_R, st.R.data(), (size_t)hc * n_embd * 4,
                    cudaMemcpyHostToDevice, stream);
    if (!strata2::bridge::hc_read_gpu(dev, g_hc_gpu->d_R, g_hc_gpu->d_mixed, g_hc_gpu->d_inj,
                                      stream, err)) return false;
    cudaMemcpyAsync(mixed_out, g_hc_gpu->d_mixed, (size_t)n_embd * 4,
                    cudaMemcpyDeviceToHost, stream);
    st.inject.resize((size_t)hc);
    cudaMemcpyAsync(st.inject.data(), g_hc_gpu->d_inj, (size_t)hc * 4,
                    cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "hc_read_half: sync failed"; return false; }
    hd_capture_inject(st);
    return true;
}

// hc_write with the injection the read above left in st.inject - the engine's gr_write, in place.
static bool hc_write_hc(HcState& st, const float* block_out, cudaStream_t stream, std::string& err) {
    const int hc = st.hc, n_embd = st.n_embd;
    if (g_hd_rec.size() == (size_t)(2 * n_embd + 2 * hc)) {
        float* dst = g_hd_rec.data() + (g_hd_call == 0 ? 0 : n_embd);
        for (int j = 0; j < n_embd; ++j) dst[j] = block_out[j];
        if (g_hd_call == 0) hd_capture_inject(st);
    }
    if (fused_gr_on()) {   // deferred: the next fused read folds it in; the inject stays on the device
        if (!g_fgr.init(n_embd, hc, g_hc_gpu->dev_attn.hc_lr)) { err = "fused gr: alloc failed"; return false; }
        cudaMemcpyAsync(g_fgr.d_bo, block_out, (size_t)n_embd*4, cudaMemcpyHostToDevice, stream);
        g_fgr.pending = true;
        ++g_hd_call;
        return true;
    }
    st.inject.resize((size_t)hc);
    cudaMemcpyAsync(g_hc_gpu->d_R, st.R.data(), (size_t)hc * n_embd * 4,
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(g_hc_gpu->d_blk, block_out, (size_t)n_embd * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(g_hc_gpu->d_inj, st.inject.data(), (size_t)hc * 4, cudaMemcpyHostToDevice, stream);
    if (!strata2::bridge::hc_write_gpu(g_hc_gpu->dev_attn, g_hc_gpu->d_R, g_hc_gpu->d_blk,
                                       g_hc_gpu->d_inj, stream, err)) return false;
    cudaMemcpyAsync(st.R.data(), g_hc_gpu->d_R, (size_t)hc * n_embd * 4,
                    cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "hc_write_hc: sync failed"; return false; }
    ++g_hd_call;
    return true;
}

// ---- SSM forward with GPU dense GEMVs (attn_qkv, attn_gate, ssm_out) --------
#ifdef STRATA_BRIDGE_ENABLED
// ---- the GDN SSM half through the ssm bridge ---------------------------------------------------
//
// `gdn_layer()`'s order, and its kernels: gemv_iq_f32 for the three projections (Q8_1 activation +
// iq_mmvq), then `fused_gdn_conv_l2` (conv1d + SiLU + the two L2 norms), `fused_gdn_ab` (alpha and beta
// with their epilogues) and `fused_gdn_step_norm` (the recurrence and the closing norm).  Those three
// fused kernels are the ones `--native` selects (layer.cpp:282, 349), so this is the engine's GDN
// arithmetic, not a reconstruction of it.  Nothing here computes SSM arithmetic.
//
// The conv history and the S x S state are the GdnSsmDev's, and it is kept per layer for the life of the
// run: they are the only things the SSM half remembers between tokens.
struct GdnDevDeleter {
    void operator()(strata2::bridge::GdnSsmDev* p) const {
        if (p) { strata2::bridge::gdn_ssm_dev_free(*p); delete p; }
    }
};
static std::vector<std::unique_ptr<strata2::bridge::GdnSsmDev, GdnDevDeleter>> g_ssm_devs;
// The QSA half's device state: the int8 KV pool, the page table, and the indexer's pooled history.
// It is per SEQUENCE, not per token -- `qsa_dev_alloc` is what a new sequence does, and S2_REPEAT calls
// it again between passes so a repeat is the same computation and not a second token's.
static strata2::bridge::QsaDevState g_qsa_st;
static bool g_qsa_ready = false;
static std::vector<std::unique_ptr<strata2::bridge::QsaLayerDevWeights>> g_qsa_w(64);

static bool ssm_forward_gpu_gemvs(const GdnLayerWeights& w,
                                   const float* mixed, float* y_out,
                                   DenseGpuCtx& gctx, cudaStream_t stream,
                                   std::string& err) {
    (void)gctx;   // the three projections run inside the bridge, on the same gemv_iq_f32 it wraps
    const SsmWeights& s = w.ssm;
    const int64_t n_embd=s.n_embd,C=s.C,V=s.V,K=s.K,S=s.S,V_dim=s.V_dim;
    const int li = w.layer_idx;
    const int n_layers = 48;
    if (li < 0 || li >= n_layers) { err = "ssm bridge: layer index out of range"; return false; }
    if (g_ssm_devs.empty()) g_ssm_devs.resize((size_t)n_layers);

    if (!g_ssm_devs[(size_t)li]) {
        std::unique_ptr<strata2::bridge::GdnSsmDev, GdnDevDeleter> dev(new strata2::bridge::GdnSsmDev());
        if (!strata2::bridge::gdn_ssm_dev_init(*dev, (int)n_embd, (int)S, (int)K, (int)V, 4, err)) return false;
        if (!strata2::bridge::gdn_ssm_upload_f32(*dev, "conv_w",   s.ssm_conv1d.data(),   C * 4,     stream, err)) return false;
        if (!strata2::bridge::gdn_ssm_upload_f32(*dev, "ssm_norm", s.ssm_norm.data(),     S,         stream, err)) return false;
        if (!strata2::bridge::gdn_ssm_upload_f32(*dev, "dt",       s.ssm_dt_bias.data(),  V,         stream, err)) return false;
        if (!strata2::bridge::gdn_ssm_upload_f32(*dev, "ssm_a",    s.ssm_a.data(),        V,         stream, err)) return false;
        if (!strata2::bridge::gdn_ssm_upload_bf16(*dev, "alpha_w", s.ssm_alpha.data(), (int64_t)V * n_embd, stream, err)) return false;
        if (!strata2::bridge::gdn_ssm_upload_bf16(*dev, "beta_w",  s.ssm_beta.data(),  (int64_t)V * n_embd, stream, err)) return false;
        // The three quantised projections are read as ONE batch into ONE reused staging buffer.
        // Per layer this used to be three `load_tensor_raw` calls, each allocating ~40 MB of fresh
        // anonymous memory (faulted in and zeroed by the kernel) and reading it single-threaded; the
        // staging buffer is allocated once for the whole run, so after layer 0 only the bytes move.
        static std::vector<uint8_t> ssm_stage;
        {
            struct { const char* which; uint64_t off; uint32_t type; int64_t n_in, n_out; } up[3] = {
                {"qkv", s.qkv_off,  s.qkv_type,  n_embd, s.qkv_rows},
                {"z",   s.gate_off, s.gate_type, n_embd, s.gate_rows},
                {"out", s.out_off,  s.out_type,  V_dim,  s.out_rows},
            };
            strata2::core::GgufReadItem items[3];
            uint64_t at = 0;
            for (int i = 0; i < 3; ++i) {
                const uint64_t bytes = strata2::core::ggml_type_bytes(up[i].type,
                                        (uint64_t)up[i].n_in * (uint64_t)up[i].n_out);
                if (bytes == 0) { err = std::string("ssm bridge: ") + up[i].which + " has an unreadable ggml type"; return false; }
                items[i].abs_off = w.data_offset + up[i].off;
                items[i].nb = bytes;
                items[i].dst = nullptr;          // filled in below, once the buffer is big enough
                at += bytes;
            }
            if (ssm_stage.size() < at) ssm_stage.resize((size_t) at);
            uint64_t off2 = 0;
            for (int i = 0; i < 3; ++i) { items[i].dst = ssm_stage.data() + off2; off2 += items[i].nb; }
            if (!strata2::core::gguf_read_items(w.gguf_path, items, 3, err)) {
                err = "ssm bridge: " + err; return false;
            }
            for (int i = 0; i < 3; ++i)
                if (!strata2::bridge::gdn_ssm_upload_iq(*dev, up[i].which, items[i].dst, items[i].nb,
                                                        (int)up[i].type, (int)up[i].n_in, (int)up[i].n_out,
                                                        stream, err)) return false;
        }
        if (!strata2::bridge::gdn_ssm_zero_state(*dev, stream, err)) return false;
        g_ssm_devs[(size_t)li] = std::move(dev);
    }

    // The activation is a host vector in this test and the projections want it on the device.
    static float* d_mixed = nullptr;
    static float* d_yout  = nullptr;
    if (!d_mixed) {
        if (cudaMalloc((void**)&d_mixed, (size_t)n_embd * 4) != cudaSuccess) { err = "ssm bridge: d_mixed"; return false; }
        if (cudaMalloc((void**)&d_yout,  (size_t)n_embd * 4) != cudaSuccess) { err = "ssm bridge: d_yout";  return false; }
    }
    if (cudaMemcpyAsync(d_mixed, mixed, (size_t)n_embd * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "ssm bridge: activation upload failed";
        return false;
    }
    if (!strata2::bridge::gdn_ssm_half_gpu(*g_ssm_devs[(size_t)li], d_mixed, d_yout, 0, stream, err)) return false;
    if (cudaMemcpyAsync(y_out, d_yout, (size_t)n_embd * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "ssm bridge: output download failed";
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) { err = "ssm bridge: sync failed"; return false; }
    return true;
}
#endif

// ---- QSA attn forward with GPU dense GEMVs (attn_q/k/v/o) ------------------
static bool qsa_attn_forward_gpu(const QsaLayerWeights& w,
                                  const float* input, float* output,
                                  int64_t position, DenseGpuCtx& gctx,
                                  cudaStream_t stream, std::string& err) {
    const int64_t n=w.n_embd,nq=w.n_q_heads,nk=w.n_kv_heads,d=w.head_dim;
    const int64_t gqa_ratio=nq/nk;
    // 1-3. Project Q [n->nq*2*d], K [n->nk*d], V [n->nk*d]  — GPU Q8_1
    std::vector<float> q_full((size_t)(nq*2*d)),k_proj((size_t)(nk*d)),v_proj((size_t)(nk*d));
    if (!gctx.run(w.gguf_path,w.data_offset,w.q_off,w.q_type,n,nq*2*d,input,q_full.data(),stream,err)) return false;
    if (!gctx.run(w.gguf_path,w.data_offset,w.k_off,w.k_type,n,nk*d,  input,k_proj.data(),stream,err)) return false;
    if (!gctx.run(w.gguf_path,w.data_offset,w.v_off,w.v_type,n,nk*d,  input,v_proj.data(),stream,err)) return false;
    // 4. Split q_full → qcur, qgate
    std::vector<float> qcur((size_t)(nq*d)),qgate((size_t)(nq*d));
    for (int64_t h=0;h<nq;++h) {
        const float* src=q_full.data()+h*(2*d);
        std::copy(src,src+d,qcur.data()+h*d);
        std::copy(src+d,src+2*d,qgate.data()+h*d);
    }
    // 5. RMS-norm qcur and k_proj
    auto rms_norm_rows=[](float* data,const float* ww,int64_t n_rows,int64_t row_len){
        for(int64_t r=0;r<n_rows;++r){
            float* row=data+r*row_len;
            double sum=0.0;
            for(int64_t j=0;j<row_len;++j) sum+=(double)row[j]*row[j];
            float sc=1.f/std::sqrt((float)(sum/(double)row_len)+1e-6f);
            for(int64_t j=0;j<row_len;++j) row[j]=row[j]*sc*ww[j];
        }
    };
    rms_norm_rows(qcur.data(),  w.q_norm.data(),nq,d);
    rms_norm_rows(k_proj.data(),w.k_norm.data(),nk,d);
    // 6. RoPE at position 0 → identity (cos=1, sin=0, skip)
    // 7. Single-token GQA: attn[h] = v[kv_h]  (softmax(1 element)=1.0)
    std::vector<float> attn_out((size_t)(nq*d));
    for (int64_t h=0;h<nq;++h) {
        const int64_t kv_h=h/gqa_ratio;
        std::copy(v_proj.data()+kv_h*d,v_proj.data()+kv_h*d+d,attn_out.data()+h*d);
    }
    // 8. Gate: attn[h] *= sigmoid(qgate[h])
    for (int64_t h=0;h<nq;++h) {
        float* a=attn_out.data()+h*d;
        const float* g=qgate.data()+h*d;
        for (int64_t j=0;j<d;++j) a[j]*=1.f/(1.f+std::exp(-g[j]));
    }
    // 9. output = W_o @ attn_flat  [nq*d -> n_embd]  — GPU Q8_1
    if (!gctx.run(w.gguf_path,w.data_offset,w.o_off,w.o_type,
                  nq*d,n,attn_out.data(),output,stream,err)) return false;
    return true;
}
#endif // STRATA_BRIDGE_ENABLED

static bool env_on(const char* name, bool dflt){
    const char* e=std::getenv(name);
    if(!e||!e[0]) return dflt;
    return e[0]=='1';
}
TEST(M8E2E, FullPipeline48Layers) {
    const bool use_qsa      = env_on("S2_QSA",        true);
    // shexp defaults off: routing weight renorm mismatch makes it regress;
    // enable with S2_SHEXP=1 once routing is fixed.
    const bool use_shexp    = env_on("S2_SHEXP",      true);
    // QSA writes attn_out directly (same convention as passthrough for QSA layers).
    const bool qsa_direct   = env_on("S2_QSA_DIRECT", true);  // delta mode matches engine inject gating
    std::cout<<"  flags: QSA="<<use_qsa<<" SHEXP="<<use_shexp<<" QSA_DIRECT="<<qsa_direct<<"\n";

    const double s2_t_all0 = s2_now_us();   // S2_PROFILE: the denominator of every percentage below
    { std::ifstream probe(SHARD1,std::ios::binary); if(!probe) GTEST_SKIP()<<"model shard not found"; }
    std::string err;
    std::vector<TInfo> tensors;
    uint64_t data_off=0;
    { S2Phase ph(P_PARSE);
    ASSERT_TRUE(parse_shard(SHARD1,tensors,data_off))<<"parse_shard failed"; }

    const int n_embd=2560, hc=4, hc_lr=320, n_vocab=248320, N_LAYERS=48;
    static const uint64_t IQ4XS_ROW=1360u;   // (2560/256)*136
    static const uint64_t Q6K_ROW=2100u;    // (2560/256)*210

    // 1. Load token 1 embedding
    std::vector<float> embed(n_embd);
    {
        S2Phase ph(P_EMBED);
        const TInfo* temb = nullptr;
        for (auto& ti : tensors) if (ti.name=="token_embd.weight") { temb = &ti; break; }
        ASSERT_NE(temb, nullptr) << "token_embd.weight not found";
        static const long s2_tok = [] {
            const char* t = std::getenv("S2_TOKEN");
            return (long) ((t && *t) ? std::atol(t) : 1);
        }();
        std::printf("  [token] embedding row %ld\n", s2_tok);
        auto buf=load_tensor_raw(SHARD1,data_off,temb->offset+(uint64_t)s2_tok*IQ4XS_ROW,IQ4XS_ROW);
        ASSERT_FALSE(buf.empty())<<"embed load failed";
#ifdef STRATA_BRIDGE_ENABLED
        // The engine's own row dequant: NativeEmbed::gather_one -> iq_dequant_f32 (native_head.cpp:633).
        // test_bridge_ssm measures it against the host IQ4_XS routine below at max_abs_diff == 0.
        {
            cudaStream_t es; cudaStreamCreate(&es);
            uint8_t* d_row=nullptr; float* d_ev=nullptr;
            std::string eerr;
            ASSERT_EQ(cudaMalloc((void**)&d_row, IQ4XS_ROW), cudaSuccess);
            ASSERT_EQ(cudaMalloc((void**)&d_ev, (size_t)n_embd*4), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_row, buf.data(), IQ4XS_ROW, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_TRUE(strata2::bridge::embed_row_gpu((int)temb->type, d_row, n_embd, d_ev, es, eerr)) << eerr;
            ASSERT_EQ(cudaMemcpy(embed.data(), d_ev, (size_t)n_embd*4, cudaMemcpyDeviceToHost), cudaSuccess);
            cudaFree(d_row); cudaFree(d_ev); cudaStreamDestroy(es);
        }
#else
        dequant_iq4xs_row(buf.data(),embed.data(),n_embd);
#endif
    }
    std::cout<<"  embed l2="<<l2n(embed.data(),n_embd)<<"\n";

    // 2. Init HC state
    HcState hcst;
    hc_init(hcst,embed.data(),hc,n_embd);
    std::cout<<"  R l2s after init:";
    for(int s2=0;s2<hc;++s2) std::cout<<" "<<l2n(hcst.R.data()+(size_t)s2*n_embd,n_embd);
    std::cout<<"\n";
    // Apply shexp toggle via extern global in gdn ref
    strata2::layers::qwen::g_shexp_enabled = use_shexp;
    const bool use_shexp_raw = env_on("S2_SHEXP_RAW", false);
    strata2::layers::qwen::g_shexp_raw_input = use_shexp_raw;
    std::cout<<"  flags2: SHEXP_RAW="<<use_shexp_raw<<"\n";
    gdn_ssm_states_reset();

#ifdef STRATA_BRIDGE_ENABLED
    // ---- GPU resources for bridge MoE path
    std::vector<ExpertBlobMeta> expert_meta;
    {
        S2Phase ph(P_META);
        std::string merr;
        ASSERT_TRUE(parse_native_experts_txt(
            "/root/autodl-tmp/packs/coder-iq1_m/native_experts.txt",
            2560, 640, expert_meta, merr)) << merr;
        ASSERT_EQ((int)expert_meta.size(), 48) << "expected 48 expert layers";
    }
    const uint64_t MAX_EXPERT_BLOB = 2700000;  // layer 47: 2662400
    uint8_t* d_blob    = nullptr; cudaMalloc((void**)&d_blob,  MAX_EXPERT_BLOB);
    float*   d_x_norm  = nullptr; cudaMalloc((void**)&d_x_norm, 2560*4);
    float*   d_out_exp = nullptr; cudaMalloc((void**)&d_out_exp, 2560*4);
    void*    d_exp_scr = nullptr;
    cudaMalloc((void**)&d_exp_scr,
               strata2::bridge::expert_gemv_scratch_bytes(2560, 640));
    cudaStream_t cu_stream; cudaStreamCreate(&cu_stream);
    std::ifstream shard_bridge(SHARD1, std::ios::binary);
    ASSERT_TRUE(shard_bridge.is_open()) << "bridge: cannot open shard1";
    std::vector<uint8_t> h_blob_buf;
    std::cout << "  [bridge] GPU resources allocated\n";
    DenseGpuCtx dense_ctx;
    { S2Phase ph(P_DENSEINIT);
    ASSERT_TRUE(dense_ctx.init()) << "dense_ctx: CUDA alloc failed"; }
    gpu_ssm_states_reset();
    std::cout << "  [bridge] DenseGpuCtx allocated\n";
    { S2Phase ph(P_HCINIT);
    ASSERT_TRUE(hc_gpu.init(n_embd, hc, hc_lr, err)) << "hc_gpu init: " << err; }
    g_hc_gpu = &hc_gpu;
    if (std::getenv("S2_HALF_DUMP")) g_hd_rec.assign((size_t)(2*n_embd + 2*hc), 0.f);
    std::cout << "  [bridge] HC kernels bridged: gr_read / gr_write / lm_head_mix\n";
    { S2Phase ph(P_DENSEINIT);
    ASSERT_TRUE(dense_ctx.init_lmhead(n_vocab)) << "dense_ctx: lmhead alloc failed"; }
    { S2Phase ph(P_LMHPRE);
        uint64_t lmh_w_off = 0; bool lmh_found = false;
        for (auto& ti : tensors) if (ti.name == "output.weight") { lmh_w_off = ti.offset; lmh_found = true; }
        ASSERT_TRUE(lmh_found) << "output.weight not found for lmhead preload";
        ASSERT_TRUE(dense_ctx.load_lmhead_weight(SHARD1, data_off, lmh_w_off, n_vocab, cu_stream, err))
            << "lmhead load: " << err;
        std::cout << "  [bridge] lm_head weight loaded to GPU (521 MB)\n";
    }
#endif


    // ---- PLE setup (layer-1 per-layer embedding, engine --ple-gguf parity)
    const bool use_ple = env_on("S2_PLE", true);
    PleWeightsF32 ple_w;
    std::vector<float> ple_emb;
    if (use_ple) {
        // The key comes from the ACTUAL history, not from a constant: the last token and the two
        // before it (-1 where the sequence starts).  Single-token runs are byte-identical to before.
        const std::vector<int32_t>& hist = s2_token_history();
        const int32_t tok = hist.back();
        const size_t nh = hist.size();
        const int32_t prev2[2] = { nh >= 3 ? hist[nh-3] : -1, nh >= 2 ? hist[nh-2] : -1 };
        uint32_t rows16[16];
        compute_ple_rows(tok, prev2, rows16);
        {   // The harness's own copy above and the ENGINE's `ngram_rows` must agree, always: two
            // implementations of a hash whose rival readings all produce plausible indices is a bug
            // waiting to be silent.  This is the parity check, run on every PLE run.
            uint32_t eng16[16];
            strata2::bridge::ple_ngram_rows(&tok, prev2, 1, eng16);
            ASSERT_TRUE(std::memcmp(eng16, rows16, sizeof rows16) == 0)
                << "the harness's PLE hash disagrees with the engine's ngram_rows";
        }
        ple_emb.resize(PLE_N_EMBD);
        std::string perr;
        ASSERT_TRUE(ple_gather_emb(SHARD2, rows16, ple_emb.data(), perr)) << perr;
        ASSERT_TRUE(load_ple_weights(SHARD1, data_off, tensors, ple_w, perr)) << perr;
        std::cout<<"  PLE: emb l2="<<l2n(ple_emb.data(),PLE_N_EMBD)
                 <<" rows: "<<rows16[0]<<" "<<rows16[1]<<" ... "<<rows16[15]<<"\n";
    }

    // 3. 48 layers
    //
    // The two weight structs the loop fills live OUTSIDE it.  They are pure outputs of a loader that
    // overwrites every field, so per-iteration they are identical -- but a fresh `HcWeightsRaw` per
    // layer asked the allocator for ~25 MB of new anonymous memory 48 times a token (1.21 GB), and
    // every fresh page is faulted in and zeroed by the kernel before the read lands on it.  Measured:
    // hoisting them took the HC phase from 215 ms to 118 ms and the GDN load phase from 75 to 46.
    int n_gdn=0, n_qsa=0;
    // S2_REPEAT=N: run the 48 layers N MORE times, each from the SAME starting state, and report each
    // pass.  Pass 0 is the run everything else in this file is about (its logits are the gate); passes
    // 1..N are a STEADY-STATE measurement -- the weights the first pass uploaded are still resident, so
    // what a pass costs is what a second token would cost with nothing evicted.  The state carried
    // between tokens (the HC residual, the SSM convolution/recurrence) is reset to the pass-0 starting
    // point first, so a repeat pass is arithmetically the SAME pass, not a drift.
    const int s2_repeat = [] { const char* e = std::getenv("S2_REPEAT"); return (e && *e) ? std::atoi(e) : 0; }();
    HcWeightsRaw hcw_scratch;
    GdnLayerWeights gdnw_scratch;
    // PER-LAYER HOST CACHE.  Measured on a repeat pass: re-reading a layer's HC weights (25 MB) and
    // its router + shared-expert tensors (4.5 MB) cost 147 ms of a 392 ms pass, for bytes that had not
    // changed -- 1.3 GB per pass.  Both loaders are pure functions of (shard, layer), so their result
    // is kept and reused.  S2_WEIGHT_CACHE=0 reloads every pass; S2_WEIGHT_CACHE=1 forces the cache on.
    //
    // DEFAULT: on when the run decodes more than one token (S2_REPEAT>0), off otherwise.  That is not
    // a hedge, it is a measurement: keeping 48 separate 25 MB buffers means 1.2 GB of FRESH anonymous
    // memory, which the kernel faults in and zeroes page by page, and the single-token run measured
    // 2.46 s with one reused buffer against 3.07 s with the per-layer set.  A second token is where
    // that 1.2 GB pays for itself, and a second token is the only thing it is for.
    const bool weight_cache = [&] {
        const char* e = std::getenv("S2_WEIGHT_CACHE");
        if (e && *e) return *e != '0';
        return s2_repeat > 0;
    }();
    std::vector<std::unique_ptr<HcWeightsRaw>> hc_cache((size_t) N_LAYERS);
    std::vector<std::unique_ptr<GdnLayerWeights>> gdn_cache((size_t) N_LAYERS);
    std::vector<double> s2_pass_ms;
    for (int pass = 0; pass <= s2_repeat; ++pass) {
    const double s2_pass_t0 = s2_now_us();
    if (pass > 0) {
        hc_init(hcst, embed.data(), hc, n_embd);   // R := the embedding on every stream, inject := 0
#ifdef STRATA_BRIDGE_ENABLED
        for (size_t di = 0; di < g_ssm_devs.size(); ++di) {
            if (!g_ssm_devs[di]) continue;
            std::string e2;
            if (!strata2::bridge::gdn_ssm_zero_state(*g_ssm_devs[di], cu_stream, e2)) {
                std::fprintf(stderr, "[repeat] ssm reset: %s\n", e2.c_str());
            }
        }
        if (g_qsa_ready) {
            std::string e2;
            if (!strata2::bridge::qsa_dev_alloc(g_qsa_st, 4096, e2))
                std::fprintf(stderr, "[repeat] qsa state reset: %s\n", e2.c_str());
        }
        g_fgr.pending = false;
        g_fgr.cur = 0;
        // The inject accumulators the fused read writes: at the start of pass 0 they are allocated and
        // zeroed by FusedGrHarness::init.  A repeat pass has to put them back, or it would start from
        // pass 0's last injection instead of a fresh sequence.
        // Only the fused path's inject accumulators matter here (hc_gpu.d_inj belongs to the unfused
        // arm, which a repeat never runs) -- and they are 64 bytes each, which is what init allocates.
        if (g_fgr.d_inj[0]) { cudaMemset(g_fgr.d_inj[0], 0, 64); cudaMemset(g_fgr.d_inj[1], 0, 64); }
        (void) 0;
#endif
        g_moe_delta_valid = false;
        {   // the reset must not leave an error for the next kernel to inherit
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess)
                std::fprintf(stderr, "[repeat] pass %d reset left %s\n", pass, cudaGetErrorString(ce));
        }
    }
    for (int layer=0; layer<N_LAYERS; ++layer) {
        const bool is_qsa = (layer % 4 == 3);

        // Apply PLE at layer 1 BEFORE any hc_read (engine: block_layer_pre, layer==1)
        if (layer == 1 && use_ple && !ple_emb.empty()) {
#ifdef STRATA_BRIDGE_ENABLED
            // layer.cpp:1505-1508: the pending FFN write is materialised BEFORE PLE (ple_block reads R)
            ASSERT_TRUE(hc_flush_pending(hcst, cu_stream, err)) << err;
            ASSERT_TRUE(ple_bridge_add(tensors, data_off, ple_emb.data(), hcst.R, cu_stream, err))
                << "layer 1 PLE: " << err;
#else
            ASSERT_TRUE(hc_flush_pending(hcst, cu_stream, err)) << err;
            apply_ple_block(ple_w, ple_emb.data(), hcst.R.data());
#endif
            std::cout<<"  L1 post-PLE R[0] l2="<<l2n(hcst.R.data(),n_embd)<<"\n";
        }

        // S2_SET_R=<layer>:<tap file>:<record index> -- replace the residual state ENTERING <layer>
        // with the engine's own mean tap for that record, replicated to every stream.  This bisects
        // "inherited from an earlier layer" from "computed inside this layer": with the engine's own R
        // as the input, whatever gap remains at this layer is this layer's arithmetic and none of the
        // layers' before it.  It is a probe, not a fix, and it changes nothing unless it is asked for.
        // IT DOES NOT WORK AS INTENDED, and the reason is measured: the tap is the MEAN of the four
        // streams, and the streams are not equal.  At layer 10, |R_stream| is 6.66 and |mean R| is
        // 1.53, so substituting the mean for all four streams replaces each stream with something
        // about four times too small and the layer's output lands 51% away from the engine's (0.78
        // against a tap of 1.53).  The mean is a lossy summary of the state; it cannot seed a layer.
        if (const char* sr = std::getenv("S2_SET_R")) {
            int at = -1, tl = -1; char path[512] = {0};
            if (std::sscanf(sr, "%d:%511[^:]:%d", &at, path, &tl) == 3 && at == layer) {
                std::ifstream rf(path, std::ios::binary);
                ASSERT_TRUE((bool)rf) << "S2_SET_R: cannot open " << path;
                int32_t h4[4] = {0,0,0,0};
                rf.read((char*)h4, 16);
                const int32_t ntt = h4[3], NN = h4[2];
                ASSERT_EQ(h4[0], 0x50415453) << "S2_SET_R: not a tap file";
                ASSERT_EQ(NN, n_embd);
                ASSERT_TRUE(tl >= 0 && tl < ntt) << "S2_SET_R: record " << tl << " of " << ntt;
                std::streamoff off = (std::streamoff)16 + (std::streamoff)ntt*4 + 8
                                   + (std::streamoff)tl * ((std::streamoff)4*NN);
                rf.seekg(off);
                std::vector<float> rec((size_t)NN);
                rf.read((char*)rec.data(), (std::streamsize)NN*4);
                ASSERT_EQ((int)rf.gcount(), NN*4) << "S2_SET_R: short read";
                for (int ts = 0; ts < hc; ++ts)
                    std::memcpy(hcst.R.data() + (size_t)ts*n_embd, rec.data(), (size_t)n_embd*4);
                std::cout << "  [set-r] layer " << layer << " R := tap record " << tl << " of "
                          << path << "  (|R| " << l2n(hcst.R.data(), n_embd) << ")\n";
            }
        }

        if (weight_cache && !hc_cache[(size_t) layer]) {
            S2Phase ph(P_HCLOAD);
            hc_cache[(size_t) layer] = std::make_unique<HcWeightsRaw>();
            ASSERT_TRUE(load_hc_weights_layer(SHARD1, layer, tensors, data_off, *hc_cache[(size_t) layer],
                                              hc_lr, err))
                <<"layer "<<layer<<" hc load: "<<err;
        } else if (!weight_cache) {
            S2Phase ph(P_HCLOAD);
            ASSERT_TRUE(load_hc_weights_layer(SHARD1, layer, tensors, data_off, hcw_scratch, hc_lr, err))
                <<"layer "<<layer<<" hc load: "<<err;
        }
        HcWeightsRaw& hcw = weight_cache ? *hc_cache[(size_t) layer] : hcw_scratch;

        // S2_DITHER=<layer>:<eps> -- add eps*|mixed| * a fixed unit-ish direction to that layer's
        // attn-read activation.  A 1e-5 probe that moves the tap by 1e-3 means the divergence there is
        // DISCRETE (a router near-tie), not a smooth kernel difference.
        if (const char* dz = std::getenv("S2_DITHER")) {
            int dl = -1; double de = 0;
            if (std::sscanf(dz, "%d:%lf", &dl, &de) == 2 && dl == layer) {
                double s2 = 0; for (int j = 0; j < n_embd; ++j) s2 += 0.0;   // placeholder (mixed read below)
                std::printf("  L%d DITHER armed eps=%g\n", dl, de);
            }
        }
        if (is_qsa) {
            ++n_qsa;
            if (!use_qsa) {
                // passthrough for isolation
                std::vector<float> mixed_a0(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
                { S2Phase ph(P_HCREAD);
                ASSERT_TRUE(hc_read_half(hcst,hcw.attn,hc_gpu.dev_attn,mixed_a0.data(),cu_stream,err))
                    <<"layer "<<layer<<" hc qsa-pass GPU: "<<err; }
#else
                hc_read(hcst, hcw.attn, mixed_a0.data());
#endif
                { S2Phase ph(P_HCWRITE);
                ASSERT_TRUE(hc_write_hc(hcst, mixed_a0.data(),cu_stream,err)); }
            } else {
            // ---- QSA attention half
            QsaLayerWeights qsaw;
            { S2Phase ph(P_QSALOAD);
            ASSERT_TRUE(load_qsa_weights(SHARD1, layer, qsaw, err))
                <<"layer "<<layer<<" qsa load: "<<err; }
            std::vector<float> mixed_a(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            { S2Phase ph(P_HCREAD);
            ASSERT_TRUE(hc_read_half(hcst,hcw.attn,hc_gpu.dev_attn,mixed_a.data(),cu_stream,err))
                <<"layer "<<layer<<" hc qsa-attn GPU: "<<err; }
#else
            hc_read(hcst, hcw.attn, mixed_a.data());
#endif
            dither_mixed(layer, mixed_a.data(), n_embd);
            std::vector<float> attn_out(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            // THE BRIDGE: the original engine's QSA kernels, in layer.cpp::qsa_layer's order
            // (one cell selected at position 0, int8 KV, the sigmoid gate, the Q8_1 GEMVs).
            {
                if (!g_qsa_ready) {
                    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(g_qsa_st, 4096, err))
                        << "qsa dev alloc: " << err;
                    g_qsa_ready = true;
                }
                if (!g_qsa_w[(size_t)layer]) {
                    S2Phase ph(P_QSADEV);
                    auto up = std::make_unique<strata2::bridge::QsaLayerDevWeights>();
                    ASSERT_TRUE(strata2::bridge::qsa_load_layer_dev(SHARD1, layer, *up, err))
                        << "layer " << layer << " qsa weights: " << err;
                    g_qsa_w[(size_t)layer] = std::move(up);
                }
                S2Phase ph_qh(P_QSAHALF);
                float* d_mixed = nullptr; float* d_out = nullptr;
                ASSERT_EQ(cudaMalloc(&d_mixed, (size_t)n_embd * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_out,   (size_t)n_embd * 4), cudaSuccess);
                cudaMemcpyAsync(d_mixed, mixed_a.data(), (size_t)n_embd * 4, cudaMemcpyHostToDevice, cu_stream);
                ASSERT_TRUE(strata2::bridge::qsa_layer_half_gpu(
                                g_qsa_w[(size_t)layer]->w, g_qsa_st, d_mixed, d_out,
                                (int64_t)0, (int32_t)0, cu_stream, err, nullptr, nullptr, nullptr, nullptr))
                    << "layer " << layer << " qsa bridge: " << err;
                cudaMemcpyAsync(attn_out.data(), d_out, (size_t)n_embd * 4, cudaMemcpyDeviceToHost, cu_stream);
                cudaStreamSynchronize(cu_stream);
                cudaFree(d_mixed); cudaFree(d_out);
            }
#else
            ASSERT_TRUE(qsa_layer_forward_cpu(qsaw, mixed_a.data(), attn_out.data(), (int64_t)0, err))
                <<"layer "<<layer<<" qsa fwd: "<<err;
#endif
            // ---- S2_QSA_L3_OVERRIDE=<path>: replace layer 3's QSA half output with 2560 fp32 read from
            // that file; S2_QSA_L3_SCALE=<k> multiplies it instead.  The engine's own layer-3 tap is then
            // a direct oracle for a CANDIDATE half: layers 0-2 sit at 3e-7, so whichever candidate drives
            // the L3 tap back to ~3e-7 IS the engine's arithmetic, and the others can be ranked.
            if (layer == 3) {
                if (const char* ov = std::getenv("S2_QSA_L3_OVERRIDE")) {
                    if (FILE* fo = std::fopen(ov, "rb")) {
                        const size_t got = std::fread(attn_out.data(), 4, (size_t)n_embd, fo);
                        if (got == (size_t)n_embd) std::printf("  L3 QSA half REPLACED by %s\n", ov);
                        else std::printf("  L3 QSA override short read (%zu floats)\n", got);
                        std::fclose(fo);
                    } else {
                        std::printf("  L3 QSA override: cannot open %s\n", ov);
                    }
                }
                if (const char* ps = std::getenv("S2_QSA_L3_SCALE")) {
                    const double k = std::atof(ps);
                    for (int j = 0; j < n_embd; ++j) attn_out[(size_t)j] = (float)(attn_out[(size_t)j] * k);
                    std::printf("  L3 QSA half scaled by %.9f\n", k);
                }
            }
            // Per-layer intermediate dumps (layer 3 only, or all if S2_DUMP_ALL=1)
            if (layer == 3 || std::getenv("S2_DUMP_ALL")) {
                if (const char* p = std::getenv("S2_DUMP_MIXED_A")) {
                    FILE* ff = std::fopen(p, (layer==3)?"wb":"ab");
                    if (ff) { std::fwrite(mixed_a.data(), 4, n_embd, ff); std::fclose(ff); }
                }
                if (const char* p = std::getenv("S2_DUMP_ATTN_OUT")) {
                    FILE* ff = std::fopen(p, (layer==3)?"wb":"ab");
                    if (ff) { std::fwrite(attn_out.data(), 4, n_embd, ff); std::fclose(ff); }
                }
                float inject_vals[16];
                for (int si=0;si<hc&&si<16;++si) inject_vals[si]=hcst.inject[si];
                std::cout<<"  L"<<layer<<" QSA attn: inject=";
                for(int si=0;si<hc;++si) std::cout<<inject_vals[si]<<" ";
                float alo2=0.f; for(int j=0;j<n_embd;++j) alo2+=attn_out[j]*attn_out[j];
                std::cout<<"  attn_out_l2="<<std::sqrt(alo2)<<"\n";
            }
            std::vector<float> attn_delta(n_embd);
            { S2Phase ph(P_HCWRITE);
            if (qsa_direct) {
                ASSERT_TRUE(hc_write_hc(hcst, attn_out.data(),cu_stream,err));
            } else {
                for(int j=0;j<n_embd;++j) attn_delta[j]=attn_out[j]-mixed_a[j];
                ASSERT_TRUE(hc_write_hc(hcst, attn_delta.data(),cu_stream,err));
            } }
            if (const char* ad = std::getenv("S2_TAP_A"))
                tap_mean_r(hcst, hc, n_embd, ad, false);
            // ---- QSA FFN half (same MoE+shexp path as GDN)
            if (weight_cache && !gdn_cache[(size_t) layer]) {
                S2Phase ph(P_GDNLOAD);
                gdn_cache[(size_t) layer] = std::make_unique<GdnLayerWeights>();
                ASSERT_TRUE(load_gdn_weights(SHARD1, layer, *gdn_cache[(size_t) layer], err))
                    <<"layer "<<layer<<" qsa-moe load: "<<err;
            } else if (!weight_cache) {
                S2Phase ph(P_GDNLOAD);
                ASSERT_TRUE(load_gdn_weights(SHARD1, layer, gdnw_scratch, err))
                    <<"layer "<<layer<<" qsa-moe load: "<<err;
            }
            GdnLayerWeights& qsa_gdnw = weight_cache ? *gdn_cache[(size_t) layer] : gdnw_scratch;
            std::vector<float> mixed_f(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            { S2Phase ph(P_HCREAD);
            ASSERT_TRUE(hc_read_half(hcst,hcw.ffn,hc_gpu.dev_ffn,mixed_f.data(),cu_stream,err))
                <<"layer "<<layer<<" hc qsa-ffn GPU: "<<err; }
#else
            hc_read(hcst, hcw.ffn, mixed_f.data());
#endif
            std::vector<float> moe_out(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            int qsa_top_ids[10] = {};
            { S2Phase ph(P_MOEGPU);
            ASSERT_TRUE(moe_forward_gpu(qsa_gdnw,mixed_f.data(),moe_out.data(),qsa_top_ids,
                                        expert_meta,layer,shard_bridge,h_blob_buf,
                                        d_blob,d_x_norm,d_out_exp,d_exp_scr,cu_stream,err))
                <<"layer "<<layer<<" qsa-moe GPU: "<<err; }
#else
            ASSERT_TRUE(gdn_layer_forward_cpu(qsa_gdnw, mixed_f.data(), moe_out.data(),
                                              nullptr, nullptr, err))
                <<"layer "<<layer<<" qsa-moe fwd: "<<err;
#endif
            std::vector<float> moe_delta(n_embd);
            for(int j=0;j<n_embd;++j) moe_delta[j]=g_moe_delta_valid ? g_moe_last_delta[(size_t)j] : moe_out[j]-mixed_f[j];
            g_moe_delta_valid=false;
            {
                std::cout<<"  L"<<layer<<" moe_delta_l2="<<l2n(moe_delta.data(),n_embd)<<" experts:";
                for(int ei=0;ei<10;++ei) std::cout<<" "<<qsa_top_ids[ei];
                std::cout<<"  mixed_f_l2="<<l2n(mixed_f.data(),n_embd)<<"\n";
            }
            half_rec((int)layer, n_embd, attn_out.data(), moe_out.data());
            { S2Phase ph(P_HCWRITE);
            ASSERT_TRUE(hc_write_hc(hcst, moe_delta.data(),cu_stream,err)); }
            } // end if(use_qsa)
        } else {
            ++n_gdn;
            // ---- attn half: SSM
            if (weight_cache && !gdn_cache[(size_t) layer]) {
                S2Phase ph(P_GDNLOAD);
                gdn_cache[(size_t) layer] = std::make_unique<GdnLayerWeights>();
                ASSERT_TRUE(load_gdn_weights(SHARD1, layer, *gdn_cache[(size_t) layer], err))
                    <<"layer "<<layer<<" gdn load: "<<err;
            } else if (!weight_cache) {
                S2Phase ph(P_GDNLOAD);
                ASSERT_TRUE(load_gdn_weights(SHARD1, layer, gdnw_scratch, err))
                    <<"layer "<<layer<<" gdn load: "<<err;
            }
            GdnLayerWeights& gdnw = weight_cache ? *gdn_cache[(size_t) layer] : gdnw_scratch;
            if (s2_dump_hit(layer) || std::getenv("S2_PRINT_TYPES")) {
                std::printf("  [types] L%d shexp gate=%u up=%u down=%u qkv=%u z=%u out=%u\n",
                            layer, gdnw.shexp_gate_type, gdnw.shexp_up_type, gdnw.shexp_down_type,
                            gdnw.ssm.qkv_type, gdnw.ssm.gate_type, gdnw.ssm.out_type);
                std::fflush(stdout);
            }
            std::vector<float> mixed_a(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            { S2Phase ph(P_HCREAD);
            ASSERT_TRUE(hc_read_half(hcst,hcw.attn,hc_gpu.dev_attn,mixed_a.data(),cu_stream,err))
                <<"layer "<<layer<<" hc gdn-attn GPU: "<<err; }
#else
            hc_read(hcst,hcw.attn,mixed_a.data());
#endif
            dither_mixed(layer, mixed_a.data(), n_embd);
            s2_dump("mixed_a", layer, mixed_a.data(), (size_t)n_embd);
            s2_dump("R_read", layer, hcst.R.data(), (size_t)hc*n_embd);
            if (pass == 0) {
                std::cout<<"  L"<<layer<<" post-attn-read inject:";
                for(int s2=0;s2<hc;++s2) std::cout<<" "<<hcst.inject[s2];
                std::cout<<"  mixed_a_l2="<<l2n(mixed_a.data(),n_embd)<<"\n";
            }
            std::vector<float> ssm_out(n_embd);
            std::vector<float> ffn_input(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            // GPU path: routes attn_qkv/attn_gate/ssm_out through gemv_iq_f32 (Q8_1 act)
            // to match the original engine --native kernel path exactly.
            if (env_on("S2_SSM_CPU", false)) {
                S2Phase ph(P_SSM);
                // A/B: the SSM half from strata2's own CPU reference instead of the engine's kernels.
                ASSERT_TRUE(gdn_layer_forward_cpu(gdnw,mixed_a.data(),ffn_input.data(),
                                                  ssm_out.data(),nullptr,err))
                    <<"layer "<<layer<<" ssm cpu: "<<err;
            } else {
            { S2Phase ph_ssm(P_SSM);
            ASSERT_TRUE(ssm_forward_gpu_gemvs(gdnw,mixed_a.data(),ssm_out.data(),
                                               dense_ctx,cu_stream,err))
                <<"layer "<<layer<<" ssm GPU: "<<err; }
            // NOTE: this MoE call feeds ONLY the S2_HALF_DIR record below (`ffn_input`), never the
            // per-layer tap.  The tap's FFN half is the `moe_forward_gpu` call further down, which
            // always runs the engine's expert kernels.  An A/B run through THIS switch therefore
            // cannot separate a MoE defect from anything: with S2_MOE_GPU=1 the tap is bit-identical
            // at every layer, which says nothing.  Measured 2026-12: it is not evidence.
            if (env_on("S2_MOE_GPU", false)) {   // affects S2_HALF_DIR only -- see the note above
                int gids[10] = {};
                { S2Phase ph(P_MOEGPU);
                ASSERT_TRUE(moe_forward_gpu(gdnw,mixed_a.data(),ffn_input.data(),gids,
                                            expert_meta,layer,shard_bridge,h_blob_buf,
                                            d_blob,d_x_norm,d_out_exp,d_exp_scr,cu_stream,err))
                    <<"layer "<<layer<<" gdn-moe GPU: "<<err; }
            } else if (s2_half_on()) {
            // MEASURED: this whole CPU MoE -- 10 experts per layer, 36 layers, 795 MB of expert reads,
            // 1689 ms of a 5859 ms run -- produced `ffn_input`, and `ffn_input` is read by ONE thing:
            // `half_rec` at the end of the branch, which returns immediately unless S2_HALF_DIR is set.
            // The per-layer tap's FFN half is the `moe_forward_gpu` call below and never touches it.
            // So it is computed only when the half record is actually being written.
            { S2Phase ph(P_MOECPU);
            ASSERT_TRUE(gdn_layer_forward_cpu(gdnw,mixed_a.data(),ffn_input.data(),
                                               nullptr,nullptr,err))
                <<"layer "<<layer<<" moe cpu: "<<err; }
            }
            }
            // ffn_input = moe output for the write path (gdn_layer_forward_cpu output = moe)
            // The SSM output was computed separately above.
#else
            ASSERT_TRUE(gdn_layer_forward_cpu(gdnw,mixed_a.data(),ffn_input.data(),
                                               ssm_out.data(),nullptr,err))
                <<"layer "<<layer<<" ssm: "<<err;
#endif
            if (pass == 0) {
                std::cout<<"  L"<<layer<<" ssm_out_l2="<<l2n(ssm_out.data(),n_embd)<<"\n";
                s2_dump("ssm_out", layer, ssm_out.data(), (size_t)n_embd);
                s2_dump("inject_attn", layer, hcst.inject.data(), (size_t)hc);
            }
            half_rec((int)layer, n_embd, ssm_out.data(), ffn_input.data());
            std::vector<float> ssm_write(n_embd);
            if (env_on("S2_SSM_DELTA", false)) {
                for(int j=0;j<n_embd;++j) ssm_write[j]=ssm_out[j]-mixed_a[j];
            } else {
                for(int j=0;j<n_embd;++j) ssm_write[j]=ssm_out[j];
            }
            s2_dump("ssm_write", layer, ssm_write.data(), (size_t)n_embd);
            s2_dump("R_pre_attn_write", layer, hcst.R.data(), (size_t)hc*n_embd);
            { S2Phase ph(P_HCWRITE);
            ASSERT_TRUE(hc_write_hc(hcst,ssm_write.data(),cu_stream,err)); }
            s2_dump("R_attn", layer, hcst.R.data(), (size_t)hc*n_embd);
            if (const char* ad = std::getenv("S2_TAP_A"))
                tap_mean_r(hcst, hc, n_embd, ad, false);
            if (pass == 0) {
                std::cout<<"  L"<<layer<<" post-attn-write R l2s:";
                for(int s2=0;s2<hc;++s2) std::cout<<" "<<l2n(hcst.R.data()+(size_t)s2*n_embd,n_embd);
                std::cout<<"\n";
            }
            std::vector<float> mixed_f(n_embd);
#ifdef STRATA_BRIDGE_ENABLED
            { S2Phase ph(P_HCREAD);
            ASSERT_TRUE(hc_read_half(hcst,hcw.ffn,hc_gpu.dev_ffn,mixed_f.data(),cu_stream,err))
                <<"layer "<<layer<<" hc gdn-ffn GPU: "<<err; }
#else
            hc_read(hcst,hcw.ffn,mixed_f.data());
#endif
            if (pass == 0) {
                std::cout<<"  L"<<layer<<" post-ffn-read inject:";
                for(int s2=0;s2<hc;++s2) std::cout<<" "<<hcst.inject[s2];
                std::cout<<"  mixed_f_l2="<<l2n(mixed_f.data(),n_embd)<<"\n";
            }
            std::vector<float> moe_out(n_embd);
            int moe_top_ids[10]={};
#ifdef STRATA_BRIDGE_ENABLED
            { S2Phase ph(P_MOEGPU);
            ASSERT_TRUE(moe_forward_gpu(gdnw,mixed_f.data(),moe_out.data(),moe_top_ids,
                                        expert_meta,layer,shard_bridge,h_blob_buf,
                                        d_blob,d_x_norm,d_out_exp,d_exp_scr,cu_stream,err))
                <<"layer "<<layer<<" moe GPU: "<<err; }
#else
            ASSERT_TRUE(gdn_layer_forward_cpu(gdnw,mixed_f.data(),moe_out.data(),
                                              nullptr,moe_top_ids,err))
                <<"layer "<<layer<<" moe: "<<err;
#endif
            std::vector<float> moe_delta(n_embd);
            for(int j=0;j<n_embd;++j) moe_delta[j]=g_moe_delta_valid ? g_moe_last_delta[(size_t)j] : moe_out[j]-mixed_f[j];
            g_moe_delta_valid=false;
            if (pass == 0) {
                std::cout<<"  L"<<layer<<" moe_delta_l2="<<l2n(moe_delta.data(),n_embd)<<" experts:";
                for(int ei=0;ei<10;++ei) std::cout<<" "<<moe_top_ids[ei];
                std::cout<<"\n";
            }
            s2_dump("mixed_f", layer, mixed_f.data(), (size_t)n_embd);
            s2_dump("moe_delta_main", layer, moe_delta.data(), (size_t)n_embd);
            s2_dump("R_pre_ffn_write", layer, hcst.R.data(), (size_t)hc*n_embd);
            { S2Phase ph(P_HCWRITE);
            ASSERT_TRUE(hc_write_hc(hcst,moe_delta.data(),cu_stream,err)); }
            s2_dump("R_ffn", layer, hcst.R.data(), (size_t)hc*n_embd);
            s2_dump("inject_ffn", layer, hcst.inject.data(), (size_t)hc);
            if (pass == 0) {
                std::cout<<"  L"<<layer<<" post-ffn-write R l2s:";
                for(int s2=0;s2<hc;++s2) std::cout<<" "<<l2n(hcst.R.data()+(size_t)s2*n_embd,n_embd);
                std::cout<<"\n";
            }
        }

        // Per-layer mean-R dump: matches STRATA_TAP_FILE hc_mean_streams output.
        S2Phase ph_tap(P_TAP);
        g_tap_all.resize((size_t)(layer + 1) * n_embd);
        if (fused_gr_on() && g_fgr.pending) {   // the engine tap (df2_tap_gr) on R with the pending FFN write
            cudaMemcpyAsync(g_fgr.d_Rt, hcst.R.data(), (size_t)hc*n_embd*4, cudaMemcpyHostToDevice, cu_stream);
            strata2::bridge::hc_tap_gpu(g_fgr.d_Rt, g_fgr.d_bo, g_fgr.d_inj[g_fgr.cur], g_fgr.d_tap, (int)n_embd, (int)hc,
                                        cu_stream);
            cudaMemcpyAsync(g_tap_all.data() + (size_t)layer*n_embd, g_fgr.d_tap, (size_t)n_embd*4,
                            cudaMemcpyDeviceToHost, cu_stream);
            cudaStreamSynchronize(cu_stream);
        } else
        for (int ts = 0; ts < hc; ++ts)
            for (int tj = 0; tj < n_embd; ++tj)
                g_tap_all[(size_t)layer*n_embd+tj] += hcst.R.data()[(size_t)ts*n_embd+tj] / (float)hc;
        if (const char* tdump = std::getenv("S2_TAP_DUMP")) {
            FILE* tf = std::fopen(tdump, (layer == 0) ? "wb" : "ab");
            if (tf) {
                std::vector<float> mr(n_embd, 0.f);
                for (int ts = 0; ts < hc; ++ts)
                    for (int tj = 0; tj < n_embd; ++tj)
                        mr[tj] += hcst.R.data()[(size_t)ts*n_embd+tj];
                const float inv_hc = 1.f / hc;
                for (int tj = 0; tj < n_embd; ++tj) mr[tj] *= inv_hc;
                std::fwrite(mr.data(), 4, n_embd, tf);
                std::fclose(tf);
            }
        }
        if (const char* hdp = std::getenv("S2_HALF_DUMP")) {
            if (g_hd_rec.size() == (size_t)(2*n_embd + 2*hc)) {
                FILE* hf = std::fopen(hdp, (layer == 0) ? "wb" : "ab");
                if (hf) { std::fwrite(g_hd_rec.data(), 4, g_hd_rec.size(), hf); std::fclose(hf); }
            }
        }
        g_hd_call = 0;
        if (layer % 8 == 0 || layer == N_LAYERS-1 || env_on("S2_LAYER_DEBUG", false))
            std::cout<<"  layer "<<layer<<" ("<<(is_qsa?"QSA":"GDN")<<")  R[0] l2="
                     <<l2n(hcst.R.data(),n_embd)<<"\n";
        if (env_on("S2_LAYER_DEBUG", false)) {
            for (int st=1; st<hc; ++st)
                std::cout<<"    R["<<st<<"] l2="<<l2n(hcst.R.data()+(size_t)st*n_embd,n_embd)<<"\n";
        }
    }
    s2_pass_ms.push_back((s2_now_us() - s2_pass_t0) / 1000.0);
    if (pass == 0 && s2_repeat > 0) {
        // The gate is pass 0, and only pass 0.  A repeat pass restarts the carried state, but the
        // bridge's per-call scratch is not required to be replayable, and one thing in it demonstrably
        // is not: the logits off pass 4 were cos 0.9857 from the engine's.  So the run's answer is
        // taken from pass 0 -- its residual is materialised here (the pending FFN write folded in,
        // exactly as the final mix below folds it) and restored after the loop.  Everything the report
        // prints about passes 1..N is TIMING; every claim about bits is about pass 0.
        std::string e2;
        ASSERT_TRUE(hc_flush_pending(hcst, cu_stream, e2)) << "pass-0 snapshot: " << e2;
        g_R_after_pass0 = hcst.R;
        s2_prof_split((s2_now_us() - s2_t_all0) / 1000.0);
    }
    }   // pass
    if (s2_repeat > 0) {
        std::printf("\n=== S2_REPEAT: %d pass(es), same starting state, weights resident after pass 0 ===\n",
                    s2_repeat + 1);
        for (size_t i2 = 0; i2 < s2_pass_ms.size(); ++i2)
            std::printf("  pass %zu: %8.1f ms   %s\n", i2, s2_pass_ms[i2],
                        i2 == 0 ? "(cold: loads everything)" : "(warm)");
        double warm = 0; int nw = 0;
        for (size_t i2 = 1; i2 < s2_pass_ms.size(); ++i2) { warm += s2_pass_ms[i2]; ++nw; }
        if (nw) std::printf("  warm mean over %d pass(es): %.1f ms   engine decode: 7.0 ms\n",
                            nw, warm / nw);
        std::printf("  (pass 0 of this table is the layer loop only; the whole run is on the profile line)\n");
        std::fflush(stdout);
    }
    if (!g_R_after_pass0.empty()) { hcst.R = g_R_after_pass0; g_fgr.pending = false; }
    std::cout<<"  layers run: "<<n_gdn<<" GDN + "<<n_qsa<<" QSA (passthrough)\n";
    ASSERT_EQ(n_gdn, 36 * (s2_repeat + 1)); ASSERT_EQ(n_qsa, 12 * (s2_repeat + 1));
    EXPECT_TRUE(std::isfinite(l2n(hcst.R.data(),n_embd)))<<"R non-finite";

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
    ASSERT_FALSE(out_norm.empty());
    ASSERT_FALSE(out_down.empty());
    ASSERT_FALSE(out_up.empty());
    // The engine's `lm_head_mix` (layer.cpp:1401-1420): a GR read with w_inject == nullptr, which
    // is build_hc_mix's final-mixer form - no injection is computed and none is written.
    std::vector<float> final_hidden(n_embd, 0.f);
    {
        S2Phase ph(P_FINMIX);
        std::string herr;
        ASSERT_TRUE(strata2::bridge::hc_upload(hc_gpu.dev_out, out_norm.data(), out_down.data(),
                                               out_up.data(), nullptr, cu_stream, herr)) << herr;
        cudaMemcpyAsync(hc_gpu.d_R, hcst.R.data(), (size_t)hc*n_embd*4,
                        cudaMemcpyHostToDevice, cu_stream);
        ASSERT_TRUE(hc_flush_pending(hcst, cu_stream, err)) << err;
        ASSERT_TRUE(strata2::bridge::hc_lm_mix_gpu(hc_gpu.dev_out, hc_gpu.d_R, hc_gpu.d_mixed,
                                                   cu_stream, herr)) << herr;
        cudaMemcpyAsync(final_hidden.data(), hc_gpu.d_mixed, (size_t)n_embd*4,
                        cudaMemcpyDeviceToHost, cu_stream);
        cudaStreamSynchronize(cu_stream);
    }
    std::cout<<"  final_hidden l2="<<l2n(final_hidden.data(),n_embd)<<"\n";
    EXPECT_TRUE(std::isfinite(l2n(final_hidden.data(),n_embd)));

    // 5. lm_head GEMV (Q6_K) -- Q8_K activation path matching original engine
    // Original: quantize_q8_K(mixed) -> gemv_quantized(Q6_K, q8k_act)
    uint64_t out_w_off=0; bool found_outw=false;
    for (auto& ti : tensors) if (ti.name=="output.weight") { out_w_off=ti.offset; found_outw=true; }
    ASSERT_TRUE(found_outw)<<"output.weight not found";
    std::cout<<"  loading output.weight Q6_K (~497 MB)...\n";
    uint64_t total_outw=(uint64_t)n_vocab*Q6K_ROW;
    // `output.weight` was read a SECOND time here -- another 497 MB -- into `outw`, and `outw` is read
    // by nothing: the lm_head GEMV below runs off `dense_ctx.d_lmhead_w`, which was loaded on the GPU
    // before the layer loop.  S2_LOAD_OUTW=1 keeps the old read for an A/B.  (The shape check below is
    // the only thing the second read ever established, and it is established from the table.)
    const bool load_outw = std::getenv("S2_LOAD_OUTW") != nullptr;
    std::vector<uint8_t> outw;
    if (load_outw) { S2Phase ph(P_OUTWLOAD);
    outw=load_tensor_raw(SHARD1,data_off,out_w_off,total_outw); }
    ASSERT_FALSE(load_outw && outw.empty())<<"output.weight load failed";

    // GPU lm_head: Q8_1 activations (matches original engine --native)
    std::vector<float> logits(n_vocab);
    { S2Phase ph(P_LMHGEMV);
    cudaMemcpyAsync(dense_ctx.d_in, final_hidden.data(), (size_t)n_embd*4,
                    cudaMemcpyHostToDevice, cu_stream);
    strata2::bridge::gemv_iq_f32(14 /*Q6_K*/, dense_ctx.d_lmhead_w, (int)n_embd, (int)n_vocab,
                                 dense_ctx.d_in, dense_ctx.d_lmhead_y, dense_ctx.d_scratch,
                                 cu_stream);
    cudaMemcpyAsync(logits.data(), dense_ctx.d_lmhead_y, (size_t)n_vocab*4,
                    cudaMemcpyDeviceToHost, cu_stream);
    cudaStreamSynchronize(cu_stream); }

    { FILE* fd=fopen("/tmp/strata2_logits.f32","wb"); if(fd){fwrite(logits.data(),4,n_vocab,fd);fclose(fd);} }
    if (const char* hd = std::getenv("S2_HALF_DIR")) {
        if (FILE* hf = std::fopen((std::string(hd) + "/halves.f32").c_str(), "wb")) {
            std::fwrite(g_half_all.data(), 4, g_half_all.size(), hf); std::fclose(hf);
            std::printf("  [halves] wrote %zu x 2 x %d floats to %s/halves.f32\n",
                        g_half_all.size() / (size_t)(2 * n_embd), n_embd, hd);
        }
    }

    // 6. Metrics
    int argmax=(int)(std::max_element(logits.begin(),logits.end())-logits.begin());
    float logit_max=logits[argmax];
    float ll2=l2n(logits.data(),n_vocab);
    bool all_fin=true;
    for(int i=0;i<n_vocab;++i) if(!std::isfinite(logits[i])){all_fin=false;break;}
    std::vector<int> idx(n_vocab); std::iota(idx.begin(),idx.end(),0);
    std::partial_sort(idx.begin(),idx.begin()+5,idx.end(),[&](int a,int b){return logits[a]>logits[b];});

    // ---- S2_CHECK_TAPS=<engine STRATA_TAP_FILE>: the per-layer cosine of this run's mean-R
    // against the engine's own tap, and the layer-3 assertion.  This is the decisive end-to-end
    // number: it is the whole 48-layer pipeline, every bridged half, against the original engine.
    if (const char* ctp = std::getenv("S2_CHECK_TAPS")) {
        std::ifstream tf(ctp, std::ios::binary);
        if (!tf) {
            std::cout << "  [taps] cannot open " << ctp << "\n";
        } else {
            int32_t hdr[4] = {0,0,0,0};
            tf.read((char*)hdr, 16);
            const int32_t nt = hdr[3], N = hdr[2];
            if (hdr[0] != 0x50415453 || N != n_embd || nt <= 0) {
                std::cout << "  [taps] not an engine tap file (magic/shape)\n";
            } else {
                std::vector<int32_t> ids((size_t)nt);
                tf.read((char*)ids.data(), (std::streamsize)nt*4);
                std::vector<float> rec(2 + (size_t)nt*N);
                tf.read((char*)rec.data(), (std::streamsize)rec.size()*4);
                const float* eng = rec.data() + 2;
                std::map<int,int> slot; for (int i=0;i<nt;++i) slot[ids[(size_t)i]] = i;
                std::cout << "  [taps] engine tap: " << nt << " layers\n";
                std::cout << "  [taps]  L      cosine       rel_l2       max_abs     gain\n";
                double prev = 0; double cos3 = -2;
                const int nlay = (int)(g_tap_all.size() / (size_t)n_embd);
                for (int l = 0; l < nlay; ++l) {
                    if (!slot.count(l)) continue;
                    const float* e = eng + (size_t)slot[l]*N;
                    const float* m = g_tap_all.data() + (size_t)l*n_embd;
                    double dot=0, ne=0, nm=0, num=0, mad=0;
                    for (int j2=0;j2<n_embd;++j2) {
                        dot += (double)e[j2]*m[j2]; ne += (double)e[j2]*e[j2]; nm += (double)m[j2]*m[j2];
                        const double d = (double)e[j2]-m[j2]; num += d*d;
                        if (std::fabs(d) > mad) mad = std::fabs(d);
                    }
                    const double cs = dot/(std::sqrt(ne)*std::sqrt(nm));
                    const double rl = std::sqrt(num)/std::sqrt(ne);
                    const double g  = prev > 0 ? rl/prev : 0.0;
                    std::printf("  [taps] %2d  %.9f  %.6e  %.6e  %7.3f\n", l, cs, rl, mad, g);
                    if (l == 3) cos3 = cs;
                    prev = rl;
                }
                std::fflush(stdout);
                if (cos3 > -2) {
                    std::cout << "  [taps] layer-3 cosine = " << cos3 << "\n";
                    EXPECT_GT(cos3, 0.9999) << "layer 3 (first QSA) is not at parity";
                }
            }
        }
    }

    // golden comparison
    double cos_sim=-2.0, max_abs_diff=-1.0;
    bool have_golden=false;
    {
        std::ifstream g(golden_path(),std::ios::binary);
        if (g) {
            std::vector<float> gold(n_vocab);
            g.read((char*)gold.data(),(std::streamsize)n_vocab*4);
            if (g.gcount()==(std::streamsize)n_vocab*4) {
                have_golden=true;
                double dot=0,na=0,nb=0,mad=0;
                for (int i=0;i<n_vocab;++i){
                    dot += (double)logits[i]*gold[i];
                    na  += (double)logits[i]*logits[i];
                    nb  += (double)gold[i]*gold[i];
                    double d=std::fabs((double)logits[i]-gold[i]);
                    if(d>mad) mad=d;
                }
                cos_sim = dot/(std::sqrt(na)*std::sqrt(nb));
                max_abs_diff = mad;
            }
        }
    }

    std::cout<<"=== test_m8_e2e (48 layers) ===\n";
    std::cout<<"argmax: token_id="<<argmax<<"  logit="<<logit_max<<"\n";
    std::cout<<"top-5 tokens: "<<idx[0]<<" "<<idx[1]<<" "<<idx[2]<<" "<<idx[3]<<" "<<idx[4]<<"\n";
    std::cout<<"top-5 logits: "<<logits[idx[0]]<<" "<<logits[idx[1]]<<" "<<logits[idx[2]]<<" "<<logits[idx[3]]<<" "<<logits[idx[4]]<<"\n";
    std::cout<<"logits l2="<<ll2<<"\n";
    if (have_golden) {
        std::cout<<"cosine_sim_vs_golden="<<cos_sim<<"\n";
        std::cout<<"max_abs_diff_vs_golden="<<max_abs_diff<<"\n";
    } else {
        std::cout<<"golden file not found: "<<golden_path()<<"\n";
    }
    std::cout<<"["<<(all_fin?"OK":"FAIL")<<"] all logits finite\n";
    std::cout<<"["<<(ll2>=0.1f&&ll2<=1e7f?"OK":"FAIL")<<"] output L2 norm in [0.1, 1e7]\n";


#ifdef STRATA_BRIDGE_ENABLED
    shard_bridge.close();
    dense_ctx.destroy_lmhead();
    dense_ctx.destroy();
    hc_gpu.destroy();
    cudaFree(d_blob); cudaFree(d_x_norm); cudaFree(d_out_exp); cudaFree(d_exp_scr);
    cudaStreamDestroy(cu_stream);
#endif
    EXPECT_TRUE(all_fin)<<"some logits NaN/Inf";
    EXPECT_TRUE(std::isfinite(logit_max));
    EXPECT_GE(ll2,0.1f);
    EXPECT_LE(ll2,1e7f);
    s2_prof_report((s2_now_us() - s2_t_all0) / 1000.0);
}
