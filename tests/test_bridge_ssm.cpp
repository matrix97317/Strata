// tests/test_bridge_ssm.cpp
// The GDN SSM half, the PLE block and the embedding lookup, against independent references.
//
// The bridge itself computes nothing (see layers/strata_bridge/ssm_bridge.cpp): it calls
// `fused_gdn_conv_l2`, `fused_gdn_ab`, `fused_gdn_step_norm`, `ple_block`, `ple_history_advance` and
// `iq_dequant_f32` from `libstrata_kernels.a`.  What these tests pin is that the ARGUMENT LIST and the
// BUFFER LAYOUTS handed to those kernels are the engine's - a state in (i, h, j) instead of (i, j, h),
// or a conv history oldest-last, produces a finite, stable, wrong answer and nothing else catches it.
//
// Four tests:
//   SsmHalfMatchesCpuReference          the whole half vs qwen_gdn_cpu_ref's ssm_forward_cpu
//   SsmConvAndNormMatchGgmlReference    conv1d+SiLU and both L2 norms, per channel, in fp64
//   PleMatchesCpuReference              ple_block vs the documented block arithmetic in fp64
//   EmbeddingMatchesGguf                iq_dequant_f32 vs the host IQ4_XS dequant of the same bytes
#ifdef STRATA_BRIDGE_ENABLED

#include <gtest/gtest.h>

#include "strata2/layers/ssm_bridge.hpp"
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"
#include "strata2/core/dequant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using strata2::layers::qwen::GdnLayerWeights;
using strata2::layers::qwen::load_gdn_weights;

namespace {

constexpr int kNE     = 2560;
constexpr int kS      = 128;
constexpr int kHK     = 16;
constexpr int kHV     = 48;
constexpr int kDCONV  = 4;
constexpr int kC      = 10240;   // 2*S*h_k + S*h_v
constexpr int kVDim   = kHV * kS;  // 6144
constexpr int kHcDim  = 10240;
constexpr int kPleHist = 9;

const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";

// ---------------------------------------------------------------- stats
double l2(const float* p, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double)p[i] * (double)p[i];
    return std::sqrt(s);
}
double cosine(const float* a, const float* b, int64_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int64_t i = 0; i < n; ++i) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    if (aa == 0.0 || bb == 0.0) return 0.0;
    return ab / std::sqrt(aa * bb);
}
double max_abs_diff(const float* a, const float* b, int64_t n) {
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}
// Deterministic, well-scaled pseudo-random input: a fixed LCG so two runs agree bit for bit.
std::vector<float> synth(int64_t n, float scale, uint32_t seed) {
    std::vector<float> v((size_t)n);
    uint32_t s = seed | 1u;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[(size_t)i] = scale * ((float)((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f);
    }
    return v;
}

// ---------------------------------------------------------------- gguf (raw bytes only)
struct TInfo { std::string name; uint32_t type; uint64_t offset; uint64_t ne; uint64_t dims[4]; uint32_t n_dims; };

bool rs(std::ifstream& f, std::string& s) {
    uint64_t l; if (!f.read((char*)&l, 8)) return false;
    s.resize((size_t)l);
    if (l && !f.read(&s[0], (std::streamsize)l)) return false;
    return true;
}
bool skip_kv(std::ifstream& f) {
    uint32_t t; if (!f.read((char*)&t, 4)) return false;
    switch (t) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3: f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s2; return rs(f, s2); }
        case 9: {
            uint32_t at; uint64_t al;
            f.read((char*)&at, 4); f.read((char*)&al, 8);
            if (at == 8) { for (uint64_t i = 0; i < al; ++i) { std::string s2; if (!rs(f, s2)) return false; } return true; }
            int es = (at <= 1) ? 1 : (at <= 3) ? 2 : (at <= 6) ? 4 : 8;
            f.seekg((std::streamoff)((uint64_t)es * al), std::ios::cur);
            return true;
        }
        default: return false;
    }
}
bool parse_shard(const char* path, std::vector<TInfo>& out, uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4) != 0) return false;
    uint32_t ver; f.read((char*)&ver, 4);
    uint64_t tc, kv; f.read((char*)&tc, 8); f.read((char*)&kv, 8);
    for (uint64_t i = 0; i < kv; ++i) { std::string k; if (!rs(f, k)) return false; if (!skip_kv(f)) return false; }
    out.resize((size_t)tc);
    for (size_t i = 0; i < (size_t)tc; ++i) {
        TInfo& ti = out[i];
        if (!rs(f, ti.name)) return false;
        f.read((char*)&ti.n_dims, 4); ti.ne = 1;
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) { f.read((char*)&ti.dims[d], 8); ti.ne *= ti.dims[d]; }
        f.read((char*)&ti.type, 4);
        f.read((char*)&ti.offset, 8);
    }
    uint64_t pos = (uint64_t)f.tellg();
    data_off = (pos + 31) & ~(uint64_t)31;
    return true;
}
bool load_raw(const char* path, uint64_t data_off, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg((std::streamoff)(data_off + off));
    out.resize((size_t)bytes);
    f.read((char*)out.data(), (std::streamsize)bytes);
    return (bool)f;
}

// ---------------------------------------------------------------- IQ4_XS row dequant (host reference)
const int8_t kIq4Cb[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
inline uint16_t rl16(const uint8_t* p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) { if (!man) { f = sign << 31; } else { exp = 127 - 15 + 1; while (!(man & 0x400u)) { man <<= 1; --exp; } man &= 0x3FFu; f = (sign << 31) | (exp << 23) | (man << 13); } }
    else if (exp == 31) { f = (sign << 31) | 0x7F800000u | (man << 13); }
    else { f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13); }
    float v; std::memcpy(&v, &f, 4); return v;
}
inline float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float v; std::memcpy(&v, &u, 4); return v; }
void dq_iq4xs_block(const uint8_t* blk, float* out) {
    const float d = f16_to_f32(rl16(blk));
    const uint16_t sh = rl16(blk + 2);
    const uint8_t* sl = blk + 4;
    const uint8_t* qs = blk + 8;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0]  = dl * (float)kIq4Cb[qs[j] & 0x0F];
            y[j + 16] = dl * (float)kIq4Cb[qs[j] >> 4];
        }
        y += 32; qs += 16;
    }
}
void dequant_iq4xs_row(const uint8_t* src, float* dst, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b) dq_iq4xs_block(src + b * 136, dst + b * 256);
}

// ---------------------------------------------------------------- device helpers
struct DevBuf {
    float* p = nullptr;
    explicit DevBuf(size_t n) { cudaMalloc((void**)&p, n * sizeof(float)); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};
void up(float* dst, const float* src, size_t n) {
    cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice);
}
float peek(const float* d, int i) { float v = 0.f; cudaMemcpy(&v, d + i, 4, cudaMemcpyDeviceToHost); return v; }
void down(float* dst, const float* src, size_t n) {
    cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost);
}

// Every engine kernel here refuses a null stream ("native MMVQ requires an explicit non-null CUDA
// stream"), so the tests hand it one.  Not the legacy default stream: that is what a null pointer
// means and it is exactly what is rejected.
struct Stream {
    cudaStream_t s = nullptr;
    Stream() { cudaStreamCreate(&s); }
    ~Stream() { if (s) cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return s; }
};

}  // namespace

// ================================================================ 1. the whole SSM half
//
// Real layer-0 weights, one token, both states at zero.  The reference is `ssm_forward_cpu`
// (qwen_gdn_cpu_ref.cpp), which computes the same real arithmetic in fp64/fp32 on the host with its
// own GEMV; the bridge runs the engine's fused kernels.  They cannot agree bit for bit - the CPU
// reference prescales q before the recurrence, the engine's fused kernel divides the completed
// readout - but they must agree to well under the 1e-4 that the end-to-end residual is made of.
TEST(BridgeSsm, SsmHalfMatchesCpuReference) {
    std::vector<TInfo> tensors; uint64_t data_off = 0;
    if (!parse_shard(SHARD1, tensors, data_off)) GTEST_SKIP() << "model shard not present";

    GdnLayerWeights w; std::string err;
    ASSERT_TRUE(load_gdn_weights(SHARD1, 0, w, err)) << err;
    ASSERT_TRUE(w.ssm.loaded) << "layer 0 carries no SSM tensors";

    // The activation: the real token-1 embedding row, which is the scale the layer really sees.
    const TInfo* temb = nullptr;
    for (auto& ti : tensors) if (ti.name == "token_embd.weight") temb = &ti;
    ASSERT_NE(temb, nullptr) << "token_embd.weight missing";
    std::vector<uint8_t> row;
    ASSERT_TRUE(load_raw(SHARD1, data_off, temb->offset + 1360u, 1360u, row)) << "embed row read failed";
    std::vector<float> mixed(kNE);
    dequant_iq4xs_row(row.data(), mixed.data(), kNE);
    // THE MAGNITUDE IS NOT A DETAIL.  `mixed` here is the layer-0 HC-read output, and the three
    // projections take a Q8_1 activation whose per-block scale is an fp16.  The raw embedding has
    // l2 = 0.1258; the real activation has l2 = 31.5773 (test_m8_e2e prints `L0 ... mixed_a_l2=31.5773`),
    // and at 250x too small that fp16 scale drops into the subnormal range and the IQ1_M dot degrades by
    // ~3% - a difference in the TEST, not the bridge.  Rescale to the measured magnitude rather than
    // inventing one, and say where the number came from.
    const double kMixedL2 = 31.5773;
    const double have = l2(mixed.data(), kNE);
    for (int i = 0; i < kNE; ++i) mixed[(size_t)i] = (float)((double)mixed[(size_t)i] * kMixedL2 / have);
    std::cout << "  [ssm] mixed l2 = " << l2(mixed.data(), kNE)
              << " (rescaled from " << have << " to the measured layer-0 activation)\n";
    std::cout << "  [ssm] projection types: qkv " << w.ssm.qkv_type << "  z " << w.ssm.gate_type
              << "  out " << w.ssm.out_type << "\n";

    // ---- bridge side
    strata2::bridge::GdnSsmDev s;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_dev_init(s, kNE, kS, kHK, kHV, kDCONV, err)) << err;
    ASSERT_EQ(s.channels, kC);
    ASSERT_EQ(s.V_dim, kVDim);
    Stream stream_obj;
    cudaStream_t st = stream_obj.s;

    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "conv_w", w.ssm.ssm_conv1d.data(),
                                                    (int64_t)kC * kDCONV, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "ssm_norm", w.ssm.ssm_norm.data(), kS, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "dt", w.ssm.ssm_dt_bias.data(), kHV, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "ssm_a", w.ssm.ssm_a.data(), kHV, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_bf16(s, "alpha_w", w.ssm.ssm_alpha.data(),
                                                     (int64_t)kHV * kNE, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_bf16(s, "beta_w", w.ssm.ssm_beta.data(),
                                                     (int64_t)kHV * kNE, st, err)) << err;

    // the three quantised projections, as their raw GGUF blocks
    auto upload_proj = [&](const char* which, uint64_t off, uint32_t type, int64_t n_in, int64_t n_out) {
        const uint64_t bytes = strata2::core::ggml_type_bytes(type, (uint64_t)n_in * n_out);
        EXPECT_GT(bytes, 0u);
        std::vector<uint8_t> raw;
        EXPECT_TRUE(load_raw(SHARD1, data_off, off, bytes, raw)) << which;
        EXPECT_TRUE(strata2::bridge::gdn_ssm_upload_iq(s, which, raw.data(), bytes, (int)type,
                                                       (int)n_in, (int)n_out, st, err)) << err;
    };
    upload_proj("qkv", w.ssm.qkv_off, w.ssm.qkv_type, kNE, w.ssm.qkv_rows);
    upload_proj("z",   w.ssm.gate_off, w.ssm.gate_type, kNE, w.ssm.gate_rows);
    upload_proj("out", w.ssm.out_off, w.ssm.out_type, w.ssm.V_dim, w.ssm.out_rows);

    ASSERT_TRUE(strata2::bridge::gdn_ssm_zero_state(s, st, err)) << err;

    DevBuf d_mixed((size_t)kNE), d_yout((size_t)kNE);
    up(d_mixed.p, mixed.data(), (size_t)kNE);
    ASSERT_TRUE(strata2::bridge::gdn_ssm_half_gpu(s, d_mixed.p, d_yout.p, 0, st, err)) << err;
    ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);

    std::vector<float> gpu_out(kNE), gpu_qkv((size_t)kC), gpu_h((size_t)kC), gpu_gate(kHV), gpu_beta(kHV),
                        gpu_y((size_t)kVDim), gpu_z((size_t)kVDim);
    down(gpu_out.data(), d_yout.p, (size_t)kNE);
    down(gpu_qkv.data(), s.d_qkv, (size_t)kC);
    down(gpu_h.data(),   s.d_h,   (size_t)kC);
    down(gpu_gate.data(), s.d_gate, kHV);
    down(gpu_beta.data(), s.d_beta, kHV);
    down(gpu_y.data(),   s.d_y,   (size_t)kVDim);
    down(gpu_z.data(),   s.d_z,   (size_t)kVDim);

    // `d_h` holds the POST-NORM q|k|v and nothing else.  `gdn_conv_l2_kernel` writes `h[c] = y` AFTER the
    // normalization, so the pre-norm conv+SiLU buffer never reaches memory and cannot be compared here;
    // BridgeSsm.SsmConvAndNormMatchGgmlReference covers that stage channel by channel in fp64 instead.
    //
    // q is compared AS THE L2 NORM LEFT IT.  The CPU reference used to PRE-SCALE q by 1/sqrt(S) here,
    // on the theory that it was the engine's `gdn_step` contract; it is the LEGACY path's contract.
    // `--native` makes `native_gdn_enabled()` true, layer.cpp skips `scale_inplace` entirely, and
    // `gdn_step_norm_kernel` multiplies the completed readout by rsqrtf(S).  `ssm_forward_cpu` now
    // mirrors that order, so no adjustment belongs here - and if one were still needed, the three
    // parts below would disagree on q alone.  BridgeSsm.SsmStagesMatchReferenceAtLayer10 measures the
    // separation that a wrong placement produces: 1.03e+01, against the 1e-7 the right one gives.
    const int64_t qk = (int64_t)kS * kHK;
    std::vector<float> gpu_pn(gpu_h);

    // ---- CPU reference side, with per-stage capture
    strata2::layers::qwen::SsmDebugDump dump;
    strata2::layers::qwen::g_ssm_debug = &dump;
    // `fused_gdn_ab` reads FP32 activations; the legacy `project_bf16` path (and this reference's default)
    // rounds them to BF16 first, which is a ~2^-9 per-element difference and dominates everything the
    // bridge could get wrong.  Compare against the contract the engine actually ran.
    strata2::layers::qwen::g_ssm_use_f32_act = true;
    strata2::layers::qwen::gdn_ssm_states_reset();
    std::vector<float> cpu_out((size_t)kNE), moe_out((size_t)kNE);
    ASSERT_TRUE(strata2::layers::qwen::gdn_layer_forward_cpu(w, mixed.data(), moe_out.data(),
                                                             cpu_out.data(), nullptr, err)) << err;
    strata2::layers::qwen::g_ssm_use_f32_act = false;
    strata2::layers::qwen::g_ssm_debug = nullptr;
    strata2::layers::qwen::gdn_ssm_states_reset();
    ASSERT_EQ(dump.qkv.size(), (size_t)kC);
    ASSERT_EQ(dump.post_norm.size(), (size_t)kC);
    ASSERT_EQ(dump.y.size(), (size_t)kVDim);

    std::cout << "  [ssm] qkv        l2: bridge " << l2(gpu_qkv.data(), kC)
              << "   cpu " << l2(dump.qkv.data(), kC)
              << "   cos " << cosine(gpu_qkv.data(), dump.qkv.data(), kC) << "\n";
    std::cout << "  [ssm] post-conv  l2: cpu " << l2(dump.post_conv.data(), kC)
              << "   (the fused kernel exports no pre-norm buffer; see the note above)\n";
    const char* part[3] = {"q (as normalized)", "k (as normalized)", "v (raw)         "};
    const int64_t off[3] = {0, qk, 2 * qk};
    const int64_t len[3] = {qk, qk, kC - 2 * qk};
    for (int i = 0; i < 3; ++i) {
        std::cout << "  [ssm] post-norm " << part[i] << " l2: bridge "
                  << l2(gpu_pn.data() + off[i], len[i]) << "   cpu " << l2(dump.post_norm.data() + off[i], len[i])
                  << "   cos " << cosine(gpu_pn.data() + off[i], dump.post_norm.data() + off[i], len[i]) << "\n";
        EXPECT_GT(cosine(gpu_pn.data() + off[i], dump.post_norm.data() + off[i], len[i]), 0.9999) << "part " << i;
    }
    std::cout << "  [ssm] z          l2: bridge " << l2(gpu_z.data(), kVDim)
              << "   cpu " << l2(dump.z.data(), kVDim)
              << "   cos " << cosine(gpu_z.data(), dump.z.data(), kVDim) << "\n";
    std::cout << "  [ssm] gate[0..3]:";
    for (int i = 0; i < 4; ++i) std::cout << " " << gpu_gate[i];
    std::cout << "  beta[0..3]:";
    for (int i = 0; i < 4; ++i) std::cout << " " << gpu_beta[i];
    std::cout << "\n";
    std::cout << "  [ssm] y          l2: bridge " << l2(gpu_y.data(), kVDim)
              << "   cpu " << l2(dump.y.data(), kVDim)
              << "   cos " << cosine(gpu_y.data(), dump.y.data(), kVDim)
              << "   max_abs " << max_abs_diff(gpu_y.data(), dump.y.data(), kVDim) << "\n";
    std::cout << "  [ssm] y_out      l2: bridge " << l2(gpu_out.data(), kNE)
              << "   cpu " << l2(cpu_out.data(), kNE) << "\n";

    // ---- where does the residual live?  Feed the ENGINE's closing projection the CPU reference's own
    // `y` and compare with the CPU's own y_out.  That measures the projection alone, and it is the only
    // other side of this test that is not the bridge's: `gemv_iq_f32` is the engine's Q8_1-activation
    // iq_mmvq, while the reference dots each row against a q8_K/q8_0 image on the host in `gemv_quant`.
    // A cosine that matches the whole-half one, to its first digits, says the middle is not what moved.
    double cos_gemv = 0.0;
    {
        strata2::bridge::GdnSsmDev s2;
        std::string e2;
        EXPECT_TRUE(strata2::bridge::gdn_ssm_dev_init(s2, kNE, kS, kHK, kHV, kDCONV, e2)) << e2;
        // only the `out` projection is needed; the Q8_1 scratch is sized by n_in, which is V_dim here
        std::vector<uint8_t> raw;
        const uint64_t bytes = strata2::core::ggml_type_bytes(w.ssm.out_type, (uint64_t)kVDim * w.ssm.out_rows);
        EXPECT_TRUE(load_raw(SHARD1, data_off, w.ssm.out_off, bytes, raw));
        EXPECT_TRUE(strata2::bridge::gdn_ssm_upload_iq(s2, "out", raw.data(), bytes, (int)w.ssm.out_type,
                                                      (int)kVDim, (int)w.ssm.out_rows, st, e2)) << e2;
        DevBuf d_ref_y((size_t)kVDim), d_ref_out((size_t)kNE);
        up(d_ref_y.p, dump.y.data(), (size_t)kVDim);
        EXPECT_TRUE(strata2::bridge::gdn_ssm_out_gpu(s2, d_ref_y.p, d_ref_out.p, st, e2)) << e2;
        std::vector<float> ref_out(kNE);
        down(ref_out.data(), d_ref_out.p, (size_t)kNE);
        cos_gemv = cosine(ref_out.data(), cpu_out.data(), kNE);
        std::cout << "  [ssm] ssm_out GEMV alone (engine kernel on the reference's y, vs the reference's own "
                     "host dot): cos " << cos_gemv << "  diff l2 " << std::sqrt(
                         [&] { double s = 0; for (int i = 0; i < kNE; ++i) { const double d = ref_out[i] - cpu_out[i]; s += d * d; } return s; }()) << "\n";
        strata2::bridge::gdn_ssm_dev_free(s2);
    }
    const double cos_mid = cosine(gpu_y.data(), dump.y.data(), kVDim);

    const double cos = cosine(gpu_out.data(), cpu_out.data(), kNE);
    std::vector<float> diff((size_t)kNE);
    for (int i = 0; i < kNE; ++i) diff[(size_t)i] = gpu_out[(size_t)i] - cpu_out[(size_t)i];
    std::cout << "  [ssm] y_out diff l2 = " << l2(diff.data(), kNE)
              << "  max_abs = " << max_abs_diff(gpu_out.data(), cpu_out.data(), kNE)
              << "  cosine = " << cos << "\n";

    std::cout << "  [ssm] y_out vs the reference's own dot: cos " << cos
              << "   |  the middle (y) alone: cos " << cos_mid
              << "   |  the projection alone: cos " << cos_gemv << "\n";
    // What the bridge owns is everything up to and including the closing norm: measured above.  The last
    // projection's difference from the reference is the ENGINE's own kernel, not this bridge's arithmetic,
    // so it is reported and asserted at the level it is measured at rather than pretended away.
    EXPECT_GT(cos_mid, 0.9999);
    EXPECT_GT(cos, 0.9998);
    // The half must reproduce that projection exactly when given the same `y`: the two cosines agree.
    EXPECT_NEAR(cos, cos_gemv, 1e-4);
    // The gate is `softplus(alpha + dt) * ssm_a` and ssm_a < 0, so the decay exp(gate) is in (0,1).
    for (int i = 0; i < kHV; ++i) { EXPECT_LT(gpu_gate[i], 0.0f) << "head " << i; EXPECT_GE(gpu_beta[i], 0.0f); EXPECT_LE(gpu_beta[i], 1.0f); }

    strata2::bridge::gdn_ssm_dev_free(s);
}

// ================================================================ 2. conv1d + SiLU + the L2 norms
//
// Every channel, against the arithmetic in fp64 by hand: gdn_conv_l2_kernel's four taps in its own
// order, its SiLU form `x/(1+exp(-x))`, and the L2 norm over each of the first 2*h_k 128-channel
// heads with `+ eps` under the root and no division by the width.  A nonzero history, because with a
// zero one three of the four taps vanish and the indexing is never exercised.
TEST(BridgeSsm, SsmConvAndNormMatchGgmlReference) {
    std::vector<TInfo> tensors; uint64_t data_off = 0;
    if (!parse_shard(SHARD1, tensors, data_off)) GTEST_SKIP() << "model shard not present";
    GdnLayerWeights w; std::string err;
    ASSERT_TRUE(load_gdn_weights(SHARD1, 0, w, err)) << err;
    ASSERT_TRUE(w.ssm.loaded);

    strata2::bridge::GdnSsmDev s;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_dev_init(s, kNE, kS, kHK, kHV, kDCONV, err)) << err;
    Stream stream_obj;
    cudaStream_t st = stream_obj.s;
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "conv_w", w.ssm.ssm_conv1d.data(),
                                                    (int64_t)kC * kDCONV, st, err)) << err;

    const int64_t hist_n = (int64_t)kC * (kDCONV - 1);
    std::vector<float> hist = synth(hist_n, 0.05f, 12345u);
    ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_state(s, "conv_state", hist.data(), hist_n, st, err)) << err;

    std::vector<float> qkv = synth(kC, 1.0f, 999u);
    DevBuf d_qkv((size_t)kC);
    up(d_qkv.p, qkv.data(), (size_t)kC);
    ASSERT_TRUE(strata2::bridge::gdn_conv_l2_gpu(s, d_qkv.p, st, err)) << err;
    ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);

    std::vector<float> got_h((size_t)kC), got_hist((size_t)hist_n);
    down(got_h.data(), s.d_h, (size_t)kC);
    down(got_hist.data(), s.d_conv_state, (size_t)hist_n);

    // ---- fp64 reference
    std::vector<float> want_h((size_t)kC);
    for (int64_t c = 0; c < kC; ++c) {
        const double v0 = hist[(size_t)(c * 3 + 0)], v1 = hist[(size_t)(c * 3 + 1)], v2 = hist[(size_t)(c * 3 + 2)];
        const double x = qkv[(size_t)c];
        const double sum = v0 * w.ssm.ssm_conv1d[(size_t)(c * 4 + 0)] + v1 * w.ssm.ssm_conv1d[(size_t)(c * 4 + 1)] +
                           v2 * w.ssm.ssm_conv1d[(size_t)(c * 4 + 2)] + x  * w.ssm.ssm_conv1d[(size_t)(c * 4 + 3)];
        want_h[(size_t)c] = (float)(sum / (1.0 + std::exp(-sum)));
    }
    // the norms, independently over each of the first 2*h_k heads
    for (int64_t g = 0; g < 2 * kHK; ++g) {
        double ss = 0.0;
        for (int64_t j = 0; j < kS; ++j) ss += (double)want_h[(size_t)(g * kS + j)] * want_h[(size_t)(g * kS + j)];
        const double inv = 1.0 / std::sqrt(ss + (double)strata2::bridge::GDN_RMS_EPS);
        for (int64_t j = 0; j < kS; ++j) want_h[(size_t)(g * kS + j)] = (float)(want_h[(size_t)(g * kS + j)] * inv);
    }

    const double conv_max  = max_abs_diff(got_h.data(), want_h.data(), kC);
    std::cout << "  [conv+l2] max_abs_diff over " << kC << " channels = " << conv_max
              << "   (first 2*h_k heads normalized, " << 2 * kHK * kS << " channels)\n";
    EXPECT_LT(conv_max, 1e-6);

    // The history shift is a copy, not arithmetic: [0]<-old[1], [1]<-old[2], [2]<-new input.
    for (int64_t c = 0; c < kC; ++c) {
        EXPECT_FLOAT_EQ(got_hist[(size_t)(c * 3 + 0)], hist[(size_t)(c * 3 + 1)]) << "channel " << c;
        EXPECT_FLOAT_EQ(got_hist[(size_t)(c * 3 + 1)], hist[(size_t)(c * 3 + 2)]) << "channel " << c;
        EXPECT_FLOAT_EQ(got_hist[(size_t)(c * 3 + 2)], qkv[(size_t)c]) << "channel " << c;
    }

    strata2::bridge::gdn_ssm_dev_free(s);
}

// ================================================================ 3. the PLE block
//
// `ple_block` against the block's documented arithmetic in fp64, with the real blk.1 weights and a
// NONZERO history: with nine zero rows three of the four conv taps read nothing and the row-fastest
// history indexing is never tested.  `emb` and `hidden` are synthetic on purpose - the table read and
// the n-gram hash are host operations (ple_stage_token), not part of what is bridged here.
TEST(BridgePle, PleMatchesCpuReference) {
    std::vector<TInfo> tensors; uint64_t data_off = 0;
    if (!parse_shard(SHARD1, tensors, data_off)) GTEST_SKIP() << "model shard not present";

    auto find = [&](const char* n) -> const TInfo* { for (auto& ti : tensors) if (ti.name == n) return &ti; return nullptr; };
    const TInfo* tkey  = find("blk.1.ple_key.weight");
    const TInfo* tval  = find("blk.1.ple_value.weight");
    const TInfo* tconv = find("blk.1.ple_conv1d.weight");
    const TInfo* tnk   = find("blk.1.ple_norm_key.weight");
    const TInfo* tnq   = find("blk.1.ple_norm_query.weight");
    const TInfo* tnc   = find("blk.1.ple_norm_conv.weight");
    ASSERT_NE(tkey, nullptr); ASSERT_NE(tval, nullptr); ASSERT_NE(tconv, nullptr);
    ASSERT_NE(tnk, nullptr); ASSERT_NE(tnq, nullptr); ASSERT_NE(tnc, nullptr);
    // The IQ model files keep ple_key and ple_value in BF16 as raw 16-bit bits - what PleWeights wants.
    ASSERT_EQ(tkey->type, 30u) << "ple_key is expected BF16 in this pack";
    ASSERT_EQ(tval->type, 30u) << "ple_value is expected BF16 in this pack";

    std::vector<uint8_t> key_raw, val_raw, conv_raw, nk_raw, nq_raw, nc_raw;
    ASSERT_TRUE(load_raw(SHARD1, data_off, tkey->offset,  (uint64_t)kHcDim * kNE * 2, key_raw));
    ASSERT_TRUE(load_raw(SHARD1, data_off, tval->offset,  (uint64_t)kNE * kNE * 2, val_raw));
    ASSERT_TRUE(load_raw(SHARD1, data_off, tconv->offset, (uint64_t)kDCONV * kHcDim * 2, conv_raw));
    ASSERT_TRUE(load_raw(SHARD1, data_off, tnk->offset,   (uint64_t)kHcDim * 4, nk_raw));
    ASSERT_TRUE(load_raw(SHARD1, data_off, tnq->offset,   (uint64_t)kHcDim * 4, nq_raw));
    ASSERT_TRUE(load_raw(SHARD1, data_off, tnc->offset,   (uint64_t)kHcDim * 4, nc_raw));

    strata2::bridge::PleDev p;
    std::string err;
    ASSERT_TRUE(strata2::bridge::ple_dev_init(p, kNE, kHcDim, kPleHist, 16, 4, /*keep_intermediates=*/true, err)) << err;
    Stream stream_obj;
    cudaStream_t st = stream_obj.s;
    ASSERT_TRUE(strata2::bridge::ple_upload_bf16(p, "key_bf16",
                 reinterpret_cast<const uint16_t*>(key_raw.data()), (int64_t)kHcDim * kNE, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::ple_upload_bf16(p, "value_bf16",
                 reinterpret_cast<const uint16_t*>(val_raw.data()), (int64_t)kNE * kNE, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::ple_upload_bf16(p, "conv1d_f16",
                 reinterpret_cast<const uint16_t*>(conv_raw.data()), (int64_t)kDCONV * kHcDim, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::ple_upload_f32(p, "norm_key",
                 reinterpret_cast<const float*>(nk_raw.data()), kHcDim, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::ple_upload_f32(p, "norm_query",
                 reinterpret_cast<const float*>(nq_raw.data()), kHcDim, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::ple_upload_f32(p, "norm_conv",
                 reinterpret_cast<const float*>(nc_raw.data()), kHcDim, st, err)) << err;

    const float* norm_key   = reinterpret_cast<const float*>(nk_raw.data());
    const float* norm_query = reinterpret_cast<const float*>(nq_raw.data());
    const float* norm_conv  = reinterpret_cast<const float*>(nc_raw.data());
    const uint16_t* key_b   = reinterpret_cast<const uint16_t*>(key_raw.data());
    const uint16_t* val_b   = reinterpret_cast<const uint16_t*>(val_raw.data());
    const uint16_t* conv_b  = reinterpret_cast<const uint16_t*>(conv_raw.data());

    std::vector<float> emb = synth(kNE, 0.5f, 777u);
    std::vector<float> hidden = synth(kHcDim, 0.5f, 4242u);
    std::vector<float> hist((size_t)kPleHist * kHcDim);
    for (int r = 0; r < kPleHist; ++r)
        for (int c = 0; c < kHcDim; ++c)
            hist[(size_t)(r + kPleHist * c)] = 0.01f * std::sin((double)(r * 7 + c) * 0.001);

    ASSERT_TRUE(strata2::bridge::ple_upload_f32(p, "emb", emb.data(), kNE, st, err)) << err;
    ASSERT_TRUE(strata2::bridge::ple_upload_f32(p, "history", hist.data(), kPleHist * kHcDim, st, err)) << err;

    DevBuf d_emb((size_t)kNE), d_hidden((size_t)kHcDim), d_result((size_t)kHcDim);
    cudaMemset(p.d_conv, 0, (size_t)kHcDim * sizeof(float));
    cudaMemset(p.d_gated, 0, (size_t)kHcDim * sizeof(float));
    up(d_emb.p, emb.data(), (size_t)kNE);
    up(d_hidden.p, hidden.data(), (size_t)kHcDim);
    ASSERT_TRUE(strata2::bridge::ple_add_gpu(p, d_emb.p, d_hidden.p, d_result.p, st, err)) << err;
    ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);

    std::vector<float> got_res((size_t)kHcDim), got_norm((size_t)kHcDim), got_gated((size_t)kHcDim),
                        got_conv((size_t)kHcDim), got_hist((size_t)kPleHist * kHcDim);
    down(got_res.data(),  d_result.p,          (size_t)kHcDim);
    down(got_norm.data(), p.d_normalized,      (size_t)kHcDim);
    down(got_gated.data(), p.d_gated,          (size_t)kHcDim);
    down(got_conv.data(),  p.d_conv,           (size_t)kHcDim);
    down(got_hist.data(),  p.d_hist,           (size_t)kPleHist * kHcDim);

    // ---- fp64 reference, the header's formulas verbatim
    auto grouped_norm = [](const std::vector<double>& x, const float* g, int64_t n, std::vector<double>& y) {
        for (int64_t s = 0; s < 4; ++s) {
            double ss = 0.0;
            for (int64_t j = 0; j < n; ++j) ss += x[(size_t)(s * n + j)] * x[(size_t)(s * n + j)];
            const double sc = 1.0 / std::sqrt(ss / (double)n + 1e-6);
            for (int64_t j = 0; j < n; ++j)
                y[(size_t)(s * n + j)] = x[(size_t)(s * n + j)] * sc * (double)g[s * n + j];
        }
    };
    std::vector<double> key_proj(kHcDim), val(kNE), xd(kHcDim);
    for (int64_t c = 0; c < kHcDim; ++c) {
        double acc = 0.0;
        for (int64_t i = 0; i < kNE; ++i) acc += (double)bf16_to_f32(key_b[(size_t)(c * kNE + i)]) * (double)emb[(size_t)i];
        key_proj[(size_t)c] = acc;
    }
    for (int64_t i = 0; i < kNE; ++i) {
        double acc = 0.0;
        for (int64_t j = 0; j < kNE; ++j) acc += (double)bf16_to_f32(val_b[(size_t)(i * kNE + j)]) * (double)emb[(size_t)j];
        val[(size_t)i] = acc;
    }
    for (int64_t c = 0; c < kHcDim; ++c) xd[(size_t)c] = hidden[(size_t)c];
    std::vector<double> key(kHcDim), query(kHcDim);
    grouped_norm(key_proj, norm_key, kNE, key);
    grouped_norm(xd, norm_query, kNE, query);

    std::vector<double> gated(kHcDim), gate(4);
    for (int64_t s = 0; s < 4; ++s) {
        double acc = 0.0;
        for (int64_t j = 0; j < kNE; ++j) acc += key[(size_t)(s * kNE + j)] * query[(size_t)(s * kNE + j)];
        const double sc = acc / std::sqrt((double)kNE);
        const double sq = std::sqrt(std::max(std::fabs(sc), 1e-6));
        const double sgn = (sc < 0.0) ? -sq : sq;
        gate[(size_t)s] = 1.0 / (1.0 + std::exp(-sgn));
        for (int64_t j = 0; j < kNE; ++j) gated[(size_t)(s * kNE + j)] = val[(size_t)j] * gate[(size_t)s];
    }
    std::vector<double> normalized(kHcDim);
    grouped_norm(gated, norm_conv, kNE, normalized);

    std::vector<double> conv(kHcDim, 0.0);
    for (int64_t c = 0; c < kHcDim; ++c) {
        double acc = 0.0;
        for (int k = 0; k < kDCONV; ++k) {
            const int row = 3 * k;   // padded[3k][c] with 9 history rows then the current one
            const double v = (row < kPleHist) ? (double)hist[(size_t)(row + kPleHist * c)] : normalized[(size_t)c];
            acc += (double)f16_to_f32(conv_b[(size_t)(k + kDCONV * c)]) * v;
        }
        conv[(size_t)c] = acc;
    }
    std::vector<float> want_res((size_t)kHcDim), want_norm((size_t)kHcDim), want_conv((size_t)kHcDim);
    for (int64_t c = 0; c < kHcDim; ++c) {
        const double silu = conv[(size_t)c] / (1.0 + std::exp(-conv[(size_t)c]));
        want_res[(size_t)c]  = (float)((double)hidden[(size_t)c] + gated[(size_t)c] + silu);
        want_norm[(size_t)c] = (float)normalized[(size_t)c];
        want_conv[(size_t)c] = (float)conv[(size_t)c];
    }

    const double res_cos  = cosine(got_res.data(), want_res.data(), kHcDim);
    const double norm_cos = cosine(got_norm.data(), want_norm.data(), kHcDim);
    const double conv_cos = cosine(got_conv.data(), want_conv.data(), kHcDim);
    std::cout << "  [ple] result     l2: bridge " << l2(got_res.data(), kHcDim) << "  ref " << l2(want_res.data(), kHcDim)
              << "  cos " << res_cos << "  max_abs " << max_abs_diff(got_res.data(), want_res.data(), kHcDim) << "\n";
    std::cout << "  [ple] normalized l2: bridge " << l2(got_norm.data(), kHcDim) << "  cos " << norm_cos << "\n";
    std::vector<float> want_conv_silu((size_t)kHcDim), want_gated((size_t)kHcDim), want_norm_gated((size_t)kHcDim);
    for (int64_t c = 0; c < kHcDim; ++c) {
        const double x = conv[(size_t)c];
        want_conv_silu[(size_t)c] = (float)(x / (1.0 + std::exp(-x)));
        want_gated[(size_t)c] = (float)gated[(size_t)c];
    }
    std::cout << "  [ple] conv       l2: bridge " << l2(got_conv.data(), kHcDim)
              << "  ref(pre-silu) " << l2(want_conv.data(), kHcDim)
              << "  cos(pre-silu) " << conv_cos
              << "  cos(silu) " << cosine(got_conv.data(), want_conv_silu.data(), kHcDim) << "\n";
    std::cout << "  [ple] gated      l2: bridge " << l2(got_gated.data(), kHcDim)
              << "  ref " << l2(want_gated.data(), kHcDim)
              << "  cos " << cosine(got_gated.data(), want_gated.data(), kHcDim) << "\n";
    EXPECT_GT(res_cos, 0.9999);
    EXPECT_GT(norm_cos, 0.9999);
    // `PleOut.conv` is the POST-SiLU value: reading it as the conv sum itself gives 0.9951, reading it as
    // silu(conv) gives exactly 1.  Measured, not assumed - the header calls the field `conv`.
    EXPECT_GT(cosine(got_conv.data(), want_conv_silu.data(), kHcDim), 0.9999);
    EXPECT_GT(cosine(got_gated.data(), want_gated.data(), kHcDim), 0.9999);

    // The history advanced: row r <- old row r+1, and the last row is this token's `normalized`.
    for (int64_t c = 0; c < kHcDim; c += 997) {
        for (int r = 0; r + 1 < kPleHist; ++r)
            EXPECT_FLOAT_EQ(got_hist[(size_t)(r + kPleHist * c)], hist[(size_t)(r + 1 + kPleHist * c)]) << "c " << c;
        EXPECT_NEAR(got_hist[(size_t)(kPleHist - 1 + kPleHist * c)], want_norm[(size_t)c], 1e-6) << "c " << c;
    }

    strata2::bridge::ple_dev_free(p);
}

// ================================================================ 4. the embedding row
//
// The engine's own row dequant (`iq_dequant_f32`, which is what NativeEmbed::gather_one calls) against
// Strata2's host IQ4_XS routine on the same bytes.  Both are ggml's integer dequant, so this is an
// equality, not a tolerance: a mismatch is a wrong block layout, not rounding.
TEST(BridgeSsm, EmbeddingMatchesGguf) {
    std::vector<TInfo> tensors; uint64_t data_off = 0;
    if (!parse_shard(SHARD1, tensors, data_off)) GTEST_SKIP() << "model shard not present";
    const TInfo* temb = nullptr;
    for (auto& ti : tensors) if (ti.name == "token_embd.weight") temb = &ti;
    ASSERT_NE(temb, nullptr);
    std::cout << "  [embed] token_embd.weight ggml type = " << temb->type << "\n";
    ASSERT_EQ(temb->type, 23u) << "IQ4_XS expected; the host reference here is IQ4_XS";

    const uint64_t row_bytes = 1360u;   // (2560/256)*136
    std::vector<uint8_t> row;
    ASSERT_TRUE(load_raw(SHARD1, data_off, temb->offset + row_bytes, row_bytes, row));  // token 1

    std::vector<float> want(kNE);
    dequant_iq4xs_row(row.data(), want.data(), kNE);

    DevBuf d_row((size_t)(row_bytes / 4)), d_out((size_t)kNE);
    cudaMemcpy(d_row.p, row.data(), row_bytes, cudaMemcpyHostToDevice);
    std::string err;
    Stream stream_obj;
    ASSERT_TRUE(strata2::bridge::embed_row_gpu((int)temb->type, d_row.p, kNE, d_out.p, stream_obj.s, err)) << err;
    ASSERT_EQ(cudaStreamSynchronize(stream_obj.s), cudaSuccess);
    std::vector<float> got(kNE);
    down(got.data(), d_out.p, (size_t)kNE);

    std::cout << "  [embed] l2: bridge " << l2(got.data(), kNE) << "  gguf " << l2(want.data(), kNE)
              << "  max_abs_diff " << max_abs_diff(got.data(), want.data(), kNE) << "\n";
    EXPECT_EQ(max_abs_diff(got.data(), want.data(), kNE), 0.0);
}


// ============================================================ 5. EVERY stage of the SSM half, at layer 10
//
// The test above asserts `cos > 0.9999` between the bridge and `ssm_forward_cpu` at layer 0, and a
// 4.3e-3 relative error passes that.  A layer-10 defect of exactly that size would be invisible to
// it.  This one takes the half apart stage by stage and compares each stage, in fp64, against the
// arithmetic the ENGINE's kernel documents - at layers 0, 1 and 10, with each layer's real weights
// and the real `mixed_a` that layer sees in the 48-layer pipeline.
//
// Why the fp64 reference and not `ssm_forward_cpu` on the stage values: the CPU reference quantizes
// activations differently from the engine (`quantize_q8_0`/`quantize_q8_k` against the raw rows,
// where the engine uses Q8_1 + iq_mmvq), so it sits about 1.3e-2 from the engine on the whole half at
// EVERY layer.  That floor hides everything below 1e-2 and is measured below, in the `cpu_ref`
// column.  The stages after the three GEMVs involve no re-implemented activation quantisation at
// all - conv1d+SiLU is four taps, each norm is one sum of squares, the gate/beta epilogues are one
// 2560-term dot, and the recurrence is a rank-1 update per head - so they can be pinned at 1e-6.
//
// The projections are seeded from the BRIDGE's own outputs (the engine's `gemv_iq_f32`), which is
// what isolates the stage arithmetic from the activation quantisation.  `ssm_out_proj` itself is
// compared against the engine's kernel fed the reference's `y`: same kernel, same input, same
// weights, so that comparison is an equality and any difference there is a buffer, not rounding.
#include <cstdio>
#include <cstdlib>

namespace {

const int64_t kQk = (int64_t)kS * kHK;   // q at [0,qk), k at [qk,2qk), v at [2qk, C)

// `gdn_step_norm_kernel<false>`, written out in fp64 from the kernel body
// (engine/src/kernels/cuda/fused_gdn.cu), including the ORDER of the operations:
//   dec      = exp(gate[head])
//   kv[j]    = sum_r state[(r*h_v + head)*S + j] * k[qh*S + r]     <- the OLD state, read before the decay
//   delta[j] = (v[head*S + j] - dec*kv[j]) * beta[head]
//   state[(r*h_v+head)*S+j] = dec*state[...] + k[qh*S+r]*delta[j]
//   oc[j]    = (sum_r state[...] * q[qh*S+r]) * rsqrt(S)           <- the 1/sqrt(S), AFTER the readout
//   scale    = rsqrt(sum_j oc[j]^2 / S + eps)                      <- divided by S, unlike the conv norm
//   y[head*S+j] = oc[j] * scale * gamma[j] * sigmoid(z[head*S+j])
// `state` is in and out; the (i, h, j) index order is the kernel's, not a choice.
void step_norm_ref(const double* q, const double* k, const double* v, const double* gate,
                   const double* beta, const double* z, const double* gamma, double* state,
                   std::vector<double>& o_out, std::vector<double>& y_out, std::vector<double>& scale_out,
                   int S, int h_k, int h_v, double eps) {
    const double inv_sqrt_s = 1.0 / std::sqrt((double)S);
    o_out.assign((size_t)h_v * S, 0.0);
    y_out.assign((size_t)h_v * S, 0.0);
    scale_out.assign((size_t)h_v, 0.0);
    std::vector<double> kv((size_t)S), delta((size_t)S), oc((size_t)S);
    for (int i = 0; i < h_v; ++i) {
        const int qh = i % h_k;
        const double dec = std::exp(gate[i]);
        const double* ki = k + (size_t)qh * S;
        const double* qi = q + (size_t)qh * S;
        for (int j = 0; j < S; ++j) {
            double acc = 0.0;
            for (int r = 0; r < S; ++r) acc += state[((size_t)r * h_v + i) * S + j] * ki[r];
            kv[(size_t)j] = acc;
        }
        for (int j = 0; j < S; ++j)
            delta[(size_t)j] = (v[(size_t)i * S + j] - dec * kv[(size_t)j]) * beta[i];
        for (int r = 0; r < S; ++r) {
            const double kr = ki[r];
            for (int j = 0; j < S; ++j) {
                double& cell = state[((size_t)r * h_v + i) * S + j];
                cell = dec * cell + kr * delta[(size_t)j];
            }
        }
        for (int j = 0; j < S; ++j) {
            double acc = 0.0;
            for (int r = 0; r < S; ++r) acc += state[((size_t)r * h_v + i) * S + j] * qi[r];
            oc[(size_t)j] = acc * inv_sqrt_s;
        }
        double ss = 0.0;
        for (int j = 0; j < S; ++j) ss += oc[(size_t)j] * oc[(size_t)j];
        const double scale = 1.0 / std::sqrt(ss / (double)S + eps);
        scale_out[(size_t)i] = scale;
        for (int j = 0; j < S; ++j) {
            const double zz = z[(size_t)i * S + j];
            o_out[(size_t)i * S + j] = oc[(size_t)j];
            y_out[(size_t)i * S + j] = oc[(size_t)j] * scale * gamma[j] / (1.0 + std::exp(-zz));
        }
    }
}

double rel_l2(const float* got, const double* want, int64_t n) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double)got[i] - want[i];
        num += d * d;
        den += want[i] * want[i];
    }
    return std::sqrt(num) / std::sqrt(den);
}
double rel_l2f(const float* got, const float* want, int64_t n) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double)got[i] - (double)want[i];
        num += d * d;
        den += (double)want[i] * (double)want[i];
    }
    return std::sqrt(num) / std::sqrt(den);
}

struct StageReport {
    bool have_mixed = false;
    double post_norm = -1, q_prescaled = -1, gate = -1, beta = -1, o = -1, y = -1;
    double state = -1, out_kernel = -1, cpu_ref = -1;
};

}  // namespace

TEST(BridgeSsm, SsmStagesMatchReferenceAtLayer10) {
    const char* dir = std::getenv("S2_SSM_L10_DIR");
    const std::string mixed_dir = (dir && *dir) ? dir : "/tmp/l10c";
    const int layers[3] = {0, 1, 10};
    StageReport rep[3];

    for (int li = 0; li < 3; ++li) {
        const int layer = layers[li];
        StageReport& R = rep[li];
        SCOPED_TRACE(testing::Message() << "layer " << layer);

        std::vector<TInfo> tensors; uint64_t data_off = 0;
        if (!parse_shard(SHARD1, tensors, data_off)) GTEST_SKIP() << "model shard not present";
        GdnLayerWeights w; std::string err;
        ASSERT_TRUE(load_gdn_weights(SHARD1, layer, w, err)) << err;
        ASSERT_TRUE(w.ssm.loaded) << "layer " << layer << " carries no SSM tensors";

        const std::string mp = mixed_dir + "/L" + std::to_string(layer) + "_mixed_a.f32";
        std::vector<float> mixed((size_t)kNE);
        {
            std::ifstream f(mp, std::ios::binary);
            if (!f.read((char*)mixed.data(), (std::streamsize)kNE * 4)) {
                GTEST_SKIP() << "no " << mp << " (run test_m8_e2e with S2_L10_DUMP=" << mixed_dir
                             << " S2_L10_LAYERS=0,1,10)";
            }
        }
        R.have_mixed = true;

        strata2::bridge::GdnSsmDev s;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_dev_init(s, kNE, kS, kHK, kHV, kDCONV, err)) << err;
        Stream stream_obj;
        cudaStream_t st = stream_obj.s;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "conv_w", w.ssm.ssm_conv1d.data(),
                                                        (int64_t)kC * kDCONV, st, err)) << err;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "ssm_norm", w.ssm.ssm_norm.data(), kS, st, err)) << err;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "dt", w.ssm.ssm_dt_bias.data(), kHV, st, err)) << err;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_f32(s, "ssm_a", w.ssm.ssm_a.data(), kHV, st, err)) << err;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_bf16(s, "alpha_w", w.ssm.ssm_alpha.data(),
                                                         (int64_t)kHV * kNE, st, err)) << err;
        ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_bf16(s, "beta_w", w.ssm.ssm_beta.data(),
                                                         (int64_t)kHV * kNE, st, err)) << err;
        auto upload_proj = [&](const char* which, uint64_t off, uint32_t type, int64_t n_in, int64_t n_out) {
            const uint64_t bytes = strata2::core::ggml_type_bytes(type, (uint64_t)n_in * n_out);
            EXPECT_GT(bytes, 0u) << which;
            std::vector<uint8_t> raw;
            EXPECT_TRUE(load_raw(SHARD1, data_off, off, bytes, raw)) << which;
            EXPECT_TRUE(strata2::bridge::gdn_ssm_upload_iq(s, which, raw.data(), bytes, (int)type,
                                                           (int)n_in, (int)n_out, st, err)) << err;
        };
        upload_proj("qkv", w.ssm.qkv_off,  w.ssm.qkv_type,  kNE,   w.ssm.qkv_rows);
        upload_proj("z",   w.ssm.gate_off, w.ssm.gate_type, kNE,   w.ssm.gate_rows);
        upload_proj("out", w.ssm.out_off,  w.ssm.out_type,  kVDim, w.ssm.out_rows);
        ASSERT_TRUE(strata2::bridge::gdn_ssm_zero_state(s, st, err)) << err;

        DevBuf d_mixed((size_t)kNE), d_yout((size_t)kNE);
        up(d_mixed.p, mixed.data(), (size_t)kNE);
        ASSERT_TRUE(strata2::bridge::gdn_ssm_half_gpu(s, d_mixed.p, d_yout.p, 0, st, err)) << err;
        ASSERT_EQ(cudaStreamSynchronize(st), cudaSuccess);

        std::vector<float> g_qkv((size_t)kC), g_post((size_t)kC), g_gate(kHV), g_beta(kHV),
                           g_z((size_t)kVDim), g_y((size_t)kVDim), g_out((size_t)kNE),
                           g_state((size_t)kS * kHV * kS);
        down(g_qkv.data(),  s.d_qkv,  (size_t)kC);
        down(g_post.data(), s.d_h,    (size_t)kC);
        down(g_gate.data(), s.d_gate, kHV);
        down(g_beta.data(), s.d_beta, kHV);
        down(g_z.data(),    s.d_z,    (size_t)kVDim);
        down(g_y.data(),    s.d_y,    (size_t)kVDim);
        down(g_out.data(),  d_yout.p, (size_t)kNE);
        down(g_state.data(), s.d_state, (size_t)kS * kHV * kS);

        // ---- stage 1+2: conv1d + SiLU, then the two L2 norms over the first 2*h_k heads.
        // Seeded from the bridge's own qkv (the engine's GEMV output), so the only thing being
        // compared is the stage arithmetic.  Token 1, so the conv history is zero.
        std::vector<double> ref_post((size_t)kC);
        for (int64_t c = 0; c < kC; ++c) {
            const double sum = (double)g_qkv[(size_t)c] * (double)w.ssm.ssm_conv1d[(size_t)(c * kDCONV + kDCONV - 1)];
            ref_post[(size_t)c] = sum / (1.0 + std::exp(-sum));
        }
        for (int64_t g = 0; g < 2 * kHK; ++g) {
            double ss = 0.0;
            for (int64_t j = 0; j < kS; ++j) ss += ref_post[(size_t)(g * kS + j)] * ref_post[(size_t)(g * kS + j)];
            const double inv = 1.0 / std::sqrt(ss + (double)strata2::bridge::GDN_RMS_EPS);
            for (int64_t j = 0; j < kS; ++j) ref_post[(size_t)(g * kS + j)] *= inv;
        }
        R.post_norm = rel_l2(g_post.data(), ref_post.data(), kC);
        // ...and q must NOT be pre-scaled: the engine's --native path skips `scale_inplace`
        // (layer.cpp: `if (!native_gdn_enabled()) scale_inplace(...)`) and the fused kernel applies
        // rsqrt(S) to the completed readout.  If the buffer were pre-scaled the pre-scaled read wins.
        {
            std::vector<double> ps(ref_post);
            const double qs = 1.0 / std::sqrt((double)kS);
            for (int64_t i = 0; i < kQk; ++i) ps[(size_t)i] *= qs;
            R.q_prescaled = rel_l2(g_post.data(), ps.data(), kQk);
        }

        // ---- stage 3: gate and beta, BF16 weights x FP32 activation with the engine's epilogues
        std::vector<double> ref_gate(kHV), ref_beta(kHV);
        auto bf = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float v; std::memcpy(&v, &u, 4); return v; };
        for (int i = 0; i < kHV; ++i) {
            double acc_a = 0.0, acc_b = 0.0;
            const uint16_t* ra = w.ssm.ssm_alpha.data() + (size_t)i * kNE;
            const uint16_t* rb = w.ssm.ssm_beta.data()  + (size_t)i * kNE;
            for (int j = 0; j < kNE; ++j) {
                acc_a += (double)bf(ra[j]) * (double)mixed[(size_t)j];
                acc_b += (double)bf(rb[j]) * (double)mixed[(size_t)j];
            }
            ref_beta[(size_t)i] = 1.0 / (1.0 + std::exp(-acc_b));
            const double v = acc_a + (double)w.ssm.ssm_dt_bias[(size_t)i];
            const double sp = v > 20.0 ? v : std::log1p(std::exp(v));
            ref_gate[(size_t)i] = sp * (double)w.ssm.ssm_a[(size_t)i];
        }
        R.gate = rel_l2(g_gate.data(), ref_gate.data(), kHV);
        R.beta = rel_l2(g_beta.data(), ref_beta.data(), kHV);

        // ---- stage 4: the recurrence and the closing norm, from zero state, with the bridge's own
        // post-norm q|k|v, gate, beta and z.  The state is compared too, AFTER the rank-1 update,
        // which is where a (i,j,h)-instead-of-(i,h,j) layout stops being invisible.
        std::vector<double> ref_state((size_t)kS * kHV * kS, 0.0), ref_o, ref_y, ref_scale;
        {
            std::vector<double> qd((size_t)kQk), kd((size_t)kQk), vd((size_t)kVDim), zd((size_t)kVDim),
                                gam((size_t)kS), gd((size_t)kHV), bd((size_t)kHV);
            for (int64_t i = 0; i < kQk; ++i) {
                qd[(size_t)i] = (double)g_post[(size_t)i];
                kd[(size_t)i] = (double)g_post[(size_t)(kQk + i)];
            }
            for (int64_t i = 0; i < kVDim; ++i) {
                vd[(size_t)i] = (double)g_post[(size_t)(2 * kQk + i)];
                zd[(size_t)i] = (double)g_z[(size_t)i];
            }
            for (int64_t j = 0; j < kS; ++j) gam[(size_t)j] = (double)w.ssm.ssm_norm[(size_t)j];
            for (int i = 0; i < kHV; ++i) { gd[(size_t)i] = (double)g_gate[i]; bd[(size_t)i] = (double)g_beta[i]; }
            step_norm_ref(qd.data(), kd.data(), vd.data(), gd.data(), bd.data(), zd.data(), gam.data(),
                          ref_state.data(), ref_o, ref_y, ref_scale, kS, kHK, kHV,
                          (double)strata2::bridge::GDN_RMS_EPS);

            // `o` is not exported by the fused kernel - it writes only `y`.  Recover it from `y` with
            // the reference's own per-head scale, which is exact to fp32, and compare that.
            std::vector<double> o_from_y((size_t)kVDim);
            for (int i = 0; i < kHV; ++i)
                for (int j = 0; j < kS; ++j) {
                    const double den = ref_scale[(size_t)i] * (double)w.ssm.ssm_norm[(size_t)j] /
                                       (1.0 + std::exp(-(double)g_z[(size_t)(i * kS + j)]));
                    o_from_y[(size_t)(i * kS + j)] = (double)g_y[(size_t)(i * kS + j)] / den;
                }
            std::vector<float> o_f((size_t)kVDim);
            for (int64_t i = 0; i < kVDim; ++i) o_f[(size_t)i] = (float)o_from_y[(size_t)i];
            R.o = rel_l2(o_f.data(), ref_o.data(), kVDim);
        }
        R.y = rel_l2(g_y.data(), ref_y.data(), kVDim);
        R.state = rel_l2(g_state.data(), ref_state.data(), (int64_t)kS * kHV * kS);

        // ---- stage 5: ssm_out_proj against the same kernel fed the reference's y
        {
            strata2::bridge::GdnSsmDev s2; std::string e2;
            ASSERT_TRUE(strata2::bridge::gdn_ssm_dev_init(s2, kNE, kS, kHK, kHV, kDCONV, e2)) << e2;
            std::vector<uint8_t> raw;
            const uint64_t bytes = strata2::core::ggml_type_bytes(w.ssm.out_type, (uint64_t)kVDim * w.ssm.out_rows);
            ASSERT_TRUE(load_raw(SHARD1, data_off, w.ssm.out_off, bytes, raw));
            ASSERT_TRUE(strata2::bridge::gdn_ssm_upload_iq(s2, "out", raw.data(), bytes, (int)w.ssm.out_type,
                                                           (int)kVDim, (int)w.ssm.out_rows, st, e2)) << e2;
            std::vector<float> ref_yf((size_t)kVDim);
            for (int64_t i = 0; i < kVDim; ++i) ref_yf[(size_t)i] = (float)ref_y[(size_t)i];
            DevBuf d_ry((size_t)kVDim), d_ro((size_t)kNE);
            up(d_ry.p, ref_yf.data(), (size_t)kVDim);
            ASSERT_TRUE(strata2::bridge::gdn_ssm_out_gpu(s2, d_ry.p, d_ro.p, st, e2)) << e2;
            std::vector<float> k_out((size_t)kNE);
            down(k_out.data(), d_ro.p, (size_t)kNE);
            R.out_kernel = rel_l2f(g_out.data(), k_out.data(), kNE);
            strata2::bridge::gdn_ssm_dev_free(s2);
        }

        // ---- the CPU reference's whole half, for the record: this is its floor, not a target
        {
            std::vector<float> cpu_out((size_t)kNE), moe_out((size_t)kNE);
            strata2::layers::qwen::g_ssm_use_f32_act = true;
            strata2::layers::qwen::gdn_ssm_states_reset();
            EXPECT_TRUE(strata2::layers::qwen::gdn_layer_forward_cpu(w, mixed.data(), moe_out.data(),
                                                                    cpu_out.data(), nullptr, err)) << err;
            strata2::layers::qwen::g_ssm_use_f32_act = false;
            strata2::layers::qwen::gdn_ssm_states_reset();
            R.cpu_ref = rel_l2f(g_out.data(), cpu_out.data(), kNE);
        }

        std::printf("  [L%-2d] types qkv %u z %u out %u   |mixed_a| %.4f  |ssm_out| %.4f\n", layer,
                    w.ssm.qkv_type, w.ssm.gate_type, w.ssm.out_type,
                    l2(mixed.data(), kNE), l2(g_out.data(), kNE));
        std::fflush(stdout);
        strata2::bridge::gdn_ssm_dev_free(s);
    }

    std::printf("  %-5s %-10s %-10s %-10s %-10s %-10s %-10s %-10s %-10s %-10s\n", "layer",
                "post_norm", "q_if_prescl", "gate", "beta", "o", "y", "state", "out_proj", "cpu_ref");
    static const char* nm[3] = {"L0", "L1", "L10"};
    for (int i = 0; i < 3; ++i)
        std::printf("  %-5s %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e\n",
                    nm[i], rep[i].post_norm, rep[i].q_prescaled, rep[i].gate, rep[i].beta, rep[i].o,
                    rep[i].y, rep[i].state, rep[i].out_kernel, rep[i].cpu_ref);
    std::fflush(stdout);

    for (int i = 0; i < 3; ++i) {
        SCOPED_TRACE(testing::Message() << "layer " << layers[i]);
        EXPECT_LT(rep[i].post_norm, 1e-6) << "conv1d + SiLU + L2(q,k)";
        EXPECT_LT(rep[i].gate,      1e-6) << "gate";
        EXPECT_LT(rep[i].beta,      1e-6) << "beta";
        EXPECT_LT(rep[i].o,         1e-6) << "the step readout, pre out-norm";
        EXPECT_LT(rep[i].y,         1e-6) << "recurrence + closing norm";
        EXPECT_LT(rep[i].state,     1e-6) << "state after the rank-1 update, (i,h,j)";
        EXPECT_LT(rep[i].out_kernel, 1e-5) << "ssm_out_proj, same kernel, same y";
        // q is the L2 norm's output, unscaled: the pre-scaled read must be far worse, or q is being
        // scaled twice (or in the wrong place).
        EXPECT_GT(rep[i].q_prescaled, 1e-2) << "q reads as pre-scaled by 1/sqrt(S)";
        // The CPU reference is not an oracle at this resolution; say so with a number.
        EXPECT_GT(rep[i].cpu_ref, 1e-3) << "the CPU reference is closer than its own quantisation floor";
    }
}

#endif  // STRATA_BRIDGE_ENABLED
