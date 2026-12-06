// include/strata2/layers/ssm_bridge.hpp
// The GDN layer's SSM half, the PLE block and the embedding lookup, on the GPU, built ONLY from
// the original engine's kernels.
//
// WHAT WAS HAND-WRITTEN BEFORE THIS FILE, and where each piece goes now.  `engine/src/core/layer.cpp`
// `gdn_layer()` (L251-403) runs, between the three projections, exactly this sequence:
//
//   L285  fused_gdn_conv_l2(conv_state, qkv, conv_kernel, h, C, 2*h_k, RMS_EPS, stream)
//             conv1d(k=4) + SiLU over all C channels, then the L2 norm of each of the first
//             2*h_k 128-wide heads (q then k).  ONE kernel.  gdn_conv_l2_kernel.
//   L322  fused_gdn_ab(mixed, w_alpha_bf16, w_beta_bf16, dt, ssm_a, gate, beta, n_embd, h_v, stream)
//             the alpha and beta BF16 GEMVs with epilogues in the same kernel:
//                 beta[r] = 1/(1+exp(-acc))
//                 gate[r] = (v > 20 ? v : log1pf(exp(v))) * ssm_a[r],  v = acc + dt[r]
//             gdn_ab_kernel.
//   L1471 fused_gdn_step_norm(state, q, k, v, gate, beta, z, ssm_norm, RMS_EPS, y, h_k, h_v, stream)
//             the DeltaNet recurrence AND y = rms_norm(o)*ssm_norm*sigmoid(z), one kernel.
//             gdn_step_norm_kernel<false>.
//
// `g_fused_gdn` is true by default (layer.cpp:51) and every `--native` run turns `native_gdn` and
// `native_bf16` on (generate.cpp:5161-5165), so `fused_pre` (L282) and `fused_gdn` (L349) are both
// TRUE for the reference run: those three fused kernels ARE the engine's GDN arithmetic.
//
// This matters because the unfused alternatives are not bitwise the same.  `native_gdn_step` gives
// each warp one (head, column) and strides its lanes over the 128 rows; `gdn_step_norm_kernel` gives
// each thread 32 CONTIGUOUS rows and adds the four row-group partials, with fmaf where the native
// step multiplies then adds, and `rsqrtf(128)` where the native step uses `1/sqrtf(128)`.  Both are
// the same real arithmetic and neither is "wrong", but only one of them is the number the engine
// produced, so only one of them lets Strata2 agree to the last bit.
//
// The three projections (attn_qkv, attn_gate, ssm_out) stay on `gemv_iq_f32` (iq_gemv_bridge.hpp),
// which is the engine's Q8_1 + iq_mmvq path; only the middle is replaced here.
//
// Also in this file, for the same reason (the engine has a kernel and Strata2 had hand arithmetic):
//
//   PLE        `ple_block`  (ple.hpp) - key/value projections, the grouped norms, the signed-sqrt
//              gate, the conv with its row-fastest history, and `hidden + gated + silu(conv)`.
//              The history shift is `ple_history_advance`, a separate kernel by contract.
//   embedding  `iq_dequant_f32` (iq_kernels.hpp) - the engine's own row dequant, which is what
//              `NativeEmbed::gather_one` calls (native_head.cpp:633).
//
// Only compiled when STRATA_BRIDGE_ENABLED is defined.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata2::bridge {

// The engine's RMS epsilon (layer.cpp:54, `constexpr float RMS_EPS = 1e-6f`).
constexpr float GDN_RMS_EPS = 1e-6f;

// ------------------------------------------------------------------ GDN SSM half
//
// One of these per GDN layer.  The conv history and the S x S state persist across tokens; everything
// else is a per-call working buffer so the caller can compare stages.
//
// STATE LAYOUTS, both the engine's and both silent if wrong:
//   conv_state  (channels, d_conv-1), r-fastest: `conv_state[c*(d_conv-1) + r]`, r = 0 OLDEST.
//               gdn_conv_l2_kernel shifts it in place: [0]<-old[1], [1]<-old[2], [2]<-new.
//   state       (S, h_v, S) = (i, h, j), j fastest: `state[(i*h_v + h)*S + j]`.  NOT (i, j, h) -
//               gdn.hpp names coalescing as the reason the two differ.
struct GdnSsmDev {
    int n_embd  = 0;   // 2560
    int channels = 0;  // C = 2*S*h_k + S*h_v = 10240
    int S       = 0;   // 128
    int h_k     = 0;   // 16
    int h_v     = 0;   // 48
    int V_dim   = 0;   // h_v*S = 6144
    int d_conv  = 0;   // 4

    // ---- persistent across tokens (zeroed by gdn_ssm_zero_state) ----
    float* d_conv_state = nullptr;  // (channels, d_conv-1)
    float* d_state      = nullptr;  // (S, h_v, S)

    // ---- per-call working set ----
    float* d_qkv  = nullptr;  // channels: the attn_qkv projection's output
    float* d_h    = nullptr;  // channels: post-conv/SiLU, then q at [0,S*h_k), k at [S*h_k,2*S*h_k)
    float* d_gate = nullptr;  // h_v
    float* d_beta = nullptr;  // h_v
    float* d_z    = nullptr;  // V_dim: the attn_gate projection's output
    float* d_y    = nullptr;  // V_dim: the out-norm's result, input to ssm_out

    // ---- weights ----
    float*    d_conv_w   = nullptr;  // channels*d_conv   F32, `kW[c*d_conv + i]` tap i of channel c
    float*    d_ssm_norm = nullptr;  // S                 F32, one gamma of S broadcast over every head
    float*    d_dt       = nullptr;  // h_v               F32
    float*    d_ssm_a    = nullptr;  // h_v               F32
    uint16_t* d_alpha_w  = nullptr;  // h_v*n_embd        BF16, row r at [r*n_embd]
    uint16_t* d_beta_w   = nullptr;  // h_v*n_embd        BF16, same layout

    // The three quantised projections, uploaded as their raw GGUF blocks and run through
    // `gemv_iq_f32` (the engine's Q8_1 activation + iq_mmvq).  `type` is the ggml type id.
    struct Proj {
        void* w     = nullptr;
        int   type  = -1;
        int   n_in  = 0;
        int   n_out = 0;
    };
    Proj qkv, z, out;
    void*       d_iq_scratch   = nullptr;  // gemv_iq_scratch_bytes(max n_in)
    std::size_t iq_scratch_bytes = 0;
};

// Allocate every buffer.  Sets the engine's globals the reference `--native` run sets
// (`gr_set_native_mmvf(true)` is already the HC bridge's job, but this file asserts it too, so the
// SSM bridge cannot depend on which of the two ran first).
bool gdn_ssm_dev_init(GdnSsmDev& s, int n_embd, int S, int h_k, int h_v, int d_conv, std::string& err);
void gdn_ssm_dev_free(GdnSsmDev& s);

// Zero the conv history and the recurrence state - the start of a sequence.
bool gdn_ssm_zero_state(GdnSsmDev& s, void* stream, std::string& err);

// Weight uploads.  `which` is one of the names in the table in ssm_bridge.cpp; an unknown name is an
// error rather than a silent no-op.  These synchronise `stream`.
bool gdn_ssm_upload_f32(GdnSsmDev& s, const char* which, const float* host, int64_t count, void* stream,
                        std::string& err);
bool gdn_ssm_upload_bf16(GdnSsmDev& s, const char* which, const uint16_t* host, int64_t count, void* stream,
                         std::string& err);
bool gdn_ssm_upload_iq(GdnSsmDev& s, const char* which, const void* host_raw, std::size_t bytes, int ggml_type,
                       int n_in, int n_out, void* stream, std::string& err);
// Raw f32 into the conv history or the S x S state (tests only: they need a nonzero start).
bool gdn_ssm_upload_state(GdnSsmDev& s, const char* which, const float* host, int64_t count, void* stream,
                          std::string& err);

// The three middle ops, individually, so a test can compare each stage instead of only the sum.
//   gdn_conv_l2_gpu   reads qkv (device, `channels` floats), updates d_conv_state, writes d_h.
//   gdn_ab_gpu        reads `mixed_dev`, writes d_gate and d_beta.
//   gdn_step_norm_gpu reads d_h (q|k|v views), d_gate, d_beta, d_z; updates d_state; writes d_y.
bool gdn_conv_l2_gpu(GdnSsmDev& s, const float* qkv_dev, void* stream, std::string& err);
bool gdn_ab_gpu(const GdnSsmDev& s, const float* mixed_dev, void* stream, std::string& err);
bool gdn_step_norm_gpu(GdnSsmDev& s, void* stream, std::string& err);

// The closing projection on its own: y_out = ssm_out @ y (layer.cpp:389).  Separate from the half so a
// test can feed it a known `y` and measure the projection apart from the seven steps before it.
bool gdn_ssm_out_gpu(GdnSsmDev& s, const float* y_dev, float* out_dev, void* stream, std::string& err);

// The whole SSM half in the engine's order:
//   qkv = attn_qkv @ mixed                       (gemv_iq_f32)
//   conv1d + SiLU + L2(q) + L2(k)                (fused_gdn_conv_l2)
//   gate, beta                                   (fused_gdn_ab)
//   z = attn_gate @ mixed                        (gemv_iq_f32)
//   recurrence + out norm                        (fused_gdn_step_norm)
//   y_out = ssm_out @ d_y                        (gemv_iq_f32)
// `pos` is not read by any of these kernels - the SSM half is position-free, its state is its only
// memory - and is carried for the multi-token work (roadmap 6-8), where it will index the history.
bool gdn_ssm_half_gpu(GdnSsmDev& s, const float* mixed_dev, float* y_out_dev, int64_t pos, void* stream,
                      std::string& err);

// ------------------------------------------------------------------ PLE block
// The engine's `ple_block` plus `ple_history_advance` (ple.hpp).  Layer 1 only, and the residual is
// `hidden + gated + silu(conv)` added IN PLACE (the engine passes `po.result = bb.R`).
struct PleDev {
    int n_embd   = 0;   // 2560
    int hc_dim   = 0;   // 10240 = 4 streams * n_embd
    int hist     = 0;   // 9   = (kernel-1) * NG_HIST... = (4-1)*3
    int n_heads  = 0;   // 16
    int head_dim = 0;   // 160
    int n_streams = 0;  // 4

    // weights
    uint16_t* d_key_bf16   = nullptr;  // hc_dim*n_embd   (the IQ model files keep ple_key in BF16)
    uint16_t* d_value_bf16 = nullptr;  // n_embd*n_embd
    float*    d_norm_key   = nullptr;  // hc_dim
    float*    d_norm_query = nullptr;  // hc_dim
    float*    d_norm_conv  = nullptr;  // hc_dim
    uint16_t* d_conv1d_f16 = nullptr;  // 4*hc_dim, flat index k + 4*c

    // working set
    float* d_emb    = nullptr;  // n_embd: the 16 gathered 160-wide rows
    float* d_hist   = nullptr;  // hist*hc_dim, ROW-fastest: hist[row + hist*channel]
    float* d_normalized = nullptr;  // hc_dim, exported so the history can be advanced
    void*  d_scratch = nullptr;
    std::size_t scratch_bytes = 0;

    // intermediates, so a test can say WHICH stage diverged (all may be null in a lean build)
    float* d_key = nullptr; float* d_value = nullptr; float* d_gate = nullptr;
    float* d_gated = nullptr; float* d_conv = nullptr;
};

bool ple_dev_init(PleDev& p, int n_embd, int hc_dim, int hist_rows, int n_heads, int n_streams,
                  bool keep_intermediates, std::string& err);
void ple_dev_free(PleDev& p);
bool ple_upload_bf16(PleDev& p, const char* which, const uint16_t* host, int64_t count, void* stream,
                     std::string& err);
bool ple_upload_f32(PleDev& p, const char* which, const float* host, int64_t count, void* stream,
                    std::string& err);
bool ple_zero_history(PleDev& p, void* stream, std::string& err);

// One token: `hidden_dev` is the residual (hc_dim, in place when `result_dev == hidden_dev`), `emb_dev`
// the 16 gathered rows.  Advances the PLE conv history.  `result_dev` may be null -> hidden_dev.
bool ple_add_gpu(PleDev& p, const float* emb_dev, float* hidden_dev, float* result_dev, void* stream,
                 std::string& err);

// ------------------------------------------------------------------ embedding
// One GGUF embedding row (device pointer to `row_bytes` of `ggml_type`) -> n_embd floats.
// This is `NativeEmbed::gather_one` (native_head.cpp:633) without the host bookkeeping.
bool embed_row_gpu(int ggml_type, const void* row_dev, int n_embd, float* out_dev, void* stream,
                   std::string& err);

}  // namespace strata2::bridge
