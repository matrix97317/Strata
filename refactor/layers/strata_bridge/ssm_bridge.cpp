// layers/strata_bridge/ssm_bridge.cpp
// The GDN SSM half, the PLE block and the embedding lookup, routed to the original engine's own
// kernels.
//
// Nothing in this file computes any of that arithmetic.  Every real operation is a call into
// `libstrata_kernels.a` at the entry point `engine/src/core/layer.cpp` itself calls.  What is left
// here is allocation, upload, and the argument list - the same division of labour as hc_bridge.cpp
// and qsa_bridge.cpp.
#ifdef STRATA_BRIDGE_ENABLED

#include "strata2/layers/ssm_bridge.hpp"

#include "strata2/layers/iq_gemv_bridge.hpp"   // gemv_iq_f32 / gemv_bf16_f32 / gemv_iq_scratch_bytes

#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata2::bridge {
namespace {

std::string cuda_msg(const char* what) {
    return std::string("ssm_bridge: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
}

bool alloc_f(void** p, size_t n, const char* what, std::string& err) {
    if (cudaMalloc(p, n * sizeof(float)) != cudaSuccess) { err = cuda_msg(what); return false; }
    return true;
}

bool ready(const GdnSsmDev& s, const char* who, std::string& err) {
    if (s.S <= 0 || s.h_k <= 0 || s.h_v <= 0 || s.channels <= 0 ||
        s.d_state == nullptr || s.d_conv_state == nullptr || s.d_h == nullptr) {
        err = std::string("ssm_bridge: ") + who + " called on an uninitialised GdnSsmDev";
        return false;
    }
    return true;
}

bool weights_ready(const GdnSsmDev& s, const char* who, std::string& err) {
    if (!ready(s, who, err)) return false;
    if (s.d_conv_w == nullptr || s.d_ssm_norm == nullptr || s.d_dt == nullptr || s.d_ssm_a == nullptr ||
        s.d_alpha_w == nullptr || s.d_beta_w == nullptr) {
        err = std::string("ssm_bridge: ") + who + " called before the layer's weights were uploaded";
        return false;
    }
    return true;
}

bool proj_ready(const GdnSsmDev::Proj& p, const char* name, std::string& err) {
    if (p.w == nullptr || p.type < 0 || p.n_in <= 0 || p.n_out <= 0) {
        err = std::string("ssm_bridge: projection ") + name + " was never uploaded";
        return false;
    }
    return true;
}

}  // namespace

// ------------------------------------------------------------------ init / free
bool gdn_ssm_dev_init(GdnSsmDev& s, int n_embd, int S, int h_k, int h_v, int d_conv, std::string& err) {
    gdn_ssm_dev_free(s);
    if (n_embd <= 0 || S <= 0 || h_k <= 0 || h_v <= 0 || h_v % h_k != 0 || d_conv < 1) {
        err = "gdn_ssm_dev_init: bad geometry";
        return false;
    }
    // `gdn_conv_l2_kernel` is written for four taps and 128-wide heads and carries no runtime guard:
    // it reads w[c*4 .. c*4+3] and reduces 128 lanes.  Say so here rather than launch it wrong.
    if (S != 128 || d_conv != 4) {
        err = "gdn_ssm_dev_init: fused_gdn_conv_l2 is compiled for S=128 and d_conv=4";
        return false;
    }
    s.n_embd   = n_embd;
    s.S        = S;
    s.h_k      = h_k;
    s.h_v      = h_v;
    s.d_conv   = d_conv;
    s.V_dim    = h_v * S;
    s.channels = 2 * S * h_k + S * h_v;

    // The reference run is `strata generate --native`; generate.cpp:6105-6119 sets
    // gr_native_mmvf, native_bf16 and native_gdn for every such run.  Setting them from a kernel
    // entry point is not what layer.cpp does, but leaving them unset from here would make this
    // file's result depend on whether the HC bridge happened to run first.
    strata::kernels::gr_set_native_mmvf(true);

    const size_t C = (size_t)s.channels;
    if (!alloc_f((void**)&s.d_state,      (size_t)s.S * s.h_v * s.S, "state", err))      return false;
    if (!alloc_f((void**)&s.d_conv_state, C * (size_t)(d_conv - 1), "conv_state", err))  return false;
    if (!alloc_f((void**)&s.d_qkv,        C, "qkv", err))                                return false;
    if (!alloc_f((void**)&s.d_h,          C, "h", err))                                  return false;
    if (!alloc_f((void**)&s.d_gate,       (size_t)h_v, "gate", err))                     return false;
    if (!alloc_f((void**)&s.d_beta,       (size_t)h_v, "beta", err))                     return false;
    if (!alloc_f((void**)&s.d_z,          (size_t)s.V_dim, "z", err))                    return false;
    if (!alloc_f((void**)&s.d_y,          (size_t)s.V_dim, "y", err))                    return false;
    if (!alloc_f((void**)&s.d_conv_w,     C * (size_t)d_conv, "conv_w", err))            return false;
    if (!alloc_f((void**)&s.d_ssm_norm,   (size_t)S, "ssm_norm", err))                   return false;
    if (!alloc_f((void**)&s.d_dt,         (size_t)h_v, "dt", err))                       return false;
    if (!alloc_f((void**)&s.d_ssm_a,      (size_t)h_v, "ssm_a", err))                    return false;
    if (cudaMalloc((void**)&s.d_alpha_w, (size_t)h_v * n_embd * 2) != cudaSuccess) { err = cuda_msg("alpha_w"); return false; }
    if (cudaMalloc((void**)&s.d_beta_w,  (size_t)h_v * n_embd * 2) != cudaSuccess) { err = cuda_msg("beta_w");  return false; }
    return true;
}

void gdn_ssm_dev_free(GdnSsmDev& s) {
    if (s.d_state)      cudaFree(s.d_state);
    if (s.d_conv_state) cudaFree(s.d_conv_state);
    if (s.d_qkv)        cudaFree(s.d_qkv);
    if (s.d_h)          cudaFree(s.d_h);
    if (s.d_gate)       cudaFree(s.d_gate);
    if (s.d_beta)       cudaFree(s.d_beta);
    if (s.d_z)          cudaFree(s.d_z);
    if (s.d_y)          cudaFree(s.d_y);
    if (s.d_conv_w)     cudaFree(s.d_conv_w);
    if (s.d_ssm_norm)   cudaFree(s.d_ssm_norm);
    if (s.d_dt)         cudaFree(s.d_dt);
    if (s.d_ssm_a)      cudaFree(s.d_ssm_a);
    if (s.d_alpha_w)    cudaFree(s.d_alpha_w);
    if (s.d_beta_w)     cudaFree(s.d_beta_w);
    if (s.qkv.w)        cudaFree(s.qkv.w);
    if (s.z.w)          cudaFree(s.z.w);
    if (s.out.w)        cudaFree(s.out.w);
    if (s.d_iq_scratch) cudaFree(s.d_iq_scratch);
    s = GdnSsmDev{};
}

bool gdn_ssm_zero_state(GdnSsmDev& s, void* stream, std::string& err) {
    if (!ready(s, "gdn_ssm_zero_state", err)) return false;
    if (cudaMemsetAsync(s.d_state, 0, (size_t)s.S * s.h_v * s.S * 4, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg("zero state");
        return false;
    }
    if (cudaMemsetAsync(s.d_conv_state, 0, (size_t)s.channels * (s.d_conv - 1) * 4, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg("zero conv_state");
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ uploads
// One table, so a misspelt name is an error instead of a wrong-sized copy into a right-shaped buffer.
bool gdn_ssm_upload_f32(GdnSsmDev& s, const char* which, const float* host, int64_t count, void* stream,
                        std::string& err) {
    struct Entry { const char* name; float** dst; int64_t want; };
    const int64_t C = s.channels;
    Entry table[] = {
        {"conv_w",   &s.d_conv_w,   C * s.d_conv},
        {"ssm_norm", &s.d_ssm_norm, s.S},
        {"dt",       &s.d_dt,       s.h_v},
        {"ssm_a",    &s.d_ssm_a,    s.h_v},
    };
    for (auto& e : table) {
        if (std::strcmp(e.name, which) != 0) continue;
        if (*e.dst == nullptr) { err = std::string("ssm_upload: ") + which + " has no device buffer (init first)"; return false; }
        if (count != e.want) {
            err = std::string("ssm_upload: ") + which + " wants " + std::to_string((long long)e.want) +
                  " floats, got " + std::to_string((long long)count);
            return false;
        }
        if (cudaMemcpyAsync(*e.dst, host, (size_t)count * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream) != cudaSuccess) {
            err = cuda_msg(which);
            return false;
        }
        if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg(which); return false; }
        return true;
    }
    err = std::string("ssm_upload_f32: unknown tensor '") + which + "'";
    return false;
}

bool gdn_ssm_upload_bf16(GdnSsmDev& s, const char* which, const uint16_t* host, int64_t count, void* stream,
                         std::string& err) {
    uint16_t* dst = nullptr;
    if (std::strcmp(which, "alpha_w") == 0)      dst = s.d_alpha_w;
    else if (std::strcmp(which, "beta_w") == 0)  dst = s.d_beta_w;
    else { err = std::string("ssm_upload_bf16: unknown tensor '") + which + "'"; return false; }
    const int64_t want = (int64_t)s.h_v * s.n_embd;
    if (count != want) {
        err = std::string("ssm_upload_bf16: ") + which + " wants " + std::to_string((long long)want) +
              " values, got " + std::to_string((long long)count);
        return false;
    }
    if (cudaMemcpyAsync(dst, host, (size_t)count * 2, cudaMemcpyHostToDevice, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg(which);
        return false;
    }
    if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg(which); return false; }
    return true;
}

bool gdn_ssm_upload_iq(GdnSsmDev& s, const char* which, const void* host_raw, std::size_t bytes, int ggml_type,
                       int n_in, int n_out, void* stream, std::string& err) {
    GdnSsmDev::Proj* p = nullptr;
    if      (std::strcmp(which, "qkv") == 0) p = &s.qkv;
    else if (std::strcmp(which, "z") == 0)   p = &s.z;
    else if (std::strcmp(which, "out") == 0) p = &s.out;
    else { err = std::string("ssm_upload_iq: unknown projection '") + which + "'"; return false; }

    if (p->w) { cudaFree(p->w); p->w = nullptr; }
    if (cudaMalloc(&p->w, bytes) != cudaSuccess) { err = cuda_msg(which); return false; }
    if (cudaMemcpyAsync(p->w, host_raw, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg(which);
        return false;
    }
    if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg(which); return false; }
    p->type  = ggml_type;
    p->n_in  = n_in;
    p->n_out = n_out;

    // The Q8_1 image is sized by n_in; one scratch big enough for the widest projection serves all
    // three, and `gemv_iq_f32` never runs two at once on this stream.
    const std::size_t need = gemv_iq_scratch_bytes(std::max(n_in, s.V_dim > 0 ? s.V_dim : n_in));
    if (s.d_iq_scratch == nullptr || need > s.iq_scratch_bytes) {
        if (s.d_iq_scratch) cudaFree(s.d_iq_scratch);
        if (cudaMalloc(&s.d_iq_scratch, need) != cudaSuccess) { err = cuda_msg("iq scratch"); return false; }
        s.iq_scratch_bytes = need;
    }
    return true;
}

bool gdn_ssm_upload_state(GdnSsmDev& s, const char* which, const float* host, int64_t count, void* stream,
                          std::string& err) {
    float* dst = nullptr;
    int64_t want = 0;
    if (std::strcmp(which, "conv_state") == 0) {
        dst  = s.d_conv_state;
        want = (int64_t)s.channels * (s.d_conv - 1);
    } else if (std::strcmp(which, "state") == 0) {
        dst  = s.d_state;
        want = (int64_t)s.S * s.h_v * s.S;
    } else {
        err = std::string("ssm_upload_state: unknown buffer '") + which + "'";
        return false;
    }
    if (count != want) {
        err = std::string("ssm_upload_state: ") + which + " wants " + std::to_string((long long)want) +
              " floats, got " + std::to_string((long long)count);
        return false;
    }
    if (cudaMemcpyAsync(dst, host, (size_t)count * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg(which);
        return false;
    }
    if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg(which); return false; }
    return true;
}

// ------------------------------------------------------------------ the three middle ops
bool gdn_conv_l2_gpu(GdnSsmDev& s, const float* qkv_dev, void* stream, std::string& err) {
    if (!ready(s, "gdn_conv_l2_gpu", err)) return false;
    if (qkv_dev == nullptr || s.d_conv_w == nullptr) { err = "gdn_conv_l2_gpu: null input or conv weight"; return false; }
    try {
        // layer.cpp:285 - the fused pre.  `2*h_k` heads normalized is the q|k run of the buffer; v is
        // not normalised and is not touched here.
        strata::kernels::fused_gdn_conv_l2(s.d_conv_state, qkv_dev, s.d_conv_w, s.d_h,
                                           s.channels, 2 * s.h_k, GDN_RMS_EPS, stream);
    } catch (const std::exception& e) {
        err = std::string("fused_gdn_conv_l2: ") + e.what();
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = cuda_msg("fused_gdn_conv_l2"); return false; }
    return true;
}

bool gdn_ab_gpu(const GdnSsmDev& s, const float* mixed_dev, void* stream, std::string& err) {
    if (!weights_ready(s, "gdn_ab_gpu", err)) return false;
    if (mixed_dev == nullptr) { err = "gdn_ab_gpu: null activation"; return false; }
    try {
        // layer.cpp:322 - the two BF16 GEMVs and both epilogues in one kernel.  `mixed` is FP32 here,
        // NOT bf16-rounded: gdn_ab_kernel reads float4 activations (that is what `native_bf16` means).
        strata::kernels::fused_gdn_ab(mixed_dev, s.d_alpha_w, s.d_beta_w, s.d_dt, s.d_ssm_a,
                                      s.d_gate, s.d_beta, s.n_embd, s.h_v, stream);
    } catch (const std::exception& e) {
        err = std::string("fused_gdn_ab: ") + e.what();
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = cuda_msg("fused_gdn_ab"); return false; }
    return true;
}

bool gdn_step_norm_gpu(GdnSsmDev& s, void* stream, std::string& err) {
    if (!weights_ready(s, "gdn_step_norm_gpu", err)) return false;
    const int64_t qk = (int64_t)s.S * s.h_k;
    try {
        // layer.cpp:365 - the recurrence and the closing norm in one kernel.  The q|k|v views are
        // contiguous runs of `h`; q is NOT pre-scaled, the kernel divides the completed readout by
        // sqrt(S) with rsqrtf.
        strata::kernels::fused_gdn_step_norm(s.d_state, s.d_h, s.d_h + qk, s.d_h + 2 * qk,
                                             s.d_gate, s.d_beta, s.d_z, s.d_ssm_norm,
                                             GDN_RMS_EPS, s.d_y, s.h_k, s.h_v, stream);
    } catch (const std::exception& e) {
        err = std::string("fused_gdn_step_norm: ") + e.what();
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = cuda_msg("fused_gdn_step_norm"); return false; }
    return true;
}

bool gdn_ssm_out_gpu(GdnSsmDev& s, const float* y_dev, float* out_dev, void* stream, std::string& err) {
    if (!proj_ready(s.out, "out", err)) return false;
    if (y_dev == nullptr || out_dev == nullptr || s.d_iq_scratch == nullptr) {
        err = "gdn_ssm_out_gpu: null input, output or Q8_1 scratch";
        return false;
    }
    // layer.cpp:389 - `gemv_quantized(*w_out, ..., b.y_q8_0, b.y_q8k, out, ssm_value_dim, n_embd, ...,
    // x_f32 = b.y)`, i.e. the Q8_1 image of `y` against the raw IQ blocks.
    gemv_iq_f32(s.out.type, s.out.w, s.out.n_in, s.out.n_out, y_dev, out_dev, s.d_iq_scratch, stream);
    if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg("gdn_ssm_out_gpu"); return false; }
    return true;
}

// ------------------------------------------------------------------ the whole half
bool gdn_ssm_half_gpu(GdnSsmDev& s, const float* mixed_dev, float* y_out_dev, int64_t pos, void* stream,
                      std::string& err) {
    (void)pos;   // no SSM kernel takes a position; the state is the layer's only memory
    if (!weights_ready(s, "gdn_ssm_half_gpu", err)) return false;
    if (!proj_ready(s.qkv, "qkv", err) || !proj_ready(s.z, "z", err) || !proj_ready(s.out, "out", err)) return false;
    if (mixed_dev == nullptr || y_out_dev == nullptr || s.d_iq_scratch == nullptr) {
        err = "gdn_ssm_half_gpu: null activation, output or Q8_1 scratch";
        return false;
    }

    // 1. qkv = attn_qkv @ mixed            (layer.cpp:287, gemv_quantized -> Q8_1 + iq_mmvq)
    gemv_iq_f32(s.qkv.type, s.qkv.w, s.qkv.n_in, s.qkv.n_out, mixed_dev, s.d_qkv, s.d_iq_scratch, stream);

    // 2. conv1d + SiLU + L2(q) + L2(k)     (layer.cpp:285)
    if (!gdn_conv_l2_gpu(s, s.d_qkv, stream, err)) return false;

    // 3. gate, beta                        (layer.cpp:322)
    if (!gdn_ab_gpu(s, mixed_dev, stream, err)) return false;

    // 4. z = attn_gate @ mixed             (layer.cpp:367, inside stage 14, before the fused step)
    gemv_iq_f32(s.z.type, s.z.w, s.z.n_in, s.z.n_out, mixed_dev, s.d_z, s.d_iq_scratch, stream);

    // 5. recurrence + out norm             (layer.cpp:365)
    if (!gdn_step_norm_gpu(s, stream, err)) return false;

    // 6. y_out = ssm_out @ y               (layer.cpp:389)
    return gdn_ssm_out_gpu(s, s.d_y, y_out_dev, stream, err);
}

// ------------------------------------------------------------------ PLE
bool ple_dev_init(PleDev& p, int n_embd, int hc_dim, int hist_rows, int n_heads, int n_streams,
                  bool keep_intermediates, std::string& err) {
    ple_dev_free(p);
    if (n_embd <= 0 || hc_dim <= 0 || hist_rows <= 0 || n_heads <= 0 || n_embd % n_heads != 0) {
        err = "ple_dev_init: bad geometry";
        return false;
    }
    // The engine's block is compiled for this artifact (native_ple_postops.hpp: embd=2560, streams=4,
    // history=9, kernel=4, dilation=3).  Refuse anything else instead of producing a plausible sum.
    if (!strata::kernels::ple_block_available()) { err = "ple_dev_init: ple_block is not available on this card"; return false; }

    p.n_embd    = n_embd;
    p.hc_dim    = hc_dim;
    p.hist      = hist_rows;
    p.n_heads   = n_heads;
    p.head_dim  = n_embd / n_heads;
    p.n_streams = n_streams;

    // The reference `--native` run sets native_bf16_extra (generate.cpp:5161), which selects the
    // BF16/F32 MMVF value projection (ple_set_native_bf16) and the pinned post-projection arithmetic
    // (ple_set_native_postops, generate.cpp:6141).  Setting only one of the two is a different model.
    strata::kernels::ple_set_native_bf16(true);
    strata::kernels::ple_set_native_postops(true);

    if (cudaMalloc((void**)&p.d_key_bf16, (size_t)hc_dim * n_embd * 2) != cudaSuccess) { err = cuda_msg("ple key"); return false; }
    if (cudaMalloc((void**)&p.d_value_bf16, (size_t)n_embd * n_embd * 2) != cudaSuccess) { err = cuda_msg("ple value"); return false; }
    if (!alloc_f((void**)&p.d_norm_key,   (size_t)hc_dim, "ple norm_key", err))   return false;
    if (!alloc_f((void**)&p.d_norm_query, (size_t)hc_dim, "ple norm_query", err)) return false;
    if (!alloc_f((void**)&p.d_norm_conv,  (size_t)hc_dim, "ple norm_conv", err))  return false;
    if (cudaMalloc((void**)&p.d_conv1d_f16, (size_t)4 * hc_dim * 2) != cudaSuccess) { err = cuda_msg("ple conv1d"); return false; }

    if (!alloc_f((void**)&p.d_emb,  (size_t)n_embd, "ple emb", err))          return false;
    if (!alloc_f((void**)&p.d_hist, (size_t)hist_rows * hc_dim, "ple hist", err)) return false;
    if (!alloc_f((void**)&p.d_normalized, (size_t)hc_dim, "ple normalized", err)) return false;

    p.scratch_bytes = strata::kernels::ple_block_scratch_bytes();
    if (cudaMalloc(&p.d_scratch, p.scratch_bytes) != cudaSuccess) { err = cuda_msg("ple scratch"); return false; }

    if (keep_intermediates) {
        if (!alloc_f((void**)&p.d_key,   (size_t)hc_dim, "ple out key", err))   return false;
        if (!alloc_f((void**)&p.d_value, (size_t)n_embd, "ple out value", err)) return false;
        if (!alloc_f((void**)&p.d_gate,  (size_t)n_streams, "ple out gate", err)) return false;
        if (!alloc_f((void**)&p.d_gated, (size_t)hc_dim, "ple out gated", err)) return false;
        if (!alloc_f((void**)&p.d_conv,  (size_t)hc_dim, "ple out conv", err))  return false;
    }
    return true;
}

void ple_dev_free(PleDev& p) {
    if (p.d_key_bf16)   cudaFree(p.d_key_bf16);
    if (p.d_value_bf16) cudaFree(p.d_value_bf16);
    if (p.d_norm_key)   cudaFree(p.d_norm_key);
    if (p.d_norm_query) cudaFree(p.d_norm_query);
    if (p.d_norm_conv)  cudaFree(p.d_norm_conv);
    if (p.d_conv1d_f16) cudaFree(p.d_conv1d_f16);
    if (p.d_emb)        cudaFree(p.d_emb);
    if (p.d_hist)       cudaFree(p.d_hist);
    if (p.d_normalized) cudaFree(p.d_normalized);
    if (p.d_scratch)    cudaFree(p.d_scratch);
    if (p.d_key)        cudaFree(p.d_key);
    if (p.d_value)      cudaFree(p.d_value);
    if (p.d_gate)       cudaFree(p.d_gate);
    if (p.d_gated)      cudaFree(p.d_gated);
    if (p.d_conv)       cudaFree(p.d_conv);
    p = PleDev{};
}

bool ple_upload_bf16(PleDev& p, const char* which, const uint16_t* host, int64_t count, void* stream,
                     std::string& err) {
    uint16_t* dst = nullptr;
    int64_t want = 0;
    if (std::strcmp(which, "key_bf16") == 0)        { dst = p.d_key_bf16;   want = (int64_t)p.hc_dim * p.n_embd; }
    else if (std::strcmp(which, "value_bf16") == 0) { dst = p.d_value_bf16; want = (int64_t)p.n_embd * p.n_embd; }
    else if (std::strcmp(which, "conv1d_f16") == 0) { dst = p.d_conv1d_f16; want = (int64_t)4 * p.hc_dim; }
    else { err = std::string("ple_upload_bf16: unknown tensor '") + which + "'"; return false; }
    if (want != count) {
        err = std::string("ple_upload_bf16: ") + which + " wants " + std::to_string((long long)want) +
              " values, got " + std::to_string((long long)count);
        return false;
    }
    if (cudaMemcpyAsync(dst, host, (size_t)count * 2, cudaMemcpyHostToDevice, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg(which);
        return false;
    }
    if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg(which); return false; }
    return true;
}

bool ple_upload_f32(PleDev& p, const char* which, const float* host, int64_t count, void* stream,
                    std::string& err) {
    struct Entry { const char* name; float** dst; int64_t want; };
    Entry table[] = {
        {"norm_key",   &p.d_norm_key,   p.hc_dim},
        {"norm_query", &p.d_norm_query, p.hc_dim},
        {"norm_conv",  &p.d_norm_conv,  p.hc_dim},
        {"emb",        &p.d_emb,        p.n_embd},
        {"history",    &p.d_hist,       (int64_t)p.hist * p.hc_dim},
    };
    for (auto& e : table) {
        if (std::strcmp(e.name, which) != 0) continue;
        if (e.dst == nullptr || *e.dst == nullptr) { err = std::string("ple_upload_f32: ") + which + " unallocated"; return false; }
        if (e.want != count) {
            err = std::string("ple_upload_f32: ") + which + " wants " + std::to_string((long long)e.want) +
                  " floats, got " + std::to_string((long long)count);
            return false;
        }
        if (cudaMemcpyAsync(*e.dst, host, (size_t)count * 4, cudaMemcpyHostToDevice, (cudaStream_t)stream) != cudaSuccess) {
            err = cuda_msg(which);
            return false;
        }
        if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) { err = cuda_msg(which); return false; }
        return true;
    }
    err = std::string("ple_upload_f32: unknown tensor '") + which + "'";
    return false;
}

bool ple_zero_history(PleDev& p, void* stream, std::string& err) {
    if (p.d_hist == nullptr) { err = "ple_zero_history: unallocated"; return false; }
    if (cudaMemsetAsync(p.d_hist, 0, (size_t)p.hist * p.hc_dim * 4, (cudaStream_t)stream) != cudaSuccess) {
        err = cuda_msg("ple history");
        return false;
    }
    return true;
}

bool ple_add_gpu(PleDev& p, const float* emb_dev, float* hidden_dev, float* result_dev, void* stream,
                 std::string& err) {
    if (p.d_scratch == nullptr || p.d_hist == nullptr || p.d_normalized == nullptr ||
        p.d_key_bf16 == nullptr || p.d_value_bf16 == nullptr) {
        err = "ple_add_gpu: PleDev is not initialised";
        return false;
    }
    if (emb_dev == nullptr || hidden_dev == nullptr) { err = "ple_add_gpu: null input"; return false; }
    float* result = result_dev ? result_dev : hidden_dev;

    // The IQ model files keep `ple_key` in BF16 ([n_embd, hc_dim], `w[o*n_embd+i]`), which ple.hpp
    // says replaces both S2 paths; `ple_value` is BF16 in every pack.  So no codes/scales here.
    strata::kernels::PleWeights w;
    w.value_bf16 = p.d_value_bf16;
    w.key_bf16   = p.d_key_bf16;
    w.norm_key   = p.d_norm_key;
    w.norm_query = p.d_norm_query;
    w.norm_conv  = p.d_norm_conv;
    w.conv1d_f16 = p.d_conv1d_f16;

    strata::kernels::PleOut o;
    o.key        = p.d_key;
    o.value      = p.d_value;
    o.gate       = p.d_gate;
    o.gated      = p.d_gated;
    o.conv       = p.d_conv;
    o.normalized = p.d_normalized;
    o.result     = result;

    try {
        // layer.cpp:1526 - `ple_block(emb, R, hist, w, po, scratch, stream)`.  The history is
        // row-fastest [hist, hc_dim]; the block does not write it back, by contract.
        strata::kernels::ple_block(emb_dev, hidden_dev, p.d_hist, w, o, p.d_scratch, stream);
    } catch (const std::exception& e) {
        err = std::string("ple_block: ") + e.what();
        return false;
    }
    if (cudaPeekAtLastError() != cudaSuccess) { err = cuda_msg("ple_block"); return false; }

    try {
        // layer.cpp:1541 - the shift, once per token.
        strata::kernels::ple_history_advance(p.d_hist, p.d_normalized, stream);
    } catch (const std::exception& e) {
        err = std::string("ple_history_advance: ") + e.what();
        return false;
    }
    if (cudaPeekAtLastError() != cudaSuccess) { err = cuda_msg("ple_history_advance"); return false; }
    return true;
}

// ------------------------------------------------------------------ embedding
bool embed_row_gpu(int ggml_type, const void* row_dev, int n_embd, float* out_dev, void* stream,
                   std::string& err) {
    if (row_dev == nullptr || out_dev == nullptr || n_embd <= 0) { err = "embed_row_gpu: null pointer or size"; return false; }
    if (!strata::kernels::embed_type_supported(ggml_type)) {
        err = "embed_row_gpu: ggml type " + std::to_string(ggml_type) + " is not an embedding type";
        return false;
    }
    if (n_embd % 256 != 0) { err = "embed_row_gpu: n_embd must be a multiple of 256"; return false; }
    try {
        // native_head.cpp:633 `NativeEmbed::gather_one` is exactly this call.
        strata::kernels::iq_dequant_f32(ggml_type, row_dev, n_embd, out_dev, stream);
    } catch (const std::exception& e) {
        err = std::string("iq_dequant_f32: ") + e.what();
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = cuda_msg("iq_dequant_f32"); return false; }
    return true;
}

}  // namespace strata2::bridge
#endif  // STRATA_BRIDGE_ENABLED
