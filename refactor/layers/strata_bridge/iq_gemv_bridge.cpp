// layers/strata_bridge/iq_gemv_bridge.cpp
// Routes to iq_mmvq (i-quants) or the specific native_*_mmvq (K-quants / standard).
// Activation: Q8_1 (llama.cpp CUDA contract).
#ifdef STRATA_BRIDGE_ENABLED

#include "strata2/layers/iq_gemv_bridge.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/gdn.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

namespace strata2::bridge {

// Q8_1 block = fp16 scale + fp16 sum + 32 int8 = 36 bytes per 32 values.
static std::size_t q8_1_bytes(int n) noexcept {
    return (std::size_t)(n / 32) * 36;
}

std::size_t gemv_iq_scratch_bytes(int n_in) noexcept {
    return q8_1_bytes(n_in);
}

// Dispatch a single-row (ncols=1) MMVQ to the right kernel given ggml type.
// x_q8_1 must already be quantized.
static void dispatch_mmvq(int t, const void* w, const void* x_q8_1,
                          float* y, int n_in, int n_out, void* stream) {
    switch (t) {
        // Standard quants: native_mmvq.hpp
        case  2: strata::kernels::native_q4_0_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        case  6: strata::kernels::native_q5_0_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        case  8: strata::kernels::native_q8_0_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        // K-quants: native_mmvq.hpp
        case 11: strata::kernels::native_q3_k_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        case 12: strata::kernels::native_q4_k_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        case 13: strata::kernels::native_q5_k_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        case 14: strata::kernels::native_q6_k_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        // Q2_0 (Strata-specific)
        case 42: strata::kernels::native_q2_0_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        // IQ4_XS
        case 23: strata::kernels::native_iq4_xs_mmvq(w, x_q8_1, y, n_in, n_out, 1, stream); return;
        // All i-quant types (IQ1_M=29, IQ2_*=16/17, IQ3_*=18/21, IQ4_NL=20, IQ2_S=22, IQ3_S=21...)
        default:
            if (strata::kernels::iq_supported(t)) {
                strata::kernels::iq_mmvq(t, w, x_q8_1, y, n_in, n_out, 1, stream);
            } else {
                std::fprintf(stderr,
                    "strata2::bridge: no MMVQ kernel for ggml type %d\n", t);
            }
            return;
    }
}

void gemv_iq_f32(int ggml_type,
                 const void* w_gguf, int n_in, int n_out,
                 const float* x,
                 float* y,
                 void* scratch,
                 void* stream) {
    // The engine verify path quant_in (verify.cpp): native_quantize_q8_1, compiled with --use_fast_math
    // (strata_gpu_engine.cmake:259-272), so q8_1_quant divides with div.full.f32 (q8_1_finite.hpp #3948).
    // quantize_q8_1_rows (iq_kernels.cu, no fast math, no STRATA_Q81_FASTMATH_DIV) divides IEEE and rounds
    // ~1 code in 1e6 differently - the discrete step the per-layer taps showed.
    strata::kernels::native_quantize_q8_1(x, scratch, n_in, 1, stream);
    dispatch_mmvq(ggml_type, w_gguf, scratch, y, n_in, n_out, stream);
}

std::size_t expert_gemv_scratch_bytes(int64_t n_embd, int64_t n_ff) noexcept {
    return q8_1_bytes((int)n_embd)
         + strata::kernels::native_expert_scratch_bytes(1, n_ff);
}

bool expert_gemv_supported(int gu_type, int d_type,
                           int64_t n_embd, int64_t n_ff) noexcept {
    return strata::kernels::native_expert_supported(gu_type, d_type, n_embd, n_ff);
}

void expert_gemv_swiglu_f32(int gu_type, int d_type,
                             const void* blob_dev,
                             int64_t n_embd, int64_t n_ff,
                             const float* x_dev,
                             float* y_dev,
                             void* scratch,
                             void* stream) {
    using strata::kernels::NativeExpertLayout;
    using strata::kernels::native_expert_layout;
    using strata::kernels::native_expert_scratch_bytes;
    using strata::kernels::native_expert_grouped;

    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    if (L.bytes == 0) {
        std::fprintf(stderr,
            "strata2::bridge: no native expert layout for gu=%d d=%d\n",
            gu_type, d_type);
        return;
    }

    cudaStream_t s = (cudaStream_t)stream;

    // Quantize activation to Q8_1 into scratch, with the engine quantizer: native_expert_grouped is the kernel
    // verify.cpp feeds (quant_in = native_quantize_q8_1, fast-math divided).  quantize_q8_1_rows divides IEEE
    // and rounds about one code in 1e6 differently (see q8_1_finite.hpp #3948), which is a latent flip.
    void* x_q8_1 = scratch;
    strata::kernels::native_quantize_q8_1(x_dev, x_q8_1, (int) n_embd, 1, stream);

    // Device-side grouped-call metadata: one group, one entry.
    unsigned long long grp_ptr[1]  = { (unsigned long long)(uintptr_t)blob_dev };
    int32_t grp_start[2]           = { 0, 1 };
    int32_t n_groups_v[1]          = { 1 };
    int32_t ent_dst[1]             = { 0 };
    int32_t ent_tok[1]             = { 0 };

    unsigned long long* d_grp   = nullptr;
    int32_t*            d_start = nullptr;
    int32_t*            d_ng    = nullptr;
    int32_t*            d_dst   = nullptr;
    int32_t*            d_tok   = nullptr;
    cudaMalloc((void**)&d_grp,   8);
    cudaMalloc((void**)&d_start, 8);
    cudaMalloc((void**)&d_ng,    4);
    cudaMalloc((void**)&d_dst,   4);
    cudaMalloc((void**)&d_tok,   4);
    cudaMemcpyAsync(d_grp,   grp_ptr,   8, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_start, grp_start, 8, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_ng,    n_groups_v,4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_dst,   ent_dst,   4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_tok,   ent_tok,   4, cudaMemcpyHostToDevice, s);

    void* work = (char*)scratch + q8_1_bytes((int)n_embd);
    native_expert_grouped(L, d_grp, d_start, d_ng, d_dst, d_tok,
                          /*cap_groups=*/1, /*cap_entries=*/1,
                          x_q8_1, work, y_dev, stream);
    cudaStreamSynchronize(s);
    cudaFree(d_grp); cudaFree(d_start); cudaFree(d_ng);
    cudaFree(d_dst); cudaFree(d_tok);
}

void gemv_bf16_f32(const uint16_t* w_dev, const float* x_dev, float* y_dev,
                   int64_t n_in, int64_t n_out, void* stream) {
    strata::kernels::bf16_gemv_fp32_mmvf(x_dev, w_dev, y_dev, n_in, n_out, stream);
}


void gdn_step_native(void* state_dev, const void* q_dev, const void* k_dev,
                     const void* v_dev, const void* gate_dev, const void* beta_dev,
                     void* o_dev, void* stream) {
    strata::kernels::GdnShapes gs;
    gs.S = 128; gs.h_k = 16; gs.h_v = 48;
    strata::kernels::native_gdn_step(
        (float*)state_dev, (const float*)q_dev, (const float*)k_dev,
        (const float*)v_dev, (const float*)gate_dev, (const float*)beta_dev,
        (float*)o_dev, gs, stream);
}


void gdn_out_norm_gpu(const float* o_dev, const float* z_dev, const float* ssm_norm_dev,
                      float* y_dev, int h_v, int S, float eps, void* stream) {
    strata::kernels::gdn_out_norm(o_dev, z_dev, ssm_norm_dev, y_dev,
                                  (int64_t)h_v, (int64_t)S, eps, stream);
}

} // namespace strata2::bridge
#endif // STRATA_BRIDGE_ENABLED
