// include/strata2/layers/moe_bridge.hpp
// The MoE block through the ENGINE kernels the golden decode path runs (verify.cpp, 1-token window,
// all native toggles off): router_top10, shared_expert_multi, moe_combine.  No synchronisation inside;
// every call is ordered on the given stream so the later async work is not blocked.
// Only compiled when STRATA_BRIDGE_ENABLED is defined.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata2::bridge {

// engine router_top10 (router_top10.cu): softmax over all experts in double, stable descending
// selection, renormalise in double with the 2**-14 clamp.  Device pointers.
void moe_router_topk(const float* logits_dev, int n_expert, int k, int* ids_dev, float* w_dev,
                     void* stream);

// engine native_moe_combine (native_moe.cu, the --native preset): y = fp32 fmaf over experts in order + shared.
// parts_dev: k contiguous rows of n_embd.  shared_dev may be null.
void moe_combine_engine(const float* parts_dev, const float* w_dev, const float* shared_dev,
                        float* y_dev, int64_t n_embd, int64_t k, void* stream);

// Scratch for shared_expert_engine.
std::size_t shared_expert_bridge_scratch_bytes(int64_t n_embd, int64_t n_ff) noexcept;

// engine shared_expert_multi with n_tok = 1 and the native BF16 gate off, which is exactly what the
// golden run executes: x -> bf16 (f32_to_bf16_bulk), gate/up native MMVQ on q8_1(x), SwiGLU (fast-math)
// + q8_1, down MMVQ, scalar gate = sigmoid(bf16(x).bf16(w)) in double, out *= gate.
// Native BF16 gate (the --native preset): g = bf16_gemv_fp32_mmvf(x_f32, w) raw logit, out *= sigmoid(g)
// with __expf. out_dev receives the GATED shared output; g_dev (1 float) receives the RAW gate logit.
void shared_expert_engine(const float* x_dev,
                          int gate_type, const void* gate_dev,
                          int up_type, const void* up_dev,
                          int down_type, const void* down_dev,
                          const uint16_t* gate_inp_bf16_dev,
                          int64_t n_embd, int64_t n_ff,
                          void* scratch, float* out_dev, float* g_dev, void* stream);

// Routed-expert fallback (types native_expert does not take): SwiGLU on device with the engine fused
// swiglu+q8_1 quantizer, then the down MMVQ.  gate/up already computed.  q8_scratch sized by
// gemv_iq_scratch_bytes(n_ff).
void swiglu_down_engine(int d_type, const void* down_dev, const float* gate_dev, const float* up_dev,
                        int64_t n_ff, int64_t n_embd, void* q8_scratch, float* y_dev, void* stream);

} // namespace strata2::bridge
