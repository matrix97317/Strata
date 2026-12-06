// include/strata2/layers/iq_gemv_bridge.hpp
// GPU GEMV bridge via the original engine kernels (iq_mmvq + native_expert_grouped).
// Only compiled when STRATA_BRIDGE_ENABLED is defined.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata2::bridge {

// Bytes of Q8_1 scratch needed for a single gemv_iq_f32 call with n_in activations.
std::size_t gemv_iq_scratch_bytes(int n_in) noexcept;

// y[r] = row_r(w_gguf) . x  for r in [0, n_out).
// w_gguf: device pointer, raw GGUF blocks, n_out rows of n_in elements each.
// x:      device pointer, n_in floats.
// y:      device pointer, n_out floats (overwritten, not accumulated).
// scratch: device scratch of at least gemv_iq_scratch_bytes(n_in) bytes.
// stream: non-null CUDA stream.
void gemv_iq_f32(int ggml_type,
                 const void* w_gguf, int n_in, int n_out,
                 const float* x,
                 float* y,
                 void* scratch,
                 void* stream);

// Bytes of scratch needed for expert_gemv_swiglu_f32.
std::size_t expert_gemv_scratch_bytes(int64_t n_embd, int64_t n_ff) noexcept;

// One expert: h = swiglu(gate@x, up@x), y = down@h.
// blob_dev: device pointer to [gate_rows | up_rows | down_rows] raw GGUF blocks.
// x_dev:   device pointer, n_embd floats.
// y_dev:   device pointer, n_embd floats (overwritten).
// scratch: device scratch of at least expert_gemv_scratch_bytes(n_embd, n_ff) bytes.
// stream: non-null CUDA stream.
void expert_gemv_swiglu_f32(int gu_type, int d_type,
                             const void* blob_dev,
                             int64_t n_embd, int64_t n_ff,
                             const float* x_dev,
                             float* y_dev,
                             void* scratch,
                             void* stream);

// Returns false when the engine has no kernel for this gu/d type pair.
bool expert_gemv_supported(int gu_type, int d_type,
                           int64_t n_embd, int64_t n_ff) noexcept;

// BF16 weight GEMV: y[n_out] = w[n_out,n_in] @ x[n_in], device ptrs, F32 in/out.
// Routes to bf16_gemv_fp32_mmvf — the same kernel the original engine uses for HC.
void gemv_bf16_f32(const uint16_t* w_dev, const float* x_dev, float* y_dev,
                   int64_t n_in, int64_t n_out, void* stream);


// One native GDN recurrence step (engine's native_gdn_step: S=128, h_k=16, h_v=48).
// state_dev: (S, h_v, S) f32 layout state[(i*h_v+h)*S+j], persistent across calls.
// q/k: L2-normalized F32 (h_k, S), q NOT pre-scaled; v: (h_v, S).
// gate: PRE-exp decay value (h_v,); beta: sigmoided (h_v,).
// o_dev: receives (h_v, S) readout with the 1/sqrt(S) scale applied.
void gdn_step_native(void* state_dev, const void* q_dev, const void* k_dev,
                     const void* v_dev, const void* gate_dev, const void* beta_dev,
                     void* o_dev, void* stream);


// GDN output norm: y[h,j] = rms_norm(o[h,j]) * ssm_norm[j] * sigmoid(z[h,j])
// All pointers device. h_v=48, S=128, eps=1e-6.
void gdn_out_norm_gpu(const float* o_dev, const float* z_dev, const float* ssm_norm_dev,
                      float* y_dev, int h_v, int S, float eps, void* stream);

} // namespace strata2::bridge
