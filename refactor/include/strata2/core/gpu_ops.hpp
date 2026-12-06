#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace strata2::core {

// Fused Q6_K GEMV on GPU: out[n_rows] = W[n_rows, n_cols] @ x[n_cols]
// W_d: device pointer to Q6_K rows, (n_cols/256)*210 bytes per row
// x_d, out_d: device float arrays
void q6k_gemv_gpu(const uint8_t* W_d, const float* x_d, float* out_d,
                  int n_rows, int n_cols, cudaStream_t s = nullptr);

// BF16 GEMV on GPU: out[n_rows] = W_bf16[n_rows, n_cols] @ x[n_cols]
void bf16_gemv_gpu(const uint16_t* W_d, const float* x_d, float* out_d,
                   int n_rows, int n_cols, cudaStream_t s = nullptr);

// Memory helpers
uint8_t* gpu_alloc(int64_t bytes);
void     gpu_h2d(void* dst_d, const void* src_h, int64_t bytes);
void     gpu_d2h(void* dst_h, const void* src_d, int64_t bytes);
void     gpu_free(void* ptr_d);

} // namespace strata2::core
