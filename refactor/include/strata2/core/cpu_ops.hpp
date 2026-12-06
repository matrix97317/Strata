// include/strata2/core/cpu_ops.hpp
// CPU math primitives for M2 single-layer reference path.
#pragma once
#include "strata2/core/dequant.hpp"
#include <cstdint>
#include <cmath>

namespace strata2::core {

// RMS norm: y[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]
void rms_norm_cpu(const float* x, const float* weight, float* y, int64_t n, float eps = 1e-6f);

// GEMV for quantized weight matrix: out[i] = sum_j W[i,j] * x[j]
// W is row-major quantized [n_out, n_in] matrix.
bool gemv_quant_cpu(DType dtype, const void* W_q, const float* x,
                    float* out, int64_t n_in, int64_t n_out);

// GEMV for BF16 weight matrix: out[i] = sum_j W[i,j] * x[j]
// W is row-major BF16 [n_out, n_in] matrix.
void gemv_bf16_cpu(const uint16_t* W, const float* x, float* out,
                   int64_t n_in, int64_t n_out);

// SiLU activation in-place.
void silu_cpu(float* x, int64_t n);

// Softmax in-place.
void softmax_cpu(float* x, int64_t n);

} // namespace strata2::core
