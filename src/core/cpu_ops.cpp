// src/core/cpu_ops.cpp
#include "strata2/core/cpu_ops.hpp"
#include "strata2/core/dequant.hpp"
#include <cmath>
#include <cstring>
#include <vector>
#include <cassert>

namespace strata2::core {

void rms_norm_cpu(const float* x, const float* weight, float* y, int64_t n, float eps) {
    float sum = 0.f;
    for (int64_t i = 0; i < n; ++i) sum += x[i] * x[i];
    float scale = 1.f / std::sqrt(sum / (float)n + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * weight[i];
}

bool gemv_quant_cpu(DType dtype, const void* W_q, const float* x,
                    float* out, int64_t n_in, int64_t n_out) {
    const int64_t be = block_elems(dtype);
    const uint64_t bb = block_bytes(dtype);
    if (be == 0 || bb == 0) return false;
    if (n_in % be != 0) return false;

    // Dequantize one row at a time and dot with x.
    const int64_t row_bytes = (int64_t)(n_in / be) * (int64_t)bb;
    const uint8_t* W = (const uint8_t*)W_q;
    std::vector<float> row_f(n_in);

    for (int64_t i = 0; i < n_out; ++i) {
        if (!dequantize(dtype, W + i * row_bytes, row_f.data(), n_in))
            return false;
        float acc = 0.f;
        for (int64_t j = 0; j < n_in; ++j) acc += row_f[j] * x[j];
        out[i] = acc;
    }
    return true;
}

void gemv_bf16_cpu(const uint16_t* W, const float* x, float* out,
                   int64_t n_in, int64_t n_out) {
    for (int64_t i = 0; i < n_out; ++i) {
        float acc = 0.f;
        const uint16_t* row = W + i * n_in;
        for (int64_t j = 0; j < n_in; ++j) {
            uint32_t f = (uint32_t)row[j] << 16;
            float v; std::memcpy(&v, &f, 4);
            acc += v * x[j];
        }
        out[i] = acc;
    }
}

void silu_cpu(float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        x[i] = x[i] / (1.f + std::exp(-x[i]));
}

void softmax_cpu(float* x, int64_t n) {
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) if (x[i] > mx) mx = x[i];
    float sum = 0.f;
    for (int64_t i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    for (int64_t i = 0; i < n; ++i) x[i] /= sum;
}

} // namespace strata2::core
