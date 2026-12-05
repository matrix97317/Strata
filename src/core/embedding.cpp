// src/core/embedding.cpp - Embedding lookup + LM head
#include "strata2/core/model_runner.hpp"
#include "strata2/core/tensor_storage.hpp"
#include <cuda_runtime.h>
#include <cstring>
#include <vector>

namespace strata2::core {

// CPU 版本 embedding lookup（CUDA 版本需要用 kernel）
bool embedding_lookup_cpu(const float* table,     // [n_vocab, n_embd]
                          const int32_t* tokens,  // [batch_size]
                          float* output,          // [batch_size, n_embd]
                          int64_t batch_size,
                          int64_t n_vocab,
                          int64_t n_embd) {
    for (int64_t b = 0; b < batch_size; ++b) {
        int32_t token = tokens[b];
        if (token < 0 || token >= n_vocab) return false;
        const float* row = table + (size_t)token * n_embd;
        float* out_row = output + b * n_embd;
        std::memcpy(out_row, row, (size_t)n_embd * sizeof(float));
    }
    return true;
}

// CPU 版本 lm_head: hidden [n_embd] × weight [n_embd, n_vocab]^T → logits [n_vocab]
void lm_head_cpu(const float* hidden,   // [n_embd]
                 const float* weight,   // [n_vocab, n_embd]
                 float* logits,         // [n_vocab]
                 int64_t n_embd,
                 int64_t n_vocab) {
    // 简化：用朴素 GEMV
    for (int64_t v = 0; v < n_vocab; ++v) {
        float sum = 0.0f;
        const float* w_row = weight + v * n_embd;
        for (int64_t e = 0; e < n_embd; ++e) {
            sum += hidden[e] * w_row[e];
        }
        logits[v] = sum;
    }
}

} // namespace strata2::core
