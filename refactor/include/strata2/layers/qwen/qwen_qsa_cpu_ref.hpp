// include/strata2/layers/qwen/qwen_qsa_cpu_ref.hpp
// CPU reference forward for one QSA layer: GQA + RoPE attention.
// Confirmed from pack blk.3:
//   attn_q.weight [2560, 12288] IQ4_XS  → n_q_heads=24, head_dim=256 (q+gate interleaved)
//   attn_k.weight [2560,   512] Q6_K    → n_kv_heads=2
//   attn_v.weight [2560,   512] Q6_K
//   attn_output.weight [6144, 2560] Q4_K → W_o input = n_q_heads*head_dim = 6144
//   attn_q_norm.weight [256] F32
//   attn_k_norm.weight [256] F32
#pragma once
#include "strata2/core/dequant.hpp"
#include <vector>
#include <string>
#include <cstdint>

namespace strata2::layers::qwen {

struct QsaLayerWeights {
    std::vector<float> q_norm; // [head_dim = 256] F32
    std::vector<float> k_norm; // [head_dim = 256] F32
    std::string  gguf_path;
    uint64_t data_offset = 0;
    uint64_t q_off = 0; uint32_t q_type = 0; // attn_q  rows = n_q_heads*2*head_dim
    uint64_t k_off = 0; uint32_t k_type = 0; // attn_k  rows = n_kv_heads*head_dim
    uint64_t v_off = 0; uint32_t v_type = 0; // attn_v  rows = n_kv_heads*head_dim
    uint64_t o_off = 0; uint32_t o_type = 0; // attn_output rows = n_embd
    // Geometry
    int64_t n_embd     = 2560;
    int64_t n_q_heads  = 24;
    int64_t n_kv_heads = 2;
    int64_t head_dim   = 256;
    int     layer_idx  = 0;
};

// Load metadata and F32 norm weights from a GGUF shard for one QSA layer.
bool load_qsa_weights(const std::string& gguf_path, int layer_idx,
                      QsaLayerWeights& out, std::string& err);

// Single-token CPU reference forward.
// input  [n_embd]: HC-read mixed vector.
// output [n_embd]: attention result (complete, not a delta — caller may subtract input).
bool qsa_layer_forward_cpu(const QsaLayerWeights& w,
                            const float* input, float* output,
                            int64_t position, std::string& err);

} // namespace strata2::layers::qwen
