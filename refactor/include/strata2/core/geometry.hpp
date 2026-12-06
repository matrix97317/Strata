// strata2/core/geometry.hpp
// 运行时 ModelGeometry：维度从 GGUF 读取，不再编译期固定。
// CUDA kernel 分发层通过 if/switch 选择正确的 template 实例。
#pragma once
#include <cstdint>
#include <string>

namespace strata2::core {

struct ModelGeometry {
    // 基础
    int64_t n_embd        = 2560;
    int64_t n_layers      = 48;
    int64_t n_vocab       = 248320;
    double  rms_eps       = 1e-6;

    // MoE
    int64_t n_expert      = 256;  // default for Qwen3.8-Flash-Next; override from GGUF metadata
    int64_t n_expert_used = 10;
    int64_t n_ff          = 640;
    int64_t n_ff_shexp    = 640;

    // Attention (QSA)
    int64_t n_head        = 24;
    int64_t n_head_kv     = 2;
    int64_t head_dim      = 256;
    int64_t n_rot         = 64;
    int64_t qsa_interval  = 4;   // 每 4 层一个 full attention

    // GDN (SSM)
    int64_t ssm_state_size    = 128;
    int64_t ssm_k_heads       = 16;
    int64_t ssm_v_heads       = 48;
    int64_t ssm_d_conv        = 4;
    int64_t ssm_conv_channels = 10240;  // 2*128*16 + 128*48
    int64_t ssm_value_dim     = 6144;   // 128*48

    // Hyper-Connection (gated residual)
    int64_t hc            = 4;
    int64_t hc_lr         = 320;

    // Indexer (QSA only)
    int64_t idx_q_heads   = 4;
    int64_t idx_key_dim   = 128;
    int64_t idx_top_k     = 2048;

    // MTP
    int64_t n_mtp_layers  = 0;

    // 派生值
    int64_t hc_dim()         const { return hc * n_embd; }
    int64_t n_qsa_layers()   const { return n_layers / qsa_interval; }
    int64_t n_gdn_layers()   const { return n_layers - n_qsa_layers(); }
    bool    has_indexer()    const { return idx_q_heads > 0; }
    bool    has_hyper_conn() const { return hc > 0; }
    bool    is_qsa_layer(int64_t layer) const {
        return layer % qsa_interval == qsa_interval - 1;
    }

    // 验证（启动时调用）
    bool validate(std::string& err) const;
};

// 从 GGUF metadata map 读取
struct GGUFMeta;
bool read_geometry_from_gguf(const std::string& path, ModelGeometry& g, std::string& err);

} // namespace strata2::core
