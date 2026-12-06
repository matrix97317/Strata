// include/strata2/layers/qwen/qwen_gdn_cpu_ref.hpp
// CPU reference forward for one GDN layer: SSM block + MoE FFN.
#pragma once
#include "strata2/core/dequant.hpp"
#include <vector>
#include <string>
#include <cstdint>

namespace strata2::layers::qwen {

struct SsmWeights {
    // F32 small tensors
    std::vector<float>    ssm_a;          // [v_heads = 48]
    std::vector<float>    ssm_dt_bias;    // [v_heads = 48]
    std::vector<float>    ssm_norm;       // [state_size = 128]
    std::vector<float>    ssm_conv1d;     // [C=10240, k=4] F32, channel-major
    std::vector<float>    hc_attn_norm;   // [hc*n_embd = 10240]
    // BF16 projections
    std::vector<uint16_t> ssm_alpha;      // [v_heads=48, n_embd=2560] row-major
    std::vector<uint16_t> ssm_beta;       // [v_heads=48, n_embd=2560] row-major
    // Quantised projection offsets (rows loaded on demand from GGUF)
    uint64_t qkv_off = 0;  uint32_t qkv_type = 0;  int64_t qkv_rows = 0;
    uint64_t gate_off = 0; uint32_t gate_type = 0; int64_t gate_rows = 0;
    uint64_t out_off = 0;  uint32_t out_type = 0;  int64_t out_rows = 0;
    // Geometry
    int64_t n_embd = 2560;
    int64_t C = 10240;    // ssm_conv_channels
    int64_t V = 48;      // ssm_v_heads
    int64_t K = 16;      // ssm_k_heads
    int64_t S = 128;     // ssm_state_size
    int64_t V_dim = 6144; // V*S
    bool loaded = false;
};

struct GdnLayerWeights {
    // ---- MoE / FFN half ----
    std::vector<float>    hc_ffn_norm;        // [hc_norm_dim] F32
    int64_t               hc_norm_dim = 0;
    std::vector<uint16_t> ffn_gate_inp;        // [n_expert * n_embd] BF16
    int64_t router_n_expert = 0;
    int64_t router_n_embd   = 0;
    std::string gguf_path;
    uint64_t data_offset = 0;
    uint64_t up_exps_off = 0;    uint32_t up_exps_type = 18;
    uint64_t gate_exps_off = 0; uint32_t gate_exps_type = 18;
    uint64_t down_exps_off = 0; uint32_t down_exps_type = 20;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    int64_t n_expert = 0;
    int64_t k_top = 0;
    int layer_idx = 0;   // which blk.* these weights came from
    // ---- shared expert (always-active FFN) ----
    std::vector<uint16_t> shexp_gate_inp;        // [n_embd] BF16 scalar routing gate
    uint64_t shexp_gate_off = 0; uint32_t shexp_gate_type = 0; // ffn_gate_shexp [n_embd, n_ff_shexp]
    uint64_t shexp_up_off   = 0; uint32_t shexp_up_type   = 0; // ffn_up_shexp   [n_embd, n_ff_shexp]
    uint64_t shexp_down_off = 0; uint32_t shexp_down_type = 0; // ffn_down_shexp [n_ff_shexp, n_embd]
    int64_t  n_ff_shexp = 0;    // 640
    bool     shexp_loaded = false;
    // ---- SSM / attn half ----
    SsmWeights ssm;
};

// Load metadata + small tensors for the given GDN layer from a GGUF shard.
bool load_gdn_weights(const std::string& gguf_path, int layer_idx,
                      GdnLayerWeights& out, std::string& err);

// Activation contract for the alpha/beta BF16 projections, matching the engine's own switch
// (`native_bf16_projections`, layer.cpp:288).  False, the default, rounds the activation to BF16 the
// way the legacy `project_bf16` path does; TRUE leaves it in FP32 the way `fused_gdn_ab` reads it, and
// FP32 is what every `--native` run uses.  Read at every call, so a test can set it per test.
extern bool g_ssm_use_f32_act;

// Optional per-stage capture for the bridge parity tests (test_bridge_ssm).  Null, the default:
// nothing is copied and this forward is bit-for-bit what it was.  The engine has no such hook; it
// exists so a test can compare EACH stage of `ssm_forward_cpu` with the bridge's, not only the last
// projection - a stage whose norms are reported but never compared is how a layout error hides.
struct SsmDebugDump {
    std::vector<float> qkv;        // after the attn_qkv projection
    std::vector<float> post_conv;  // after conv1d + SiLU, BEFORE the L2 norms (the buffer is in place)
    std::vector<float> post_norm;  // after the q/k L2 norms and the 1/sqrt(S) prescale on q
    std::vector<float> post_step_o;// the recurrence's readout, before the closing norm
    std::vector<float> z;          // after the attn_gate projection
    std::vector<float> y;          // after the closing norm, the ssm_out input
};
extern SsmDebugDump* g_ssm_debug;

// Full forward: SSM block (writes ssm_out_proj[n_embd], may be null) + MoE.
bool gdn_layer_forward_cpu(const GdnLayerWeights& w,
                           const float* input, float* output,
                           float* ssm_out_proj,
                           int* top_expert_ids, std::string& err);

// MoE-only forward (legacy entry, keeps older tests compiling).
bool gdn_layer_forward_cpu(const GdnLayerWeights& w,
                           const float* input, float* output,
                           int* top_expert_ids, std::string& err);

// Reset the per-layer SSM recurrence/conv states (call between sequences).
void gdn_ssm_states_reset();

} // namespace strata2::layers::qwen
