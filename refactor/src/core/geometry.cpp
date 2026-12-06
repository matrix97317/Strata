#include "strata2/core/geometry.hpp"

namespace strata2::core {

bool ModelGeometry::validate(std::string& err) const {
    if (n_embd <= 0)        { err = "n_embd must be > 0"; return false; }
    if (n_layers <= 0)      { err = "n_layers must be > 0"; return false; }
    if (n_expert <= 0)      { err = "n_expert must be > 0"; return false; }
    if (n_expert_used <= 0) { err = "n_expert_used must be > 0"; return false; }
    if (n_expert_used > n_expert) {
        err = "n_expert_used > n_expert"; return false;
    }
    if (n_head <= 0)        { err = "n_head must be > 0"; return false; }
    if (head_dim <= 0)      { err = "head_dim must be > 0"; return false; }
    if (qsa_interval <= 0)  { err = "qsa_interval must be > 0"; return false; }
    if (n_layers % qsa_interval != 0) {
        err = "n_layers must be divisible by qsa_interval"; return false;
    }
    if (ssm_state_size <= 0)  { err = "ssm_state_size must be > 0"; return false; }
    if (ssm_v_heads <= 0)     { err = "ssm_v_heads must be > 0"; return false; }
    if (hc < 0)               { err = "hc must be >= 0"; return false; }
    // derived sanity
    const int64_t expected_conv = 2 * ssm_state_size * ssm_k_heads
                                + ssm_state_size * ssm_v_heads;
    if (ssm_conv_channels != expected_conv) {
        err = "ssm_conv_channels mismatch with ssm_state_size/k_heads/v_heads";
        return false;
    }
    if (ssm_value_dim != ssm_state_size * ssm_v_heads) {
        err = "ssm_value_dim mismatch with ssm_state_size * ssm_v_heads";
        return false;
    }
    return true;
}

} // namespace strata2::core
