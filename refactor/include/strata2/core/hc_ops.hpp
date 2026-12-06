// include/strata2/core/hc_ops.hpp
// M3: Hyper-Connection residual state for CPU reference path.
// R is a [hc, n_embd] matrix (flattened as hc*n_embd floats).
#pragma once
#include <vector>
#include <cstdint>

namespace strata2::core {

struct HcState {
    std::vector<float> R;      // [hc * n_embd] row-major: R[s*n_embd + j]
    std::vector<float> inject; // [hc] per-stream scalar, written by hc_read, read by hc_write
    int hc;                    // number of streams (4)
    int n_embd;                // embedding width (2560)
};

struct HcWeights {
    // norm.weight [hc_dim = hc*n_embd] F32
    std::vector<float>    norm;
    // down.weight [hc_lr, hc_dim] BF16
    std::vector<uint16_t> down;
    // up.weight   [hc_dim, hc_lr] BF16
    std::vector<uint16_t> up;
    // inject.weight [hc, hc_dim] BF16 (unused in simplified write)
    std::vector<uint16_t> inject;
    int hc_lr;              // 320
};

// Initialize HC state: R[0] = embedding, R[1..hc-1] = 0.
void hc_init(HcState& st, const float* embedding, int hc, int n_embd);

// Read from HC state: mixed[n_embd] via gate+norm projection.
void hc_read(HcState& st, const HcWeights& w, float* mixed_out);

// Write block output to all HC streams with inject gate: R[s] += block_out * 2*sigmoid(inject[s]/hc).
void hc_write(HcState& st, const float* block_out);

} // namespace strata2::core
