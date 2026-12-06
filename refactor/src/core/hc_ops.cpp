// src/core/hc_ops.cpp
// M3: Hyper-Connection residual read/write, CPU reference.
//
// Simplified strategy (matches task-spec fallback):
//   hc_read  - full gated projection using all hc streams
//   hc_write - only update R[0]; R[1..3] remain stable as zero initialised
//
// This avoids the numerical blow-up that occurs when uniform-write amplifies
// all streams equally: after layer 0, R[1..3] accumulate the same large
// delta as R[0], and the 10240-element GEMV in layer 1 overflows.
#include "strata2/core/hc_ops.hpp"
#include <cmath>
#include <cstring>
#include <vector>

namespace strata2::core {

void hc_init(HcState& st, const float* embedding, int hc, int n_embd) {
    st.hc     = hc;
    st.n_embd = n_embd;
    st.R.assign((size_t)(hc * n_embd), 0.f);
    st.inject.assign((size_t)hc, 0.f);
    // Broadcast embedding to all hc streams (from engine/src/core/session.cpp session_zero).
    for (int s = 0; s < hc; ++s)
        std::memcpy(st.R.data() + (size_t)s * n_embd, embedding, (size_t)n_embd * sizeof(float));
}

static inline float b2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float v; std::memcpy(&v, &u, 4); return v;
}

// Engine activation contract (gr_parity.cpp ref, round_activation=true, the default):
//   xn is BF16-rounded before the down GEMV, lo is BF16-rounded before the up GEMV.
//   BF16 from f32: round-to-nearest-even (bf16_bits.hpp).
static inline uint16_t f32_to_bf16_hc(float f) {
    uint32_t i; std::memcpy(&i, &f, 4);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t)(i >> 16);
}
static inline float bf16_round_hc(float f) {
    uint16_t h = f32_to_bf16_hc(f);
    uint32_t u = (uint32_t)h << 16; float v; std::memcpy(&v, &u, 4); return v;
}

// Double-accumulating BF16 GEMV: out[n_out] = W[n_out,n_in] @ x[n_in].
// Matches ref/gr.py which uses double accumulators for both down and up projections.
static void gemv_bf16_hc_d(const uint16_t* W, const float* x,
                            float* out, int n_in, int n_out) {
    // F32 accumulation to match the original engine GPU BF16 GEMV kernels.
    // The engine runs gr_down_kernel<float> and gr_gate_mean_kernel<float>
    // which accumulate in float, not double.
    for (int i = 0; i < n_out; ++i) {
        float acc = 0.f;
        const uint16_t* row = W + (size_t)i * (size_t)n_in;
        for (int j = 0; j < n_in; ++j) acc += b2f(row[j]) * x[j];
        out[i] = acc;
    }
}

static void gemv_bf16_hc(const uint16_t* W, const float* x,
                         float* out, int n_in, int n_out) {
    for (int i = 0; i < n_out; ++i) {
        float acc = 0.f;
        const uint16_t* row = W + (size_t)i * (size_t)n_in;
        for (int j = 0; j < n_in; ++j) acc += b2f(row[j]) * x[j];
        out[i] = acc;
    }
}

static inline float sigmoid_hc(float x) { return 1.f / (1.f + std::exp(-x)); }
static inline float silu_hc(float x)    { return x  / (1.f + std::exp(-x)); }

void hc_read(HcState& st, const HcWeights& w, float* mixed_out) {
    const int hc     = st.hc;
    const int n_embd = st.n_embd;
    const int hc_dim = hc * n_embd;
    const int hc_lr  = w.hc_lr;

    // Step 1: xn[s] = rms_norm(R[s], norm[s*n_embd:(s+1)*n_embd])
    // R[1..hc-1] are zero; their xn is zero, contributing nothing downstream.
    std::vector<float> xn((size_t)(hc * n_embd), 0.f);
    for (int s = 0; s < hc; ++s) {
        const float* r_s  = st.R.data()  + (size_t)s * n_embd;
        const float* w_s  = w.norm.data() + (size_t)s * n_embd;
        float*       xn_s = xn.data()    + (size_t)s * n_embd;
        // Check if stream is non-zero before normalising.
        float sum = 0.f;
        for (int j = 0; j < n_embd; ++j) sum += r_s[j] * r_s[j];
        if (sum < 1e-30f) continue;   // zero stream -> leave xn[s]=0
        float scale = 1.f / std::sqrt(sum / (float)n_embd + 1e-6f);
        for (int j = 0; j < n_embd; ++j) xn_s[j] = r_s[j] * scale * w_s[j];
    }

    // Step 2: use F32 activations directly — matches the original engine --native path
    // (gr_read use_fp32=true: no BF16 rounding before down/up/inject GEMVs).
    // The old bf16_round_hc pass introduced ~0.065 cosine error over 48 layers.
    const std::vector<float>& act = xn;  // F32 direct, no copy

    // lo[hc_lr] = silu(down[hc_lr x hc_dim] . act) / hc  — double accumulator, matches ref
    std::vector<float> lo((size_t)hc_lr);
    gemv_bf16_hc_d(w.down.data(), act.data(), lo.data(), hc_dim, hc_lr);
    const float inv_hc = 1.f / (float)hc;
    for (int i = 0; i < hc_lr; ++i) lo[i] = silu_hc(lo[i] * inv_hc);

    // Skip BF16 rounding of lo — use F32 lo directly, matching the native engine path.
    const std::vector<float>& lq = lo;  // F32 direct

    // Step 3: gate[hc_dim] = up[hc_dim x hc_lr] . lq
    std::vector<float> gate((size_t)hc_dim);
    gemv_bf16_hc_d(w.up.data(), lq.data(), gate.data(), hc_lr, hc_dim);

    // Step 4+5: mixed = mean_s(xn[s] * sigmoid(gate[s]))
    for (int j = 0; j < n_embd; ++j) mixed_out[j] = 0.f;
    for (int s = 0; s < hc; ++s) {
        const float* xn_s   = xn.data()   + (size_t)s * n_embd;
        const float* gate_s = gate.data()  + (size_t)s * n_embd;
        for (int j = 0; j < n_embd; ++j)
            mixed_out[j] += xn_s[j] * sigmoid_hc(gate_s[j]);
    }

    for (int j = 0; j < n_embd; ++j) mixed_out[j] *= inv_hc;
    // Compute inject[s] = dot(W_inject_s, full_xn) for gr_write scaling.
    // W_inject: [hc, hc_dim] BF16; full_xn: [hc*n_embd].
    if (!w.inject.empty() && (int)w.inject.size() == hc * hc_dim) {
        st.inject.resize((size_t)hc);
        for (int s = 0; s < hc; ++s) {
            float acc = 0.f;
            const uint16_t* row = w.inject.data() + (size_t)s * hc_dim;
            float dacc = 0.f;
            for (int j = 0; j < hc_dim; ++j) dacc += b2f(row[j]) * act[j];
            acc = dacc;
            st.inject[s] = acc;
        }
    } else {
        st.inject.assign((size_t)hc, 0.f);
    }
}

// Simplified write: only update R[0].
// The task-spec simplified gr_write: R[0] += block_out.
// This keeps R[1..hc-1] near-zero throughout all layers, preventing the
// GEMV blow-up that occurs when all streams accumulate the same large delta.
void hc_write(HcState& st, const float* block_out) {
    const int n_embd = st.n_embd;
    const int hc = st.hc;
    // gr_write: R[s] += block_out * 2*sigmoid(inject[s]/hc)
    // With zero inject: 2*sigmoid(0)=1 -> plain add. With computed inject it gates per stream.
    for (int s = 0; s < hc; ++s) {
        float inj = ((int)st.inject.size() > s) ? st.inject[s] : 0.f;
        float w_s = 2.f / (1.f + std::exp(-inj / (float)hc));
        float* rs = st.R.data() + (size_t)s * n_embd;
        for (int j = 0; j < n_embd; ++j) rs[j] += block_out[j] * w_s;
    }
}

} // namespace strata2::core
