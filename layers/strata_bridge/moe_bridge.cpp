// layers/strata_bridge/moe_bridge.cpp - see include/strata2/layers/moe_bridge.hpp.
#ifdef STRATA_BRIDGE_ENABLED

#include "strata2/layers/moe_bridge.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"

#include <algorithm>

namespace strata2::bridge {

namespace {
std::size_t al16(std::size_t b) { return (b + 15) & ~(std::size_t) 15; }
}

void moe_router_topk(const float* logits_dev, int n_expert, int k, int* ids_dev, float* w_dev,
                     void* stream) {
    // layer.cpp:423 - the generic kernel (the native router is 512x10 only and off by default)
    strata::kernels::router_top10(logits_dev, 1, n_expert, k, ids_dev, w_dev, stream);
}

void moe_combine_engine(const float* parts_dev, const float* w_dev, const float* shared_dev,
                        float* y_dev, int64_t n_embd, int64_t k, void* stream) {
    // layer.cpp:524 - the --native preset (generate.cpp:5163) enables native_moe_combine: fp32, first product
    // rounded, fmaf in expert order, shared added (combine_k10_vec4 for k=10, aligned, shared present)
    strata::kernels::native_moe_combine(parts_dev, w_dev, shared_dev, y_dev, n_embd, k, stream);
}

std::size_t shared_expert_bridge_scratch_bytes(int64_t n_embd, int64_t n_ff) noexcept {
    return al16((std::size_t) n_embd * 2)                       // x_bf16
         + al16((std::size_t) n_ff * 4) * 2                     // gate, up
         + al16(strata::kernels::native_q8_1_bytes((int) std::max(n_embd, n_ff), 1));
}

void shared_expert_engine(const float* x_dev,
                          int gate_type, const void* gate_dev,
                          int up_type, const void* up_dev,
                          int down_type, const void* down_dev,
                          const uint16_t* gate_inp_bf16_dev,
                          int64_t n_embd, int64_t n_ff,
                          void* scratch, float* out_dev, float* g_dev, void* stream) {
    uint8_t* p = (uint8_t*) scratch;
    uint16_t* x_bf16 = (uint16_t*) p;  p += al16((std::size_t) n_embd * 2);
    float* gate = (float*) p;          p += al16((std::size_t) n_ff * 4);
    float* up = (float*) p;            p += al16((std::size_t) n_ff * 4);
    void* q8 = p;
    // verify.cpp:2744 - the bf16 image the non-native scalar gate reads
    strata::kernels::f32_to_bf16_bulk(x_dev, x_bf16, n_embd, stream);
    strata::kernels::NativeSharedWeights nw;
    nw.gate_type = gate_type; nw.gate_data = gate_dev;
    nw.up_type = up_type;     nw.up_data = up_dev;
    nw.down_type = down_type; nw.down_data = down_dev;
    nw.q8_1 = q8;
    // --native preset (generate.cpp:5162) sets native_bf16_extra -> shared_expert_set_native_bf16(true)
    // (generate.cpp:6117): scalar gate = bf16_gemv_fp32_mmvf(x_f32) + launch_sigmoid_scale_rows; g keeps the raw logit
    strata::kernels::shared_expert_set_native_bf16(true);
    // verify.cpp:2747 - n_tok 1, no pre-quantized x, lfuse 0
    strata::kernels::shared_expert_multi(1, x_dev, x_bf16, nw, gate_inp_bf16_dev, gate, up, g_dev, out_dev,
                                         n_embd, n_ff, stream, nullptr, 0);
}

void swiglu_down_engine(int d_type, const void* down_dev, const float* gate_dev, const float* up_dev,
                        int64_t n_ff, int64_t n_embd, void* q8_scratch, float* y_dev, void* stream) {
    strata::kernels::native_swiglu_quantize_q8_1(gate_dev, up_dev, q8_scratch, (int) n_ff, 1, stream);
    if (strata::kernels::native_mmvq_supported(d_type))
        strata::kernels::native_mmvq(d_type, down_dev, q8_scratch, y_dev, (int) n_ff, (int) n_embd, 1, stream);
    else
        strata::kernels::iq_mmvq(d_type, down_dev, q8_scratch, y_dev, (int) n_ff, (int) n_embd, 1, stream);
}

} // namespace strata2::bridge
#endif // STRATA_BRIDGE_ENABLED
