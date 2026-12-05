// layers/strata_bridge/hc_fused_bridge.cpp - the fused hyper-connection read and the engine tap.
#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/hc_bridge.hpp"
#include "strata/kernels/fused_gr.hpp"
#include <cstdint>
#include <string>

namespace strata::kernels {
// dflash2.cu:1665, restated so this file does not depend on the dflash2.hpp build guard
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride,
                float* out, int64_t out_stride, int rows, int64_t n_embd, int hc, void* stream);
}

namespace strata2::bridge {

std::size_t hc_fused_xn_floats(int n_embd, int hc) noexcept { return (std::size_t) 8 * hc * n_embd; }

bool hc_fused_read_gpu(const HcDev& w, float* R_dev, bool apply, const float* bo_prev_dev, const float* inj_prev_dev,
                       float* inj_out_dev, float* mixed_dev, float* lo_dev, float* rs_dev, float* xn_dev,
                       void* stream, std::string& err) {
    if (!strata::kernels::fused_gr_supported(w.n_embd, w.hc, w.hc_lr)) {
        err = "fused_gr_supported(" + std::to_string(w.n_embd) + "," + std::to_string(w.hc) + "," +
              std::to_string(w.hc_lr) + ") = false";
        return false;
    }
    // verify.cpp:1796-1817 gr_read_group, one token
    strata::kernels::FusedGrArgs fa;
    fa.R = R_dev; fa.R_out = R_dev; fa.apply = apply;
    fa.bo_prev = bo_prev_dev; fa.inj_prev = inj_prev_dev;
    fa.w_norm = w.d_norm; fa.w_down = w.d_down; fa.w_up = w.d_up; fa.w_inject = w.d_inject;
    fa.eps = HC_RMS_EPS; fa.lo = lo_dev; fa.rs = rs_dev; fa.inject_out = inj_out_dev; fa.mixed = mixed_dev;
    strata::kernels::fused_gr_read_multi(&fa, 1, xn_dev, stream, nullptr, 0);
    return true;
}

void hc_tap_gpu(const float* R_dev, const float* bo_dev, const float* inj_dev, float* out_dev, int n_embd, int hc,
                void* stream) {
    // verify.cpp:2973 - the engine tap: (sum_c R[c] + bo * sum_c 2 sigmoid(inj[c]/hc)) / hc
    strata::kernels::df2_tap_gr(R_dev, (int64_t) hc * n_embd, bo_dev, n_embd, inj_dev, hc, out_dev, n_embd, 1, n_embd, hc,
                                stream);
}

}  // namespace strata2::bridge
#endif
