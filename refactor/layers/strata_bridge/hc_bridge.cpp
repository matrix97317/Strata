// layers/strata_bridge/hc_bridge.cpp
// The hyper-connection read/write, routed to the original engine's own kernels.
//
// Nothing in this file computes gr arithmetic.  `gr_read`, `gr_write` and `gr_workspace_init` are
// the engine's exported entry points (`libstrata_kernels.a`, `engine/src/kernels/cuda/gr.cu`), and
// they are linked straight in.  What is left here is allocation, upload, and the argument list.
#ifdef STRATA_BRIDGE_ENABLED

#include "strata2/layers/hc_bridge.hpp"

#include "strata/kernels/gr.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace strata2::bridge {
namespace {

// The engine's own GrShapes / GrWorkspace, filled from our plain ints.  Kept out of the public
// header so no Strata2 translation unit has to see the engine's types.
strata::kernels::GrShapes shapes_of(const HcDev& w) {
    strata::kernels::GrShapes s;
    s.n_embd = w.n_embd;
    s.hc     = w.hc;
    s.hc_lr  = w.hc_lr;
    return s;
}

bool check_ready(const HcDev& w, const char* who, std::string& err) {
    if (w.n_embd <= 0 || w.hc <= 0 || w.hc_lr <= 0 ||
        w.d_norm == nullptr || w.d_down == nullptr || w.d_up == nullptr || w.d_ws == nullptr) {
        err = std::string("hc_bridge: ") + who + " called on an uninitialised HcDev";
        return false;
    }
    return true;
}

std::string cuda_msg(const char* what) {
    return std::string("hc_bridge: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
}

}  // namespace

bool hc_dev_init(HcDev& w, int n_embd, int hc, int hc_lr, bool with_inject, std::string& err) {
    hc_dev_free(w);
    if (n_embd <= 0 || hc <= 0 || hc_lr <= 0) {
        err = "hc_dev_init: non-positive geometry";
        return false;
    }
    w.n_embd = n_embd;
    w.hc     = hc;
    w.hc_lr  = hc_lr;

    // The reference run is `strata generate --native`, and generate.cpp:5161 sets
    // `o.gr_native_mmvf = true` for every --native run, so the engine's own layer loop runs
    // `gr_set_native_mmvf(true)`.  That is a different activation contract (FP32 instead of
    // BF16-rounded) and a different reduction tree, so it has to be set here too or the "same"
    // kernel is not the same function.
    strata::kernels::gr_set_native_mmvf(true);

    const std::size_t hc_dim = (std::size_t) hc * (std::size_t) n_embd;
    auto alloc = [&](void** p, std::size_t bytes, const char* what) {
        if (cudaMalloc(p, bytes) != cudaSuccess) {
            err = std::string("hc_dev_init: cudaMalloc(") + what + "): " + cudaGetErrorString(cudaGetLastError());
            hc_dev_free(w);
            return false;
        }
        return true;
    };

    if (!alloc((void**) &w.d_norm, hc_dim * sizeof(float), "norm") ||
        !alloc((void**) &w.d_down, (std::size_t) hc_lr * hc_dim * sizeof(uint16_t), "down") ||
        !alloc((void**) &w.d_up, hc_dim * (std::size_t) hc_lr * sizeof(uint16_t), "up")) {
        return false;
    }
    if (with_inject && !alloc((void**) &w.d_inject, (std::size_t) hc * hc_dim * sizeof(uint16_t), "inject")) {
        return false;
    }

    // `gr_workspace_init` carves a DEVICE buffer into the read's scratch and stamps `bytes`, which
    // `gr_read` checks - so an undersized buffer is a loud failure at the first call rather than a
    // corrupted read.  gr.hpp is explicit that this pointer must be device memory.
    const strata::kernels::GrShapes gs = shapes_of(w);
    w.ws_bytes = strata::kernels::gr_workspace_bytes(gs);
    if (!alloc(&w.d_ws, w.ws_bytes, "gr_workspace")) return false;
    strata::kernels::GrWorkspace carved;
    strata::kernels::gr_workspace_init(gs, w.d_ws, carved);
    return true;
}

void hc_dev_free(HcDev& w) {
    if (w.d_norm)   { cudaFree(w.d_norm);   w.d_norm   = nullptr; }
    if (w.d_down)   { cudaFree(w.d_down);   w.d_down   = nullptr; }
    if (w.d_up)     { cudaFree(w.d_up);     w.d_up     = nullptr; }
    if (w.d_inject) { cudaFree(w.d_inject); w.d_inject = nullptr; }
    if (w.d_ws)     { cudaFree(w.d_ws);     w.d_ws     = nullptr; }
    w.n_embd = w.hc = w.hc_lr = 0;
    w.ws_bytes = 0;
}

bool hc_upload(HcDev& w, const float* norm, const uint16_t* down, const uint16_t* up,
               const uint16_t* inject, void* stream, std::string& err) {
    if (!check_ready(w, "hc_upload", err)) return false;
    if (norm == nullptr || down == nullptr || up == nullptr) {
        err = "hc_upload: a required weight pointer is null";
        return false;
    }
    if (w.d_inject != nullptr && inject == nullptr) {
        err = "hc_upload: this half has inject weights but none were given";
        return false;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const std::size_t hc_dim = (std::size_t) w.hc * (std::size_t) w.n_embd;
    const std::size_t n_down = (std::size_t) w.hc_lr * hc_dim;
    const std::size_t n_up   = hc_dim * (std::size_t) w.hc_lr;
    const std::size_t n_inj  = (std::size_t) w.hc * hc_dim;

    if (cudaMemcpyAsync(w.d_norm, norm, hc_dim * sizeof(float), cudaMemcpyHostToDevice, s) != cudaSuccess)
        { err = cuda_msg("upload norm"); return false; }
    if (cudaMemcpyAsync(w.d_down, down, n_down * sizeof(uint16_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
        { err = cuda_msg("upload down"); return false; }
    if (cudaMemcpyAsync(w.d_up, up, n_up * sizeof(uint16_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
        { err = cuda_msg("upload up"); return false; }
    if (w.d_inject != nullptr &&
        cudaMemcpyAsync(w.d_inject, inject, n_inj * sizeof(uint16_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
        { err = cuda_msg("upload inject"); return false; }
    if (cudaStreamSynchronize(s) != cudaSuccess) { err = cuda_msg("upload sync"); return false; }
    return true;
}

bool hc_read_gpu(const HcDev& w, const float* R_dev, float* mixed_dev, float* inject_dev,
                 void* stream, std::string& err) {
    if (!check_ready(w, "hc_read_gpu", err)) return false;
    if (R_dev == nullptr || mixed_dev == nullptr) {
        err = "hc_read_gpu: a required device pointer is null";
        return false;
    }
    if (w.d_inject != nullptr && inject_dev == nullptr) {
        err = "hc_read_gpu: this half has inject weights but no inject buffer was given";
        return false;
    }
    // gr.hpp: `w_inject` NULL is how `gr_read` recognises the FINAL mixer, and it then computes no
    // injection at all.  So the null is not an optimisation here, it is the contract.
    strata::kernels::GrWorkspace ws;
    strata::kernels::gr_workspace_init(shapes_of(w), w.d_ws, ws);
    try {
        strata::kernels::gr_read(R_dev, w.d_norm, w.d_down, w.d_up, w.d_inject, HC_RMS_EPS,
                                 shapes_of(w), ws, mixed_dev, inject_dev, stream);
    } catch (const std::exception& e) {
        err = std::string("hc_read_gpu: gr_read threw: ") + e.what();
        return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("hc_read_gpu: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool hc_write_gpu(const HcDev& w, float* R_dev, const float* block_out_dev, const float* inject_dev,
                  void* stream, std::string& err) {
    if (!check_ready(w, "hc_write_gpu", err)) return false;
    if (R_dev == nullptr || block_out_dev == nullptr) {
        err = "hc_write_gpu: a required device pointer is null";
        return false;
    }
    if (w.d_inject != nullptr && inject_dev == nullptr) {
        err = "hc_write_gpu: this half has inject weights but no inject buffer was given";
        return false;
    }
    // layer.cpp passes `bb.R` as both `R` and `R_out`; the engine's kernel supports the alias.
    strata::kernels::gr_write(R_dev, block_out_dev, inject_dev, shapes_of(w), R_dev, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("hc_write_gpu: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool hc_lm_mix_gpu(const HcDev& w_out, const float* R_dev, float* mixed_dev, void* stream,
                   std::string& err) {
    if (!check_ready(w_out, "hc_lm_mix_gpu", err)) return false;
    if (R_dev == nullptr || mixed_dev == nullptr) {
        err = "hc_lm_mix_gpu: a required device pointer is null";
        return false;
    }
    strata::kernels::GrWorkspace ws;
    strata::kernels::gr_workspace_init(shapes_of(w_out), w_out.d_ws, ws);
    try {
        // lm_head_mix (layer.cpp:1401-1420) passes nullptr for w_inject and drops the inject output.
        strata::kernels::gr_read(R_dev, w_out.d_norm, w_out.d_down, w_out.d_up, nullptr, HC_RMS_EPS,
                                 shapes_of(w_out), ws, mixed_dev, nullptr, stream);
    } catch (const std::exception& e) {
        err = std::string("hc_lm_mix_gpu: gr_read threw: ") + e.what();
        return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("hc_lm_mix_gpu: ") + cudaGetErrorString(e); return false; }
    return true;
}

}  // namespace strata2::bridge
#endif  // STRATA_BRIDGE_ENABLED
