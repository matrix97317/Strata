// include/strata2/layers/hc_bridge.hpp
// The hyper-connection (gated residual) half, on the GPU, built ONLY from the original engine's
// kernels.
//
// This is the "wrap the original code" path the project requires: no gr arithmetic is
// reimplemented here.  Each call below IS the engine's own entry point, called with the same
// arguments `engine/src/core/layer.cpp` passes:
//
//   layer.cpp:1401-1420  lm_head_mix()     -> gr_read(R, output_hc_norm/down/up, w_inject=nullptr)
//   layer.cpp:1560-1570  block_layer_pre   half 0 (attention)
//                                          -> gr_read(R, hc_attn_{norm,down,up,inject}, -> mixed, inject)
//   layer.cpp:1572-1574  block_layer_pre   stage 2 (skipped when the fused read is on)
//                                          -> gr_write(R, block_out, inject, R)
//   layer.cpp:1580-1592  block_layer_pre   half 1 (ffn)
//                                          -> gr_read(R, hc_ffn_{norm,down,up,inject}, -> mixed, inject)
//   layer.cpp:1636-1646  block_layer_post
//                                          -> gr_write(R, block_out, inject, R)
//
// So `hc_read_gpu` is `build_hc_mix` and `hc_write_gpu` is `build_hc_combine`, exactly as
// `gr.hpp` documents them, including the divisions that are easy to get wrong:
//
//   lo     = silu((wf32(xn) @ w_down.T) / hc)      the /hc is INSIDE the silu
//   mixed  = mean_c( xn * sigmoid(wf32(lo) @ w_up.T) )
//   inject = wf32(xn) @ w_inject.T                 absent for the final mixer (w_inject == nullptr)
//   R'     = R + block_out * 2*sigmoid(inject/hc)  the same block_out for every stream
//
// `wf32` is the identity: the engine's `--native` path sets `gr_set_native_mmvf(true)`, which
// selects the FP32-activation contract (`use_fp32 = fp32_activations || use_native`, gr.cu).
// `hc_dev_init` therefore sets it too - the reference run is a `--native` run, and a bridge that
// shipped the default BF16 contract would be a different model from the engine's.
//
// The weights are BF16 in the GGUF as the HIGH 16 BITS of an f32 (`WeightKind::Bf16InF32`), which
// is what `gr.hpp` says `gr_read` wants: the pack's 32-bit promotion is lossless padding, so the
// tensor is uploaded as its low half and nothing is re-rounded.  The gemma-style `(1 + w)` fold
// some qwen4exp converters do is NOT applied - the engine's `--native` GGUF loader does not fold
// either, and M16 measured that folding it collapses the tap cosine to 0.415.
//
// Only compiled when STRATA_BRIDGE_ENABLED is defined.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata2::bridge {

// Device-side HC weights for ONE half (attn, ffn or the output mixer), plus the caller-owned
// `GrWorkspace` the engine's `gr_read` requires.  Every pointer is device memory.
//
// `d_inject` is null for the output mixer: `gr_read` identifies the final mixer by a null
// `w_inject` and then writes no injection at all (gr.cu), which is the contract `lm_head_mix`
// relies on.
struct HcDev {
    int n_embd = 0;      // 2560
    int hc     = 0;      // 4
    int hc_lr  = 0;      // 320

    float*    d_norm   = nullptr;   // (hc*n_embd)        f32,  the plain gamma
    uint16_t* d_down   = nullptr;   // (hc_lr, hc*n_embd) bf16, manifest layout
    uint16_t* d_up     = nullptr;   // (hc*n_embd, hc_lr) bf16, manifest layout
    uint16_t* d_inject = nullptr;   // (hc, hc*n_embd)    bf16, or null (final mixer)

    void*  d_ws      = nullptr;     // the carved GrWorkspace (opaque here: its size is engine-side)
    size_t ws_bytes  = 0;
};

// Allocate every buffer for one half.  `with_inject=false` sizes the output mixer (no inject
// weights, no injection).  Sets the engine's FP32-activation/native-MMVF contract on first call,
// because the reference `--native` run has it on.
bool hc_dev_init(HcDev& w, int n_embd, int hc, int hc_lr, bool with_inject, std::string& err);

// Free everything `hc_dev_init` allocated and reset the struct.
void hc_dev_free(HcDev& w);

// Copy one half's host weights into the device buffers.  `norm` is (hc*n_embd) f32; `down`, `up`
// and `inject` are the raw BF16-in-F32 high halves: (hc_lr * hc * n_embd), (hc * n_embd * hc_lr)
// and (hc * hc * n_embd) uint16 respectively.  `inject` may be null when the HcDev has no inject
// buffer.  Synchronises `stream` before returning so the caller can free its host copy.
bool hc_upload(HcDev& w, const float* norm, const uint16_t* down, const uint16_t* up,
               const uint16_t* inject, void* stream, std::string& err);

// `build_hc_mix` - the engine's `gr_read`, one token.
//   R_dev      (hc, n_embd) device
//   mixed_dev  (n_embd)     device out
//   inject_dev (hc)         device in/out: written here, consumed by the matching hc_write_gpu.
//                           Kept on the device across the pair, as the engine keeps it in bb.inject.
// `inject_dev` is NOT touched when the HcDev is an output mixer (no inject weights).
bool hc_read_gpu(const HcDev& w, const float* R_dev, float* mixed_dev, float* inject_dev,
                 void* stream, std::string& err);

// `build_hc_combine` - the engine's `gr_write`, in place (R_dev is both source and destination, as
// layer.cpp passes `bb.R` twice).
bool hc_write_gpu(const HcDev& w, float* R_dev, const float* block_out_dev, const float* inject_dev,
                  void* stream, std::string& err);

// `lm_head_mix` - `gr_read` with `w_inject == nullptr`.  Same as hc_read_gpu without an injection.
bool hc_lm_mix_gpu(const HcDev& w_out, const float* R_dev, float* mixed_dev, void* stream,
                   std::string& err);

// RMS epsilon the engine passes (`layer.cpp:54`, `constexpr float RMS_EPS = 1e-6f`).
constexpr float HC_RMS_EPS = 1e-6f;

// The FUSED read the --native decode path runs (verify.cpp gr_read_group -> fused_gr_read_multi, one token):
// when apply, R += bo_prev * 2 sigmoid(inj_prev / hc) in place (the previous half gr_write folded in), then the
// read.  inj_prev and inj_out must differ.  xn_dev: hc_fused_xn_floats floats; lo_dev: hc_lr; rs_dev: hc.
std::size_t hc_fused_xn_floats(int n_embd, int hc) noexcept;
bool hc_fused_read_gpu(const HcDev& w, float* R_dev, bool apply, const float* bo_prev_dev, const float* inj_prev_dev,
                       float* inj_out_dev, float* mixed_dev, float* lo_dev, float* rs_dev, float* xn_dev,
                       void* stream, std::string& err);
// The engine tap (df2_tap_gr): mean over streams of R with the pending write applied, R not materialised.
void hc_tap_gpu(const float* R_dev, const float* bo_dev, const float* inj_dev, float* out_dev, int n_embd, int hc,
                void* stream);

}  // namespace strata2::bridge
