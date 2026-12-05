// include/strata2/core/dequant.hpp
// CPU scalar dequantizers + quantized activation + integer dot functions.
// Derived from ggml (MIT), re-exposed under strata2::core.
#pragma once
#include <cstdint>

namespace strata2::core {

enum class DType {
    F32,     // ggml type 0  (4 B/elem, the activation and the norm tensors)
    F16,     // ggml type 1
    Q8_0,    // ggml type 8  (34 B/32) -- one `ffn_down_shexp` in this pack is Q8_0
    Q4_0,    // ggml type 2  (18 B/32)
    Q5_0,    // ggml type 6  (22 B/32)
    BF16,    // ggml type 30
    Q4_K,    // ggml type 12
    Q5_K,    // ggml type 13 (176 bytes/256)
    Q6_K,    // ggml type 14
    IQ1_M,   // ggml type 29 (56 bytes/256)
    IQ3_XXS, // ggml type 18 (98 bytes/256)
    IQ4_NL,  // ggml type 20 (18 bytes/32)
    IQ4_XS,  // ggml type 23 (136 bytes/256)
    Q2_0,    // ggml type 42 (18 bytes/64)
    IQ2_S,   // ggml type 22 (82 bytes/256)
    IQ3_S,   // ggml type 21 (110 bytes/256)
    IQ1_S,   // ggml type 19 (50 bytes/256)
};

// BF16 -> FP32 inline helper (also used by cpu_ops.hpp)
static inline float bf16_to_fp32(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float v; __builtin_memcpy(&v, &f, 4); return v;
}

// Dequantize n elements from src into dst (float32).
// n must be a multiple of block_elems(dtype).
bool dequantize(DType dtype, const void* src, float* dst, int64_t n);

// ------------------------------------------------------------------ the ONE block table
//
// Every loader in this tree has to answer the same two questions for a GGUF tensor: how many
// elements are in a block, and how many bytes is it.  There used to be FIVE hand-copied tables
// answering them (`weight_loader.cpp`, `qsa_tensor_bytes`, `tensor_bytes_for_type`, the e2e's
// `nbytes_shexp`, and `qsa_bridge.cpp`'s `ggml_block_geometry`), and they disagreed: two had no
// Q8_0 case and fell through to `ne * 2` -- 1.88x the real size for a 34-byte block, a read that
// walks into the next tensor without faulting.  A loader cannot check a layout it invented, so the
// layout is stated once, here, and the loaders REFUSE (`false`) rather than guess.
bool ggml_type_blocks(uint32_t ggml_type, int64_t& block_elems_out, int64_t& block_bytes_out);

// Total bytes of a whole tensor of `n_elems`.  0 when this build cannot read that type, or when the
// element count is not a whole number of blocks -- both of which are refusals, not roundings.
uint64_t ggml_type_bytes(uint32_t ggml_type, uint64_t n_elems);

// ggml type id (0 F32, 1 F16, 8 Q8_0, 12 Q4_K, ...) -> DType.  False when unsupported.
bool ggml_type_dtype(uint32_t ggml_type, DType& out);

// Raw bytes per quantization block.
uint64_t block_bytes(DType dtype);

// Elements per block.
int64_t block_elems(DType dtype);

// ------------------------------------------------------------------ quantized activation

// Q8_0 quantizer: d = amax/127, qs = roundf(x/d).  Block = 34 bytes / 32 elements.
// buf must be at least q8_0_buf_bytes(n) bytes.
void quantize_q8_0(const float* x, uint8_t* buf, int64_t n);

// Q8_K quantizer: d = -max/127 (nearest_int, half-to-even).  Block = 292 bytes / 256 elements.
// buf must be at least q8_k_buf_bytes(n) bytes.
void quantize_q8_k(const float* x, uint8_t* buf, int64_t n);

// Buffer size helpers.
int64_t q8_0_buf_bytes(int64_t n);   // (n/32)*34
int64_t q8_k_buf_bytes(int64_t n);   // (n/256)*292

// ------------------------------------------------------------------ integer dot dispatch

// Returns true if wtype has an integer dot path (i.e. gemv_row_quant is valid for it).
bool has_quant_dot(DType wtype);

// Integer dot of one weight row (quantized) against pre-quantized activation.
// act_q8_0 must have been produced by quantize_q8_0 (Q8_0-path types: IQ4_NL, Q2_0).
// act_q8k  must have been produced by quantize_q8_k (Q8_K-path types: all _K and IQ types).
// Which buffer is used depends on wtype; pass both; unused pointer may be null.
float gemv_row_quant(DType wtype, const uint8_t* wrow, int64_t n,
                     const uint8_t* act_q8_0, const uint8_t* act_q8k);

} // namespace strata2::core
