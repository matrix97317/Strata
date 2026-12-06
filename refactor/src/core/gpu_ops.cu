// gpu_ops.cu - CUDA kernels for Strata2 dense projections.
// Q6_K layout matches src/core/dequant.cpp dequant_q6_K (210 B / 256 elems).
// BF16 GEMV: 8 threads per row, warp-reduced, activation converted to BF16
// in registers (same round-to-nearest-even contract as the engine router).
#include "strata2/core/gpu_ops.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace strata2::core {

static inline __device__ float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t e    = (h >> 10) & 0x1Fu;
    uint32_t m    = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) { f = sign << 31; }
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; --e; } m &= 0x3FFu;
               f = (sign << 31) | (e << 23) | (m << 13); }
    } else if (e == 31) { f = (sign << 31) | 0x7F800000u | (m << 13); }
    else { f = (sign << 31) | ((e - 15 + 127) << 23) | (m << 13); }
    float o; memcpy(&o, &f, 4); return o;
}

// ---------------------------------------------------------------- Q6_K GEMV
// One block (256 threads) per row; each thread handles one 256-value
// block segment? Simpler: one block of 256 threads per row, thread t
// processes the (t % 256)-th element across all super-blocks, then
// block-reduces. n_cols must be a multiple of 256.

// The per-element mapping is irregular, so a thread-per-element scheme is
// cleanest: 256 threads, thread t computes element t of the super-block.
__global__ void q6k_gemv_kernel2(const uint8_t* __restrict__ W,
                                 const float*  __restrict__ x,
                                 float* __restrict__ out,
                                 int n_rows, int n_cols) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const uint8_t* rowb = W + (size_t)row * ((n_cols / 256) * 210);
    const int nblocks = n_cols / 256;
    const int t = threadIdx.x;               // element within super-block 0..255
    // l/shift mapping from dequant_q6_K:
    //   for n=0 half: l = t (0..31)->y[l]; t 32..63 -> y[l+32]; 64..95 -> y[l+64]; 96..127 -> y[l+96]
    // We just compute element t directly:
    float acc = 0.f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* blk = rowb + (size_t)b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = (const int8_t*)(blk + 192);
        const float    d  = fp16_bits_to_f32(((uint16_t)blk[208] | ((uint16_t)blk[209] << 8)));

        // element t in 0..255: n = t/128, l = t%128 mapped as below
        const int n = (t < 128) ? 0 : 128;
        const int tt = t & 127;              // 0..127
        const int l = tt & 31;               // 0..31
        const int group = tt >> 5;           // 0..3 -> offsets +0,+32,+64,+96
        int q;
        float s;
        if (n == 0) {
            switch (group) {
            case 0: q = (int)((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 0]; break;
            case 1: q = (int)((ql[l+32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 2]; break;
            case 2: q = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 4]; break;
            default: q = (int)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 6]; break;
            }
        } else {
            // second 128-elem half: in the original loop sc advances by 8 (sc += 8)
            switch (group) {
            case 0: q = (int)((ql[l+64] & 0x0F) | (((qh[l+32] >> 0) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 0 + 8]; break;
            case 1: q = (int)((ql[l+96] & 0x0F) | (((qh[l+32] >> 2) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 2 + 8]; break;
            case 2: q = (int)((ql[l+64] >> 4) | (((qh[l+32] >> 4) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 4 + 8]; break;
            default: q = (int)((ql[l+96] >> 4) | (((qh[l+32] >> 6) & 3) << 4)) - 32;
                    s = (float)sc[(l/16) + 6 + 8]; break;
            }
        }
        acc += x[b*256 + t] * (d * s * (float)q);
    }
    // block reduce (256 threads) -> lane 0 writes
    __shared__ float red[256];
    red[t] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) red[t] += red[t + stride];
        __syncthreads();
    }
    if (t == 0) out[row] = red[0];
}

void q6k_gemv_gpu(const uint8_t* W_d, const float* x_d, float* out_d,
                  int n_rows, int n_cols, cudaStream_t s) {
    q6k_gemv_kernel2<<<n_rows, 256, 0, s>>>(W_d, x_d, out_d, n_rows, n_cols);
}

// ---------------------------------------------------------------- BF16 GEMV
// Row-split: TPR threads cooperate on one row, warp-style reduce via shared.
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ W,
                                  const float* __restrict__ x,
                                  float* __restrict__ out,
                                  int n_rows, int n_cols) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const uint16_t* wr = W + (size_t)row * n_cols;
    const int tid = threadIdx.x;
    const int tpr = blockDim.x;              // power of two
    float acc = 0.f;
    for (int j = tid; j < n_cols; j += tpr) {
        // activation cast to BF16 (RNE) then back, matching engine contract
        uint32_t xi; memcpy(&xi, &x[j], 4);
        uint16_t xb = (uint16_t)((xi + 0x7fffu + ((xi >> 16) & 1u)) >> 16);
        uint32_t xf = (uint32_t)xb << 16;
        float xbf; memcpy(&xbf, &xf, 4);
        uint32_t wf = (uint32_t)wr[j] << 16;
        float wff; memcpy(&wff, &wf, 4);
        acc += xbf * wff;
    }
    __shared__ float red[64];
    red[tid] = acc;
    __syncthreads();
    for (int stride = tpr/2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[row] = red[0];
}

void bf16_gemv_gpu(const uint16_t* W_d, const float* x_d, float* out_d,
                   int n_rows, int n_cols, cudaStream_t s) {
    bf16_gemv_kernel<<<n_rows, 64, 0, s>>>(W_d, x_d, out_d, n_rows, n_cols);
}

// ---------------------------------------------------------------- helpers
uint8_t* gpu_alloc(int64_t bytes) {
    void* p = nullptr;
    cudaMalloc(&p, (size_t)bytes);
    return (uint8_t*)p;
}
void gpu_h2d(void* dst_d, const void* src_h, int64_t bytes) {
    cudaMemcpy(dst_d, src_h, (size_t)bytes, cudaMemcpyHostToDevice);
}
void gpu_d2h(void* dst_h, const void* src_d, int64_t bytes) {
    cudaMemcpy(dst_h, src_d, (size_t)bytes, cudaMemcpyDeviceToHost);
}
void gpu_free(void* ptr_d) { cudaFree(ptr_d); }

} // namespace strata2::core
