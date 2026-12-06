// include/strata2/layers/qsa_bridge.hpp
// One complete QSA attention half on the GPU, built ONLY from the original engine's kernels.
//
// This is the "wrap the original code" path the project requires: no QSA arithmetic is
// reimplemented here.  Every step below is the kernel `engine/src/core/layer.cpp::qsa_layer`
// itself calls, in the same order, with the same arguments:
//
//    1. quantize_q8_1_rows(x)  -> the Q8_1 activation every native_mmvq projection wants
//    2. f32_to_bf16_bulk(x)    -> the bf16 activation the indexer's BF16 projections want
//    3. project indexer.k_proj (BF16)      -> idx_raw          [idx_key_dim]
//    4. native_mmvq attn_k                 -> kcur             [n_head_kv*head_dim]
//    5. native_qsa_rms_norm_weighted + native_rope_apply (k)
//    6. kv_append_q8_step (int8 KV)        -> the paged cache
//    7. native_qsa_indexer_append(idx_raw) -> pooled / dead
//    8. native_mmvq attn_q                 -> q_full           [n_head*2*head_dim]
//    9. the q|gate half split (per head: q first, gate second)
//   10. native_qsa_rms_norm_weighted + native_rope_apply (q)
//   11. project indexer.q_proj (BF16) -> native_qsa_rms_norm_weighted + native_rope_apply
//   12. qsa_block_scores + qsa_block_topk                      -> ids
//   13. kv_gather_q8_step                            (SLOW path only) -> k_scratch / v_scratch
//   14. qsa_decode_attn_step over the POOLS           (the engine's DEFAULT, `g_fast_attn`)
//       or qsa_attend_step over step 13's gather      (only when `--no-fast-attn`) -> attn (pre-gate)
//   15. native_qsa_gate_apply                                  -> attn32
//   16. native_mmvq attn_output                                -> out  [n_embd]
//
// STEP 14 HAS TWO KERNELS AND THE DEFAULT ONE IS NOT THE OBVIOUS ONE.  `layer.cpp` runs
// `qsa_decode_attn_step` unless the run passes `--no-fast-attn` (`g_fast_attn`, layer.cpp:51/550,
// set at generate.cpp:6108) or a dump slot is active.  That kernel reads the int8 POOLS through the
// page table and dequantises V as `code * scale` in FP32; the other one first gathers the selected
// cells through `kv_gather_q8_step` into an FP16 scratch, so its V carries one extra FP16 rounding.
// At position 0 the whole difference between the two is that rounding -- and it is worth 1.1e-3 of
// the residual at layer 3, which compounds to 1.9e-2 by layer 46.  This bridge used the gathered
// path and was therefore a faithful implementation of the WRONG kernel.
//
// The caller supplies the device-side weights (raw GGUF blocks, exactly as they sit in the
// shard) and receives the `attn_output` projection.  The HC write is deliberately NOT here:
// it is shared with the GDN half and already verified.
//
// Only compiled when STRATA_BRIDGE_ENABLED is defined.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata2::bridge {

// Geometry of one QSA layer of this artifact, taken from the original engine's own
// `qsa_real_shapes()` (n_head 24, n_head_kv 2, head_dim 256, n_rot 64,
// indexer 4 x 128, block 4, top-k 2048).
struct QsaGeometry {
    int64_t n_embd     = 2560;
    int64_t n_head     = 24;
    int64_t n_head_kv  = 2;
    int64_t head_dim   = 256;
    int64_t n_rot      = 64;
    int64_t idx_n_head = 4;
    int64_t idx_dim    = 128;
    int64_t idx_block  = 4;
    int64_t idx_top_k  = 2048;
    int64_t page_size  = 4;
    int64_t cap() const { return idx_top_k + idx_block - 1; }   // qsa_selection_width(kTopkMaxCells)
    int64_t idx_q_out() const { return idx_n_head * idx_dim; }
    int64_t kv_elems() const { return n_head_kv * head_dim; }
    int64_t q_out() const { return n_head * 2 * head_dim; }
    int64_t attn_elems() const { return n_head * head_dim; }
};

// The layer's device-resident weights.  `*_type` is the ggml type taken from the GGUF tensor
// table; `w_*` are device pointers to the raw GGUF blocks of that tensor.
struct QsaDevWeights {
    int q_type = 0, k_type = 0, v_type = 0, o_type = 0;
    const void*     w_q = nullptr;        // attn_q.weight        [n_embd -> n_head*2*head_dim]
    const void*     w_k = nullptr;        // attn_k.weight        [n_embd -> n_head_kv*head_dim]
    const void*     w_v = nullptr;        // attn_v.weight        [n_embd -> n_head_kv*head_dim]
    const void*     w_o = nullptr;        // attn_output.weight   [n_head*head_dim -> n_embd]
    const float*    q_norm = nullptr;     // attn_q_norm.weight   [head_dim]  F32
    const float*    k_norm = nullptr;     // attn_k_norm.weight   [head_dim]  F32
    const uint16_t* idx_q_proj = nullptr; // indexer.q_proj.weight BF16 [n_embd -> idx_n_head*idx_dim]
    const uint16_t* idx_k_proj = nullptr; // indexer.k_proj.weight BF16 [n_embd -> idx_dim]
    const float*    idx_q_norm = nullptr; // indexer.q_norm.weight [idx_dim] F32
    const float*    idx_k_norm = nullptr; // indexer.k_norm.weight [idx_dim] F32
};

// Scratch and persistent per-layer state, allocated once by qsa_dev_alloc.
struct QsaDevState {
    QsaGeometry geo;
    int64_t max_cells  = 0;
    int64_t max_blocks = 0;
    // == `layer.cpp`'s `g_fast_attn`, which is ON unless the run passes `--no-fast-attn`
    // (layer.cpp:51 default true, 550 the setter, generate.cpp:6108 the CLI).  The golden
    // single-token run does not pass it, so this must be true to match the engine.  The gathered
    // `qsa_attend_step` path is kept for `S2_QSA_SLOW_ATTN=1`, which is what a dump/verify run of
    // the engine itself does (`dump != nullptr` in layer.cpp:1287).
    bool fast_attn = true;

    void*     gemv_scratch = nullptr;  // Q8_1 activation scratch (largest of the four GEMVs)
    uint16_t* x_bf16       = nullptr;  // [n_embd]
    float*    idx_raw      = nullptr;  // [idx_dim]
    float*    q_idx        = nullptr;  // [idx_n_head*idx_dim]
    float*    q_full       = nullptr;  // [n_head*2*head_dim]
    float*    qcur         = nullptr;  // [n_head*head_dim]
    float*    kcur         = nullptr;  // [n_head_kv*head_dim]
    float*    vcur         = nullptr;  // [n_head_kv*head_dim]
    float*    attn         = nullptr;  // [n_head*head_dim]   pre-gate
    float*    attn32       = nullptr;  // [n_head*head_dim]   post-gate

    int8_t*   k_q  = nullptr;          // int8 KV codes [pages][n_head_kv][page_size][head_dim]
    int8_t*   v_q  = nullptr;
    uint16_t* k_scale   = nullptr;
    uint16_t* v_scale   = nullptr;
    int32_t*  page_table = nullptr;
    int32_t*  step       = nullptr;    // kStepCount ints, device
    int32_t*  host_step  = nullptr;    // pinned staging for `step`
    int32_t*  pos_dev    = nullptr;    // [n_head]
    int32_t*  host_pos   = nullptr;

    uint16_t* k_scratch = nullptr;     // [cap][n_head_kv][head_dim]
    uint16_t* v_scratch = nullptr;
    int32_t*  ids         = nullptr;   // [cap]
    float*    cell_scores = nullptr;   // [max_blocks]

    float*    attn_scratch  = nullptr; // qsa_decode_attn_step's partials (the engine's fast path)
    float*    idx_tail      = nullptr; // [(idx_block-1)][idx_dim]
    float*    idx_dead      = nullptr; // [idx_dim]
    float*    idx_pooled    = nullptr; // [max_cells/idx_block + 2][idx_dim]
    int32_t*  idx_block_pos = nullptr;
};

bool qsa_dev_alloc(QsaDevState& st, int64_t max_cells, std::string& err);
void qsa_dev_free(QsaDevState& st);

// Runs the QSA attention half for ONE layer, exactly as `layer.cpp::qsa_layer` does.
//   mixed_d  device [n_embd]  the HC-read activation
//   out_d    device [n_embd]  the attn_output projection (overwritten)
//   pos      the cell's position in the sequence (0 for a 1-token prompt)
//   pos_base the sequence's first cell position (0 here)
// Optional debug outputs (device pointers, may be null):
//   attn_pre_gate_d  [n_head*head_dim]  qsa_attend_step's output, before the sigmoid gate
//   attn_gated_d     [n_head*head_dim]  native_qsa_gate_apply's output
//   ids_host         [cap] host ints, the selected cells after this call (synchronizes)
//   cell_scores_host [idx_block] host floats, the indexer's per-cell scores (synchronizes)
bool qsa_layer_half_gpu(const QsaDevWeights& w, QsaDevState& st, const float* mixed_d, float* out_d,
                        int64_t pos, int32_t pos_base, void* stream, std::string& err,
                        float* attn_pre_gate_d = nullptr, float* attn_gated_d = nullptr,
                        int32_t* ids_host = nullptr, float* cell_scores_host = nullptr);

// A layer's device weights, loaded straight from the GGUF shard's tensor table.
// `owned` holds the allocations so the struct cleans up after itself.
struct QsaLayerDevWeights {
    QsaDevWeights w{};
    std::vector<void*> owned;
    int q_type_ggml = 0, k_type_ggml = 0, v_type_ggml = 0, o_type_ggml = 0;
    QsaLayerDevWeights() = default;
    QsaLayerDevWeights(const QsaLayerDevWeights&) = delete;
    QsaLayerDevWeights& operator=(const QsaLayerDevWeights&) = delete;
    ~QsaLayerDevWeights() { free(); }
    void free();
};

// Parses `gguf_path`'s tensor table, reads layer `layer`'s ten QSA tensors and uploads them.
bool qsa_load_layer_dev(const std::string& gguf_path, int layer, QsaLayerDevWeights& out, std::string& err);

} // namespace strata2::bridge
