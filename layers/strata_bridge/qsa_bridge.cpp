// layers/strata_bridge/qsa_bridge.cpp
// One QSA attention half, composed ENTIRELY of the original engine's kernels.
// See include/strata2/layers/qsa_bridge.hpp for the call sequence and its provenance.
//
// Nothing in this file reimplements QSA arithmetic.  The order, the arguments and the
// activation contracts are transcribed from engine/src/core/layer.cpp::qsa_layer
// (lines 1153-1315).
#ifdef STRATA_BRIDGE_ENABLED

#include "strata2/layers/qsa_bridge.hpp"
#include "strata2/layers/iq_gemv_bridge.hpp"
#include "strata2/core/dequant.hpp"
#include "strata2/core/gguf_table.hpp"

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata2::bridge {

namespace {

// The engine's own geometry for this artifact (`qsa_real_shapes()` in the engine header).
strata::kernels::QsaShapes to_shapes(const QsaGeometry& g) {
    strata::kernels::QsaShapes s;
    s.n_head     = g.n_head;
    s.n_head_kv  = g.n_head_kv;
    s.head_dim   = g.head_dim;
    s.n_rot      = g.n_rot;
    s.idx_n_head = g.idx_n_head;
    s.idx_dim    = g.idx_dim;
    s.idx_block  = g.idx_block;
    s.idx_top_k  = g.idx_top_k;
    s.page_size  = g.page_size;
    return s;
}

constexpr float kRmsEps = 1e-6f;   // `attention.layer_norm_rms_epsilon` == qsa_rms_eps()

// ============================ S2_QSA_DUMP ============================
// `S2_QSA_DUMP=<dir>` writes EVERY intermediate buffer of this half to `<dir>/<step>_<name>.<ext>`, and
// appends `<name> <ext> <count>` to `<dir>/00_index.txt`.  Off by default, and a pure readback: it
// changes no kernel, no argument and no order.  It is how the fp64 hand computation is checked step by
// step (`tools/qsa_step_table.py`), which is the only way to tell WHICH of the seventeen steps carries a
// wrong argument when the whole half is off by 0.1% and every individual kernel is right.
namespace dump {
inline const char* dir() {
    static const char* d = [] { const char* e = std::getenv("S2_QSA_DUMP"); return (e && *e) ? e : nullptr; }();
    return d;
}
inline bool on() { return dir() != nullptr; }

inline void put(void* stream, const char* name, const void* dev, int64_t count, const char* ext) {
    if (!on() || dev == nullptr || count <= 0) return;
    (void) cudaStreamSynchronize((cudaStream_t) stream);
    const size_t es = (std::strcmp(ext, "i8") == 0) ? 1
                    : (std::strcmp(ext, "u16") == 0 || std::strcmp(ext, "f16") == 0) ? 2 : 4;
    std::vector<uint8_t> h((size_t) count * es);
    if (cudaMemcpy(h.data(), dev, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    const std::string base = std::string(dir()) + "/" + name;
    if (FILE* f = std::fopen((base + "." + ext).c_str(), "wb")) {
        std::fwrite(h.data(), es, (size_t) count, f); std::fclose(f);
    }
    if (FILE* m = std::fopen((std::string(dir()) + "/00_index.txt").c_str(), "a")) {
        std::fprintf(m, "%s %s %lld\n", name, ext, (long long) count); std::fclose(m);
    }
}
// An int32 buffer read as float, for ids/step (the engine's own dump_slot does the same cast).
inline void put_i32(void* stream, const char* name, const int32_t* dev, int64_t count) {
    put(stream, name, dev, count, "i32");
}
}  // namespace dump

// `S2_QSA_SLOW_ATTN=1` selects the GATHERED attention path (`kv_gather_q8_step` into the FP16 scratch,
// then `qsa_attend_step`), which the engine itself only reaches with `--no-fast-attn` or an active dump
// slot.  The default follows `QsaDevState::fast_attn`.
inline bool slow_attn_env() {
    static const bool on = [] { const char* e = std::getenv("S2_QSA_SLOW_ATTN"); return e && e[0] == '1'; }();
    return on;
}   // `attention.layer_norm_rms_epsilon` == qsa_rms_eps()

bool chk(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("qsa_bridge: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool alloc(T** p, size_t n, const char* what, std::string& err) {
    return chk(cudaMalloc((void**) p, n * sizeof(T)), what, err);
}

}  // namespace

bool qsa_dev_alloc(QsaDevState& st, int64_t max_cells, std::string& err) {
    qsa_dev_free(st);
    st.geo = QsaGeometry{};
    st.max_cells  = max_cells > 0 ? max_cells : 4096;
    st.max_blocks = (st.max_cells / st.geo.idx_block) + 2;

    const QsaGeometry& g = st.geo;
    const int64_t cap = g.cap();
    const int64_t n_pages = (st.max_cells + g.page_size - 1) / g.page_size;

    // The largest projection input is attn_output's n_head*head_dim (6144).
    const size_t q8_1 = gemv_iq_scratch_bytes((int) g.attn_elems());

    if (!chk(cudaMalloc(&st.gemv_scratch, q8_1), "gemv scratch", err)) return false;
    if (!alloc(&st.x_bf16, (size_t) g.n_embd, "x_bf16", err)) return false;
    if (!alloc(&st.idx_raw, (size_t) g.idx_dim, "idx_raw", err)) return false;
    if (!alloc(&st.q_idx, (size_t) g.idx_q_out(), "q_idx", err)) return false;
    if (!alloc(&st.q_full, (size_t) g.q_out(), "q_full", err)) return false;
    if (!alloc(&st.qcur, (size_t) g.attn_elems(), "qcur", err)) return false;
    if (!alloc(&st.kcur, (size_t) g.kv_elems(), "kcur", err)) return false;
    if (!alloc(&st.vcur, (size_t) g.kv_elems(), "vcur", err)) return false;
    if (!alloc(&st.attn, (size_t) g.attn_elems(), "attn", err)) return false;
    if (!alloc(&st.attn32, (size_t) g.attn_elems(), "attn32", err)) return false;

    // int8 KV: `kv_q8.hpp`'s layout is [page][kv_head][page_size][head_dim] for the codes and
    // [page][kv_head][page_size][head_dim/64] for the fp16 scales.  **THE PAGE FACTOR IS NOT OPTIONAL**:
    // without it the pool holds n_pages cells instead of n_pages*page_size, so cell 1024 of a 4096-cell
    // state is written past the end of `k_q` into `v_q`.  Nothing faults; the K/V of every cell from
    // 1024 on is silently mixed.  Every term below carries it.
    if (!alloc(&st.k_q, (size_t) (n_pages * g.page_size * g.kv_elems()), "k_q", err)) return false;
    if (!alloc(&st.v_q, (size_t) (n_pages * g.page_size * g.kv_elems()), "v_q", err)) return false;
    if (!alloc(&st.k_scale, (size_t) (n_pages * g.page_size * g.n_head_kv * (g.head_dim / 64)), "k_scale", err)) return false;
    if (!alloc(&st.v_scale, (size_t) (n_pages * g.page_size * g.n_head_kv * (g.head_dim / 64)), "v_scale", err)) return false;
    if (!alloc(&st.page_table, (size_t) n_pages, "page_table", err)) return false;
    if (!alloc(&st.step, (size_t) strata::kernels::kStepCount, "step", err)) return false;
    if (!alloc(&st.pos_dev, (size_t) g.n_head, "pos_dev", err)) return false;

    // Identity page table; the pools are one page granule each in a fresh allocation.
    {
        std::vector<int32_t> pt((size_t) n_pages);
        for (int64_t i = 0; i < n_pages; ++i) pt[(size_t) i] = (int32_t) i;
        if (!chk(cudaMemcpy(st.page_table, pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice),
                 "page table", err)) return false;
    }

    if (!alloc(&st.k_scratch, (size_t) (cap * g.kv_elems()), "k_scratch", err)) return false;
    if (!alloc(&st.v_scratch, (size_t) (cap * g.kv_elems()), "v_scratch", err)) return false;
    if (!alloc(&st.ids, (size_t) cap, "ids", err)) return false;
    if (!alloc(&st.cell_scores, (size_t) (st.max_blocks > st.max_cells ? st.max_blocks : st.max_cells),
                "cell_scores", err)) return false;

    if (!alloc(&st.attn_scratch,
               (size_t) strata::kernels::qsa_decode_attn_scratch_floats(cap, to_shapes(g)),
               "attn_scratch", err)) return false;
    if (!alloc(&st.idx_tail, (size_t) ((g.idx_block - 1) * g.idx_dim), "idx_tail", err)) return false;
    if (!alloc(&st.idx_dead, (size_t) g.idx_dim, "idx_dead", err)) return false;
    if (!alloc(&st.idx_pooled, (size_t) (st.max_blocks * g.idx_dim), "idx_pooled", err)) return false;
    if (!alloc(&st.idx_block_pos, 1, "idx_block_pos", err)) return false;

    if (!chk(cudaMallocHost((void**) &st.host_step, strata::kernels::kStepCount * sizeof(int32_t)),
             "host_step", err)) return false;
    if (!chk(cudaMallocHost((void**) &st.host_pos, (size_t) g.n_head * sizeof(int32_t)),
             "host_pos", err)) return false;

    // The indexer state is a fresh sequence: a zero tail and an unused spare slot.
    if (!chk(cudaMemset(st.idx_tail, 0, (size_t) ((g.idx_block - 1) * g.idx_dim) * sizeof(float)),
             "idx_tail zero", err)) return false;
    if (!chk(cudaMemset(st.idx_pooled, 0, (size_t) (st.max_blocks * g.idx_dim) * sizeof(float)),
             "idx_pooled zero", err)) return false;
    return true;
}

void qsa_dev_free(QsaDevState& st) {
    auto f = [](void* p) { if (p) (void) cudaFree(p); };
    f(st.gemv_scratch); f(st.x_bf16); f(st.idx_raw); f(st.q_idx); f(st.q_full);
    f(st.qcur); f(st.kcur); f(st.vcur); f(st.attn); f(st.attn32);
    f(st.k_q); f(st.v_q); f(st.k_scale); f(st.v_scale); f(st.page_table);
    f(st.step); f(st.pos_dev); f(st.k_scratch); f(st.v_scratch);
    f(st.ids); f(st.cell_scores);
    f(st.attn_scratch);
    f(st.idx_tail); f(st.idx_dead); f(st.idx_pooled); f(st.idx_block_pos);
    if (st.host_step) (void) cudaFreeHost(st.host_step);
    if (st.host_pos)  (void) cudaFreeHost(st.host_pos);
    st = QsaDevState{};
}

bool qsa_layer_half_gpu(const QsaDevWeights& w, QsaDevState& st, const float* mixed_d, float* out_d,
                        int64_t pos, int32_t pos_base, void* stream, std::string& err,
                        float* attn_pre_gate_d, float* attn_gated_d,
                        int32_t* ids_host, float* cell_scores_host) {
    using namespace strata::kernels;
    if (mixed_d == nullptr || out_d == nullptr) { err = "qsa_layer_half_gpu: null activation"; return false; }
    const QsaGeometry& g = st.geo;
    const QsaShapes s = to_shapes(g);
    const int64_t cap = g.cap();
    cudaStream_t cs = (cudaStream_t) stream;
    const char* const tag = dump::on() ? "" : "";   // keeps the dump calls below free in a normal run
    (void) tag;

    if (pos < 0 || pos >= st.max_cells) { err = "qsa_layer_half_gpu: pos outside the state"; return false; }

    // ---- 1. the activation images.  `gemv_iq_f32` builds the Q8_1 image internally; the engine also
    // builds a Q8_K and a BF16 image (`quantize_q8_K`, `f32_to_bf16_bulk`) for the tensors that ask for
    // them -- and `project_bf16` reads the BF16 image, not the fp32.  Both are dumped here so the hand
    // computation can use whichever one a step really reads.
    dump::put(cs, "01_x_f32", mixed_d, g.n_embd, "f32");
    if (dump::on()) {
        // The Q8_1 blocks the next GEMV will consume (one image, `n_embd` values, 32 per 36-byte block).
        gemv_iq_f32(w.k_type, w.w_k, (int) g.n_embd, (int) g.kv_elems(), mixed_d, st.kcur, st.gemv_scratch, cs);
        dump::put(cs, "01_x_q8_1", st.gemv_scratch, (int64_t) ((g.n_embd / 32) * 36), "i8");
        std::vector<uint16_t> bf((size_t) g.n_embd);
        std::vector<float> xh((size_t) g.n_embd);
        (void) cudaMemcpy(xh.data(), mixed_d, (size_t) g.n_embd * 4, cudaMemcpyDeviceToHost);
        for (int64_t i = 0; i < g.n_embd; ++i) {
            uint32_t u; std::memcpy(&u, &xh[(size_t) i], 4);
            bf[(size_t) i] = (uint16_t) (u >> 16);   // round-to-nearest is the kernel's business; this records the truncation
        }
        if (FILE* f = std::fopen((std::string(dump::dir()) + "/01_x_bf16_trunc.f16").c_str(), "wb")) {
            std::fwrite(bf.data(), 2, bf.size(), f); std::fclose(f);
        }
    }

    // ---- 2. the step state: ONE H2D carrying every per-token count (qsa_layer step 2)
    qsa_step_fill(st.host_step, pos, s);
    for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
    if (!chk(cudaMemcpyAsync(st.step, st.host_step, qsa_step_bytes(), cudaMemcpyHostToDevice, cs),
             "step upload", err)) return false;
    if (!chk(cudaMemcpyAsync(st.pos_dev, st.host_pos, (size_t) g.n_head * 4, cudaMemcpyHostToDevice, cs),
             "pos upload", err)) return false;

    // ---- 3. the indexer's RAW key: indexer.k_proj is BF16, so native_bf16_projections' kernel
    bf16_gemv_fp32_mmvf(mixed_d, w.idx_k_proj, st.idx_raw, g.n_embd, g.idx_dim, cs);

    // ---- 4. K: native_mmvq against the Q8_1 activation (the engine's `gemv_quantized` native path)
    gemv_iq_f32(w.k_type, w.w_k, (int) g.n_embd, (int) g.kv_elems(),
                mixed_d, st.kcur, st.gemv_scratch, cs);
    // V is projected from the SAME activation; the engine reuses the ready Q8_1 image, and so do we
    // by quantizing again here (bit-identical: same input, same kernel).
    gemv_iq_f32(w.v_type, w.w_v, (int) g.n_embd, (int) g.kv_elems(),
                mixed_d, st.vcur, st.gemv_scratch, cs);
    dump::put(cs, "02_step", st.step, 4, "i32");
    dump::put(cs, "03_idx_raw", st.idx_raw, g.idx_dim, "f32");
    dump::put(cs, "04_kcur_raw", st.kcur, g.kv_elems(), "f32");
    dump::put(cs, "04_vcur_raw", st.vcur, g.kv_elems(), "f32");

    // ---- 5. K norm + rotation (qsa_layer's `normalize_rotate`)
    native_qsa_rms_norm_weighted(st.kcur, w.k_norm, st.kcur, (int) g.head_dim, (int) g.n_head_kv,
                                 kRmsEps, cs);
    dump::put(cs, "05_kcur_norm", st.kcur, g.kv_elems(), "f32");
    native_rope_apply(st.kcur, st.kcur, (int) g.n_head_kv, (int) g.head_dim, (int) g.n_rot,
                      rope_scaling(), st.pos_dev, cs);
    dump::put(cs, "05_kcur_rope", st.kcur, g.kv_elems(), "f32");

    // ---- 6. into the int8 paged cache (the engine's --kv int8 path)
    kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.step,
                      st.kcur, st.vcur, s, cs, nullptr);
    // The cell that was just written, exactly as it sits: codes, scales, page.  Cell 0 is page 0's
    // first slot, so its codes are the first `kv_elems` of each pool and its scales the first
    // `n_head_kv * head_dim/64` of each scale plane.
    // The pool layout is [page][kv_head][page_size][head_dim], so a KV head's cell 0 is at
    // `kv_head * page_size * head_dim` -- NOT at `kv_head * head_dim`.  Page 0 whole, so the
    // hand computation indexes it the same way the kernel does.
    dump::put(cs, "06_k_q_page0", st.k_q, g.n_head_kv * g.page_size * g.head_dim, "i8");
    dump::put(cs, "06_v_q_page0", st.v_q, g.n_head_kv * g.page_size * g.head_dim, "i8");
    dump::put(cs, "06_k_scale_page0", st.k_scale,
              g.n_head_kv * g.page_size * (g.head_dim / 64), "u16");
    dump::put(cs, "06_v_scale_page0", st.v_scale,
              g.n_head_kv * g.page_size * (g.head_dim / 64), "u16");

    // ---- 7. the indexer's append: the raw tail plus the spare-slot pooling
    {
        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
        native_qsa_indexer_append(st.idx_raw, st.step + kStepPos, pos_base, w.idx_k_norm, kRmsEps,
                                  ib, s, st.max_cells, rope_scaling(), cs);
    }
    dump::put(cs, "07_idx_tail", st.idx_tail, (g.idx_block - 1) * g.idx_dim, "f32");
    dump::put(cs, "07_idx_dead", st.idx_dead, g.idx_dim, "f32");
    dump::put(cs, "07_idx_pooled0", st.idx_pooled, g.idx_dim, "f32");

    // ---- 8. Q, into the 2*head_dim per-head layout
    gemv_iq_f32(w.q_type, w.w_q, (int) g.n_embd, (int) g.q_out(),
                mixed_d, st.q_full, st.gemv_scratch, cs);
    dump::put(cs, "08_q_full", st.q_full, g.q_out(), "f32");

    // ---- 9. the q | gate split: per head, the FIRST head_dim is q and the SECOND is the gate
    // (`cudaMemcpy2DAsync(b.qcur, head_dim*4, b.q_full, head_dim*2*4, head_dim*4, n_head, ...)`)
    if (!chk(cudaMemcpy2DAsync(st.qcur, (size_t) g.head_dim * 4,
                              st.q_full, (size_t) g.head_dim * 2 * 4,
                              (size_t) g.head_dim * 4, (size_t) g.n_head,
                              cudaMemcpyDeviceToDevice, cs), "q/gate split", err)) return false;
    dump::put(cs, "09_qcur_split", st.qcur, g.attn_elems(), "f32");

    // ---- 10. Q norm + rotation
    native_qsa_rms_norm_weighted(st.qcur, w.q_norm, st.qcur, (int) g.head_dim, (int) g.n_head,
                                 kRmsEps, cs);
    dump::put(cs, "10_qcur_norm", st.qcur, g.attn_elems(), "f32");
    native_rope_apply(st.qcur, st.qcur, (int) g.n_head, (int) g.head_dim, (int) g.n_rot,
                      rope_scaling(), st.pos_dev, cs);
    dump::put(cs, "10_qcur_rope", st.qcur, g.attn_elems(), "f32");

    // ---- 11. the indexer's query
    bf16_gemv_fp32_mmvf(mixed_d, w.idx_q_proj, st.q_idx, g.n_embd, g.idx_q_out(), cs);
    native_qsa_rms_norm_weighted(st.q_idx, w.idx_q_norm, st.q_idx, (int) g.idx_dim, (int) g.idx_n_head,
                                 kRmsEps, cs);
    native_rope_apply(st.q_idx, st.q_idx, (int) g.idx_n_head, (int) g.idx_dim, (int) g.n_rot,
                      rope_scaling(), st.pos_dev, cs);
    dump::put(cs, "11_q_idx", st.q_idx, g.idx_q_out(), "f32");

    // ---- 12. score, select  (qsa_layer step 8; `g_fast_select`, the block-level path)
    qsa_block_scores(st.idx_pooled, st.idx_dead, st.q_idx, st.step, 1, st.max_blocks, s,
                     st.cell_scores, cs);
    dump::put(cs, "12_cell_scores", st.cell_scores, (st.max_blocks < g.idx_block ? st.max_blocks : g.idx_block), "f32");
    qsa_block_topk(st.cell_scores, st.step, 1, st.max_blocks, cap, s, st.ids, cs);
    dump::put(cs, "12_ids", st.ids, cap, "i32");
    // qsa_kv_resolve is a no-op unless KV streaming is on (st.kv_mode != 1), so it is not called here.

    // ---- 13/14. THE ATTENTION, ON THE ENGINE'S OWN PATH (`layer.cpp:1287`).
    //
    //     if (g_fast_attn && !native_flash_attn_short && dump == nullptr)
    //         qsa_decode_attn_step(qcur, qsa_attn_pools(st), ids, step, cap, s, attn_scratch, attn, stream);
    //     else { gather; qsa_attend_step(...); }
    //
    // and `g_fast_attn` is true unless the run passes `--no-fast-attn`, which the golden run does not.
    // The fast path reads the int8 pools through the page table and dequantises V as `code * scale` in
    // FP32; the gathered path rounds it to FP16 first.  **That single rounding is the whole of the
    // 1.1e-3 the tap at layer 3 carried**: measured on this artifact, `attn` from the fp32 dequant is
    // 1.99e-4 (relative L2) from `attn` off the fp16 grid, which the residual ladder amplifies ~5.6x.
    if (!st.fast_attn || slow_attn_env()) {
        kv_gather_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.ids, st.step,
                          cap, s, st.k_scratch, st.v_scratch, cs);
        dump::put(cs, "13_page_table", st.page_table, 8, "i32");
        dump::put(cs, "13_k_scratch", st.k_scratch, g.kv_elems(), "f16");
        dump::put(cs, "13_v_scratch", st.v_scratch, g.kv_elems(), "f16");
        if (attn_pre_gate_d != nullptr) {
            // Run into the caller's buffer so `st.attn` stays canonical.
            qsa_attend_step(st.qcur, st.k_scratch, st.v_scratch, st.step, cap, s, attn_pre_gate_d, nullptr, cs);
            if (!chk(cudaMemcpyAsync(st.attn, attn_pre_gate_d, (size_t) g.attn_elems() * 4,
                                     cudaMemcpyDeviceToDevice, cs), "attn copy", err)) return false;
        } else {
            qsa_attend_step(st.qcur, st.k_scratch, st.v_scratch, st.step, cap, s, st.attn, nullptr, cs);
        }
    } else {
        dump::put(cs, "13_page_table", st.page_table, 8, "i32");
        QsaAttnPools pools;   // `qsa_attn_pools(st)`: the int8 pool set (kv_mode 1)
        pools.page_table = st.page_table;
        pools.k_q = st.k_q; pools.v_q = st.v_q;
        pools.k_scale = st.k_scale; pools.v_scale = st.v_scale;
        if (attn_pre_gate_d != nullptr) {
            qsa_decode_attn_step(st.qcur, pools, st.ids, st.step, cap, s, st.attn_scratch,
                                 attn_pre_gate_d, cs);
            if (!chk(cudaMemcpyAsync(st.attn, attn_pre_gate_d, (size_t) g.attn_elems() * 4,
                                     cudaMemcpyDeviceToDevice, cs), "attn copy", err)) return false;
        } else {
            qsa_decode_attn_step(st.qcur, pools, st.ids, st.step, cap, s, st.attn_scratch, st.attn, cs);
        }
    }
    dump::put(cs, "14_attn_pre_gate", st.attn, g.attn_elems(), "f32");

    // ---- 15. the sigmoid gate on the SECOND half of each head's 2*head_dim block
    native_qsa_gate_apply(st.attn, st.q_full, st.attn32, (int) g.n_head, (int) g.head_dim, cs);
    dump::put(cs, "15_attn_gated", st.attn32, g.attn_elems(), "f32");
    if (attn_gated_d != nullptr) {
        if (!chk(cudaMemcpyAsync(attn_gated_d, st.attn32, (size_t) g.attn_elems() * 4,
                                 cudaMemcpyDeviceToDevice, cs), "attn32 copy", err)) return false;
    }

    // ---- 16. the output projection: the engine re-quantizes attn32 to Q8_1 for the native path
    gemv_iq_f32(w.o_type, w.w_o, (int) g.attn_elems(), (int) g.n_embd,
                st.attn32, out_d, st.gemv_scratch, cs);
    dump::put(cs, "16_attn32_q8_1", st.gemv_scratch, (int64_t) ((g.attn_elems() / 32) * 36), "i8");
    dump::put(cs, "17_out", out_d, g.n_embd, "f32");

    if (ids_host != nullptr) {
        if (!chk(cudaMemcpyAsync(ids_host, st.ids, (size_t) cap * 4, cudaMemcpyDeviceToHost, cs),
                 "ids readback", err)) return false;
        if (!chk(cudaStreamSynchronize(cs), "ids sync", err)) return false;
    }
    if (cell_scores_host != nullptr) {
        const int64_t n = st.max_blocks < g.idx_block ? st.max_blocks : g.idx_block;
        if (!chk(cudaMemcpyAsync(cell_scores_host, st.cell_scores, (size_t) n * 4,
                                 cudaMemcpyDeviceToHost, cs), "scores readback", err)) return false;
        if (!chk(cudaStreamSynchronize(cs), "scores sync", err)) return false;
    }
    if (!chk(cudaGetLastError(), "kernel launch", err)) return false;
    return true;
}

// ============================ the GGUF side ============================
// A tensor's byte span from its ggml type, so the raw blocks can be uploaded untouched --
// the same bytes `native_mmvq` consumes in the engine.
namespace {

// ONE table, in strata2::core.  This was the bridge's own copy, and it had no Q8_0, no IQ3_XXS,
// no IQ2_S and no IQ3_S: `qsa_load_layer_dev` would have refused those tensors, and anything it did
// accept it accepted on a width it had invented for itself.
bool ggml_block_geometry(uint32_t t, int64_t& elems, int64_t& bytes) {
    return strata2::core::ggml_type_blocks(t, elems, bytes);
}

// The header is parsed ONCE, into strata2::core's cached table (gguf_table.hpp), and the bytes come
// through `gguf_read_at`'s pread on a kept-open descriptor.  This function used to walk the whole
// header here, for every one of the ten tensors of every layer: 46.9 GB of reads to upload 372 MB.
bool gguf_table(const std::string& path, std::vector<strata2::core::GgufEnt>& out, uint64_t& data_off,
                std::string& err) {
    const strata2::core::GgufTable& t = strata2::core::gguf_table_cached(path);
    if (!t.ok) { err = t.err; return false; }
    out = t.tensors;
    data_off = t.data_off;
    return true;
}

}  // namespace

void QsaLayerDevWeights::free() {
    for (void* p : owned) if (p) (void) cudaFree(p);
    owned.clear();
    w = QsaDevWeights{};
}

bool qsa_load_layer_dev(const std::string& gguf_path, int layer, QsaLayerDevWeights& out, std::string& err) {
    out.free();
    std::vector<strata2::core::GgufEnt> tab;
    uint64_t data_off = 0;
    if (!gguf_table(gguf_path, tab, data_off, err)) return false;

    const std::string p = "blk." + std::to_string(layer) + ".";

    // ---- the ten tensors of one QSA half, read as ONE batch -------------------------------------
    // They are ~31 MB together and are needed once per layer; the old helper opened the shard and
    // copied each one separately, and (before the table was cached) walked the header in between.
    // The staging buffer is allocated once for the process: after the first layer nothing here
    // faults a page, and the bytes are read on as many threads as S2_READ_THREADS allows.
    static std::vector<uint8_t> stage;
    struct Item { const char* suffix; uint64_t nb; strata2::core::GgufEnt ent; void* dst; };
    Item items[10];
    const char* const sfx[10] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                 "attn_q_norm.weight", "attn_k_norm.weight",
                                 "indexer.q_proj.weight", "indexer.k_proj.weight",
                                 "indexer.q_norm.weight", "indexer.k_norm.weight"};
    uint64_t need = 0;
    for (int i = 0; i < 10; ++i) {
        const std::string want = p + sfx[i];
        const strata2::core::GgufEnt* t = nullptr;
        for (const auto& e : tab) if (e.name == want) { t = &e; break; }
        if (t == nullptr) { err = want + " not found in " + gguf_path; return false; }
        int64_t be = 0, bb = 0;
        if (!ggml_block_geometry(t->type, be, bb)) { err = want + ": unhandled ggml type"; return false; }
        items[i].suffix = sfx[i];
        items[i].ent = *t;
        items[i].ent.offset = t->offset;
        items[i].nb = (t->ne / (uint64_t) be) * (uint64_t) bb;
        items[i].dst = nullptr;
        need += items[i].nb;
    }
    if (stage.size() < need) stage.resize((size_t) need);
    strata2::core::GgufReadItem rd[10];
    uint64_t at = 0;
    for (int i = 0; i < 10; ++i) {
        items[i].dst = stage.data() + at;
        rd[i].dst = items[i].dst;
        rd[i].abs_off = data_off + items[i].ent.offset;
        rd[i].nb = items[i].nb;
        at += items[i].nb;
    }
    if (!strata2::core::gguf_read_items(gguf_path, rd, 10, err)) return false;
    for (int i = 0; i < 10; ++i) {
        if (std::getenv("S2_QSA_LOAD_DEBUG"))
            std::fprintf(stderr, "[qsa_load] %-34s type=%2u ne=%12llu -> %10.2f MB\n",
                         (p + items[i].suffix).c_str(), items[i].ent.type,
                         (unsigned long long) items[i].ent.ne, (double) items[i].nb / 1048576.0);
        void* d = nullptr;
        if (cudaMalloc(&d, (size_t) items[i].nb) != cudaSuccess) {
            err = p + items[i].suffix + ": cudaMalloc failed"; return false;
        }
        if (cudaMemcpy(d, items[i].dst, (size_t) items[i].nb, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaFree(d); err = p + items[i].suffix + ": upload failed"; return false;
        }
        out.owned.push_back(d);
    }

    // the device pointers, in the order the ten suffixes are listed above
    void* wq = out.owned[0]; void* wk = out.owned[1]; void* wv = out.owned[2]; void* wo = out.owned[3];
    void* qn = out.owned[4]; void* kn = out.owned[5];
    void* iq = out.owned[6]; void* ik = out.owned[7]; void* iqn = out.owned[8]; void* ikn = out.owned[9];
    const int tq = (int) items[0].ent.type, tk = (int) items[1].ent.type,
              tv = (int) items[2].ent.type, to = (int) items[3].ent.type;

    out.q_type_ggml = tq; out.k_type_ggml = tk; out.v_type_ggml = tv; out.o_type_ggml = to;
    out.w.q_type = tq; out.w.k_type = tk; out.w.v_type = tv; out.w.o_type = to;
    out.w.w_q = wq; out.w.w_k = wk; out.w.w_v = wv; out.w.w_o = wo;
    out.w.q_norm = (const float*) qn; out.w.k_norm = (const float*) kn;
    out.w.idx_q_proj = (const uint16_t*) iq; out.w.idx_k_proj = (const uint16_t*) ik;
    out.w.idx_q_norm = (const float*) iqn; out.w.idx_k_norm = (const float*) ikn;
    return true;
}

} // namespace strata2::bridge
#endif // STRATA_BRIDGE_ENABLED
