// src/layers/qwen/qwen_qsa_cpu_ref.cpp
// CPU reference for one QSA layer: GQA with RoPE (NeoX / Qwen3 style).
// Math derived from engine/src/core/layer.cpp qsa_layer():
//   1. W_q @ x  → q_full [n_q_heads, 2, head_dim] (q|gate interleaved per head)
//   2. W_k @ x  → k [n_kv_heads, head_dim]
//   3. W_v @ x  → v [n_kv_heads, head_dim]
//   4. Split q_full → qcur [n_q_heads, head_dim], gate [n_q_heads, head_dim]
//   5. RMS-norm each q head with q_norm; RMS-norm each k head with k_norm
//   6. RoPE (NeoX, theta=1e7) applied to qcur and k
//   7. GQA attention: each q head attends to its kv group
//   8. Gate: attn[h] *= sigmoid(gate[h]) element-wise
//   9. W_o @ attn_flat → output [n_embd]
//
// RoPE base theta = 1e7.  This said 1e6; the engine's `rope_scaling()` default `freq_base` is
// 1e7 (qsa_freq_base()), so every position past 0 rotated by the wrong angle.  At position 0 the
// rotation is the identity either way, which is why no single-token test ever caught it.
// At position 0: cos=1, sin=0, so RoPE is identity — no effect on single-token test.
#include "strata2/layers/qwen/qwen_qsa_cpu_ref.hpp"
#include "strata2/core/cpu_ops.hpp"
#include <fstream>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>

#include "strata2/core/gguf_table.hpp"

namespace strata2::layers::qwen {

// ------------------------------------------------------------------ GGUF parse
// (duplicated from qwen_gdn_cpu_ref.cpp for self-containment)
static bool qsa_rs(std::ifstream& f, std::string& s) {
    uint64_t l; if (!f.read((char*)&l, 8)) return false;
    s.resize((size_t)l);
    if (l && !f.read(&s[0], (std::streamsize)l)) return false;
    return true;
}
static bool qsa_skip_val(std::ifstream& f) {
    uint32_t t; if (!f.read((char*)&t, 4)) return false;
    switch (t) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3:         f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s2; return qsa_rs(f, s2); }
        case 9: {
            uint32_t at; uint64_t al;
            f.read((char*)&at, 4); f.read((char*)&al, 8);
            if (at == 8) {
                for (uint64_t i = 0; i < al; ++i) { std::string s2; if (!qsa_rs(f, s2)) return false; }
                return true;
            }
            int es = (at<=1)?1:(at<=3)?2:(at<=6)?4:8;
            f.seekg((std::streamoff)((uint64_t)es*al), std::ios::cur);
            return true;
        }
        default: return false;
    }
}
struct QsaTI {
    std::string name; uint32_t type; uint64_t offset; uint64_t ne;
    uint64_t dims[4]; uint32_t n_dims;
};
static bool qsa_parse_shard(const std::string& path, std::vector<QsaTI>& tensors,
                             uint64_t& data_off, std::string& err) {
    // Parsed once per process and shared (gguf_table.hpp): this used to re-walk the whole header --
    // tokenizer array included -- for every QSA layer AND for every tensor upload inside one layer.
    const strata2::core::GgufTable& t = strata2::core::gguf_table_cached(path);
    if (!t.ok) { err = t.err; return false; }
    tensors.resize(t.tensors.size());
    for (size_t i = 0; i < t.tensors.size(); ++i) {
        const strata2::core::GgufEnt& src = t.tensors[i];
        QsaTI& dst = tensors[i];
        dst.name = src.name; dst.type = src.type; dst.offset = src.offset; dst.ne = src.ne;
        dst.n_dims = src.n_dims;
        for (int d = 0; d < 4; ++d) dst.dims[d] = src.dims[d];
    }
    data_off = t.data_off;
    return true;
}
// One table for the whole tree: strata2::core::ggml_type_bytes.
static uint64_t qsa_tensor_bytes(uint32_t t, uint64_t ne) {
    return strata2::core::ggml_type_bytes(t, ne);
}

// Row-major quantised GEMV using integer dot path where available.
// Activation is quantised once into Q8_0 and Q8_K buffers; each weight row is
// dotted against the appropriate pre-quantised buffer, matching the engine path.
static bool qsa_gemv(const std::string& path, uint64_t data_off,
                     uint64_t w_off, uint32_t w_type,
                     int64_t n_out, int64_t n_in,
                     const float* x, float* out, std::string& err) {
    using namespace strata2::core;
    DType dt;
    // REFUSE an unknown type.  The old default answered `IQ3_XXS` for anything it did not recognise --
    // including F32 and Q8_0 -- which decodes a 98-byte IQ3_XXS block out of a 4-byte float array and
    // produces a plausible-looking weight instead of an error.
    if (!ggml_type_dtype(w_type, dt)) {
        err = "qsa_gemv: ggml type " + std::to_string(w_type) + " is not readable by this build";
        return false;
    }
    const int64_t be = block_elems(dt);
    const int64_t bb = (int64_t)block_bytes(dt);
    const int64_t row_bytes = (n_in / be) * bb;
    const uint64_t total = (uint64_t)n_out * (uint64_t)row_bytes;

    std::vector<uint8_t> wbuf((size_t)total);
    if (!strata2::core::gguf_read_at(path, data_off + w_off, wbuf.data(), total, err)) {
        err = "qsa_gemv: " + err; return false;
    }

    if (has_quant_dot(dt)) {
        // Quantise activation once; then loop with integer dot (matches engine path).
        std::vector<uint8_t> q80_buf((size_t)q8_0_buf_bytes(n_in));
        std::vector<uint8_t> q8k_buf((size_t)q8_k_buf_bytes(n_in));
        quantize_q8_0(x, q80_buf.data(), n_in);
        quantize_q8_k(x, q8k_buf.data(), n_in);
        for (int64_t r = 0; r < n_out; ++r)
            out[r] = gemv_row_quant(dt, wbuf.data() + (size_t)r * row_bytes, n_in,
                                    q80_buf.data(), q8k_buf.data());
        return true;
    }

    // Fallback: float dequant path (BF16, F16, IQ1_S)
    std::vector<float> row((size_t)n_in);
    for (int64_t r = 0; r < n_out; ++r) {
        if (!dequantize(dt, wbuf.data() + (size_t)r * row_bytes, row.data(), n_in)) {
            err = "qsa_gemv: dequantize row " + std::to_string(r); return false;
        }
        float acc = 0.f;
        for (int64_t j = 0; j < n_in; ++j) acc += row[j] * x[j];
        out[r] = acc;
    }
    return true;
}

// ------------------------------------------------------------------ weight loading
bool load_qsa_weights(const std::string& gguf_path, int layer_idx,
                      QsaLayerWeights& out, std::string& err) {
    std::vector<QsaTI> tensors; uint64_t data_off;
    if (!qsa_parse_shard(gguf_path, tensors, data_off, err)) return false;
    out.gguf_path = gguf_path; out.data_offset = data_off;
    out.layer_idx = layer_idx;

    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    const QsaTI *tq = nullptr, *tk = nullptr, *tv = nullptr,
                *to = nullptr, *tqn = nullptr, *tkn = nullptr;
    for (const auto& ti : tensors) {
        const std::string& n = ti.name;
        if      (n == p + "attn_q.weight")      tq  = &ti;
        else if (n == p + "attn_k.weight")      tk  = &ti;
        else if (n == p + "attn_v.weight")      tv  = &ti;
        else if (n == p + "attn_output.weight") to  = &ti;
        else if (n == p + "attn_q_norm.weight") tqn = &ti;
        else if (n == p + "attn_k_norm.weight") tkn = &ti;
    }
    if (!tq || !tk || !tv || !to || !tqn || !tkn) {
        err = "QSA layer " + std::to_string(layer_idx) + " missing attn weights";
        return false;
    }

    out.q_off = tq->offset; out.q_type = tq->type;
    out.k_off = tk->offset; out.k_type = tk->type;
    out.v_off = tv->offset; out.v_type = tv->type;
    out.o_off = to->offset; out.o_type = to->type;

    // Derive geometry from actual tensor dims (GGUF: dims[0]=rows fastest, dims[1]=cols)
    // attn_q dims=[n_in=2560, n_out=12288]: n_q_heads*2*head_dim = 12288 → 24 heads, dim=256
    out.n_embd     = (int64_t)tq->dims[0];            // 2560
    const int64_t q_rows = (int64_t)tq->dims[1];       // 12288
    const int64_t k_rows = (int64_t)tk->dims[1];        // 512 = n_kv * head_dim
    // head_dim from q_norm size
    out.head_dim   = (int64_t)tqn->ne;                  // 256
    out.n_kv_heads = k_rows / out.head_dim;             // 2
    // q_full rows = n_q_heads * 2 * head_dim
    out.n_q_heads  = q_rows / (2 * out.head_dim);       // 24

    if (tqn->type != 0 || tkn->type != 0) {
        err = "attn_q/k_norm expected F32"; return false;
    }
    auto lf32 = [&](const QsaTI* ti, std::vector<float>& dst) {
        dst.resize((size_t)ti->ne);
        std::string rerr;
        return strata2::core::gguf_read_at(gguf_path, data_off + ti->offset, dst.data(),
                                           (uint64_t)ti->ne * 4, rerr);
    };
    if (!lf32(tqn, out.q_norm)) { err = "attn_q_norm load failed"; return false; }
    if (!lf32(tkn, out.k_norm)) { err = "attn_k_norm load failed"; return false; }
    return true;
}

// ------------------------------------------------------------------ RMS norm (per-row in-place)
static void rms_norm_rows(float* data, const float* weight,
                          int64_t n_rows, int64_t row_len, float eps = 1e-6f) {
    for (int64_t r = 0; r < n_rows; ++r) {
        float* row = data + r * row_len;
        double sum = 0.0;
        for (int64_t j = 0; j < row_len; ++j) sum += (double)row[j] * row[j];
        float sc = 1.f / std::sqrt((float)(sum / (double)row_len) + eps);
        for (int64_t j = 0; j < row_len; ++j) row[j] = row[j] * sc * weight[j];
    }
}

// ------------------------------------------------------------------ RoPE (NeoX, Qwen3 theta=1e6)
// Applies in-place to data[n_rows, head_dim] at the given sequence position.
// NeoX layout: rotate pairs (j, j + head_dim/2) for j in [0, head_dim/2).
static void rope_apply(float* data, int64_t n_rows, int64_t head_dim,
                       int64_t position, float theta = 10000000.f) {
    if (position == 0) return; // cos=1 sin=0 everywhere — identity
    const int64_t half = head_dim / 2;
    for (int64_t r = 0; r < n_rows; ++r) {
        float* row = data + r * head_dim;
        for (int64_t j = 0; j < half; ++j) {
            float freq = 1.f / std::pow(theta, (float)(2 * j) / (float)head_dim);
            float angle = (float)position * freq;
            float c = std::cos(angle), s = std::sin(angle);
            float x0 = row[j], x1 = row[j + half];
            row[j]        = x0 * c - x1 * s;
            row[j + half] = x0 * s + x1 * c;
        }
    }
}

// ------------------------------------------------------------------ forward
bool qsa_layer_forward_cpu(const QsaLayerWeights& w,
                            const float* input, float* output,
                            int64_t position, std::string& err) {
    const int64_t n  = w.n_embd;
    const int64_t nq = w.n_q_heads;
    const int64_t nk = w.n_kv_heads;
    const int64_t d  = w.head_dim;
    const int64_t gqa_ratio = nq / nk; // 12

    // 1. Project Q: output [nq * 2 * d] with q|gate interleaved per head
    std::vector<float> q_full((size_t)(nq * 2 * d));
    if (!qsa_gemv(w.gguf_path, w.data_offset, w.q_off, w.q_type,
                  nq * 2 * d, n, input, q_full.data(), err)) return false;

    // 2. Project K: [nk * d]
    std::vector<float> k_proj((size_t)(nk * d));
    if (!qsa_gemv(w.gguf_path, w.data_offset, w.k_off, w.k_type,
                  nk * d, n, input, k_proj.data(), err)) return false;

    // 3. Project V: [nk * d]
    std::vector<float> v_proj((size_t)(nk * d));
    if (!qsa_gemv(w.gguf_path, w.data_offset, w.v_off, w.v_type,
                  nk * d, n, input, v_proj.data(), err)) return false;

    // 4. Split q_full into qcur [nq, d] and gate [nq, d]
    // The engine uses cudaMemcpy2D to pick every other half-row: q_full layout is
    // [nq rows, 2*d cols] where first d cols = q, second d cols = gate.
    std::vector<float> qcur((size_t)(nq * d));
    std::vector<float> qgate((size_t)(nq * d));
    for (int64_t h = 0; h < nq; ++h) {
        const float* src = q_full.data() + h * (2 * d);
        std::copy(src,       src + d, qcur.data()  + h * d);
        std::copy(src + d,   src + 2*d, qgate.data() + h * d);
    }

    // 5. RMS-norm qcur [nq rows, d cols] and k_proj [nk rows, d cols]
    rms_norm_rows(qcur.data(),   w.q_norm.data(), nq, d);
    rms_norm_rows(k_proj.data(), w.k_norm.data(), nk, d);

    // 6. RoPE on qcur and k_proj
    rope_apply(qcur.data(),   nq, d, position);
    rope_apply(k_proj.data(), nk, d, position);

    // 7. GQA single-token attention
    // With one token (no KV cache), the attention over {pos=0} is trivially:
    // scores[h, 0] = dot(qcur[h], k[kv_h]) / sqrt(d)
    // softmax over 1 element = 1.0
    // attn[h] = v[kv_h]
    std::vector<float> attn_out((size_t)(nq * d));
    const float scale = 1.f / std::sqrt((float)d);
    for (int64_t h = 0; h < nq; ++h) {
        const int64_t kv_h = h / gqa_ratio;
        const float* q_h = qcur.data() + h * d;
        const float* k_h = k_proj.data() + kv_h * d;
        const float* v_h = v_proj.data() + kv_h * d;
        // dot(q, k) * scale — with one KV entry softmax is always 1.0
        float dot = 0.f;
        for (int64_t j = 0; j < d; ++j) dot += q_h[j] * k_h[j];
        (void)(dot * scale); // softmax(single) = 1.0 regardless
        // attn output = v (scaled by softmax weight = 1)
        float* out_h = attn_out.data() + h * d;
        std::copy(v_h, v_h + d, out_h);
    }

    // 8. Gate: attn[h] *= sigmoid(gate[h]) element-wise
    for (int64_t h = 0; h < nq; ++h) {
        float* a = attn_out.data() + h * d;
        const float* g = qgate.data() + h * d;
        for (int64_t j = 0; j < d; ++j)
            a[j] *= 1.f / (1.f + std::exp(-g[j]));
    }

    // 9. Output projection: W_o [n_embd, nq*d] × attn_flat [nq*d] → output [n_embd]
    if (!qsa_gemv(w.gguf_path, w.data_offset, w.o_off, w.o_type,
                  n, nq * d, attn_out.data(), output, err)) return false;

    return true;
}

} // namespace strata2::layers::qwen
