// tests/test_weight_parity.cpp
// A systematic GGUF weight-loading parity audit for the 48-layer pipeline.
//
// Three independent references are used, and none of them is Strata2's own loader:
//
//   1. the GGUF header itself (dims, type, offset) parsed here from scratch,
//   2. libggml's own block geometry (`ggml_blck_size` / `ggml_type_size` / `ggml_row_size`),
//   3. libggml's own dequantizers (`ggml_get_type_traits(t)->to_float`).
//
// (b) every tensor's offset / row_bytes / total bytes are checked against (1)+(2), for every
//     tensor in both shards.  A wrong block table or a wrong row formula shows up as a table row
//     that does not add up, and a wrong offset shows up as a gap in the packed data section.
// (a) every distinct ggml type the pack uses is dequantized by Strata2 and by libggml and compared
//     element by element on REAL tensor rows: first, middle and last of the tensor.
// (c) the row boundary: the LAST row is the one a wrong row_bytes destroys, so it is compared
//     separately and asserted on its own.
// (d) the CPU integer-dot kernels (`gemv_row_quant`, what the CPU reference forward uses) are
//     compared against libggml's dequantize then an fp32 dot on the same real rows.
//
// Everything that fails here is a misload: a weight the pipeline reads at the wrong offset, with
// the wrong stride, or through the wrong decoder.
#include <gtest/gtest.h>

#include "strata2/core/dequant.hpp"

// libggml is the engine's own numerics and is already linked; it is the oracle, not a convenience.
#include "/root/workspace/Strata/engine/third_party/strata-llama/ggml/include/ggml.h"

#ifdef STRATA_BRIDGE_ENABLED
#include "strata2/layers/qsa_bridge.hpp"
#include "strata2/layers/qwen/qwen_qsa_cpu_ref.hpp"
#include "strata2/layers/iq_gemv_bridge.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using strata2::core::DType;

const char* SHARD1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
const char* SHARD2 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf";

// ---------------------------------------------------------------- GGUF header, parsed here
struct GT {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;
    uint64_t ne() const { uint64_t n = 1; for (uint64_t d : dims) n *= d; return n; }
    uint64_t rows() const { uint64_t r = 1; for (size_t i = 1; i < dims.size(); ++i) r *= dims[i]; return r; }
};

static bool rd_str(std::ifstream& f, std::string& s) {
    uint64_t l = 0;
    if (!f.read((char*) &l, 8)) return false;
    if (l > (1ull << 26)) return false;
    s.resize((size_t) l);
    return l == 0 || (bool) f.read(&s[0], (std::streamsize) l);
}

static bool skip_val(std::ifstream& f) {
    uint32_t t = 0;
    if (!f.read((char*) &t, 4)) return false;
    switch (t) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3:         f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s; return rd_str(f, s); }
        case 9: {
            uint32_t at = 0; uint64_t al = 0;
            f.read((char*) &at, 4); f.read((char*) &al, 8);
            if (at == 8) { for (uint64_t i = 0; i < al; ++i) { std::string s; if (!rd_str(f, s)) return false; } return true; }
            const int es = (at <= 1) ? 1 : (at <= 3) ? 2 : (at <= 6) ? 4 : 8;
            f.seekg((std::streamoff) ((uint64_t) es * al), std::ios::cur);
            return true;
        }
        default: return false;
    }
}

static bool parse_gguf(const std::string& path, std::vector<GT>& out, uint64_t& data_off) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4]; f.read(m, 4);
    if (std::memcmp(m, "GGUF", 4) != 0) return false;
    uint32_t ver = 0; uint64_t tc = 0, kvc = 0;
    f.read((char*) &ver, 4); f.read((char*) &tc, 8); f.read((char*) &kvc, 8);
    if (ver != 3) return false;
    for (uint64_t i = 0; i < kvc; ++i) {
        std::string k;
        if (!rd_str(f, k)) return false;
        if (!skip_val(f)) return false;
    }
    out.assign((size_t) tc, GT{});
    for (size_t i = 0; i < (size_t) tc; ++i) {
        if (!rd_str(f, out[i].name)) return false;
        uint32_t nd = 0; f.read((char*) &nd, 4);
        if (nd > 4) return false;
        for (uint32_t d = 0; d < nd; ++d) { uint64_t v = 0; f.read((char*) &v, 8); out[i].dims.push_back(v); }
        f.read((char*) &out[i].type, 4);
        f.read((char*) &out[i].offset, 8);
    }
    const uint64_t p = (uint64_t) f.tellg();
    data_off = (p + 31) & ~(uint64_t) 31;
    return true;
}

struct Shard {
    std::vector<GT> ts;
    uint64_t data_off = 0;
    bool ok = false;
};

static const Shard& shard(const char* path) {
    static std::map<std::string, Shard> cache;
    auto it = cache.find(path);
    if (it != cache.end()) return it->second;
    Shard s;
    s.ok = parse_gguf(path, s.ts, s.data_off);
    return cache.emplace(path, std::move(s)).first->second;
}

static const GT* find_tensor(const Shard& s, const std::string& name) {
    for (const GT& t : s.ts) if (t.name == name) return &t;
    return nullptr;
}

static std::vector<uint8_t> read_tensor(const char* path, const Shard& s, const GT& t) {
    const size_t row = ggml_row_size((ggml_type) t.type, (int64_t) t.dims[0]);
    const uint64_t nb = (uint64_t) row * t.rows();
    std::vector<uint8_t> b((size_t) nb);
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg((std::streamoff) (s.data_off + t.offset));
    f.read((char*) b.data(), (std::streamsize) nb);
    if (!f.good()) return {};
    return b;
}

// ---------------------------------------------------------------- Strata2's view of a ggml type
static bool s2_dtype(uint32_t t, DType& d) {
    switch (t) {
        case 0:  d = DType::F32;    return true;
        case 1:  d = DType::F16;    return true;
        case 8:  d = DType::Q8_0;   return true;
        case 12: d = DType::Q4_K;   return true;
        case 13: d = DType::Q5_K;   return true;
        case 14: d = DType::Q6_K;   return true;
        case 18: d = DType::IQ3_XXS; return true;
        case 19: d = DType::IQ1_S;  return true;
        case 20: d = DType::IQ4_NL; return true;
        case 21: d = DType::IQ3_S;  return true;
        case 22: d = DType::IQ2_S;  return true;
        case 23: d = DType::IQ4_XS; return true;
        case 29: d = DType::IQ1_M;  return true;
        case 30: d = DType::BF16;   return true;
        case 42: d = DType::Q2_0;   return true;
        default: return false;
    }
}

// ---------------------------------------------------------------- small float helpers
static double l2d(const std::vector<float>& v) {
    double s = 0; for (float x : v) s += (double) x * x; return std::sqrt(s);
}
static double cosine(const float* a, const float* b, int64_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (int64_t i = 0; i < n; ++i) { ab += (double) a[i] * b[i]; aa += (double) a[i] * a[i]; bb += (double) b[i] * b[i]; }
    if (aa == 0 || bb == 0) return 1.0;
    return ab / std::sqrt(aa * bb);
}
static double max_abs_diff(const float* a, const float* b, int64_t n) {
    double m = 0;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, (double) std::fabs((double) a[i] - (double) b[i]));
    return m;
}
static double max_abs(const float* a, int64_t n) {
    double m = 0; for (int64_t i = 0; i < n; ++i) m = std::max(m, (double) std::fabs(a[i])); return m;
}

// The oracle: libggml's own dequantizer.  F32 has no to_float in some builds; it is a memcpy.
static bool ggml_dequant(uint32_t type, const uint8_t* src, float* dst, int64_t n) {
    const ggml_type gt = (ggml_type) type;
    if (type == 0) { std::memcpy(dst, src, (size_t) n * 4); return true; }
    const ggml_type_traits* tr = ggml_get_type_traits(gt);
    if (tr == nullptr || tr->to_float == nullptr) return false;
    tr->to_float(src, dst, n);
    return true;
}

// A deterministic probe activation.
static std::vector<float> probe(int64_t n) {
    std::vector<float> x((size_t) n);
    for (int64_t i = 0; i < n; ++i) x[(size_t) i] = 0.01f * (float) ((i % 97) - 48);
    return x;
}

}  // namespace

// =====================================================================================
// (b) BYTE OFFSETS AND SIZES, for every tensor in both shards
// =====================================================================================
TEST(WeightParity, EveryTensorSizeAndOffsetMatchesGgml) {
    struct TypeRow { uint32_t type; int64_t blck, tsize; int64_t s2_blck, s2_tsize; int count; };
    std::map<uint32_t, TypeRow> types;
    int total = 0, bad_size = 0, bad_offset = 0, unmapped = 0;

    for (const char* path : {SHARD1, SHARD2}) {
        const Shard& s = shard(path);
        ASSERT_TRUE(s.ok) << "cannot parse " << path;
        std::printf("\n[bytes] %s\n[bytes]   %zu tensors, data section at %llu\n",
                    std::strrchr(path, '/') + 1, s.ts.size(), (unsigned long long) s.data_off);

        uint64_t prev_end = 0;
        for (size_t i = 0; i < s.ts.size(); ++i) {
            const GT& t = s.ts[i];
            const int64_t nrow = (int64_t) t.dims[0];
            const uint64_t rows = t.rows();

            // libggml's own geometry -- the independent expectation.
            const int64_t blck = ggml_blck_size((ggml_type) t.type);
            const int64_t tsz  = (int64_t) ggml_type_size((ggml_type) t.type);
            ASSERT_GT(blck, 0) << t.name;
            ASSERT_GT(tsz, 0) << t.name;
            const bool row_ok = (nrow % blck) == 0;
            const uint64_t expect = row_ok ? (uint64_t) ((nrow / blck) * tsz) * rows : 0;

            // Strata2's geometry, through its own public tables.
            DType dt;
            const bool mapped = s2_dtype(t.type, dt);
            int64_t s2b = 0, s2t = 0;
            if (mapped) { s2b = strata2::core::block_elems(dt); s2t = (int64_t) strata2::core::block_bytes(dt); }
            const uint64_t computed = (mapped && s2b > 0 && row_ok && (nrow % s2b) == 0)
                                    ? (uint64_t) ((nrow / s2b) * s2t) * rows : 0;

            TypeRow& tr = types[t.type];
            tr.type = t.type; tr.blck = blck; tr.tsize = tsz;
            tr.s2_blck = s2b; tr.s2_tsize = s2t; tr.count++;

            ++total;
            if (!mapped) ++unmapped;
            const bool size_ok = mapped && row_ok && expect == computed && s2b == blck && s2t == tsz;
            if (!size_ok) {
                ++bad_size;
                std::printf("[bytes] MISMATCH %-46s type=%2u(%s) dims=[", t.name.c_str(), t.type,
                            ggml_type_name((ggml_type) t.type));
                for (size_t d = 0; d < t.dims.size(); ++d) std::printf("%s%llu", d ? "," : "", (unsigned long long) t.dims[d]);
                std::printf("] expected=%llu computed=%llu  (ggml %lld/%lld, strata2 %lld/%lld, mapped=%d)\n",
                            (unsigned long long) expect, (unsigned long long) computed,
                            (long long) blck, (long long) tsz, (long long) s2b, (long long) s2t, (int) mapped);
            }

            // The data section is packed in header order, 32-byte aligned.  A wrong offset or a
            // wrong size breaks this chain, and that is how a silent misload starts.
            if (t.offset < prev_end) {
                ++bad_offset;
                std::printf("[bytes] OFFSET %-46s offset=%llu but the previous tensor ends at %llu\n",
                            t.name.c_str(), (unsigned long long) t.offset, (unsigned long long) prev_end);
            } else if (t.offset - prev_end >= 32) {
                ++bad_offset;
                std::printf("[bytes] GAP    %-46s %llu padding bytes before it (align is 32)\n",
                            t.name.c_str(), (unsigned long long) (t.offset - prev_end));
            }
            prev_end = t.offset + expect;
        }
    }

    std::printf("\n[bytes] per-type geometry (ggml block.elems / block.bytes vs Strata2's)\n");
    std::printf("[bytes]   %-8s %6s %6s   %6s %6s   %5s  %s\n",
                "type", "blck", "bytes", "s2blck", "s2byte", "count", "match");
    for (const auto& kv : types) {
        const TypeRow& r = kv.second;
        const bool ok = r.blck == r.s2_blck && r.tsize == r.s2_tsize && r.s2_blck > 0;
        std::printf("[bytes]   %-8s %6lld %6lld   %6lld %6lld   %5d  %s\n",
                    ggml_type_name((ggml_type) r.type), (long long) r.blck, (long long) r.tsize,
                    (long long) r.s2_blck, (long long) r.s2_tsize, r.count, ok ? "OK" : "*** MISMATCH ***");
    }
    std::printf("[bytes] %d tensors: %d size mismatches, %d offset problems, %d types Strata2 cannot name\n",
                total, bad_size, bad_offset, unmapped);
    EXPECT_EQ(bad_size, 0) << "a tensor's size formula disagrees with libggml";
    EXPECT_EQ(bad_offset, 0) << "the packed data section does not chain";
}

// =====================================================================================
// (a) DEQUANT PARITY against libggml, on real rows of every type the pack uses
// =====================================================================================
TEST(WeightParity, DequantMatchesGgmlOnRealRowsForEveryPackType) {
    std::map<uint32_t, const GT*> best;   // one real tensor per type, the one with the most rows
    for (const char* path : {SHARD1, SHARD2}) {
        const Shard& s = shard(path);
        ASSERT_TRUE(s.ok);
        for (const GT& t : s.ts) {
            auto it = best.find(t.type);
            if (it == best.end() || t.rows() > it->second->rows()) best[t.type] = &t;
        }
    }
    ASSERT_FALSE(best.empty());

    int failures = 0;
    for (const auto& kv : best) {
        const uint32_t type = kv.first;
        const GT& t = *kv.second;
        const char* path = (kv.second->offset < shard(SHARD1).ts.back().offset + 4096) ? SHARD1 : SHARD1;

        DType dt;
        if (!s2_dtype(type, dt)) {
            std::printf("[dequant] type %2u (%s): Strata2 has NO mapping -- cannot be read at all\n",
                        type, ggml_type_name((ggml_type) type));
            ++failures;
            continue;
        }
        const auto blob = read_tensor(path, shard(path), t);
        ASSERT_FALSE(blob.empty()) << t.name;
        const int64_t n_in = (int64_t) t.dims[0];
        const int64_t row_bytes = (int64_t) ggml_row_size((ggml_type) type, n_in);

        // first, middle, last row -- the last row is the one a wrong row_bytes destroys
        const int64_t rows = (int64_t) t.rows();
        const int64_t picks[3] = {0, rows / 2, rows - 1};
        double worst_cos = 1.0, worst_mad = 0.0, scale_ref = 0.0;
        for (int k = 0; k < 3; ++k) {
            const uint8_t* src = blob.data() + (size_t) picks[k] * (size_t) row_bytes;
            std::vector<float> a((size_t) n_in), b((size_t) n_in);
            ASSERT_TRUE(strata2::core::dequantize(dt, src, a.data(), n_in)) << t.name << ": dequantize refused";
            if (!ggml_dequant(type, src, b.data(), n_in)) continue;
            worst_cos = std::min(worst_cos, cosine(a.data(), b.data(), n_in));
            worst_mad = std::max(worst_mad, max_abs_diff(a.data(), b.data(), n_in));
            scale_ref = std::max(scale_ref, max_abs(b.data(), n_in));
        }
        const double rel = scale_ref > 0 ? worst_mad / scale_ref : 0.0;
        std::printf("[dequant] %-8s %-34s rows=%-6lld row_bytes=%-6lld  cos=%.9f  max_abs=%.3e (rel %.2e)  %s\n",
                    ggml_type_name((ggml_type) type), t.name.substr(0, 34).c_str(), (long long) rows,
                    (long long) row_bytes, worst_cos, worst_mad, rel,
                    (worst_cos >= 0.9999999 && rel < 1e-6) ? "OK" : "*** MISMATCH ***");
        if (!(worst_cos >= 0.9999999 && rel < 1e-6)) ++failures;
        EXPECT_GE(worst_cos, 0.9999999) << "type " << ggml_type_name((ggml_type) type) << " (" << t.name << ")";
        EXPECT_LT(rel, 1e-6) << "type " << ggml_type_name((ggml_type) type) << " (" << t.name << ")";
    }
    EXPECT_EQ(failures, 0);
}

// =====================================================================================
// (c) ROW BOUNDARIES: the last row of the biggest tensor of each type, on its own
// =====================================================================================
TEST(WeightParity, RowBoundariesMatchGgml) {
    std::map<uint32_t, const GT*> biggest;
    for (const GT& t : shard(SHARD1).ts) {
        auto it = biggest.find(t.type);
        if (it == biggest.end() || t.ne() > it->second->ne()) biggest[t.type] = &t;
    }
    int failures = 0;
    for (const auto& kv : biggest) {
        const uint32_t type = kv.first;
        const GT& t = *kv.second;
        DType dt;
        if (!s2_dtype(type, dt)) { ++failures; continue; }
        const auto blob = read_tensor(SHARD1, shard(SHARD1), t);
        ASSERT_FALSE(blob.empty());
        const int64_t n_in = (int64_t) t.dims[0];
        const int64_t row_bytes = (int64_t) ggml_row_size((ggml_type) type, n_in);
        const int64_t rows = (int64_t) t.rows();

        for (int64_t r : {rows - 1, (int64_t) 0}) {
            const uint8_t* src = blob.data() + (size_t) r * (size_t) row_bytes;
            // the tail 256 elements of the row, where a stride error lands
            const int64_t n_tail = std::min<int64_t>(256, n_in);
            const int64_t off = n_in - n_tail;
            const uint8_t* tail = src + (size_t) (off / strata2::core::block_elems(dt)) * (size_t) strata2::core::block_bytes(dt);
            std::vector<float> a((size_t) n_tail), b((size_t) n_tail);
            if (!strata2::core::dequantize(dt, tail, a.data(), n_tail)) { ++failures; continue; }
            if (!ggml_dequant(type, tail, b.data(), n_tail)) { ++failures; continue; }
            const double cs = cosine(a.data(), b.data(), n_tail);
            const double mad = max_abs_diff(a.data(), b.data(), n_tail);
            const bool ok = cs >= 0.9999999 && mad < 1e-6 * std::max(1e-9, max_abs(b.data(), n_tail));
            if (!ok) ++failures;
            std::printf("[row] %-8s %-32s row %-6lld tail[%lld..%lld)  cos=%.9f max_abs=%.3e %s\n",
                        ggml_type_name((ggml_type) type), t.name.substr(0, 32).c_str(), (long long) r,
                        (long long) off, (long long) n_in, cs, mad, ok ? "OK" : "*** MISMATCH ***");
            EXPECT_TRUE(ok) << t.name << " row " << r;
        }
    }
    EXPECT_EQ(failures, 0);
}

// =====================================================================================
// (d) THE CPU INTEGER DOT: what qsa_layer_forward_cpu / gdn_layer_forward_cpu use
// =====================================================================================
TEST(WeightParity, IntegerDotMatchesGgmlDequantizedDot) {
    using namespace strata2::core;
    std::map<uint32_t, const GT*> best;
    for (const GT& t : shard(SHARD1).ts) {
        auto it = best.find(t.type);
        if (it == best.end() || t.rows() > it->second->rows()) best[t.type] = &t;
    }
    int failures = 0;
    for (const auto& kv : best) {
        const uint32_t type = kv.first;
        const GT& t = *kv.second;
        DType dt;
        if (!s2_dtype(type, dt)) continue;
        const int64_t n_in = (int64_t) t.dims[0];
        if (n_in % 256 != 0) continue;                       // the dot kernels need whole Q8_K rows
        const int64_t n_out = (int64_t) t.rows();
        const auto blob = read_tensor(SHARD1, shard(SHARD1), t);
        ASSERT_FALSE(blob.empty());
        const int64_t row_bytes = (int64_t) ggml_row_size((ggml_type) type, n_in);

        auto x = probe(n_in);
        std::vector<uint8_t> q80((size_t) q8_0_buf_bytes(n_in));
        std::vector<uint8_t> q8k((size_t) q8_k_buf_bytes(n_in));
        quantize_q8_0(x.data(), q80.data(), n_in);
        quantize_q8_k(x.data(), q8k.data(), n_in);

        const int64_t take = std::min<int64_t>(n_out, 8);
        std::vector<float> ref((size_t) take), got((size_t) take);
        for (int64_t r = 0; r < take; ++r) {
            const uint8_t* src = blob.data() + (size_t) r * (size_t) row_bytes;
            std::vector<float> row((size_t) n_in);
            if (!ggml_dequant(type, src, row.data(), n_in)) { ref[(size_t) r] = 0; continue; }
            double acc = 0;
            for (int64_t j = 0; j < n_in; ++j) acc += (double) row[(size_t) j] * x[(size_t) j];
            ref[(size_t) r] = (float) acc;
            got[(size_t) r] = has_quant_dot(dt) ? gemv_row_quant(dt, src, n_in, q80.data(), q8k.data())
                                               : ref[(size_t) r];
        }
        const double cs = cosine(ref.data(), got.data(), take);
        const double rel = max_abs_diff(ref.data(), got.data(), take) / std::max(1e-30, max_abs(ref.data(), take));
        const bool ok = cs >= 0.9999;
        if (!ok) ++failures;
        std::printf("[dot] %-8s %-32s dot=%-5s rows=%lld  cos=%.8f  rel=%.2e %s\n",
                    ggml_type_name((ggml_type) type), t.name.substr(0, 32).c_str(),
                    has_quant_dot(dt) ? "int" : "f32", (long long) take, cs, rel,
                    ok ? "OK" : "*** MISMATCH ***");
        EXPECT_GE(cs, 0.9999) << t.name;
    }
    EXPECT_EQ(failures, 0);
}

// =====================================================================================
// THE QSA LAYERS: every tensor, every type, expected vs computed
// =====================================================================================
TEST(WeightParity, QsaLayerTensorInventory) {
    const Shard& s = shard(SHARD1);
    ASSERT_TRUE(s.ok);
    int n_layers = 0, bad = 0;
    for (int layer = 3; layer < 48; layer += 4) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        std::vector<const GT*> mine;
        for (const GT& t : s.ts)
            if (t.name.rfind(p, 0) == 0 && (t.name.find("attn_") != std::string::npos ||
                                            t.name.find("indexer.") != std::string::npos))
                mine.push_back(&t);
        ASSERT_FALSE(mine.empty()) << "layer " << layer;
        ++n_layers;
        std::printf("[qsa] layer %d: %zu attn/indexer tensors\n", layer, mine.size());
        for (const GT* t : mine) {
            DType dt;
            const bool mapped = s2_dtype(t->type, dt);
            const int64_t n_in = (int64_t) t->dims[0];
            const uint64_t expect = (uint64_t) ggml_row_size((ggml_type) t->type, n_in) * t->rows();
            const int64_t s2b = mapped ? strata2::core::block_elems(dt) : 0;
            const int64_t s2t = mapped ? (int64_t) strata2::core::block_bytes(dt) : 0;
            const uint64_t computed = (mapped && s2b > 0 && n_in % s2b == 0)
                                    ? (uint64_t) ((n_in / s2b) * s2t) * t->rows() : 0;
            const bool ok = expect == computed;
            if (!ok) ++bad;
            std::printf("[qsa]   %-42s type=%-2u(%-7s) dims=[%llu,%llu] expect=%-9llu computed=%-9llu %s\n",
                        t->name.c_str(), t->type, ggml_type_name((ggml_type) t->type),
                        (unsigned long long) t->dims[0], (unsigned long long) t->dims[1],
                        (unsigned long long) expect, (unsigned long long) computed,
                        ok ? "match" : "*** MISMATCH ***");
        }
    }
    std::printf("[qsa] %d QSA layers, %d size mismatches\n", n_layers, bad);
    EXPECT_EQ(n_layers, 12) << "layers 3,7,...,47 must be the QSA ones";
    EXPECT_EQ(bad, 0);
}

// =====================================================================================
// THE FFN HALF OF EVERY LAYER, QSA LAYERS INCLUDED
//
// `load_gdn_weights` is the loader BOTH layer types use for their MoE + shared-expert half: a QSA
// layer has the same `ffn_*` tensors and none of the `ssm_*` ones.  So the audit has to check that
// every tensor the FFN half reads is loaded for every layer, not just that the ones it did load are
// at the right offset.  A tensor that is silently not loaded has no wrong offset to find.
// =====================================================================================
#include "strata2/layers/qwen/qwen_gdn_cpu_ref.hpp"

TEST(WeightParity, EveryLayerFfnWeightsLoad) {
    using namespace strata2::layers::qwen;
    const Shard& s = shard(SHARD1);
    ASSERT_TRUE(s.ok);
    int missing_shexp = 0, bad_off = 0;
    for (int layer = 0; layer < 48; ++layer) {
        GdnLayerWeights w;
        std::string err;
        ASSERT_TRUE(load_gdn_weights(SHARD1, layer, w, err)) << "layer " << layer << ": " << err;
        const std::string p = "blk." + std::to_string(layer) + ".";
        auto off = [&](const char* suf) -> uint64_t {
            const GT* t = find_tensor(s, p + suf);
            return t ? t->offset : ~(uint64_t) 0;
        };
        bool ok = true;
        ok &= (w.up_exps_off   == off("ffn_up_exps.weight"));
        ok &= (w.gate_exps_off == off("ffn_gate_exps.weight"));
        ok &= (w.down_exps_off == off("ffn_down_exps.weight"));
        ok &= (w.shexp_gate_off == off("ffn_gate_shexp.weight"));
        ok &= (w.shexp_up_off   == off("ffn_up_shexp.weight"));
        ok &= (w.shexp_down_off == off("ffn_down_shexp.weight"));
        ok &= (w.shexp_loaded && w.n_ff_shexp == 640 && w.shexp_gate_inp.size() == 2560);
        if (!w.shexp_loaded) ++missing_shexp;
        if (!ok) ++bad_off;
        const bool qsa = (layer % 4) == 3;
        std::printf("[ffn] layer %-2d %s shexp_loaded=%d offs=%s gate=%2u up=%2u down=%2u n_ff=%lld\n",
                    layer, qsa ? "QSA" : "GDN", (int) w.shexp_loaded, ok ? "OK" : "*** WRONG ***",
                    w.shexp_gate_type, w.shexp_up_type, w.shexp_down_type, (long long) w.n_ff_shexp);
        EXPECT_TRUE(ok) << "layer " << layer << " FFN weights are not loaded as the GGUF says";
    }
    std::printf("[ffn] 48 layers: %d with the shared expert missing, %d with a wrong offset\n",
                missing_shexp, bad_off);
    EXPECT_EQ(missing_shexp, 0) << "the shared expert must load for QSA layers too";
    EXPECT_EQ(bad_off, 0);
}

// =====================================================================================
// EVERY TYPE THIS BUILD CLAIMS TO READ, ON SYNTHETIC BLOCKS
//
// The real-tensor test above can only cover the types THIS pack happens to use.  IQ1_M, IQ1_S,
// IQ2_S, IQ3_S, IQ3_XXS, Q4_0 and Q5_0 may appear in the next pack, and a width or a plane order
// that is wrong for them is the same class of silent misload that the Q5_K plane swap was.  ggml's
// own dequantizer is the oracle and it does not care where the bytes came from.
// =====================================================================================
TEST(WeightParity, DequantMatchesGgmlForEverySupportedType) {
    struct Case { DType dt; ggml_type gt; const char* name; };
    const Case cases[] = {
        {DType::F16,     GGML_TYPE_F16,     "F16"},
        {DType::Q4_0,    GGML_TYPE_Q4_0,    "Q4_0"},
        {DType::Q5_0,    GGML_TYPE_Q5_0,    "Q5_0"},
        {DType::Q8_0,    GGML_TYPE_Q8_0,    "Q8_0"},
        {DType::Q4_K,    GGML_TYPE_Q4_K,    "Q4_K"},
        {DType::Q5_K,    GGML_TYPE_Q5_K,    "Q5_K"},
        {DType::Q6_K,    GGML_TYPE_Q6_K,    "Q6_K"},
        {DType::Q2_0,    GGML_TYPE_Q2_0,    "Q2_0"},
        {DType::IQ1_S,   GGML_TYPE_IQ1_S,   "IQ1_S"},
        {DType::IQ1_M,   GGML_TYPE_IQ1_M,   "IQ1_M"},
        {DType::IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S"},
        {DType::IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S"},
        {DType::IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS"},
        {DType::IQ4_NL,  GGML_TYPE_IQ4_NL,  "IQ4_NL"},
        {DType::IQ4_XS,  GGML_TYPE_IQ4_XS,  "IQ4_XS"},
    };
    uint32_t seed = 20240117u;
    int failures = 0;
    for (const Case& c : cases) {
        const int64_t be = strata2::core::block_elems(c.dt);
        const int64_t nb = (int64_t) strata2::core::block_bytes(c.dt);
        EXPECT_EQ(be, ggml_blck_size(c.gt)) << c.name << ": block width disagrees with ggml";
        EXPECT_EQ(nb, (int64_t) ggml_type_size(c.gt)) << c.name << ": block size disagrees with ggml";
        const ggml_type_traits* tr = ggml_get_type_traits(c.gt);
        ASSERT_NE(tr, nullptr) << c.name;
        ASSERT_NE(tr->to_float, nullptr) << c.name;

        double worst_cos = 1.0, worst_rel = 0.0;
        int trials = 0;
        for (int trial = 0; trial < 4; ++trial) {
            std::vector<uint8_t> blk((size_t) nb);
            for (int64_t i = 0; i < nb; ++i) {
                seed = seed * 1664525u + 1013904223u;
                blk[(size_t) i] = (uint8_t) (seed >> 24);
            }
            if (trial == 1) for (int64_t i = 0; i < nb; ++i) blk[(size_t) i] = 0x00;
            if (trial == 2) for (int64_t i = 0; i < nb; ++i) blk[(size_t) i] = 0xFF;

            std::vector<float> a((size_t) be), b((size_t) be);
            ASSERT_TRUE(strata2::core::dequantize(c.dt, blk.data(), a.data(), be)) << c.name;
            tr->to_float(blk.data(), b.data(), be);
            // 0xFF random bytes can make an fp16 scale an Inf/NaN; that is not a parity question.
            bool finite = true;
            for (int64_t i = 0; i < be; ++i)
                if (!std::isfinite(a[(size_t) i]) || !std::isfinite(b[(size_t) i])) { finite = false; break; }
            if (!finite) continue;
            ++trials;
            worst_cos = std::min(worst_cos, cosine(a.data(), b.data(), be));
            const double scale = max_abs(b.data(), be);
            if (scale > 0) worst_rel = std::max(worst_rel, max_abs_diff(a.data(), b.data(), be) / scale);
        }
        const bool ok = worst_cos >= 0.9999999 && worst_rel < 1e-6;
        if (!ok) ++failures;
        std::printf("[synth] %-8s blk=%4lld B/%-3lld  %d trials  cos=%.9f  rel=%.2e  %s\n",
                    c.name, (long long) nb, (long long) be, trials, worst_cos, worst_rel,
                    ok ? "OK" : "*** MISMATCH ***");
        EXPECT_TRUE(ok) << c.name << ": Strata2's dequantize disagrees with ggml's";
    }
    EXPECT_EQ(failures, 0);
}

// =====================================================================================
// THE SHARED TABLE ITSELF: one source of truth, and it refuses what it cannot read
// =====================================================================================
TEST(WeightParity, SharedBlockTableCoversEveryGgufTypeInUse) {
    // Every type id the pack uses maps, agrees with ggml, and every id it does NOT support returns
    // 0 / false instead of a guess.
    for (uint32_t t : {0u, 1u, 2u, 6u, 8u, 12u, 13u, 14u, 18u, 19u, 20u, 21u, 22u, 23u, 29u, 30u, 42u}) {
        int64_t be = 0, bb = 0;
        ASSERT_TRUE(strata2::core::ggml_type_blocks(t, be, bb)) << "type " << t;
        EXPECT_EQ(be, ggml_blck_size((ggml_type) t)) << "type " << t;
        EXPECT_EQ(bb, (int64_t) ggml_type_size((ggml_type) t)) << "type " << t;
        EXPECT_EQ(strata2::core::ggml_type_bytes(t, (uint64_t) (be * 4)),
                  (uint64_t) (bb * 4)) << "type " << t;
    }
    // Unknown, and the reserved/removed ids, must be refusals.
    for (uint32_t t : {3u, 4u, 5u, 7u, 9u, 10u, 11u, 15u, 24u, 25u, 26u, 27u, 28u, 31u, 41u, 43u, 100u}) {
        int64_t be = 0, bb = 0;
        EXPECT_FALSE(strata2::core::ggml_type_blocks(t, be, bb)) << "type " << t << " must be refused, not guessed";
        EXPECT_EQ(strata2::core::ggml_type_bytes(t, 1024), 0u) << "type " << t;
        DType d;
        EXPECT_FALSE(strata2::core::ggml_type_dtype(t, d)) << "type " << t;
    }
    // An element count that is not a whole number of blocks is a refusal too, not a truncation.
    EXPECT_EQ(strata2::core::ggml_type_bytes(12, 200), 0u);
}

#ifdef STRATA_BRIDGE_ENABLED
// =====================================================================================
// WHAT THE BRIDGE ACTUALLY PUTS ON THE DEVICE
//
// `qsa_load_layer_dev` is the only hand-written piece of the QSA weight path: the kernels are the
// engine's.  So the question is not "is the arithmetic right" but "are these the bytes the engine
// has".  Copy every uploaded tensor back and compare it to the shard, byte for byte.
// =====================================================================================
TEST(WeightParity, BridgeUploadsExactGgufBytes) {
    const Shard& s = shard(SHARD1);
    ASSERT_TRUE(s.ok);
    struct Slot { const char* suffix; const void* dev; };
    int checked = 0, bad = 0;
    for (int layer = 3; layer < 48; layer += 4) {
        strata2::bridge::QsaLayerDevWeights w;
        std::string err;
        ASSERT_TRUE(strata2::bridge::qsa_load_layer_dev(SHARD1, layer, w, err)) << "layer " << layer << ": " << err;
        const Slot slots[] = {
            {"attn_q.weight", w.w.w_q}, {"attn_k.weight", w.w.w_k},
            {"attn_v.weight", w.w.w_v}, {"attn_output.weight", w.w.w_o},
            {"attn_q_norm.weight", w.w.q_norm}, {"attn_k_norm.weight", w.w.k_norm},
            {"indexer.q_proj.weight", w.w.idx_q_proj}, {"indexer.k_proj.weight", w.w.idx_k_proj},
            {"indexer.q_norm.weight", w.w.idx_q_norm}, {"indexer.k_norm.weight", w.w.idx_k_norm},
        };
        for (const Slot& sl : slots) {
            const GT* t = find_tensor(s, "blk." + std::to_string(layer) + "." + sl.suffix);
            ASSERT_NE(t, nullptr) << sl.suffix;
            const uint64_t nb = strata2::core::ggml_type_bytes(t->type, t->ne());
            ASSERT_EQ(nb, ggml_row_size((ggml_type) t->type, (int64_t) t->dims[0]) * t->rows());
            const auto want = read_tensor(SHARD1, s, *t);
            ASSERT_EQ(want.size(), nb);
            std::vector<uint8_t> got((size_t) nb);
            ASSERT_EQ(cudaMemcpy(got.data(), sl.dev, (size_t) nb, cudaMemcpyDeviceToHost), cudaSuccess);
            const bool same = std::memcmp(got.data(), want.data(), (size_t) nb) == 0;
            if (!same) ++bad;
            ++checked;
            if (layer == 3 || !same)
                std::printf("[upload] blk.%d.%-22s type=%-2u %8llu B  %s\n", layer, sl.suffix, t->type,
                            (unsigned long long) nb, same ? "identical" : "*** DIFFERENT ***");
        }
    }
    std::printf("[upload] %d tensors over 12 QSA layers: %d differing\n", checked, bad);
    EXPECT_EQ(bad, 0) << "the bridge does not upload the bytes the engine reads";
}

// =====================================================================================
// ONE QSA LAYER'S attn_out, COMPUTED BY HAND AT POSITION 0
//
// This does NOT use the bridge and does NOT use Strata2's integer-dot kernels.  It dequantizes the
// four projection matrices with libggml and does the arithmetic in double, following the engine's
// own qsa_layer step for step:
//
//   1. q_full = attn_q @ x                       [n_head * 2 * head_dim]
//   2. per head, the FIRST head_dim is q and the SECOND is the gate (the engine's 2-D copy)
//   3. k = attn_k @ x, v = attn_v @ x            [n_head_kv * head_dim]
//   4. RMS-norm each k head with k_norm, eps 1e-6, and NOTHING is done to v
//   5. RoPE at position 0 is the identity (`native_rope_apply`, n_rot 64, base 1e7)
//   6. one cached cell, softmax over one cell = 1, so attn = the stored V
//      (the engine stores V as int8 in 64-element groups; both images are reported)
//   7. gate: attn[h][j] *= sigmoid(q_full[h][2*head_dim + j])   -- `native_qsa_gate_apply`
//   8. out = attn_output @ attn_flat
//
// The Q8_1 MMVQ the bridge uses and the Q8_K integer dot the CPU reference uses both quantize the
// ACTIVATION to 8 bits, so both may differ from this by ~1e-3 relative and no more.  A larger
// disagreement is not precision, it is a different number.
// =====================================================================================
namespace {

struct HandMat {
    int64_t rows = 0, cols = 0;
    std::vector<float> w;   // row-major [rows][cols]
    bool load(const Shard& s, const GT& t, std::string& err) {
        const int64_t n_in = (int64_t) t.dims[0];
        rows = (int64_t) t.rows();
        cols = n_in;
        const auto blob = read_tensor(SHARD1, s, t);
        if (blob.empty()) { err = t.name + ": short read"; return false; }
        const int64_t rb = (int64_t) ggml_row_size((ggml_type) t.type, n_in);
        w.resize((size_t) (rows * cols));
        for (int64_t r = 0; r < rows; ++r)
            if (!ggml_dequant(t.type, blob.data() + (size_t) r * (size_t) rb, w.data() + (size_t) r * (size_t) cols, cols)) {
                err = t.name + ": ggml has no dequantizer"; return false;
            }
        return true;
    }
    void gemv(const float* x, float* y) const {
        for (int64_t r = 0; r < rows; ++r) {
            const float* row = w.data() + (size_t) r * (size_t) cols;
            double acc = 0;
            for (int64_t j = 0; j < cols; ++j) acc += (double) row[j] * x[j];
            y[r] = (float) acc;
        }
    }
};

}  // namespace

TEST(WeightParity, BridgeQsaHandComputedReference) {
    const Shard& s = shard(SHARD1);
    ASSERT_TRUE(s.ok);
    const int layer = 3;
    const std::string p = "blk." + std::to_string(layer) + ".";
    const int64_t n = 2560, nq = 24, nk = 2, d = 256, nd = (int64_t) d;
    auto get = [&](const char* suf) -> const GT* {
        const GT* t = find_tensor(s, p + suf);
        EXPECT_NE(t, nullptr) << suf;
        return t;
    };
    std::string err;
    HandMat Wq, Wk, Wv, Wo;
    ASSERT_TRUE(Wq.load(s, *get("attn_q.weight"), err)) << err;
    ASSERT_TRUE(Wk.load(s, *get("attn_k.weight"), err)) << err;
    ASSERT_TRUE(Wv.load(s, *get("attn_v.weight"), err)) << err;
    ASSERT_TRUE(Wo.load(s, *get("attn_output.weight"), err)) << err;
    ASSERT_EQ(Wq.rows, nq * 2 * d);
    ASSERT_EQ(Wo.cols, nq * d);

    std::vector<float> qn((size_t) d), kn((size_t) d);
    {
        const GT* tq = get("attn_q_norm.weight");
        const GT* tk = get("attn_k_norm.weight");
        ASSERT_NE(tq, nullptr); ASSERT_NE(tk, nullptr);
        ASSERT_EQ(tq->type, 0u); ASSERT_EQ(tk->type, 0u);
        const auto bq = read_tensor(SHARD1, s, *tq);
        const auto bk = read_tensor(SHARD1, s, *tk);
        std::memcpy(qn.data(), bq.data(), (size_t) d * 4);
        std::memcpy(kn.data(), bk.data(), (size_t) d * 4);
    }

    // The activation the 48-layer pipeline feeds layer 3 (else a fixed probe).
    std::vector<float> x((size_t) n);
    {
        std::ifstream f("/tmp/s2_l3_mixed_a.f32", std::ios::binary);
        bool ok = false;
        if (f) { f.read((char*) x.data(), (std::streamsize) (n * 4)); ok = (size_t) f.gcount() == (size_t) (n * 4); }
        if (!ok) x = probe(n);
    }

    // ---- the hand computation
    std::vector<float> q_full((size_t) (nq * 2 * d)), kp((size_t) (nk * d)), vp((size_t) (nk * d));
    Wq.gemv(x.data(), q_full.data());
    Wk.gemv(x.data(), kp.data());
    Wv.gemv(x.data(), vp.data());

    // k norm per head, exactly `native_qsa_rms_norm_weighted` (eps 1e-6, gamma shared per column)
    for (int64_t h = 0; h < nk; ++h) {
        double ss = 0;
        for (int64_t j = 0; j < d; ++j) ss += (double) kp[(size_t) (h * d + j)] * kp[(size_t) (h * d + j)];
        const float sc = (float) (1.0 / std::sqrt(ss / (double) d + 1e-6));
        for (int64_t j = 0; j < d; ++j) kp[(size_t) (h * d + j)] = sc * kp[(size_t) (h * d + j)] * kn[(size_t) j];
    }

    // The int8 KV image: per 64-element group, d = amax/127 (the engine's kv_q8 layout carries
    // head_dim/64 scales per head), q = round(v/d), and the cell dequantizes back to q*d.
    std::vector<float> v8 = vp;
    for (int64_t h = 0; h < nk; ++h)
        for (int64_t g0 = 0; g0 < d; g0 += 64) {
            float amax = 0;
            for (int64_t j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(vp[(size_t) (h * d + g0 + j)]));
            const float dd = amax / 127.0f;
            for (int64_t j = 0; j < 64; ++j) {
                const float vv = dd > 0 ? std::round(vp[(size_t) (h * d + g0 + j)] / dd) : 0.0f;
                v8[(size_t) (h * d + g0 + j)] = vv * dd;
            }
        }

    // gate + flatten, for each V image
    auto gated = [&](const std::vector<float>& vimg) {
        std::vector<float> g((size_t) (nq * d));
        for (int64_t h = 0; h < nq; ++h) {
            const int64_t kv = h / (nq / nk);
            for (int64_t j = 0; j < d; ++j) {
                const double gg = (double) q_full[(size_t) (h * 2 * d + d + j)];
                const double sig = 1.0 / (1.0 + std::exp(-gg));
                g[(size_t) (h * d + j)] = (float) ((double) vimg[(size_t) (kv * d + j)] * sig);
            }
        }
        return g;
    };
    const std::vector<float> gated_f32 = gated(vp);
    const std::vector<float> gated_int8 = gated(v8);
    std::vector<float> hand_out((size_t) n), hand_out_int8((size_t) n);
    Wo.gemv(gated_f32.data(), hand_out.data());
    Wo.gemv(gated_int8.data(), hand_out_int8.data());
    std::printf("[hand] |x|=%.6f |q_full|=%.6f |k|=%.6f |v|=%.6f |out|=%.6f\n",
                l2d(x), l2d(q_full), l2d(kp), l2d(vp), l2d(hand_out));

    // ---- the CPU reference, and a faithful replica of it that also exposes its gated vector
    strata2::layers::qwen::QsaLayerWeights qw;
    ASSERT_TRUE(strata2::layers::qwen::load_qsa_weights(SHARD1, layer, qw, err)) << err;
    std::vector<float> out_cpu((size_t) n);
    ASSERT_TRUE(strata2::layers::qwen::qsa_layer_forward_cpu(qw, x.data(), out_cpu.data(), 0, err)) << err;

    auto replica_gemv = [&](const GT* t, int64_t n_out, int64_t n_in, const float* xin, float* y) {
        using namespace strata2::core;
        DType dt;
        ASSERT_TRUE(ggml_type_dtype(t->type, dt));
        const auto blob = read_tensor(SHARD1, s, *t);
        ASSERT_FALSE(blob.empty());
        const int64_t rb = (int64_t) ggml_row_size((ggml_type) t->type, n_in);
        std::vector<uint8_t> q80((size_t) q8_0_buf_bytes(n_in)), q8k((size_t) q8_k_buf_bytes(n_in));
        quantize_q8_0(xin, q80.data(), n_in);
        quantize_q8_k(xin, q8k.data(), n_in);
        for (int64_t r = 0; r < n_out; ++r)
            y[r] = has_quant_dot(dt) ? gemv_row_quant(dt, blob.data() + (size_t) r * (size_t) rb, n_in, q80.data(), q8k.data())
                                     : 0.0f;
    };
    std::vector<float> r_q((size_t) (nq * 2 * d)), r_k((size_t) (nk * d)), r_v((size_t) (nk * d));
    replica_gemv(get("attn_q.weight"), nq * 2 * d, n, x.data(), r_q.data());
    replica_gemv(get("attn_k.weight"), nk * d, n, x.data(), r_k.data());
    replica_gemv(get("attn_v.weight"), nk * d, n, x.data(), r_v.data());
    std::vector<float> r_gated((size_t) (nq * d));
    for (int64_t h = 0; h < nq; ++h) {
        const int64_t kv = h / (nq / nk);
        for (int64_t j = 0; j < d; ++j) {
            const double gg = (double) r_q[(size_t) (h * 2 * d + d + j)];
            r_gated[(size_t) (h * d + j)] = (float) ((double) r_v[(size_t) (kv * d + j)] / (1.0 + std::exp(-gg)));
        }
    }
    std::vector<float> r_out((size_t) n);
    replica_gemv(get("attn_output.weight"), n, nq * d, r_gated.data(), r_out.data());

    const double cs_replica_cpu = cosine(r_out.data(), out_cpu.data(), n);
    std::printf("[hand] replica of the CPU reference vs the CPU reference: cos=%.9f (must be 1)\n", cs_replica_cpu);
    EXPECT_GE(cs_replica_cpu, 0.999999) << "the replica is not the CPU reference's arithmetic";

    // ---- the bridge
    strata2::bridge::QsaDevState st;
    ASSERT_TRUE(strata2::bridge::qsa_dev_alloc(st, 4096, err)) << err;
    strata2::bridge::QsaLayerDevWeights bw;
    ASSERT_TRUE(strata2::bridge::qsa_load_layer_dev(SHARD1, layer, bw, err)) << err;
    cudaStream_t cs; ASSERT_EQ(cudaStreamCreate(&cs), cudaSuccess);
    float* d_x = nullptr; float* d_out = nullptr; float* d_gated = nullptr;
    cudaMalloc(&d_x, (size_t) n * 4);
    cudaMalloc(&d_out, (size_t) n * 4);
    cudaMalloc(&d_gated, (size_t) (nq * d) * 4);
    cudaMemcpy(d_x, x.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
    ASSERT_TRUE(strata2::bridge::qsa_layer_half_gpu(bw.w, st, d_x, d_out, 0, 0, cs, err,
                                                    nullptr, d_gated, nullptr, nullptr)) << err;
    cudaStreamSynchronize(cs);
    std::vector<float> out_br((size_t) n), gated_br((size_t) (nq * d));
    cudaMemcpy(out_br.data(), d_out, (size_t) n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gated_br.data(), d_gated, (size_t) (nq * d) * 4, cudaMemcpyDeviceToHost);

    const double c_hand_br   = cosine(hand_out.data(), out_br.data(), n);
    const double c_hand_cpu  = cosine(hand_out.data(), out_cpu.data(), n);
    const double c_br_cpu    = cosine(out_br.data(), out_cpu.data(), n);
    const double c_h8_br     = cosine(hand_out_int8.data(), out_br.data(), n);
    const double m_hand_br   = max_abs_diff(hand_out.data(), out_br.data(), n) / max_abs(hand_out.data(), n);
    const double m_hand_cpu  = max_abs_diff(hand_out.data(), out_cpu.data(), n) / max_abs(hand_out.data(), n);
    std::printf("[hand] out:      cos(hand,bridge)=%.8f  cos(hand,cpu)=%.8f  cos(bridge,cpu)=%.8f\n",
                c_hand_br, c_hand_cpu, c_br_cpu);
    std::printf("[hand] out:      relative max_abs  hand vs bridge = %.3e,  hand vs cpu = %.3e\n",
                m_hand_br, m_hand_cpu);
    std::printf("[hand] int8-V image vs bridge: cos=%.8f\n", c_h8_br);

    // per head, the GATED attention vector: where a disagreement would have to live
    std::printf("[hand] per-head gated cos:  head : hand-vs-bridge / hand-vs-cpu-replica\n");
    double worst_b = 1, worst_c = 1;
    for (int64_t h = 0; h < nq; ++h) {
        const float* hh = gated_f32.data() + h * d;
        const float* bb = gated_br.data() + h * d;
        const float* cc = r_gated.data() + h * d;
        const double cb = cosine(hh, bb, d), ccc = cosine(hh, cc, d);
        worst_b = std::min(worst_b, cb);
        worst_c = std::min(worst_c, ccc);
        std::printf("[hand]   %2lld : %.8f / %.8f\n", (long long) h, cb, ccc);
    }
    std::printf("[hand] worst head: hand-vs-bridge=%.8f  hand-vs-cpu-replica=%.8f\n", worst_b, worst_c);

    // The hand computation is fp64 over ggml-dequantized weights; the bridge is Q8_1 MMVQ and the
    // CPU reference is a Q8_K integer dot.  Both only quantize the ACTIVATION to 8 bits, so both
    // have to land within a fraction of a percent of the hand result.  Measured: bridge 0.99999x,
    // CPU reference 0.9999x -- see the report; the floor is the structural guard.
    EXPECT_GE(c_hand_br, 0.9995) << "the engine-kernel QSA half does not match an independent fp64 computation";
    EXPECT_GE(c_hand_cpu, 0.9995) << "the CPU reference does not match an independent fp64 computation";

    cudaFree(d_x); cudaFree(d_out); cudaFree(d_gated); cudaStreamDestroy(cs);
    strata2::bridge::qsa_dev_free(st);
}
#endif  // STRATA_BRIDGE_ENABLED

#ifdef STRATA_BRIDGE_ENABLED
// =====================================================================================
// THE RIGHT KERNEL FOR THE RIGHT WEIGHT
//
// Every expert layer is a (gate/up type, down type) pair, and the engine's grouped expert kernel only covers
// some pairs.  A pair it does not cover falls back to two separate GEMVs plus a host-side SwiGLU, which is a
// DIFFERENT numeric path for the same weights: the activation is quantized at a different point.  That is not a
// wrong answer, but it is not the engine's answer either, so the audit has to say which layers take which.
// =====================================================================================
TEST(WeightParity, EveryExpertPairHasTheEngineGroupedKernel) {
    const Shard& s = shard(SHARD1);
    ASSERT_TRUE(s.ok);
    int fallback = 0;
    for (int layer = 0; layer < 48; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const GT* g = find_tensor(s, p + "ffn_gate_exps.weight");
        const GT* d = find_tensor(s, p + "ffn_down_exps.weight");
        ASSERT_NE(g, nullptr);
        ASSERT_NE(d, nullptr);
        const bool native = strata2::bridge::expert_gemv_supported((int) g->type, (int) d->type, 2560, 640);
        if (!native) ++fallback;
        std::printf("[expert] layer %-2d gate/up=%2u(%s) down=%2u(%s) grouped=%s\n", layer, g->type,
                    ggml_type_name((ggml_type) g->type), d->type, ggml_type_name((ggml_type) d->type),
                    native ? "yes" : "*** fallback ***");
        EXPECT_TRUE(native) << "layer " << layer << ": the engine has no grouped kernel for this pair";
    }
    std::printf("[expert] 48 layers: %d on the engine's grouped kernel, %d on the fallback\n", 48 - fallback, fallback);
    EXPECT_EQ(fallback, 0);
}
#endif
