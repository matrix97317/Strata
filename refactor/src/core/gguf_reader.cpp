// src/core/gguf_reader.cpp - 完整 GGUF metadata reader
#include "strata2/core/geometry.hpp"
#include <fstream>
#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace strata2::core {

enum class GGUFType : uint32_t {
    UINT8=0, INT8=1, UINT16=2, INT16=3, UINT32=4, INT32=5,
    FLOAT32=6, BOOL=7, STRING=8, ARRAY=9, UINT64=10, INT64=11, FLOAT64=12,
};

struct GGUFValue {
    GGUFType type;
    union { uint64_t u64; int64_t i64; double f64; bool b; };
    std::string str;
};

static bool read_string(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!f.read(reinterpret_cast<char*>(&len), 8)) return false;
    if (len > (1ull << 24)) return false;
    out.resize((size_t)len);
    if (len > 0 && !f.read(&out[0], (std::streamsize)len)) return false;
    return true;
}

static bool read_value(std::ifstream& f, GGUFValue& val) {
    uint32_t type_u32 = 0;
    if (!f.read(reinterpret_cast<char*>(&type_u32), 4)) return false;
    val.type = static_cast<GGUFType>(type_u32);

    switch (val.type) {
        case GGUFType::UINT8: {
            uint8_t tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 1)) return false;
            val.u64 = tmp; return true;
        }
        case GGUFType::INT8: {
            int8_t tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 1)) return false;
            val.i64 = tmp; return true;
        }
        case GGUFType::UINT16: {
            uint16_t tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 2)) return false;
            val.u64 = tmp; return true;
        }
        case GGUFType::INT16: {
            int16_t tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 2)) return false;
            val.i64 = tmp; return true;
        }
        case GGUFType::UINT32: {
            uint32_t tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 4)) return false;
            val.u64 = tmp; return true;
        }
        case GGUFType::INT32: {
            int32_t tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 4)) return false;
            val.i64 = tmp; return true;
        }
        case GGUFType::FLOAT32: {
            float tmp;
            if (!f.read(reinterpret_cast<char*>(&tmp), 4)) return false;
            val.f64 = tmp; return true;
        }
        case GGUFType::UINT64:
            return f.read(reinterpret_cast<char*>(&val.u64), 8).good();
        case GGUFType::INT64:
            return f.read(reinterpret_cast<char*>(&val.i64), 8).good();
        case GGUFType::FLOAT64:
            return f.read(reinterpret_cast<char*>(&val.f64), 8).good();
        case GGUFType::STRING:
            return read_string(f, val.str);
        case GGUFType::BOOL: {
            uint8_t b;
            if (!f.read(reinterpret_cast<char*>(&b), 1)) return false;
            val.b = (b != 0); return true;
        }
        case GGUFType::ARRAY: {
            uint32_t arr_type; uint64_t arr_len;
            if (!f.read(reinterpret_cast<char*>(&arr_type), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&arr_len), 8)) return false;

            size_t elem_size = 0;
            auto at = static_cast<GGUFType>(arr_type);
            if (at == GGUFType::UINT8 || at == GGUFType::INT8 || at == GGUFType::BOOL)
                elem_size = 1;
            else if (at == GGUFType::UINT16 || at == GGUFType::INT16)
                elem_size = 2;
            else if (at == GGUFType::UINT32 || at == GGUFType::INT32 || at == GGUFType::FLOAT32)
                elem_size = 4;
            else if (at == GGUFType::UINT64 || at == GGUFType::INT64 || at == GGUFType::FLOAT64)
                elem_size = 8;
            else if (at == GGUFType::STRING) {
                for (uint64_t i = 0; i < arr_len; ++i) {
                    uint64_t str_len;
                    if (!f.read(reinterpret_cast<char*>(&str_len), 8)) return false;
                    f.seekg((std::streamoff)str_len, std::ios::cur);
                }
                return f.good();
            } else {
                return false;
            }
            f.seekg((std::streamoff)(elem_size * arr_len), std::ios::cur);
            return f.good();
        }
        default: return false;
    }
}

bool read_geometry_from_gguf(const std::string& path, ModelGeometry& g, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }

    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        err = path + " is not a GGUF file"; return false;
    }

    uint32_t version = 0;
    f.read(reinterpret_cast<char*>(&version), 4);
    if (version < 2 || version > 3) {
        err = "unsupported GGUF version " + std::to_string(version);
        return false;
    }

    uint64_t tensor_count = 0, kv_count = 0;
    f.read(reinterpret_cast<char*>(&tensor_count), 8);
    f.read(reinterpret_cast<char*>(&kv_count), 8);

    std::unordered_map<std::string, GGUFValue> meta;
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!read_string(f, key)) {
            err = "failed to read metadata key " + std::to_string(i);
            return false;
        }
        GGUFValue val;
        if (!read_value(f, val)) {
            err = "failed to read metadata value for " + key;
            return false;
        }
        meta[key] = val;
    }

    auto get_i64 = [&](const char* key, int64_t def) -> int64_t {
        std::string full_key = std::string("qwen4exp.") + key;
        auto it = meta.find(full_key);
        if (it != meta.end() && (it->second.type == GGUFType::UINT64 ||
                                 it->second.type == GGUFType::INT64 ||
                                 it->second.type == GGUFType::UINT32 ||
                                 it->second.type == GGUFType::INT32 ||
                                 it->second.type == GGUFType::UINT16 ||
                                 it->second.type == GGUFType::INT16 ||
                                 it->second.type == GGUFType::UINT8 ||
                                 it->second.type == GGUFType::INT8)) {
            return it->second.i64;
        }
        return def;
    };

    g.n_embd = get_i64("embedding_length", g.n_embd);
    g.n_layers = get_i64("block_count", g.n_layers);
    g.n_vocab = get_i64("vocab_size", g.n_vocab);
    g.n_expert = get_i64("expert_count", g.n_expert);
    g.n_expert_used = get_i64("expert_used_count", g.n_expert_used);
    g.n_ff = get_i64("feed_forward_length", g.n_ff);
    g.n_head = get_i64("attention.head_count", g.n_head);
    g.n_head_kv = get_i64("attention.head_count_kv", g.n_head_kv);
    g.head_dim = get_i64("attention.head_dim", g.head_dim);
    g.n_rot = get_i64("rope.dimension_count", g.n_rot);
    g.ssm_state_size = get_i64("ssm.state_size", g.ssm_state_size);
    g.ssm_k_heads = get_i64("ssm.k_heads", g.ssm_k_heads);
    g.ssm_v_heads = get_i64("ssm.v_heads", g.ssm_v_heads);
    g.ssm_d_conv = get_i64("ssm.d_conv", g.ssm_d_conv);

    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads
                        + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;

    g.qsa_interval = get_i64("attention.qsa_interval", g.qsa_interval);
    g.hc = get_i64("hc", g.hc);
    g.hc_lr = get_i64("hc_lr", g.hc_lr);
    g.idx_q_heads = get_i64("indexer.q_heads", g.idx_q_heads);
    g.idx_key_dim = get_i64("indexer.key_dim", g.idx_key_dim);
    g.idx_top_k = get_i64("indexer.top_k", g.idx_top_k);

    return g.validate(err);
}

} // namespace strata2::core
