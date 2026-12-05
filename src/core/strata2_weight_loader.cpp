// src/core/weight_loader.cpp - GGUF 权重加载到 ITensorStorage
#include "strata2/core/model_runner.hpp"
#include "strata2/core/tensor_storage.hpp"
#include <fstream>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

namespace strata2::core {

// GGUF tensor info 结构
struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims;
    uint64_t dims[4];       // ne[0], ne[1], ne[2], ne[3]
    uint32_t type;          // ggml_type
    uint64_t offset;        // tensor data 在文件中的偏移
    uint64_t size_bytes;    // tensor data 大小
};

// 从 GGUF 读取 string
static bool read_gguf_string(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!f.read(reinterpret_cast<char*>(&len), 8)) return false;
    if (len > (1ull << 24)) return false;
    out.resize((size_t)len);
    if (len > 0 && !f.read(&out[0], (std::streamsize)len)) return false;
    return true;
}

// 跳过 metadata value（已在 gguf_reader.cpp 中实现，这里简化版）
static bool skip_gguf_value(std::ifstream& f) {
    uint32_t type_u32;
    if (!f.read(reinterpret_cast<char*>(&type_u32), 4)) return false;

    // 简化：只处理常见类型，跳过复杂类型
    switch (type_u32) {
        case 0: case 1: f.seekg(1, std::ios::cur); return true;  // UINT8/INT8
        case 2: case 3: f.seekg(2, std::ios::cur); return true;  // UINT16/INT16
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;  // UINT32/INT32/FLOAT32
        case 7: f.seekg(1, std::ios::cur); return true;  // BOOL
        case 8: {  // STRING
            std::string dummy;
            return read_gguf_string(f, dummy);
        }
        case 9: {  // ARRAY - 跳过
            uint32_t arr_type; uint64_t arr_len;
            if (!f.read(reinterpret_cast<char*>(&arr_type), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&arr_len), 8)) return false;
            // 简化：假设是 INT32 数组，跳过
            if (arr_type == 8) {  // STRING array
                for (uint64_t i = 0; i < arr_len; ++i) {
                    std::string s;
                    if (!read_gguf_string(f, s)) return false;
                }
            } else {
                size_t elem_sz = (arr_type <= 3) ? (1 << (arr_type/2)) : 4;
                f.seekg((std::streamoff)(elem_sz * arr_len), std::ios::cur);
            }
            return true;
        }
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;  // UINT64/INT64/FLOAT64
        default: return false;
    }
}

// 解析 GGUF header 并返回 tensor info list
static bool parse_gguf_tensors(const std::string& path,
                                std::vector<GGUFTensorInfo>& tensors,
                                uint64_t& alignment,
                                std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }

    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        err = "not a GGUF file"; return false;
    }

    uint32_t version;
    f.read(reinterpret_cast<char*>(&version), 4);
    if (version != 3) {
        err = "only GGUF v3 supported"; return false;
    }

    uint64_t tensor_count, kv_count;
    f.read(reinterpret_cast<char*>(&tensor_count), 8);
    f.read(reinterpret_cast<char*>(&kv_count), 8);

    // 跳过 metadata KV pairs
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!read_gguf_string(f, key)) {
            err = "failed to read metadata key"; return false;
        }
        if (!skip_gguf_value(f)) {
            err = "failed to skip metadata value for " + key; return false;
        }
    }

    // 读取 tensor info
    tensors.resize((size_t)tensor_count);
    for (size_t i = 0; i < (size_t)tensor_count; ++i) {
        auto& ti = tensors[i];
        if (!read_gguf_string(f, ti.name)) {
            err = "failed to read tensor name"; return false;
        }
        f.read(reinterpret_cast<char*>(&ti.n_dims), 4);
        if (ti.n_dims > 4) {
            err = "tensor " + ti.name + " has >4 dims"; return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            f.read(reinterpret_cast<char*>(&ti.dims[d]), 8);
        }
        f.read(reinterpret_cast<char*>(&ti.type), 4);
        f.read(reinterpret_cast<char*>(&ti.offset), 8);

        // 计算 size（简化：假设都是 FP16，每个元素 2 字节）
        uint64_t elems = 1;
        for (uint32_t d = 0; d < ti.n_dims; ++d) elems *= ti.dims[d];
        ti.size_bytes = elems * 2;  // 简化
    }

    // alignment（GGUF v3 默认 32）
    alignment = 32;
    return true;
}

// 加载权重到 storage
bool load_weights_from_gguf(const std::string& gguf_path,
                            ITensorStorage* storage,
                            const ModelGeometry& geom,
                            std::string& err) {
    std::vector<GGUFTensorInfo> tensors;
    uint64_t alignment = 32;
    if (!parse_gguf_tensors(gguf_path, tensors, alignment, err)) {
        return false;
    }

    // 计算 data section 的起始位置
    std::ifstream f(gguf_path, std::ios::binary);
    f.seekg(0, std::ios::end);
    uint64_t file_size = (uint64_t)f.tellg();
    f.close();

    // 简化：先只加载 embedding 和 output 权重作为验证
    // 完整实现需要遍历所有 tensors，根据名称决定加载到哪里

    for (auto& ti : tensors) {
        // 示例：加载 token_embd.weight
        if (ti.name == "token_embd.weight") {
            TensorDescriptor desc;
            desc.name = ti.name;
            desc.bytes = ti.size_bytes;
            desc.preferred_loc = TensorLocation::VRAM;
            desc.min_loc = TensorLocation::PagedRAM;

            auto handle = storage->allocate(desc);
            if (!handle.ptr) {
                err = "failed to allocate storage for " + ti.name;
                return false;
            }

            // 读取数据（简化：跳过实际读取，只验证流程）
            // 实际实现：f.seekg(data_offset + ti.offset); f.read(...)
        }
    }

    return true;
}

} // namespace strata2::core
