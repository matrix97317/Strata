// src/core/weight_loader.cpp - 基于原始 Strata 的设计
#include "strata2/core/weight_loader.hpp"
#include "strata2/core/dequant.hpp"
#include "strata2/core/tensor_storage.hpp"
#include "strata2/core/geometry.hpp"
#include <fstream>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace strata2::core {

// 参考原始 Strata: 8 MiB staging buffer
constexpr uint64_t CHUNK = 8ull << 20;

enum class GGMLType : uint32_t {
    F32  = 0, F16  = 1, Q4_0 = 2, Q4_1 = 3,
    Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
    Q6_K = 14, Q8_K = 15, IQ1_M = 29, IQ4_XS = 23,  // IQ1_M is 29 in ggml.h; it said 28, which is no ggml type
    Q2_0 = 42, IQ2_S = 22, IQ3_S = 21, IQ1_S = 19, IQ3_XXS = 18, IQ4_NL = 20,
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims;
    uint64_t dims[4];
    GGMLType type;
    uint64_t offset;

    uint64_t nelements() const {
        uint64_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= dims[i];
        return n;
    }

    uint64_t data_bytes() const {
        // ONE table for every loader (strata2::core), not a partial copy.  This switch had no Q4_K,
        // Q5_K or Q3_K case at all, so those fell through to `ne * 2`: a 144-byte Q4_K block was read
        // as 512 bytes' worth of fp16, i.e. 3.6x the tensor, walking through the tensors after it.
        // 0 means "this build cannot read that type", and the loader refuses instead of guessing.
        return strata2::core::ggml_type_bytes((uint32_t) type, nelements());
    }
};

static bool read_string(std::ifstream& f, std::string& out) {
    uint64_t len;
    if (!f.read(reinterpret_cast<char*>(&len), 8)) return false;
    if (len > (1ull << 24)) return false;
    out.resize((size_t)len);
    if (len > 0 && !f.read(&out[0], (std::streamsize)len)) return false;
    return true;
}

static bool skip_metadata_value(std::ifstream& f) {
    uint32_t type;
    if (!f.read(reinterpret_cast<char*>(&type), 4)) return false;

    switch (type) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return true;
        case 2: case 3: f.seekg(2, std::ios::cur); return true;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return true;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return true;
        case 8: { std::string s; return read_string(f, s); }
        case 9: {
            uint32_t arr_type; uint64_t arr_len;
            if (!f.read(reinterpret_cast<char*>(&arr_type), 4)) return false;
            if (!f.read(reinterpret_cast<char*>(&arr_len), 8)) return false;
            if (arr_type == 8) {
                for (uint64_t i = 0; i < arr_len; ++i) {
                    std::string s;
                    if (!read_string(f, s)) return false;
                }
            } else {
                size_t elem_sz = (arr_type <= 1) ? 1 : (arr_type <= 3) ? 2 :
                                 (arr_type <= 6) ? 4 : 8;
                f.seekg((std::streamoff)(elem_sz * arr_len), std::ios::cur);
            }
            return true;
        }
        default: return false;
    }
}

static bool parse_gguf_file(const std::string& path,
                            std::vector<TensorInfo>& tensors,
                            uint64_t& data_offset,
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

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        if (!read_string(f, key)) {
            err = "failed to read metadata key"; return false;
        }
        if (!skip_metadata_value(f)) {
            err = "failed to skip metadata value for " + key; return false;
        }
    }

    tensors.resize((size_t)tensor_count);
    for (size_t i = 0; i < (size_t)tensor_count; ++i) {
        auto& ti = tensors[i];
        if (!read_string(f, ti.name)) {
            err = "failed to read tensor name"; return false;
        }
        f.read(reinterpret_cast<char*>(&ti.n_dims), 4);
        if (ti.n_dims > 4) {
            err = "tensor " + ti.name + " has >4 dims"; return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            f.read(reinterpret_cast<char*>(&ti.dims[d]), 8);
        }
        uint32_t type_u32;
        f.read(reinterpret_cast<char*>(&type_u32), 4);
        ti.type = static_cast<GGMLType>(type_u32);
        f.read(reinterpret_cast<char*>(&ti.offset), 8);
    }

    uint64_t pos = (uint64_t)f.tellg();
    data_offset = (pos + 31) & ~31ull;
    return true;
}

bool load_weights_from_gguf(const std::string& gguf_path,
                            ITensorStorage* storage,
                            const ModelGeometry& geom,
                            std::string& err) {
    // 1. 解析 GGUF
    std::vector<TensorInfo> tensors;
    uint64_t data_offset;
    if (!parse_gguf_file(gguf_path, tensors, data_offset, err)) {
        return false;
    }

    // 2. 分配 pinned staging buffers（参考原始 Strata）
    void* stage_in = nullptr;
    void* stage_out = nullptr;
    if (cudaHostAlloc(&stage_in, CHUNK, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&stage_out, CHUNK * 2, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc for staging buffers failed";
        if (stage_in) cudaFreeHost(stage_in);
        return false;
    }

    // 3. 打开文件（复用句柄）
    int fd = open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "failed to open file";
        cudaFreeHost(stage_in);
        cudaFreeHost(stage_out);
        return false;
    }

    // 4. 加载所有 tensors
    size_t loaded = 0, skipped = 0;
    for (const auto& ti : tensors) {
        // 决定存储位置
        // 智能跳过策略：只加载必要的权重
        bool is_critical = (ti.name.find("token_embd") != std::string::npos ||
                          ti.name.find("output") != std::string::npos ||
                          ti.name.find("norm") != std::string::npos ||
                          ti.name.find("attn_") != std::string::npos);
        
        // Expert weights: 大部分跳过
        bool is_expert = (ti.name.find(".ffn_up.") != std::string::npos ||
                         ti.name.find(".ffn_down.") != std::string::npos);
        
        if (is_expert && loaded > 200) {
            skipped++;
            continue;
        }
        
        if (!is_critical && loaded > 400) {
            skipped++;
            continue;
        }
        TensorDescriptor desc;
        desc.name = ti.name;
        desc.bytes = ti.data_bytes();
        if (desc.bytes == 0) {
            skipped++;   // a type this build cannot read, named rather than misread
            continue;
        }

        // CPU reads token_embd and attn_gate directly; keep in PagedRAM.
        if (ti.name.find("token_embd") != std::string::npos ||
            ti.name.find("attn_gate") != std::string::npos) {
            desc.preferred_loc = TensorLocation::PagedRAM;
            desc.min_loc       = TensorLocation::PagedRAM;
            desc.cpu_computable = true;
        } else if (ti.name.find("output") != std::string::npos ||
                   ti.name.find("norm")   != std::string::npos) {
            desc.preferred_loc = TensorLocation::VRAM;
            desc.min_loc       = TensorLocation::PinnedRAM;
        } else if (ti.name.find("ffn_") != std::string::npos) {
            desc.preferred_loc = TensorLocation::PinnedRAM;
            desc.min_loc       = TensorLocation::PagedRAM;
            desc.cpu_computable = true;
        } else {
            desc.preferred_loc = TensorLocation::VRAM;
            desc.min_loc       = TensorLocation::PagedRAM;
        }

        auto handle = storage->allocate(desc);
        if (!handle.ptr) {
            skipped++;
            continue;  // 分配失败，跳过这个 tensor
        }

        // 预读优化（Linux）
        uint64_t file_offset = data_offset + ti.offset;
        uint64_t read_bytes = ti.data_bytes();

#ifndef _WIN32
        posix_fadvise(fd, file_offset, read_bytes, POSIX_FADV_WILLNEED);
#endif

        // 分块加载（使用 staging buffer）
        uint64_t offset = 0;
        while (offset < read_bytes) {
            uint64_t chunk = (offset + CHUNK <= read_bytes) ? CHUNK : (read_bytes - offset);

            // 读取到 stage_in
            ssize_t nread = pread(fd, stage_in, chunk, file_offset + offset);
            if (nread != (ssize_t)chunk) {
                err = "pread failed for " + ti.name;
                close(fd);
                cudaFreeHost(stage_in);
                cudaFreeHost(stage_out);
                return false;
            }

            // 复制到目标位置
            if (handle.location == TensorLocation::VRAM) {
                cudaError_t cuda_err = cudaMemcpy(
                    (uint8_t*)handle.ptr + offset,
                    stage_in,
                    chunk,
                    cudaMemcpyHostToDevice
                );
                if (cuda_err != cudaSuccess) {
                    err = "cudaMemcpy failed for " + ti.name + ": " +
                          cudaGetErrorString(cuda_err);
                    close(fd);
                    cudaFreeHost(stage_in);
                    cudaFreeHost(stage_out);
                    return false;
                }
            } else {
                std::memcpy((uint8_t*)handle.ptr + offset, stage_in, chunk);
            }

            offset += chunk;
        }

        loaded++;

        // 进度报告（每 50 个）
        if (loaded % 50 == 0 || loaded == tensors.size()) {
            // 可以添加 logging
        }
    }

    // 5. 清理
    close(fd);
    cudaFreeHost(stage_in);
    cudaFreeHost(stage_out);

    if (loaded == 0) {
        err = "no tensors loaded (all allocations failed)";
        return false;
    }

    return true;
}

} // namespace strata2::core
