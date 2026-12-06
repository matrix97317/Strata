// strata2/core/tensor_storage.hpp
// 统一的三级异构存储接口：SSD → RAM → VRAM
// 新模型只需声明 TensorDescriptor 表，无需手写传输逻辑。
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <functional>

namespace strata2::core {

enum class TensorLocation {
    Unknown   = 0,
    VRAM      = 1,  // cudaMalloc，kernel 直接访问
    PinnedRAM = 2,  // cudaHostAlloc，GPU 可 DMA
    PagedRAM  = 3,  // malloc，CPU 访问
    MappedSSD = 4,  // mmap，OS page cache
    DirectSSD = 5,  // O_DIRECT unbuffered
};

const char* location_name(TensorLocation loc);

struct TensorDescriptor {
    std::string   name;
    uint64_t      bytes          = 0;
    TensorLocation preferred_loc = TensorLocation::VRAM;
    TensorLocation min_loc       = TensorLocation::MappedSSD;
    bool          cpu_computable = false;
    uint64_t      access_count   = 0;
};

struct TensorHandle {
    void*          ptr      = nullptr;
    TensorLocation location = TensorLocation::Unknown;
    uint64_t       bytes    = 0;
    void*          gpu_ptr  = nullptr;
};

class ITensorStorage {
public:
    virtual ~ITensorStorage() = default;

    virtual TensorHandle allocate(const TensorDescriptor& desc) = 0;
    virtual void free(const std::string& name) = 0;
    virtual const TensorHandle* query(const std::string& name) const = 0;
    virtual bool fetch(const std::string& name,
                       TensorLocation dst_loc,
                       void* stream,
                       std::string& err) = 0;
    virtual void touch(const std::string& name) = 0;
    virtual uint64_t bytes_at(TensorLocation loc) const = 0;
    virtual size_t   count_at(TensorLocation loc) const = 0;
};

struct StorageConfig {
    uint64_t vram_budget_bytes    = 0;
    uint64_t pinned_budget_bytes  = 0;
    uint64_t paged_budget_bytes   = 0;
    bool     use_large_pages      = true;
    bool     use_direct_io        = true;
    int      io_threads           = 8;
};

std::unique_ptr<ITensorStorage> make_tensor_storage(const StorageConfig& cfg);

} // namespace strata2::core
