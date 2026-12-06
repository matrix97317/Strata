#include "strata2/core/tensor_storage.hpp"
#include <cuda_runtime.h>
#include <unordered_map>
#include <mutex>
#include <cstdlib>
#include <cstdio>
#include <sys/mman.h>

namespace strata2::core {

const char* location_name(TensorLocation loc) {
    switch (loc) {
        case TensorLocation::VRAM:      return "VRAM";
        case TensorLocation::PinnedRAM: return "PinnedRAM";
        case TensorLocation::PagedRAM:  return "PagedRAM";
        case TensorLocation::MappedSSD: return "MappedSSD";
        case TensorLocation::DirectSSD: return "DirectSSD";
        default:                        return "Unknown";
    }
}

// ------------------------------------------------------------
// AdaptiveTensorStorage: 自动按预算决定实际分配层级
// ------------------------------------------------------------
class AdaptiveTensorStorage : public ITensorStorage {
public:
    ~AdaptiveTensorStorage() {
        for (auto& [name, h] : table_) {
            switch (h.location) {
                case TensorLocation::VRAM:      cudaFree(h.ptr); break;
                case TensorLocation::PinnedRAM: cudaFreeHost(h.ptr); break;
                case TensorLocation::PagedRAM:  ::free(h.ptr); break;
                default: break;
            }
        }
        table_.clear();
    }
    explicit AdaptiveTensorStorage(const StorageConfig& cfg) : cfg_(cfg) {
        // 探测可用 VRAM
        if (cfg_.vram_budget_bytes == 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
                cfg_.vram_budget_bytes = (uint64_t)(free_b * 0.85); // 留 15% headroom
        }
        // 探测可用 RAM (via /proc/meminfo)
        if (cfg_.pinned_budget_bytes == 0) {
            FILE* f = fopen("/proc/meminfo", "r");
            if (f) {
                char line[256]; unsigned long long kb = 0;
                while (fgets(line, sizeof line, f))
                    if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
                fclose(f);
                cfg_.pinned_budget_bytes = (uint64_t)(kb * 1024ull * 0.70);
            }
        }
    }

    TensorHandle allocate(const TensorDescriptor& desc) override {
        std::lock_guard<std::mutex> lk(mu_);
        TensorHandle h;
        h.bytes = desc.bytes;

        // 决策：VRAM → PinnedRAM → PagedRAM → MappedSSD
        if (desc.preferred_loc <= TensorLocation::VRAM
            && vram_used_ + desc.bytes <= cfg_.vram_budget_bytes) {
            void* p = nullptr;
            if (cudaMalloc(&p, desc.bytes) == cudaSuccess) {
                h.ptr = p; h.gpu_ptr = p;
                h.location = TensorLocation::VRAM;
                vram_used_ += desc.bytes;
                table_[desc.name] = h;
                return h;
            }
        }

        if (desc.preferred_loc <= TensorLocation::PinnedRAM
            && pinned_used_ + desc.bytes <= cfg_.pinned_budget_bytes) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, desc.bytes, cudaHostAllocDefault) == cudaSuccess) {
                h.ptr = p; h.location = TensorLocation::PinnedRAM;
                cudaHostGetDevicePointer(&h.gpu_ptr, p, 0);
                pinned_used_ += desc.bytes;
                table_[desc.name] = h;
                return h;
            }
        }

        // PagedRAM fallback
        h.ptr = malloc(desc.bytes);
        h.location = TensorLocation::PagedRAM;
        h.gpu_ptr = nullptr;
        paged_used_ += desc.bytes;
        table_[desc.name] = h;
        return h;
    }

    void free(const std::string& name) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(name);
        if (it == table_.end()) return;
        auto& h = it->second;
        switch (h.location) {
            case TensorLocation::VRAM:
                cudaFree(h.ptr); vram_used_ -= h.bytes; break;
            case TensorLocation::PinnedRAM:
                cudaFreeHost(h.ptr); pinned_used_ -= h.bytes; break;
            case TensorLocation::PagedRAM:
                ::free(h.ptr); paged_used_ -= h.bytes; break;
            default: break;
        }
        table_.erase(it);
    }

    const TensorHandle* query(const std::string& name) const override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(name);
        return it == table_.end() ? nullptr : &it->second;
    }

    bool fetch(const std::string& name, TensorLocation dst_loc,
               void* stream, std::string& err) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(name);
        if (it == table_.end()) { err = name + ": not found"; return false; }
        auto& h = it->second;
        if (h.location == dst_loc) return true; // already there

        if (dst_loc == TensorLocation::VRAM && h.location == TensorLocation::PinnedRAM) {
            // PinnedRAM → VRAM
            if (vram_used_ + h.bytes > cfg_.vram_budget_bytes) {
                err = "not enough VRAM to fetch " + name; return false;
            }
            void* vram_ptr = nullptr;
            if (cudaMalloc(&vram_ptr, h.bytes) != cudaSuccess) {
                err = "cudaMalloc failed for " + name; return false;
            }
            auto st = (cudaStream_t)stream;
            cudaMemcpyAsync(vram_ptr, h.ptr, h.bytes, cudaMemcpyHostToDevice, st);
            if (!stream) cudaDeviceSynchronize();
            // 更新 handle
            cudaFreeHost(h.ptr); pinned_used_ -= h.bytes;
            h.ptr = vram_ptr; h.gpu_ptr = vram_ptr;
            h.location = TensorLocation::VRAM;
            vram_used_ += h.bytes;
            return true;
        }
        err = "fetch: unsupported location transition for " + name;
        return false;
    }

    void touch(const std::string& name) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = table_.find(name);
        if (it != table_.end()) it->second.bytes; // placeholder for LRU
    }

    uint64_t bytes_at(TensorLocation loc) const override {
        std::lock_guard<std::mutex> lk(mu_);
        switch (loc) {
            case TensorLocation::VRAM:      return vram_used_;
            case TensorLocation::PinnedRAM: return pinned_used_;
            case TensorLocation::PagedRAM:  return paged_used_;
            default: return 0;
        }
    }

    size_t count_at(TensorLocation loc) const override {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (auto& [k, h] : table_) if (h.location == loc) ++n;
        return n;
    }

private:
    StorageConfig cfg_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, TensorHandle> table_;
    uint64_t vram_used_   = 0;
    uint64_t pinned_used_ = 0;
    uint64_t paged_used_  = 0;
};

std::unique_ptr<ITensorStorage> make_tensor_storage(const StorageConfig& cfg) {
    return std::make_unique<AdaptiveTensorStorage>(cfg);
}

} // namespace strata2::core
