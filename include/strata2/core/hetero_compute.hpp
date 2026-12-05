// strata2/core/hetero_compute.hpp
// IHeteroScheduler：CPU/GPU 任务调度的统一接口。
// 新模型只提供 gpu_fn + cpu_fn，调度器自动决策和协调。
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <memory>
#include <vector>

namespace strata2::core {

enum class DeviceType { GPU, CPU, ANY };

struct ComputeTask {
    std::string name;

    // GPU 实现（device pointer in/out）
    std::function<void(void* stream)> gpu_fn;

    // CPU 实现（host pointer in/out）
    std::function<void()> cpu_fn;

    DeviceType preferred = DeviceType::ANY;
    int        priority  = 0;   // 高优先 GPU

    // 输入是否已在 GPU 上（影响是否需要 DMA）
    bool input_on_gpu = true;
};

struct SchedulerStats {
    uint64_t gpu_tasks     = 0;
    uint64_t cpu_tasks     = 0;
    uint64_t dma_transfers = 0;
    double   gpu_ms        = 0;
    double   cpu_ms        = 0;
    double   dma_ms        = 0;
};

class IHeteroScheduler {
public:
    virtual ~IHeteroScheduler() = default;

    // 提交任务，返回 task_id
    virtual uint64_t submit(const ComputeTask& task) = 0;

    // 批量提交（内部可并行执行 CPU + GPU）
    virtual void submit_batch(const std::vector<ComputeTask>& tasks,
                              std::vector<uint64_t>& out_ids) = 0;

    // 等待
    virtual void wait(uint64_t task_id) = 0;
    virtual void wait_all() = 0;

    // 配置
    virtual void set_cpu_workers(int n) = 0;
    virtual void set_pcie_fraction(float frac) = 0; // 0=全CPU, 1=全GPU DMA

    // 统计
    virtual SchedulerStats stats() const = 0;
    virtual void reset_stats() = 0;
};

struct SchedulerConfig {
    int   cpu_workers    = 8;
    float pcie_fraction  = 0.35f;
    bool  enable_async   = true;
};

std::unique_ptr<IHeteroScheduler> make_hetero_scheduler(const SchedulerConfig& cfg);

} // namespace strata2::core
