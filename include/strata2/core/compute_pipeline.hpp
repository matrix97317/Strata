// strata2/core/compute_pipeline.hpp
// ComputePipeline：计算和存储重叠的流水线框架。
// 声明 can_overlap=true 的相邻 stage 自动在不同 CUDA stream 上并行。
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <functional>
#include <memory>

namespace strata2::core {

struct PipelineStage {
    std::string name;

    // 计算函数：(input_ptr, output_ptr, cuda_stream)
    std::function<void(void*, void*, void*)> fn;

    uint64_t input_bytes  = 0;
    uint64_t output_bytes = 0;

    // 是否可与前一 stage 重叠执行
    // true = 在前一 stage 的 input 就绪后即可启动（不等 output 完成）
    bool can_overlap_prev = false;

    // 是否是 IO 型（使用独立 IO 线程，不占 CUDA stream）
    bool is_io_stage = false;
};

struct PipelineConfig {
    bool   double_buffer  = true;   // 双缓冲减少 staging 分配
    bool   profile        = false;  // 记录每个 stage 耗时
    int    n_cuda_streams = 2;      // 重叠用的 CUDA stream 数
};

struct PipelineProfile {
    std::vector<std::string> stage_names;
    std::vector<double>      stage_ms;
    double                   total_ms = 0;
};

class ComputePipeline {
public:
    explicit ComputePipeline(const PipelineConfig& cfg = {});
    ~ComputePipeline();

    // 添加 stage（按执行顺序）
    ComputePipeline& add(const PipelineStage& stage);

    // 执行整条流水线
    // initial_input: device pointer（第一个 stage 的输入）
    // final_output: device pointer（最后一个 stage 的输出）
    bool run(void* initial_input, void* final_output, std::string& err);

    // 获取上次执行的 profile
    const PipelineProfile& last_profile() const;

    // 清空所有 stage
    void clear();

    int stage_count() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata2::core
