#pragma once
#include "geometry.hpp"
#include "layer_interface.hpp"
#include "tensor_storage.hpp"
#include "hetero_compute.hpp"
#include <string>
#include <vector>
#include <memory>

namespace strata2::core {

// ModelConfig: JSON/YAML 驱动的层序列配置
// 新模型只需修改此配置，无需改核心循环
struct ModelConfig {
    std::string              arch;        // "qwen4exp", "qwen35moe", etc.
    ModelGeometry            geometry;
    std::vector<std::string> layer_types; // e.g. ["gdn","gdn","gdn","qsa",...]
    StorageConfig            storage;
    SchedulerConfig          scheduler;
    std::string              pack_dir;    // path to model pack
    std::string              shard1_path;  // --native: first GGUF model shard
    std::string              shard2_path;  // --ple-gguf: second GGUF model shard
    std::string              profile_path; // --expert-profile: ranked expert profile
    int64_t                  max_tokens  = 32768;
    int64_t                  batch_size  = 1;
};

// Forward result
struct GenerateResult {
    std::vector<int32_t> token_ids;
    double               tokens_per_sec = 0;
    std::string          error;
    bool ok() const { return error.empty(); }
};

// ModelRunner: 把 ModelConfig 变成可用的推理实例
class ModelRunner {
public:
    explicit ModelRunner(const ModelConfig& cfg);
    ~ModelRunner();

    bool load(std::string& err);
    void unload();
    bool loaded() const;

    // 单次生成（tokens in → tokens out）
    GenerateResult generate(const std::vector<int32_t>& prompt_ids,
                            int32_t max_new_tokens,
                            float temperature = 1.0f);

    // 底层：一次 forward（所有层）
    bool forward_one(const int32_t* token_ids,
                     int64_t n_tokens,
                     float* logits_out,
                     std::string& err);

    const ModelGeometry& geometry() const;
    ITensorStorage*      storage();
    IHeteroScheduler*    scheduler();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata2::core
