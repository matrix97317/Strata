// layers/strata_bridge/weight_table_adapter.hpp - WeightTable 适配器
#pragma once

#include "strata2/core/tensor_storage.hpp"
#include "strata2/core/geometry.hpp"
#include <unordered_map>
#include <vector>
#include <string>

#ifdef STRATA_BRIDGE_ENABLED
#include "strata/core/weights.hpp"
#endif

namespace strata2::layers::bridge {

using namespace strata2::core;

/**
 * WeightTableAdapter - 将 ITensorStorage 适配为 strata::core::WeightTable
 *
 * 策略：
 * 1. 遍历 ITensorStorage 中的所有已知权重名称
 * 2. 为每个权重创建 strata::core::WeightRef
 * 3. 存储在内部映射中
 * 4. 提供 find() 接口查找权重
 *
 * 注意：
 * - 这是一个简化实现，假设权重已经加载到 ITensorStorage
 * - 完整实现需要支持原始 Strata 的 pack_dir 加载方式
 * - 或者需要从 GGUF 完整加载所有权重
 */
class WeightTableAdapter {
public:
    explicit WeightTableAdapter(ITensorStorage* storage, const ModelGeometry& geometry);
    ~WeightTableAdapter();

#ifdef STRATA_BRIDGE_ENABLED
    // 查找权重（实现 WeightTable 的核心接口）
    const strata::core::WeightRef* find(const std::string& name) const;

    // 获取所有权重的统计信息
    size_t weight_count() const { return refs_.size(); }

    // 列出所有权重名称（用于调试）
    std::vector<std::string> list_weights() const;

private:
    ITensorStorage* storage_;
    ModelGeometry geometry_;

    // 权重引用映射：name -> WeightRef
    std::unordered_map<std::string, strata::core::WeightRef> refs_;

    // 初始化：构建所有权重的 WeightRef
    void build_weight_refs();

    // 辅助函数：为单个权重创建 WeightRef
    strata::core::WeightRef create_weight_ref(
        const std::string& name,
        const void* data,
        uint64_t bytes,
        int64_t ne0,
        int64_t ne1 = 0
    );

    // 生成所有已知的权重名称
    std::vector<std::string> generate_weight_names();
#endif
};

} // namespace strata2::layers::bridge
