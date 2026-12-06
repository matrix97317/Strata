// layers/strata_bridge/weight_table_adapter.cpp - 实现
#include "strata2/layers/weight_table_adapter.hpp"
#include <iostream>

namespace strata2::layers::bridge {

#ifdef STRATA_BRIDGE_ENABLED

WeightTableAdapter::WeightTableAdapter(ITensorStorage* storage,
                                     const ModelGeometry& geometry)
    : storage_(storage), geometry_(geometry) {
    build_weight_refs();
}

WeightTableAdapter::~WeightTableAdapter() {
    // 清理（如果需要）
}

const strata::core::WeightRef* WeightTableAdapter::find(const std::string& name) const {
    auto it = refs_.find(name);
    if (it != refs_.end()) {
        return &it->second;
    }
    return nullptr;
}

std::vector<std::string> WeightTableAdapter::list_weights() const {
    std::vector<std::string> names;
    names.reserve(refs_.size());
    for (const auto& pair : refs_) {
        names.push_back(pair.first);
    }
    return names;
}

void WeightTableAdapter::build_weight_refs() {
    // 生成所有权重名称
    auto weight_names = generate_weight_names();

    std::cout << "[WeightTableAdapter] Building refs for "
              << weight_names.size() << " weights..." << std::endl;

    int loaded = 0;
    int missing = 0;

    for (const auto& name : weight_names) {
        // 从 ITensorStorage 查询权重
        const void* data = storage_->query(name);
        if (!data) {
            missing++;
            continue;
        }

        // 创建 WeightRef
        // 注意：这里需要知道 tensor 的形状
        // 简化实现：从名称推断或使用默认值
        int64_t ne0 = geometry_.n_embd;  // 默认
        int64_t ne1 = 0;

        // 根据名称推断形状
        if (name.find("token_embd") != std::string::npos) {
            ne0 = geometry_.n_embd;
            ne1 = geometry_.n_vocab;
        } else if (name.find("output") != std::string::npos) {
            ne0 = geometry_.n_embd;
            ne1 = geometry_.n_vocab;
        }
        // ... 更多形状推断逻辑

        // 计算字节数（简化：假设 FP16）
        uint64_t bytes = ne0 * (ne1 > 0 ? ne1 : 1) * 2;

        auto ref = create_weight_ref(name, data, bytes, ne0, ne1);
        refs_[name] = ref;
        loaded++;
    }

    std::cout << "[WeightTableAdapter] Loaded: " << loaded
              << ", Missing: " << missing << std::endl;
}

strata::core::WeightRef WeightTableAdapter::create_weight_ref(
    const std::string& name,
    const void* data,
    uint64_t bytes,
    int64_t ne0,
    int64_t ne1) {

    strata::core::WeightRef ref;
    ref.data = data;
    ref.bytes = bytes;
    ref.ne0 = ne0;
    ref.ne1 = ne1;
    ref.elements = ne0 * (ne1 > 0 ? ne1 : 1);
    ref.kind = strata::core::WeightKind::Verbatim;

    // 量化参数（简化：假设非量化）
    ref.code_bits = 0;
    ref.code_bias = 0;
    ref.group_elems = 0;
    ref.codebook_iq4nl = false;
    ref.has_offset = false;
    ref.codes_bytes = 0;
    ref.scales_bytes = 0;

    return ref;
}

std::vector<std::string> WeightTableAdapter::generate_weight_names() {
    std::vector<std::string> names;

    // 1. Embedding
    names.push_back("token_embd.weight");

    // 2. 每一层的权重
    for (int64_t i = 0; i < geometry_.n_layers; ++i) {
        std::string prefix = "blk." + std::to_string(i) + ".";

        // 判断是 GDN 还是QSA 层
        // assumes QSA layers are uniformly spaced (every qsa_interval layers).
        // for a model with non-uniform placement, replace this with an explicit layer_types[] lookup.
        bool is_qsa = ((i + 1) % geometry_.qsa_interval == 0);

        if (is_qsa) {
            // QSA 层权重
            names.push_back(prefix + "attn_qkv.weight");
            names.push_back(prefix + "attn_o.weight");
            names.push_back(prefix + "attn_norm.weight");
            // ... 更多 QSA 权重
        } else {
            // GDN 层权重
            names.push_back(prefix + "attn_gate.weight");
            names.push_back(prefix + "attn_qkv.weight");
            // ... 更多 GDN 权重
        }

        // MoE 权重
        names.push_back(prefix + "ffn_gate.weight");
        // Expert 权重（简化：只列举部分）
        // 完整实现需要所有 experts

        // Norms
        names.push_back(prefix + "attn_norm.weight");
        names.push_back(prefix + "ffn_norm.weight");
    }

    // 3. Output
    names.push_back("output.weight");
    names.push_back("output_norm.weight");

    return names;
}

#else
// Stub 实现（STRATA_BRIDGE_ENABLED 未定义）

WeightTableAdapter::WeightTableAdapter(ITensorStorage*, const ModelGeometry&) {
}

WeightTableAdapter::~WeightTableAdapter() {
}

#endif

} // namespace strata2::layers::bridge
