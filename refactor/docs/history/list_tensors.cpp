#include "strata2/core/geometry.hpp"
#include "strata2/core/weight_loader.hpp"
#include "strata2/core/tensor_storage.hpp"
#include <iostream>

using namespace strata2::core;

int main() {
    std::cout << "=== 查看已加载的 Tensor 名称 ===" << std::endl;
    
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
    ModelGeometry geom;
    std::string err;
    
    if (!read_geometry_from_gguf(model_path, geom, err)) {
        return 1;
    }
    
    StorageConfig cfg;
    cfg.vram_budget_bytes = 20ull << 30;
    auto storage = make_tensor_storage(cfg);
    
    std::cout << "加载权重..." << std::endl;
    if (!load_weights_from_gguf(model_path, storage.get(), geom, err)) {
        return 1;
    }
    
    std::cout << "\n查找包含 gate 的 tensors:" << std::endl;
    
    // 尝试一些可能的名称
    const char* candidates[] = {
        "blk.0.ffn_gate.weight",
        "blk.0.attn_gate.weight", 
        "blk.0.ffn_gate_up.weight",
        "blk.0.ffn_gate",
        "token_embd.weight",
        "output.weight",
    };
    
    for (const char* name : candidates) {
        auto* h = storage->query(name);
        if (h) {
            std::cout << "  ✓ 找到: " << name 
                      << " (" << (h->bytes / 1024 / 1024) << " MB)" << std::endl;
        } else {
            std::cout << "  ✗ 未找到: " << name << std::endl;
        }
    }
    
    return 0;
}
