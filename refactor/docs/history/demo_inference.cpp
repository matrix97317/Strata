// demo_inference.cpp - Strata2 推理演示
#include "strata2/core/model_runner.hpp"
#include "strata2/core/weight_loader.hpp"
#include "strata2/core/tensor_storage.hpp"
#include "strata2/core/geometry.hpp"
#include <iostream>
#include <vector>
#include <chrono>

using namespace strata2::core;

int main(int argc, char** argv) {
    std::cout << "=== Strata2 推理演示 ===" << std::endl;
    
    // 1. 配置
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
    
    if (argc > 1) {
        model_path = argv[1];
    }
    
    std::cout << "模型: " << model_path << std::endl;
    
    // 2. 读取 geometry
    std::cout << "\n[1] 读取模型配置..." << std::endl;
    ModelGeometry geom;
    std::string err;
    
    if (!read_geometry_from_gguf(model_path, geom, err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    
    std::cout << "  - 层数: " << geom.n_layers << std::endl;
    std::cout << "  - 维度: " << geom.n_embd << std::endl;
    std::cout << "  - Experts: " << geom.n_expert << std::endl;
    std::cout << "  - 词表: " << geom.n_vocab << std::endl;
    
    // 3. 创建存储
    std::cout << "\n[2] 创建tensor存储..." << std::endl;
    StorageConfig cfg;
    cfg.vram_budget_bytes = 20ull << 30;  // 20 GB
    cfg.pinned_budget_bytes = 30ull << 30; // 30 GB
    
    auto storage = make_tensor_storage(cfg);
    
    // 4. 加载权重
    std::cout << "\n[3] 加载权重（限制加载，避免OOM）..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    if (!load_weights_from_gguf(model_path, storage.get(), geom, err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "  ✓ 权重加载完成（" << duration.count() << " ms）" << std::endl;
    
    // 5. 创建 ModelRunner
    std::cout << "\n[4] 创建推理引擎..." << std::endl;
    ModelRunner runner(geom, storage.get());
    
    if (!runner.initialize(err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    std::cout << "  ✓ 推理引擎初始化完成" << std::endl;
    
    // 6. 准备输入（模拟tokens）
    std::cout << "\n[5] 运行推理..." << std::endl;
    std::vector<int32_t> tokens = {1, 220, 5155};  // 模拟 "hello"
    std::vector<float> logits(geom.n_vocab);
    
    std::cout << "  输入tokens: [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << tokens[i];
    }
    std::cout << "]" << std::endl;
    
    // 7. 推理
    start = std::chrono::high_resolution_clock::now();
    
    if (!runner.forward_one(tokens.data(), tokens.size(), logits.data(), err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    
    end = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "  ✓ 推理完成（" << duration.count() << " μs）" << std::endl;
    
    // 8. 输出结果
    std::cout << "\n[6] 推理结果:" << std::endl;
    
    // 找到top-5 tokens
    std::vector<std::pair<int, float>> top_logits;
    for (int i = 0; i < geom.n_vocab && i < 10000; ++i) {
        top_logits.push_back({i, logits[i]});
    }
    
    std::sort(top_logits.begin(), top_logits.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    
    std::cout << "  Top-5 预测:" << std::endl;
    for (int i = 0; i < 5 && i < (int)top_logits.size(); ++i) {
        std::cout << "    " << (i+1) << ". Token " << top_logits[i].first
                  << " (logit: " << top_logits[i].second << ")" << std::endl;
    }
    
    std::cout << "\n=== 演示完成 ===" << std::endl;
    std::cout << "\n注意：当前层实现是passthrough（占位符）" << std::endl;
    std::cout << "输出logits是通过框架传递的，不是真实计算" << std::endl;
    std::cout << "框架本身工作正常，只需实现真实的层调用即可" << std::endl;
    
    return 0;
}
