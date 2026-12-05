// debug_inference.cpp - 调试推理输出
#include "strata2/core/model_runner.hpp"
#include "strata2/core/geometry.hpp"
#include "strata2/core/weight_loader.hpp"
#include <iostream>
#include <vector>

using namespace strata2::core;

int main() {
    std::cout << "=== 调试推理输出 ===" << std::endl;
    
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
    
    // 1. 读取 geometry
    ModelGeometry geom;
    std::string err;
    if (!read_geometry_from_gguf(model_path, geom, err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    
    std::cout << "Geometry: " << geom.n_embd << " dims" << std::endl;
    
    // 2. 创建配置
    ModelConfig cfg;
    cfg.arch = "qwen4exp";
    cfg.geometry = geom;
    cfg.pack_dir = model_path;
    
    // 使用简单的 passthrough 层先测试
    for (int64_t i = 0; i < geom.n_layers; ++i) {
        cfg.layer_types.push_back("qwen_gdn");
    }
    
    cfg.storage.vram_budget_bytes = 20ull << 30;
    cfg.storage.pinned_budget_bytes = 30ull << 30;
    
    // 3. 创建 runner
    std::cout << "\n创建 ModelRunner..." << std::endl;
    ModelRunner runner(cfg);
    
    if (!runner.load(err)) {
        std::cerr << "加载失败: " << err << std::endl;
        return 1;
    }
    std::cout << "✓ 加载成功" << std::endl;
    
    // 4. 准备输入 - 使用非零值
    std::cout << "\n准备输入数据..." << std::endl;
    std::vector<int32_t> tokens = {1, 220, 5155};
    std::vector<float> logits(geom.n_vocab, -999.0f);  // 初始化为特殊值
    
    std::cout << "输入 tokens: [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << tokens[i];
    }
    std::cout << "]" << std::endl;
    
    std::cout << "Logits buffer 初始化为: " << logits[0] << std::endl;
    
    // 5. 推理
    std::cout << "\n运行推理..." << std::endl;
    if (!runner.forward_one(tokens.data(), tokens.size(), logits.data(), err)) {
        std::cerr << "推理失败: " << err << std::endl;
        return 1;
    }
    std::cout << "✓ 推理完成" << std::endl;
    
    // 6. 检查输出
    std::cout << "\n检查输出..." << std::endl;
    std::cout << "前10个 logits: ";
    for (int i = 0; i < 10; ++i) {
        std::cout << logits[i] << " ";
    }
    std::cout << std::endl;
    
    // 检查是否全是初始值
    int unchanged = 0;
    int zero_count = 0;
    int nonzero_count = 0;
    
    for (int64_t i = 0; i < std::min((int64_t)1000, geom.n_vocab); ++i) {
        if (logits[i] == -999.0f) unchanged++;
        else if (logits[i] == 0.0f) zero_count++;
        else nonzero_count++;
    }
    
    std::cout << "\n统计（前1000个）:" << std::endl;
    std::cout << "  未改变（-999）: " << unchanged << std::endl;
    std::cout << "  零值: " << zero_count << std::endl;
    std::cout << "  非零: " << nonzero_count << std::endl;
    
    if (unchanged > 0) {
        std::cout << "\n❌ 问题：logits buffer 未被写入！" << std::endl;
    } else if (nonzero_count > 0) {
        std::cout << "\n✅ 成功：有非零输出！" << std::endl;
    } else {
        std::cout << "\n⚠️  输出全是0（可能是正常的 passthrough）" << std::endl;
    }
    
    return 0;
}
