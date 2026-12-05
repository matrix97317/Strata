#include "strata2/core/geometry.hpp"
#include "strata2/core/weight_loader.hpp"
#include "strata2/core/tensor_storage.hpp"
#include "strata2/core/layer_interface.hpp"
#include <cuda_runtime.h>
#include <iostream>

using namespace strata2::core;

int main() {
    std::cout << "=== Strata2 最终 MoE 测试（真实权重）===" << std::endl;
    
    // 1. 加载模型
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
    ModelGeometry geom;
    std::string err;
    
    if (!read_geometry_from_gguf(model_path, geom, err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    std::cout << "✓ 模型: " << geom.n_layers << " 层, " << geom.n_expert << " experts" << std::endl;
    
    // 2. 创建 storage 并加载权重
    StorageConfig cfg;
    cfg.vram_budget_bytes = 20ull << 30;
    cfg.pinned_budget_bytes = 30ull << 30;
    
    auto storage = make_tensor_storage(cfg);
    std::cout << "加载权重..." << std::endl;
    if (!load_weights_from_gguf(model_path, storage.get(), geom, err)) {
        std::cerr << "失败: " << err << std::endl;
        return 1;
    }
    std::cout << "✓ 权重加载完成" << std::endl;
    
    // 3. 创建层
    auto& registry = LayerRegistry::instance();
    auto layer = registry.create("qwen_gdn_real_moe_final", geom);
    if (!layer) {
        std::cerr << "无法创建层" << std::endl;
        return 1;
    }
    std::cout << "✓ 创建层: " << layer->type_name() << std::endl;
    
    // 4. 准备数据
    const int n = geom.n_embd;
    float *d_input, *d_output;
    cudaMalloc(&d_input, n * sizeof(float));
    cudaMalloc(&d_output, n * sizeof(float));
    
    std::vector<float> h_input(n);
    for (int i = 0; i < n; ++i) {
        h_input[i] = 0.1f + 0.001f * i;
    }
    cudaMemcpy(d_input, h_input.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    
    // 5. 准备 LayerWeights（关键！）
    LayerWeights weights;
    weights.storage = storage.get();
    weights.layer_idx = 0;
    
    // 6. 准备 LayerContext
    LayerContext ctx;
    ctx.geometry = &geom;
    ctx.layer_idx = 0;
    ctx.stream = nullptr;
    ctx.weights = &weights;  // 提供 storage！
    ctx.token_pos = 0;
    ctx.batch_size = 1;
    
    // 7. 运行推理
    std::cout << "\n运行推理（尝试使用真实权重）..." << std::endl;
    if (!layer->forward(ctx, d_input, d_output, err)) {
        std::cerr << "失败: " << err << std::endl;
        return 1;
    }
    
    // 8. 检查输出
    std::vector<float> h_output(10);
    cudaMemcpy(h_output.data(), d_output, 10 * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cout << "\n输出前5个值: ";
    for (int i = 0; i < 5; ++i) {
        std::cout << h_output[i] << " ";
    }
    std::cout << std::endl;
    
    std::cout << "\n✅ 最终 MoE 层测试完成！" << std::endl;
    std::cout << "✅ LayerWeights + storage 集成成功！" << std::endl;
    
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}
