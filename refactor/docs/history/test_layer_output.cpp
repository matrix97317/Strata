// test_layer_output.cpp - 直接测试层输出
#include "strata2/core/layer_interface.hpp"
#include "strata2/core/geometry.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

using namespace strata2::core;

int main() {
    std::cout << "=== 直接测试层输出 ===" << std::endl;
    
    // 1. 创建简单的 geometry
    ModelGeometry geom;
    geom.n_embd = 256;  // 小一点方便测试
    geom.n_layers = 1;
    
    // 2. 创建一个层（使用 passthrough 层）
    auto layer = LayerRegistry::create("qwen_gdn", geom);
    if (!layer) {
        std::cerr << "无法创建层 qwen_gdn" << std::endl;
        return 1;
    }
    std::cout << "✓ 创建层: " << layer->type_name() << std::endl;
    
    // 3. 分配 GPU buffers
    float *d_input, *d_output;
    cudaMalloc(&d_input, geom.n_embd * sizeof(float));
    cudaMalloc(&d_output, geom.n_embd * sizeof(float));
    
    // 4. 准备输入数据（非零值）
    std::vector<float> h_input(geom.n_embd);
    for (int i = 0; i < geom.n_embd; ++i) {
        h_input[i] = 1.0f + 0.01f * i;
    }
    
    std::cout << "输入前5个值: ";
    for (int i = 0; i < 5; ++i) std::cout << h_input[i] << " ";
    std::cout << std::endl;
    
    cudaMemcpy(d_input, h_input.data(), geom.n_embd * sizeof(float), cudaMemcpyHostToDevice);
    
    // 5. 调用层
    LayerContext ctx;
    ctx.geometry = &geom;
    ctx.layer_idx = 0;
    ctx.stream = nullptr;
    ctx.weights = nullptr;
    ctx.state_buf = nullptr;
    ctx.scratch_buf = nullptr;
    
    std::string err;
    bool ok = layer->forward(ctx, d_input, d_output, err);
    
    if (!ok) {
        std::cerr << "层执行失败: " << err << std::endl;
        return 1;
    }
    std::cout << "✓ 层执行成功" << std::endl;
    
    // 6. 检查输出
    std::vector<float> h_output(geom.n_embd);
    cudaMemcpy(h_output.data(), d_output, geom.n_embd * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cout << "输出前5个值: ";
    for (int i = 0; i < 5; ++i) std::cout << h_output[i] << " ";
    std::cout << std::endl;
    
    // 7. 验证输出不全是0
    int nonzero = 0;
    for (int i = 0; i < geom.n_embd; ++i) {
        if (h_output[i] != 0.0f) nonzero++;
    }
    
    std::cout << "非零输出: " << nonzero << "/" << geom.n_embd << std::endl;
    
    if (nonzero > 0) {
        std::cout << "✅ 成功！层产生了非零输出" << std::endl;
    } else {
        std::cout << "⚠️  输出全是0（passthrough？）" << std::endl;
    }
    
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}
