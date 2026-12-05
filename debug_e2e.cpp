#include "strata2/core/geometry.hpp"
#include "strata2/core/layer_interface.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

using namespace strata2::core;

int main() {
    std::cout << "=== 调试版本 ===" << std::endl;
    
    // 读取 geometry
    std::string model_path = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
    ModelGeometry geom;
    std::string err;
    
    std::cout << "1. 读取 geometry..." << std::endl;
    if (!read_geometry_from_gguf(model_path, geom, err)) {
        std::cerr << "错误: " << err << std::endl;
        return 1;
    }
    std::cout << "   ✓ 成功: " << geom.n_layers << " 层" << std::endl;
    
    // 创建层
    std::cout << "2. 获取 LayerRegistry..." << std::endl;
    auto& registry = LayerRegistry::instance();
    std::cout << "   ✓ Registry 获取成功" << std::endl;
    
    std::cout << "3. 创建第一个层..." << std::endl;
    auto layer = registry.create("qwen_gdn", geom);
    if (!layer) {
        std::cerr << "   ✗ 层创建失败！" << std::endl;
        return 1;
    }
    std::cout << "   ✓ 层创建成功: " << layer->type_name() << std::endl;
    
    // 分配 buffers
    std::cout << "4. 分配 GPU buffers..." << std::endl;
    const int n = geom.n_embd;
    float *d_input, *d_output;
    
    cudaError_t err1 = cudaMalloc(&d_input, n * sizeof(float));
    std::cout << "   cudaMalloc input: " << cudaGetErrorString(err1) << std::endl;
    
    cudaError_t err2 = cudaMalloc(&d_output, n * sizeof(float));
    std::cout << "   cudaMalloc output: " << cudaGetErrorString(err2) << std::endl;
    
    if (err1 != cudaSuccess || err2 != cudaSuccess) {
        return 1;
    }
    
    // 初始化输入
    std::cout << "5. 初始化输入..." << std::endl;
    std::vector<float> h_input(n, 0.1f);
    cudaMemcpy(d_input, h_input.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    std::cout << "   ✓ 输入已复制到 GPU" << std::endl;
    
    // 准备 LayerContext
    std::cout << "6. 准备 LayerContext..." << std::endl;
    LayerContext ctx;
    ctx.geometry = &geom;
    ctx.layer_idx = 0;
    ctx.stream = nullptr;
    ctx.weights = nullptr;
    ctx.token_pos = 0;
    ctx.batch_size = 1;
    std::cout << "   ✓ Context 准备完成" << std::endl;
    
    // 调用 forward
    std::cout << "7. 调用 forward()..." << std::endl;
    std::string forward_err;
    
    std::cout << "   调用前检查:" << std::endl;
    std::cout << "   - layer ptr: " << (void*)layer.get() << std::endl;
    std::cout << "   - d_input: " << (void*)d_input << std::endl;
    std::cout << "   - d_output: " << (void*)d_output << std::endl;
    std::cout << "   - ctx.geometry: " << (void*)ctx.geometry << std::endl;
    
    std::cout << "   正在调用 forward..." << std::endl;
    bool ok = layer->forward(ctx, d_input, d_output, forward_err);
    
    if (!ok) {
        std::cerr << "   ✗ Forward 失败: " << forward_err << std::endl;
        return 1;
    }
    std::cout << "   ✓ Forward 成功！" << std::endl;
    
    // 检查输出
    std::cout << "8. 检查输出..." << std::endl;
    std::vector<float> h_output(10);
    cudaMemcpy(h_output.data(), d_output, 10 * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cout << "   前5个输出: ";
    for (int i = 0; i < 5; ++i) std::cout << h_output[i] << " ";
    std::cout << std::endl;
    
    std::cout << "\n✅ 全部成功！" << std::endl;
    
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}
