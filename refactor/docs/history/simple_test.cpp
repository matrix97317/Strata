// simple_test.cpp - 简单测试CUDA计算
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

__global__ void test_kernel(const float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] * 2.0f + 1.0f;
    }
}

int main() {
    const int n = 10;
    std::vector<float> h_input(n);
    std::vector<float> h_output(n);
    
    // 初始化输入
    for (int i = 0; i < n; ++i) {
        h_input[i] = (float)i;
    }
    
    std::cout << "输入: ";
    for (int i = 0; i < n; ++i) std::cout << h_input[i] << " ";
    std::cout << std::endl;
    
    // GPU计算
    float *d_input, *d_output;
    cudaMalloc(&d_input, n * sizeof(float));
    cudaMalloc(&d_output, n * sizeof(float));
    
    cudaMemcpy(d_input, h_input.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    
    test_kernel<<<1, 32>>>(d_input, d_output, n);
    
    cudaMemcpy(h_output.data(), d_output, n * sizeof(float), cudaMemcpyDeviceToHost);
    
    std::cout << "输出: ";
    for (int i = 0; i < n; ++i) std::cout << h_output[i] << " ";
    std::cout << std::endl;
    
    cudaFree(d_input);
    cudaFree(d_output);
    
    // 检查结果
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        float expected = h_input[i] * 2.0f + 1.0f;
        if (std::abs(h_output[i] - expected) > 0.01f) {
            ok = false;
            break;
        }
    }
    
    if (ok) {
        std::cout << "✅ CUDA计算正确！" << std::endl;
    } else {
        std::cout << "❌ CUDA计算错误" << std::endl;
    }
    
    return 0;
}
