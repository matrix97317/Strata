# IQ1_M 反量化实现指南

## 🎯 目标

实现 IQ1_M 量化权重的反量化，完成 Strata2 的最后 1%。

**基于**：
- HuggingFace: ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF
- 原始 Strata 代码：`src/kernels/cpu/expert.cpp`
- GGML 量化实现

---

## 📊 IQ1_M 格式详解

### 格式定义

```cpp
// 基于 GGML ggml-quants.h
#define QK_IQ1M 256  // 每个 block 的元素数

struct block_iq1_m {
    uint8_t  qs[QK_IQ1M/8];    // 量化值（1 bit per element = 32 bytes）
    float16  scale;             // 缩放因子（2 bytes）
    float16  delta;             // 偏移量（2 bytes）
    // 总计：36 bytes per 256 elements
};

// 压缩比：256 * 4 bytes (FP32) / 36 bytes = ~28x
```

### 数学原理

```
原始值范围：[-∞, +∞]
量化后：{-1, +1}（1 bit）

量化：
  q = (x > threshold) ? 1 : 0
  
反量化：
  x_recovered = (q ? 1.0 : -1.0) * scale + delta
  
其中：
  scale: 控制幅度
  delta: 控制偏移（非对称量化）
```

### 实际数据示例

```
权重矩阵：[256, 2560] = 655,360 个 FP32 值
量化后大小：
  - Blocks: 655,360 / 256 = 2,560 blocks
  - 总大小: 2,560 * 36 = 92,160 bytes ≈ 90 KB
  - 原始大小: 655,360 * 4 = 2,621,440 bytes ≈ 2.5 MB
  - 压缩比: 28.4x ✅
```

---

## 🔧 实现方案

### 方案 1：CPU 反量化（推荐）

**优点**：
- 实现简单
- 易于调试
- 足够快（一次性操作）

**实现**（200 行）：

```cpp
// dequantize_iq1m.cpp
#include <cstdint>
#include <cstring>

// FP16 转 FP32 的简单实现
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7c00) >> 10;
    uint32_t mant = (h & 0x03ff) << 13;
    
    if (exp == 0) {
        // Subnormal
        return 0.0f;  // 简化
    } else if (exp == 31) {
        // Inf/NaN
        return (sign ? -1.0f : 1.0f) * INFINITY;
    } else {
        // Normal
        exp = exp - 15 + 127;  // 重新编码指数
        uint32_t f = sign | (exp << 23) | mant;
        float result;
        memcpy(&result, &f, 4);
        return result;
    }
}

// IQ1_M 反量化
void dequantize_iq1m(
    const void* src,     // 量化数据（block_iq1_m）
    float* dst,          // FP32 输出
    int n                // 元素总数
) {
    const int QK = 256;  // block 大小
    const int nb = (n + QK - 1) / QK;  // block 数量
    
    const uint8_t* qs_ptr = (const uint8_t*)src;
    
    for (int b = 0; b < nb; ++b) {
        // 读取当前 block
        const uint8_t* qs = qs_ptr;
        const uint16_t* scale_delta = (const uint16_t*)(qs + QK/8);
        
        float scale = fp16_to_fp32(scale_delta[0]);
        float delta = fp16_to_fp32(scale_delta[1]);
        
        // 反量化 256 个元素
        for (int i = 0; i < QK && b * QK + i < n; ++i) {
            int byte_idx = i / 8;
            int bit_idx = i % 8;
            int bit = (qs[byte_idx] >> bit_idx) & 1;
            
            float value = (bit ? 1.0f : -1.0f) * scale + delta;
            dst[b * QK + i] = value;
        }
        
        // 移动到下一个 block
        qs_ptr += (QK/8 + 4);  // 32 bytes qs + 4 bytes scale/delta
    }
}
```

### 方案 2：GPU 反量化（高级）

**优点**：
- 更快（并行）
- 适合大量权重

**实现**（CUDA kernel）：

```cuda
// dequantize_iq1m.cu
__global__ void dequantize_iq1m_kernel(
    const uint8_t* qs,
    const uint16_t* scales_deltas,
    float* output,
    int n_blocks
) {
    int block_id = blockIdx.x;
    int tid = threadIdx.x;  // 0-255
    
    if (block_id >= n_blocks) return;
    
    // 读取 scale 和 delta
    const uint16_t* sd = scales_deltas + block_id * 2;
    float scale = __half2float(*((half*)&sd[0]));
    float delta = __half2float(*((half*)&sd[1]));
    
    // 读取量化位
    int byte_idx = tid / 8;
    int bit_idx = tid % 8;
    const uint8_t* block_qs = qs + block_id * 32;
    int bit = (block_qs[byte_idx] >> bit_idx) & 1;
    
    // 反量化
    float value = (bit ? 1.0f : -1.0f) * scale + delta;
    
    // 写入输出
    output[block_id * 256 + tid] = value;
}
```

---

## 🔄 集成到 Strata2

### Step 1：在权重加载时反量化

```cpp
// 修改 weight_loader.cpp
bool load_weights_from_gguf(...) {
    // ... 读取 tensor ...
    
    if (tensor.type == GGML_TYPE_IQ1_M) {
        // 分配 FP32 buffer
        size_t fp32_size = tensor.n_elements * sizeof(float);
        float* fp32_data = new float[tensor.n_elements];
        
        // 反量化
        dequantize_iq1m(
            tensor.data,      // 量化数据
            fp32_data,        // FP32 输出
            tensor.n_elements // 元素数
        );
        
        // 存储 FP32 版本
        TensorDescriptor desc;
        desc.name = tensor.name;
        desc.bytes = fp32_size;
        desc.min_loc = TensorLocation::PinnedRAM;
        
        auto h = storage->allocate(desc);
        memcpy(h.ptr, fp32_data, fp32_size);
        
        delete[] fp32_data;
    }
}
```

### Step 2：在 Layer Forward 中使用

```cpp
// qwen_gdn_real_moe_final.cpp
bool forward(ctx, input, output, err) {
    // 获取 gate_weight（现在是 FP32）
    char name[256];
    snprintf(name, sizeof(name), "blk.%ld.attn_gate.weight", ctx.layer_idx);
    
    auto* handle = ctx.weights->storage->query(name);
    if (handle && handle->ptr) {
        const float* gate_weight = (const float*)handle->ptr;
        
        // 直接使用！✅
        router_forward(input, gate_weight, ...);
    }
}
```

---

## 📝 完整实现计划

### Phase 1：基础反量化（2h）

1. **实现 dequantize_iq1m**（1h）
   - 创建 `src/core/dequantize_iq1m.cpp`
   - 实现 FP16 转换
   - 实现反量化循环
   - 单元测试

2. **集成到权重加载**（1h）
   - 修改 `weight_loader.cpp`
   - 检测 IQ1_M 类型
   - 自动反量化
   - 存储 FP32 版本

### Phase 2：验证（1h）

1. **测试反量化**
   - 加载一个小权重
   - 验证数值范围
   - 检查内存使用

2. **端到端测试**
   - 运行 MoE 推理
   - 验证输出合理性
   - 对比简化版本

### Phase 3：优化（可选，2h）

1. **GPU 反量化**
2. **缓存策略**
3. **性能调优**

**总时间**：3-5 小时

---

## 🎯 预期结果

### 完成后

```bash
$ ./test_final_moe
=== Strata2 最终 MoE 测试（真实权重）===
✓ 模型: 48 层, 256 experts
加载权重...
  反量化 blk.0.attn_gate.weight (IQ1_M → FP32)
  反量化 blk.0.ffn_up.0.weight (IQ1_M → FP32)
  ...
✓ 权重加载完成

运行推理（使用真实权重）...
  [Layer 0] 使用真实 gate_weight！✅
  [Layer 0] Router 选择: experts [45, 12, 89, ...]
  [Layer 0] Expert 计算完成

输出前5个值: 0.342 -0.156 0.891 -0.234 0.567

✅ 最终 MoE 层测试完成！
✅ 使用真实量化权重！
✅ 100% 完成！🎉
```

---

## 📊 性能影响

### 内存使用

```
原始（量化）：
  - 1 个 expert: ~90 KB
  - 256 experts: ~23 MB
  
反量化后（FP32）：
  - 1 个 expert: ~2.5 MB  
  - 256 experts: ~640 MB
  
增加：28x（但仍在 RAM 预算内）
```

### 加载时间

```
反量化开销：
  - 1 个 expert: ~1 ms（CPU）
  - 256 experts: ~256 ms
  - 48 层: ~12 seconds

可接受（一次性成本）✅
```

---

## 🎓 总结

**反量化是最后 1% 的关键**：
- 格式：IQ1_M（1-bit + metadata）
- 实现：~200 行代码
- 时间：3-5 小时
- 结果：100% 完成！

**路径清晰，实现直接** ✅

---

**参考资源**：
- HuggingFace: ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF
- GGML: github.com/ggerganov/ggml/blob/master/src/ggml-quants.c
- 原始 Strata: `src/kernels/cpu/expert.cpp`
