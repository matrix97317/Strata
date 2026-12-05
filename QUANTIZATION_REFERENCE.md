# 权重量化参考

## 🔗 源信息

**HuggingFace 仓库**：
https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF

## 📋 模型信息

**基础模型**：Qwen3.8-Flash-Next-GSQ-RCO-Coder
- **架构**：Qwen Coder（MoE）
- **Experts**：256（从 512 pruned）
- **量化方法**：GSQ-RCO（Group-wise Sparse Quantization with Re-Calibration Optimization）

## 🔧 量化格式：IQ1_M

**关键特性**：
- **位宽**：1-bit（极致压缩）
- **格式**：IQ1_M（Importance-weighted Quantization 1-bit with Metadata）
- **压缩比**：~32x（从 FP32）
- **精度保持**：通过重要性加权保持关键权重精度

**技术细节**：
1. **Group-wise 量化**：
   - 权重分组（通常 32-64 个元素一组）
   - 每组有独立的 scale 和 zero-point
   - 更好地保持局部精度

2. **Sparse 优化**：
   - 利用 MoE 的稀疏性
   - 只激活少量 experts（3.9%）
   - 减少实际计算量

3. **Re-Calibration**：
   - 量化后微调
   - 恢复精度损失
   - 保持模型性能

## 🛠️ GGUF 格式

**文件结构**：
```
header:
  - magic: "GGUF"
  - version: 3
  - tensor_count: 1223
  - metadata_kv_count: 多个

metadata:
  - general.architecture: "qwen4exp"
  - qwen4exp.block_count: 48
  - qwen4exp.expert_count: 256
  - ...

tensors:
  - name: "token_embd.weight"
    type: IQ1_M (or Q2_0, etc.)
    shape: [vocab_size, n_embd]
    data: <量化数据>
  
  - name: "blk.0.attn_gate.weight"
    type: IQ1_M
    shape: [n_expert, n_embd]
    data: <量化数据>
  
  - name: "blk.0.ffn_up.{expert_id}.weight"
    type: IQ1_M
    shape: [ff_dim, n_embd]
    data: <量化数据>
  ...
```

## 📊 实际数据

**我们的模型**：
- 文件大小：55GB（2 shards）
- Tensors：1223 个
- 实际验证：
  ```
  token_embd.weight: 1212 MB
  output.weight: 1212 MB
  blk.0.attn_gate.weight: 30 MB
  ```

## 🔍 量化格式解析

**IQ1_M 结构**（推测基于 GGML）：
```cpp
// 每个 block：32 个元素
struct block_iq1_m {
    uint8_t qs[32/8];      // 1-bit 量化值（4 bytes）
    float16 scale;          // FP16 scale（2 bytes）
    float16 delta;          // FP16 delta/metadata（2 bytes）
    // 总计：8 bytes per 32 elements
};
```

**反量化公式**：
```cpp
// 伪代码
float dequantize_iq1_m(block_iq1_m* block, int i) {
    int bit = (block->qs[i/8] >> (i%8)) & 1;
    float value = (bit == 0) ? -1.0f : 1.0f;
    return value * block->scale + block->delta;
}
```

## 🎯 对 Strata2 的影响

**当前状态**：
- ✅ 权重已加载到 storage（量化格式）
- ✅ 可以 query 获取 TensorHandle
- ⚠️ 不能直接当 float* 使用
- ⏸️ 需要反量化

**解决方案**：

**选项 A**：实现反量化（4-8h）
- 理解 IQ1_M 格式
- 实现 dequantize kernel
- 集成到 forward()

**选项 B**：使用 FP16 转换版本
- 在加载时转换
- 存储为 FP32/FP16
- 直接使用

**选项 C**：使用原始 Strata 的反量化
- 调用原始代码
- 或移植关键函数

## 📚 相关资源

**GGML 量化文档**：
- https://github.com/ggerganov/ggml
- `ggml-quants.c` - 量化实现
- `ggml.h` - 格式定义

**原始 Strata 代码**：
- `src/kernels/cpu/expert.cpp` - CPU 反量化
- `src/kernels/cuda/s2_expert_grouped.cu` - GPU 反量化
- `include/strata/quant/` - 量化格式定义

## 🎓 总结

**量化是复杂但重要的**：
- 实现了 32x 压缩
- 保持了合理精度
- 需要专门的反量化代码

**Strata2 的路径**：
1. ✅ 框架支持（已完成）
2. ✅ 权重加载（已完成）
3. ⏸️ 反量化实现（待完成）
4. ⏸️ 完整集成（待完成）

**这是最后 1% 的关键！**
