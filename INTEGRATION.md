# Strata 原始代码集成路线图

## 当前状态（2024-11-29）

### ✅ 已完成
- **核心抽象层**：ITensorStorage, ILayer, IHeteroScheduler, ComputePipeline
- **Qwen 层骨架**：GdnLayer, QsaLayer（包含 state 管理）
- **ModelRunner**：配置驱动的推理引擎
- **GGUF Reader**：从真实模型读取 geometry（已验证 Qwen3.8-Flash-Next）
- **测试覆盖**：9 个套件，100% 通过

### 🚧 待完成（性能对齐原 Strata）

## Phase 1: 权重加载完整实现

### 1.1 GGUF Tensor Data 读取
**目标**：从 GGUF 文件读取所有 tensor 的实际数据（不仅是 metadata）

**原 Strata 参考**：
- `engine/src/core/weights.cpp:176` - `WeightTable::load()`
- `engine/src/core/pinned.cu:600` - expert 权重加载

**实现步骤**：
```cpp
// src/core/weight_loader.cpp 完整实现

1. 解析 GGUF header（✅ 已完成）
2. 计算 alignment 和 data_offset
3. 遍历所有 tensors：
   - 根据名称分类（embedding, norm, attention, expert, lm_head）
   - 分配 storage（调用 ITensorStorage::allocate）
   - 读取 tensor data（mmap 或 fread）
   - 格式转换（如需要）：FP16 → FP32, Q4_0 → native format
   
4. Expert 权重特殊处理：
   - 检测是否需要分片加载（原 Strata 的 FileExpertSource 逻辑）
   - 决定哪些 expert 常驻 VRAM，哪些在 RAM
   - 使用 ITensorStorage 的分级分配
```

**验证点**：
- [ ] 能加载所有 dense 权重（embedding, norms, shared expert）
- [ ] 能加载 expert 权重（支持 split shards）
- [ ] 权重格式正确（shape, dtype）
- [ ] 内存使用符合预期（VRAM vs RAM 分配比例）

---

## Phase 2: 层计算实现（复用原 Strata kernel）

### 2.1 GDN 层桥接

**原 Strata 参考**：
- `engine/src/core/layer.cpp:3800` - `gdn_layer()`
- `engine/src/kernels/cuda/native_moe.hpp` - MoE CUDA kernel

**桥接实现**：
```cpp
// layers/qwen/qwen_gdn_layer.cpp

class QwenGdnLayer : public ILayer {
    bool forward(const LayerContext& ctx,
                 const float* input,
                 float* output,
                 std::string& err) override {
        // 1. 从 ctx.weights->storage 获取权重
        const auto* w_qkv = ctx.weights->storage->query("blk." + 
            std::to_string(ctx.layer_idx) + ".attn_qkv.weight");
        
        // 2. 准备原 Strata 的参数结构
        strata::core::GdnBuffers buffers;
        buffers.R = const_cast<float*>(input);
        buffers.R_next = output;
        // ... 其他 buffer 分配
        
        // 3. 调用原 Strata 的层函数
        strata::core::WeightTable orig_weights;
        // 适配权重格式（从 ITensorStorage 到 WeightTable）
        
        return strata::core::gdn_layer(
            orig_weights,
            ctx.geometry,
            ctx.layer_idx,
            buffers,
            input,
            output,
            ctx.stream,
            err
        );
    }
};
```

**关键挑战**：
- **权重格式适配**：ITensorStorage 的 TensorHandle → 原 Strata 的 WeightRef
- **Buffer 管理**：原 Strata 使用 SessionState，需要适配到 ILayer::state
- **Stream 管理**：确保 CUDA stream 正确传递

**解决方案**：
```cpp
// 创建适配层
class StrataWeightAdapter {
    // 把 ITensorStorage 包装成 WeightTable 接口
    strata::core::WeightRef adapt(const TensorHandle* h) {
        strata::core::WeightRef wr;
        wr.data = h->ptr;
        wr.bytes = h->bytes;
        // ... 填充其他字段
        return wr;
    }
};
```

### 2.2 QSA 层桥接

**原 Strata 参考**：
- `engine/src/core/layer.cpp:4500` - `qsa_layer()`
- `engine/src/kernels/cuda/native_qsa.hpp`

**实现步骤**：
1. 适配 KV cache 管理（原 Strata 的 KvState → ILayer::state）
2. 适配 Indexer（如果模型有）
3. 调用原 Strata 的 qsa_layer()

---

## Phase 3: 端到端推理流程

### 3.1 ModelRunner::forward_one() 完整实现

**目标**：实现完整的 token → logits 流程

```cpp
bool ModelRunner::forward_one(const int32_t* token_ids,
                              int64_t n_tokens,
                              float* logits_out,
                              std::string& err) {
    // 1. Embedding lookup
    // token_ids → R_in [n_embd]
    
    // 2. 层循环
    for (int64_t i = 0; i < geometry_.n_layers; ++i) {
        LayerContext ctx;
        ctx.stream = main_stream_;
        ctx.weights = &layer_weights_[i];
        ctx.geometry = &geometry_;
        ctx.layer_idx = i;
        ctx.token_pos = current_pos_;
        
        // 交替使用 R_in 和 R_out 作为 ping-pong buffer
        const float* in  = (i % 2 == 0) ? R_in : R_out;
        float* out = (i % 2 == 0) ? R_out : R_in;
        
        if (!layers_[i]->forward(ctx, in, out, err)) {
            return false;
        }
    }
    
    // 3. Final norm
    // rms_norm(R_final, norm_weight)
    
    // 4. LM head
    // R_final [n_embd] × lm_head [n_vocab, n_embd]^T → logits [n_vocab]
    
    // 5. Softmax（如果需要采样）
    
    return true;
}
```

### 3.2 验证正确性

**对比基准**：
```bash
# 1. 原 Strata 推理
cd /root/workspace/Strata/engine/build
./strata_cli --model /root/autodl-tmp/models/... --prompt "Hello" --max-tokens 10

# 2. 新框架推理
cd /root/workspace/Strata/refactor/build
./strata2_cli --model /root/autodl-tmp/models/... --prompt "Hello" --max-tokens 10

# 3. 对比输出 token IDs
# 应该完全一致（除了采样的随机性，可以用 temperature=0 确定性采样）
```

**数值验证**：
```cpp
// 在关键点记录中间结果
// - 第一层输出 R[0:10]
// - 第24层输出 R[0:10]
// - 最后一层输出 R[0:10]
// - Final logits[0:10]
// 对比原 Strata 的中间结果，误差应 < 1e-5
```

---

## Phase 4: 性能优化对齐

### 4.1 性能指标对比

**测试场景**：
- **Prefill (prompt processing)**：128 tokens → 第一个 token
- **Decode (token generation)**：1 token → 下一个 token

**原 Strata 基准**（RTX 4090）：
```
Prefill: ~8 ms/token (128 token batch)
Decode: ~15 ms/token (single token)
Total throughput: ~60 tokens/sec
```

**新框架目标**：
```
Prefill: < 10 ms/token (误差 < 25%)
Decode: < 18 ms/token (误差 < 20%)
Total throughput: > 50 tokens/sec
```

### 4.2 性能瓶颈排查

**工具**：
- `nsys profile` - CUDA kernel 时间线
- `nvprof` - kernel 执行时间
- `cudaEventRecord` - 自定义 timing

**常见瓶颈**：
1. **权重传输**：ITensorStorage::fetch() 过慢
   - 解决：预取下一层权重（ComputePipeline 的重叠特性）
   
2. **层调用开销**：虚函数调用 overhead
   - 解决：内联 forward()，或用模板特化
   
3. **Stream 同步**：过多的 cudaStreamSynchronize
   - 解决：使用 event 而非同步，依赖图优化

### 4.3 Expert 加载优化

**原 Strata 策略**：
- 热 expert 常驻 VRAM
- 温 expert 在 PinnedRAM（GPU 可 DMA）
- 冷 expert 在 mmap'd file（按需读取）

**新框架实现**：
```cpp
// 利用 ITensorStorage 的分级分配
for (auto& expert_id : top_experts) {
    TensorDescriptor desc;
    desc.name = "expert." + std::to_string(expert_id);
    desc.preferred_loc = (热度 > 0.8) ? VRAM : PinnedRAM;
    desc.min_loc = MappedSSD;
    
    storage->allocate(desc);
}

// 利用 IHeteroScheduler 的 CPU/GPU 并行
for (auto& expert_id : selected_experts) {
    ComputeTask task;
    task.gpu_fn = [=](void* s) { /* GPU expert kernel */ };
    task.cpu_fn = [=]() { /* CPU expert AVX512 */ };
    task.preferred = (expert_in_vram) ? GPU : CPU;
    
    scheduler->submit(task);
}
```

---

## Phase 5: 完整功能对齐

### 5.1 多模态支持（如果需要）

**原 Strata**：
- `mmproj-Qwen3.8-Flash-Next-BF16.gguf`（视觉编码器）

**新框架**：
```cpp
// 新增 VisionEncoder 层类型
class QwenVisionEncoder : public ILayer { ... };
REGISTER_LAYER("qwen_vision", ...);

// ModelConfig 支持多模态
cfg.has_vision = true;
cfg.vision_model_path = ".../mmproj-....gguf";
```

### 5.2 KV Cache 管理

**原 Strata**：
- `SessionState` 管理所有层的 KV cache
- 支持 cache 复用（prefix caching）

**新框架**：
```cpp
// ILayer::state 包含 KV cache
// ModelRunner 统一管理所有层的 state
class ModelRunner {
    std::vector<void*> layer_states_;  // 每层一个 state buffer
    
    void init_states(int64_t max_tokens) {
        for (auto& layer : layers_) {
            uint64_t sb = layer->state_bytes(geometry_, max_tokens);
            void* buf;
            cudaMalloc(&buf, sb);
            layer->init_state(geometry_, max_tokens, buf, stream_, err);
            layer_states_.push_back(buf);
        }
    }
};
```

---

## 验证清单

### 功能验证
- [ ] 加载真实 Qwen3.8-Flash-Next 模型（55GB GGUF）
- [ ] 单 token 推理成功
- [ ] 多 token 推理成功（生成 100+ tokens）
- [ ] 输出 token IDs 与原 Strata 一致（temperature=0）
- [ ] 中间层输出数值误差 < 1e-5

### 性能验证
- [ ] Prefill 速度误差 < 25%
- [ ] Decode 速度误差 < 20%
- [ ] 内存使用合理（VRAM < 20GB, RAM < 40GB for 48 layers + experts）
- [ ] Expert 加载延迟 < 10ms（从 RAM 到 VRAM）

### 稳定性验证
- [ ] 连续推理 1000 tokens 无崩溃
- [ ] 多轮对话无内存泄漏
- [ ] 多线程并发推理无竞争

---

## 附录：关键文件对照表

| 功能 | 原 Strata | 新框架 (strata2) |
|------|-----------|------------------|
| 权重加载 | `weights.cpp:176` | `weight_loader.cpp` |
| GDN 层 | `layer.cpp:3800` | `qwen_gdn_layer.cpp` |
| QSA 层 | `layer.cpp:4500` | `qwen_qsa_layer.cpp` |
| Expert 加载 | `pinned.cu:600`, `expert_source.cpp` | `ITensorStorage::fetch()` |
| CPU/GPU 并行 | `expert_source.cpp:450` doorbell | `IHeteroScheduler` |
| 推理引擎 | `q36_engine.cu:200` | `ModelRunner::forward_one()` |
| 配置解析 | `geometry.hpp` (compile-time) | `gguf_reader.cpp` (runtime) |

---

## 下一步行动

**优先级 P0（核心功能）**：
1. 完成 `weight_loader.cpp` 的 tensor data 读取
2. 实现 GDN 层桥接（调用原 Strata 的 `gdn_layer`）
3. 实现 QSA 层桥接
4. 完成 `ModelRunner::forward_one()` 端到端流程

**优先级 P1（性能对齐）**：
5. 优化权重传输（预取 + 重叠）
6. Expert 加载策略优化
7. 性能 profiling 和瓶颈排查

**优先级 P2（扩展功能）**：
8. 多模态支持
9. Prefix caching
10. 批处理推理

**预估时间**：
- P0: 2-3 天（熟悉原代码 + 桥接实现）
- P1: 1-2 天（profiling + 优化）
- P2: 1 天
- **Total: ~1 周完整对齐**
