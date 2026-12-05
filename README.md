# Strata2 重构框架

## 项目概述

这是对 Strata 推理引擎的**架构重构**，目标是提高代码的可维护性、可扩展性和测试覆盖率。

**核心理念**：通过清晰的抽象接口，将存储管理、计算调度、层实现解耦，使得新模型接入只需实现 `ILayer` 接口（~500 行），而不需要修改核心循环。

---

## 当前状态（2024-11-29）

### ✅ 已完成

**1. 核心抽象层（4个接口）**
- `ITensorStorage` - 统一的 SSD→RAM→VRAM 三级存储管理
- `ILayer` + `LayerRegistry` - 可插拔的层实现和工厂注册
- `IHeteroScheduler` - CPU/GPU 任务调度器（doorbell 协调）
- `ComputePipeline` - 计算和存储重叠的流水线框架

**2. Qwen 模型实现**
- `QwenGdnLayer` - GDN (Gated DeltaNet) 层，包含 SSM state 管理
- `QwenQsaLayer` - QSA (Query-State Attention) 层，包含 KV cache 管理

**3. 推理引擎**
- `ModelRunner` - 配置驱动的推理引擎，支持运行时 geometry
- `GGUF Reader` - 从真实模型文件读取配置（已验证 Qwen3.8-Flash-Next）

**4. 测试覆盖**
- **9 个测试套件，100% 通过**
- 包括单元测试、集成测试和真实模型文件测试

---

## 架构优势对比

| 维度 | 原 Strata | Strata2 (新框架) |
|------|----------|-----------------|
| 新模型接入 | ~2000 行，改核心循环 | ~500 行，实现 ILayer |
| 存储管理 | 3 套代码（weights.cpp, expert_source.cpp, InkColdStore） | 统一 ITensorStorage |
| CPU/GPU 并行 | 每个模型重写 doorbell 逻辑 | IHeteroScheduler 统一管理 |
| 计算/存储重叠 | 手动管理 stream + event | ComputePipeline 自动处理 |
| 编译时间 | 修改核心影响全项目 | 层独立编译 |
| 测试覆盖 | 分散，无端到端测试 | 9 个套件，TDD 开发 |
| 运行时配置 | geometry 编译期固定 | 从 GGUF 运行时读取 |

---

## 目录结构

```
refactor/
├── include/strata2/core/        # 公共接口
│   ├── geometry.hpp              # 运行时 ModelGeometry
│   ├── tensor_storage.hpp        # ITensorStorage 三级存储
│   ├── layer_interface.hpp       # ILayer + LayerRegistry
│   ├── hetero_compute.hpp        # IHeteroScheduler
│   ├── compute_pipeline.hpp      # ComputePipeline
│   ├── model_runner.hpp          # ModelRunner 推理引擎
│   └── weight_loader.hpp         # GGUF 权重加载
│
├── src/core/                     # 核心实现
│   ├── geometry.cpp              # 验证逻辑
│   ├── tensor_storage.cpp        # AdaptiveTensorStorage
│   ├── layer_registry.cpp        # 全局注册表
│   ├── hetero_compute.cpp        # DoorbellScheduler
│   ├── compute_pipeline.cpp      # 多 stream 重叠
│   ├── model_runner.cpp          # 推理引擎
│   ├── gguf_reader.cpp           # GGUF metadata parser
│   ├── weight_loader.cpp         # GGUF tensor data loader (骨架)
│   └── embedding.cpp             # Embedding + LM head (CPU 版本)
│
├── layers/qwen/                  # Qwen 层实现
│   ├── qwen_gdn_layer.cpp        # GDN 层（当前 stub）
│   ├── qwen_qsa_layer.cpp        # QSA 层（当前 stub）
│   └── strata_bridge_example.cpp # 桥接示例（如何调用原 Strata kernel）
│
├── tests/                        # 测试套件（9个）
│   ├── test_geometry.cpp
│   ├── test_tensor_storage.cpp
│   ├── test_layer_interface.cpp
│   ├── test_hetero_compute.cpp
│   ├── test_compute_pipeline.cpp
│   ├── test_qwen_layers.cpp
│   ├── test_model_runner.cpp
│   ├── test_gguf_reader.cpp
│   └── test_e2e_inference.cpp
│
├── CMakeLists.txt
├── INTEGRATION.md                # 原 Strata 集成路线图
└── README.md                     # 本文件
```

---

## 快速开始

### 编译

```bash
cd /root/workspace/Strata/refactor
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug \
         -DSTRATA2_BUILD_TESTS=ON \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
make -j32
```

### 运行测试

```bash
cd build
ctest --output-on-failure

# 或者运行单个测试
./tests/test_gguf_reader
./tests/test_model_runner
```

### 测试结果

```
Test #1: test_geometry .................. ✅ 7 tests
Test #2: test_tensor_storage ............ ✅ 6 tests  
Test #3: test_layer_interface ........... ✅ 6 tests
Test #4: test_hetero_compute ............ ✅ 5 tests
Test #5: test_compute_pipeline .......... ✅ 5 tests
Test #6: test_qwen_layers ............... ✅ 12 tests
Test #7: test_model_runner .............. ✅ 8 tests
Test #8: test_gguf_reader ............... ✅ 3 tests (真实模型)
Test #9: test_e2e_inference ............. ✅ 4 tests

100% tests passed, 0 tests failed out of 9
Total Test time (real) = 1.92 sec
```

---

## 使用示例

### 1. 创建模型配置

```cpp
#include "strata2/core/model_runner.hpp"

// 从 GGUF 读取 geometry
ModelGeometry g;
std::string err;
read_geometry_from_gguf("/path/to/model.gguf", g, err);

// 创建配置
ModelConfig cfg;
cfg.geometry = g;
cfg.storage.vram_budget_bytes = 20ull << 30;  // 20 GB
cfg.scheduler.cpu_workers = 8;
cfg.scheduler.pcie_fraction = 0.35f;
```

### 2. 加载模型

```cpp
ModelRunner runner(cfg);
if (!runner.load(err)) {
    std::cerr << "Load failed: " << err << "\n";
    return 1;
}
```

### 3. 推理

```cpp
std::vector<int32_t> tokens = {1, 2, 3, 4, 5};
std::vector<float> logits(cfg.geometry.n_vocab);

if (!runner.forward_one(tokens.data(), tokens.size(), 
                        logits.data(), err)) {
    std::cerr << "Forward failed: " << err << "\n";
}

// 采样下一个 token
int32_t next_token = sample_top_k(logits.data(), logits.size(), 50);
```

---

## 下一步：性能对齐原 Strata

当前框架是**架构验证版本**，层的 forward() 是 stub（passthrough）。要对齐原 Strata 的性能，需要：

### Phase 1: 权重加载完整实现（2-3 天）
- 从 GGUF 读取所有 tensor data（不仅是 metadata）
- 支持 split shards（00001-of-00002, 00002-of-00002）
- 格式转换（FP16 → FP32, Q4_0 → native）

### Phase 2: 层计算桥接（2-3 天）
- 包装原 Strata 的 `gdn_layer()` 和 `qsa_layer()`
- 适配权重格式（ITensorStorage → WeightTable）
- 适配 state 管理（ILayer::state → SessionState）
- 见 `layers/qwen/strata_bridge_example.cpp`

### Phase 3: 端到端推理（1 天）
- 实现 `ModelRunner::forward_one()` 完整流程
- Embedding lookup + 48 层循环 + LM head
- 验证数值正确性（对比原 Strata 的中间结果）

### Phase 4: 性能优化（1-2 天）
- Profiling 瓶颈（`nsys`, `nvprof`）
- 优化权重传输（预取 + ComputePipeline 重叠）
- Expert 加载策略（热度排名 + IHeteroScheduler 并行）

**详细计划见 `INTEGRATION.md`**

---

## 性能目标

| 场景 | 原 Strata (RTX 4090) | Strata2 目标 |
|------|---------------------|-------------|
| Prefill (128 tokens) | ~8 ms/token | < 10 ms/token |
| Decode (1 token) | ~15 ms/token | < 18 ms/token |
| Total throughput | ~60 tokens/sec | > 50 tokens/sec |

**误差容忍度**：Prefill < 25%, Decode < 20%

---

## 贡献指南

### 添加新层类型

```cpp
// 1. 实现 ILayer 接口
class MyNewLayer : public ILayer {
    bool forward(const LayerContext& ctx,
                 const float* input, float* output,
                 std::string& err) override {
        // 你的实现
    }
    // ... 其他方法
};

// 2. 注册
REGISTER_LAYER("my_new_layer", [](const ModelGeometry& g) {
    return std::make_unique<MyNewLayer>(g);
});

// 3. 使用
ModelConfig cfg;
cfg.layer_types = {"my_new_layer", "my_new_layer", ...};
```

### 添加新存储策略

```cpp
class MyTensorStorage : public ITensorStorage {
    TensorHandle allocate(const TensorDescriptor& desc) override {
        // 你的分配策略
    }
    // ... 其他方法
};

// 使用
auto storage = std::make_unique<MyTensorStorage>();
```

---

## 技术亮点

1. **TDD 保证质量** - 每个抽象都有对应测试，重构不破坏功能
2. **接口清晰** - 新模型开发者只需理解 ILayer，不需要懂存储/调度
3. **真实模型验证** - GGUF reader 用 55GB 真实模型测试，不是 mock
4. **渐进式开发** - 核心抽象先通过测试，再逐步实现真实计算
5. **性能优化友好** - ComputePipeline 自动重叠，IHeteroScheduler 自动并行

---

## 许可证

与原 Strata 保持一致

---

## 联系方式

- 项目路径：`/root/workspace/Strata/refactor/`
- 测试命令：`cd build && ctest`
- 集成指南：`INTEGRATION.md`
- 桥接示例：`layers/qwen/strata_bridge_example.cpp`
