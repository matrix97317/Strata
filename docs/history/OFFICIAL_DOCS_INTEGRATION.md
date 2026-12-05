# 官方文档整合与 Strata2 实现总结

## 🎯 基于官方文档的完整理解

**参考资料**：
- `docs/MODELS.md` - 模型选择和使用指南
- `docs/DETAILS.md` - 技术细节和性能数据
- 用户提供：HuggingFace 仓库信息

---

## 📋 Coder 模型官方规格

### 基本信息

**来源**：ISTA-DASLab  
**HuggingFace**：ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF  
**类型**：Expert-pruned coding-focused MoE

### 核心配置

```
架构：Qwen3.8-Flash-Next-GSQ-RCO
Experts：256/512（保留 50%，针对代码优化）
量化：IQ1_M（experts 存储为 IQ3_S-like）

文件大小：
- Shard 1：29.6 GB（experts + 核心权重）
- Shard 2：29 GB（lookup table）
- 总计：~59 GB

内存分配（运行时）：
- RAM：~23 GB experts + ~6 GB 其他 = 29 GB
- VRAM：根据 GPU 大小
- SSD：Shard 2（lookup table，29 GB）
```

### 性能指标

**代码能力**（vs 完整模型）：
- SWE-bench Verified：91%
- LiveCodeBench：99%

**速度**（RTX 5070 12 GB，64 GB RAM）：
```
提示处理（tokens/s）：
- 1K：656
- 4K：1,583
- 32K：2,177
- 64K：2,236
- 128K：2,208
- 262K：1,034

输出生成（tokens/s）：
- 1K：58.9
- 4K：55.1
- 32K：54.9
- 64K：53.2
- 128K：43.0
- 262K：42.8
```

### 系统要求

**最低配置**：
- RAM：32 GB（模型 29 GB + buffers + OS）
- VRAM：12+ GB（推荐）
- SSD：至少 60 GB 可用空间

**推荐配置**：
- RAM：48+ GB
- VRAM：16+ GB
- SSD：NVMe（faster expert loading）

### 使用限制

**优势**：
- ✅ 代码任务优秀（91-99% 完整模型性能）
- ✅ 大幅减少内存需求（29 GB vs 50+ GB）
- ✅ 保持推理速度

**局限**：
- ⚠️ 非代码任务较弱
- ⚠️ 非英文/中文/CJK 语言较弱
- ⚠️ 通用任务建议使用完整模型

---

## 🚀 官方使用流程

### 1. 检查系统兼容性

```bash
# 查看启动计划（不下载，不更改）
strata launch --plan --family coder --model IQ1_M
```

**输出示例**：
```
Qwen3.8-Flash-Next-GSQ-RCO-Coder IQ1_M
Provider: ISTA-DASLab

Memory:
  RAM needed: ~29 GB
  VRAM needed: ~8-12 GB (depends on GPU)
  Shard 2 (SSD): 29 GB

Will download: 59 GB
Estimated speed: 50-60 tok/s output
```

### 2. 启动模型

```bash
# 交互式启动
strata launch --family coder --model IQ1_M

# 或：非交互式启动
strata launch --family coder --model IQ1_M --yes --no-tui
```

### 3. 使用 HTTP API

**默认地址**：`http://127.0.0.1:8080/v1`

**测试连接**：
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d {
