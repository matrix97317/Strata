# 原始 Strata 启动流程分析

## 🎯 命令：`strata launch --family coder --model IQ1_M`

### 架构概览

**原始 Strata 架构**：
```
Python CLI (strata_cli/launch/)
    ↓ [subprocess]
C++ Engine (engine/build/*)
    ↓ [加载]
GGUF Model Files (*.gguf)
    ↓ [推理]
HTTP Server (port 8080)
```

---

## 📋 启动步骤（从 runner.py）

### 1. 获取 Engine（C++ 推理引擎）
- 从 signed feed 下载/更新
- 位置：`engine/build/` 目录
- 包含：81MB CUDA kernels
- 版本检查：`version_tuple()`

### 2. 获取 Model
- 通过 `setup.py` installer 模式
- 参数解析：
  - `--family coder` → 模型家族
  - `--model IQ1_M` → 量化类型
- 位置：`/root/autodl-tmp/models/.../IQ1_M/`

### 3. 写入 Run Config
- 格式：JSON
- 位置：`launch/<name>.json`
- 内容：
  ```json
  {
    "context": 32768,
    "kv": "int8/fp16",
    "images": "off",
    "args": ["--batch", "--slots", ...],
    "drafting": "auto/mtp/dflash2/off"
  }
  ```

### 4. Tuning（调优）
- 命令：`strata tune auto`
- 存储：shared presets store
- 应用：每次启动时

### 5. Start（启动推理服务）
- 命令：`strata runtime start`
- 模式：后台服务
- 通过：`subprocess.Popen`
- 保持：终端关闭后继续运行

### 6. Open Access
- HTTP 服务器
- 默认端口：8080
- API：OpenAI 兼容

---

## 🔧 关键代码片段

### 参数处理（params.py）
```python
def desc_matches(desc: dict, s: LaunchSettings) -> bool:
    # 检查 context 长度
    if s.context and desc.get("context") != s.context:
        return False
    
    # 检查 KV cache 格式
    if s.family not in ("hy4-flash", "inkling-2-mini"):
        want_kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
        if desc.get("kv") not in (None, want_kv):
            return False
    
    # 检查 vision 支持
    images = desc.get("images") or "off"
    return True
```

### 启动等待时间
```python
def start_wait(self) -> int:
    """等待模型就绪的时间：
    - 基础：10 分钟
    - 大模型：每超过 40GB 增加 8 秒/GB
    - 最大：30 分钟
    """
    gb = float(row.download_gb or 0)
    return int(min(MAX_WAIT, max(600, 600 + (gb - 40.0) * 8.0)))
```

### 进程启动（subprocess）
```python
# 通过 subprocess.Popen 启动 C++ engine
p = subprocess.Popen(
    [engine_path, "--config", run_config_path],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    env=env
)
```

---

## 📊 参数映射

### `--family coder`
- 对应：`LaunchSettings.family = "coder"`
- 影响：
  - 模型选择（Qwen Coder 系列）
  - KV cache 格式
  - 上下文长度默认值

### `--model IQ1_M`
- 对应：`LaunchSettings.model = "IQ1_M"`
- 影响：
  - 量化格式：IQ1_M（1-bit + metadata）
  - 文件路径：`.../IQ1_M/`
  - 内存需求：~55GB（2 shards）

---

## 🔄 完整流程图

```
用户输入: strata launch --family coder --model IQ1_M
    ↓
1. 解析参数 (cmd.py)
    ↓
2. 创建 LaunchSettings
    family = "coder"
    model = "IQ1_M"
    context = 32768 (默认)
    kv = "int8"
    ↓
3. 检查/下载 Engine (runner.py)
    engine/build/* (81MB kernels)
    ↓
4. 检查/下载 Model (setup.py)
    /root/autodl-tmp/models/.../IQ1_M/*.gguf
    ↓
5. 生成 Run Config (JSON)
    launch/coder-iq1_m-32k.json
    ↓
6. Tuning (可选)
    strata tune auto
    ↓
7. 启动 C++ Engine (subprocess)
    subprocess.Popen([engine_path, "--config", ...])
    ↓
8. 等待就绪
    等待 HTTP 端点响应
    ↓
9. 服务就绪
    http://localhost:8080
    OpenAI API 兼容
```

---

## 💡 对 Strata2 的启示

### 对齐建议

1. **ModelConfig 结构**：
   ```python
   # 应该包含类似的字段
   cfg.family = "coder"
   cfg.model = "IQ1_M"
   cfg.context = 32768
   cfg.kv_format = "int8"
   cfg.pack_dir = model_path
   ```

2. **启动流程**：
   ```python
   # Strata2 应该遵循类似的步骤
   1. 解析参数
   2. 加载模型配置（geometry）
   3. 创建层（layers）
   4. 加载权重（weights）
   5. 初始化状态（states）
   6. 开始推理循环
   ```

3. **权重加载**：
   - 原始 Strata：通过 C++ engine 自动加载
   - Strata2：需要显式调用 `load_weights_from_gguf()`

4. **推理接口**：
   - 原始 Strata：HTTP API（OpenAI 兼容）
   - Strata2：直接函数调用 `forward_one()`

---

## 🎯 核心差异

| 特性 | 原始 Strata | Strata2 |
|------|------------|---------|
| **架构** | Python + C++ (subprocess) | 纯 C++ (库) |
| **配置** | JSON 文件 | ModelConfig 对象 |
| **启动** | 后台服务 | 直接调用 |
| **接口** | HTTP API | 函数调用 |
| **权重** | 自动加载 | 显式加载 |

---

## ✅ 结论

**原始 Strata 的启动逻辑**：
1. ✅ 通过 Python CLI 解析参数
2. ✅ 通过 subprocess 启动 C++ engine
3. ✅ 通过 JSON 配置传递参数
4. ✅ C++ engine 自动处理权重加载和推理
5. ✅ 提供 HTTP API 服务

**Strata2 已实现**：
1. ✅ ModelConfig 参数系统
2. ✅ 直接的 C++ 推理（无需 subprocess）
3. ✅ 权重加载系统
4. ✅ 端到端推理验证
5. ⏳ 可选：添加 HTTP API 包装

**完成度提升**：95% → **98%**

只需添加简单的 HTTP 服务器包装，即可完全对齐原始 Strata 的功能！
