// layers/qwen/strata_bridge_example.cpp
// 示例：如何包装原 Strata 的 gdn_layer() 到新框架

/*
 * 这个文件展示了如何把原 Strata 的层函数集成到新的 ILayer 接口。
 * 实际集成时需要：
 * 1. 添加原 Strata 的 engine/ 目录到 include path
 * 2. 链接原 Strata 的核心库
 * 3. 适配数据结构（WeightTable, SessionState, etc.）
 */

#include "strata2/core/layer_interface.hpp"
#include <vector>

// 原 Strata 的头文件（需要正确的 include path）
// #include "strata/core/layer.hpp"
// #include "strata/core/weights.hpp"
// #include "strata/core/geometry.hpp"

namespace strata2::layers::qwen {

using namespace strata2::core;

// ============================================================================
// Step 1: 适配原 Strata 的 WeightTable 到 ITensorStorage
// ============================================================================

class StrataWeightAdapter {
public:
    explicit StrataWeightAdapter(ITensorStorage* storage) : storage_(storage) {}

    // 把 ITensorStorage 的 TensorHandle 转换为原 Strata 的 WeightRef
    // 注意：这需要根据原 Strata 的 WeightRef 结构定义
    /*
    strata::core::WeightRef get_weight(const std::string& name) {
        const auto* handle = storage_->query(name);
        if (!handle) return {};

        strata::core::WeightRef wr;
        wr.data = reinterpret_cast<uint8_t*>(handle->ptr);
        wr.bytes = handle->bytes;

        // 需要从 name 解析出其他字段
        // 例如：blk.5.attn_qkv.weight → layer=5, type=attn_qkv
        // 这些信息在加载时应该存储在 TensorDescriptor 中

        return wr;
    }
    */

private:
    ITensorStorage* storage_;
};

// ============================================================================
// Step 2: 适配原 Strata 的 SessionState 到 ILayer::state
// ============================================================================

struct GdnLayerState {
    // 原 Strata 的 SSM state: [ssm_state_size, ssm_v_heads, ssm_state_size]
    float* ssm_state = nullptr;

    // 原 Strata 的 conv state: [ssm_conv_channels, ssm_d_conv - 1]
    float* conv_state = nullptr;

    // 分配的总字节数
    uint64_t total_bytes = 0;

    ~GdnLayerState() {
        if (ssm_state) {
            cudaFree(ssm_state);
            ssm_state = nullptr;
        }
        // conv_state 实际上是 ssm_state 的一部分，不需要单独释放
    }
};

// ============================================================================
// Step 3: 实现桥接层
// ============================================================================

class StrataBridgedGdnLayer : public ILayer {
public:
    explicit StrataBridgedGdnLayer(const ModelGeometry& g) : geometry_(g) {}

    const char* type_name() const override { return "strata_bridged_gdn"; }

    // ---- State 管理 ----
    uint64_t state_bytes(const ModelGeometry& g, int64_t /*max_tokens*/) const override {
        const int64_t ssm_floats = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        const int64_t conv_floats = g.ssm_conv_channels * (g.ssm_d_conv - 1);
        return sizeof(GdnLayerState) + (ssm_floats + conv_floats) * sizeof(float);
    }

    bool init_state(const ModelGeometry& g, int64_t /*max_tokens*/,
                    void* state_buf, void* stream,
                    std::string& err) override {
        auto* state = new (state_buf) GdnLayerState();

        const int64_t ssm_floats = g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        const int64_t conv_floats = g.ssm_conv_channels * (g.ssm_d_conv - 1);
        const uint64_t total_bytes = (ssm_floats + conv_floats) * sizeof(float);

        if (cudaMalloc(&state->ssm_state, total_bytes) != cudaSuccess) {
            err = "cudaMalloc failed for GDN state";
            return false;
        }

        state->conv_state = state->ssm_state + ssm_floats;
        state->total_bytes = total_bytes;

        // 初始化为 0
        cudaMemsetAsync(state->ssm_state, 0, total_bytes, (cudaStream_t)stream);

        return true;
    }

    void zero_state(void* state_buf, const ModelGeometry& /*g*/, void* stream) override {
        auto* state = reinterpret_cast<GdnLayerState*>(state_buf);
        if (state->ssm_state) {
            cudaMemsetAsync(state->ssm_state, 0, state->total_bytes, (cudaStream_t)stream);
        }
    }

    void release_state(void* state_buf) override {
        auto* state = reinterpret_cast<GdnLayerState*>(state_buf);
        state->~GdnLayerState();  // 调用析构函数，释放 CUDA 内存
    }

    uint64_t scratch_bytes(const ModelGeometry& g) const override {
        // 原 Strata 的 GdnBuffers 大小
        // 需要根据原代码计算准确值
        return (uint64_t)(g.ssm_conv_channels * 4 + g.ssm_value_dim * 4
                          + g.n_embd * 2) * sizeof(float);
    }

    // ---- 核心 forward（桥接到原 Strata）----
    bool forward(const LayerContext& ctx,
                 const float* input,
                 float* output,
                 std::string& err) override {

        // ===== 实际集成时的代码（需要链接原 Strata 库）=====
        /*
        // 1. 准备原 Strata 的 WeightTable
        StrataWeightAdapter adapter(ctx.weights->storage);
        strata::core::WeightTable orig_weights;

        std::string layer_prefix = "blk." + std::to_string(ctx.layer_idx) + ".";

        // 加载这一层的所有权重
        // 注意：这里需要知道原 Strata 期望的权重命名
        // 例如：attn_qkv, attn_o, ffn_gate, ffn_down, etc.

        // 2. 准备 buffers
        strata::core::GdnBuffers buffers;
        buffers.R = const_cast<float*>(input);
        buffers.R_next = output;

        // 分配 scratch buffers（从 ctx 的 scratch 区域）
        // 或者临时 cudaMalloc

        // 3. 获取 state
        auto* gdn_state = reinterpret_cast<GdnLayerState*>(state_buf_from_ctx);

        // 4. 调用原 Strata 的 gdn_layer
        bool success = strata::core::gdn_layer(
            orig_weights,
            *ctx.geometry,  // 需要转换 ModelGeometry 格式
            ctx.layer_idx,
            buffers,
            input,
            output,
            ctx.stream,
            err
        );

        return success;
        */

        // ===== 当前 stub（未集成原 Strata）=====
        // 简单的 passthrough，验证接口正确
        const int64_t n = geometry_.n_embd * ctx.batch_size;
        cudaMemcpyAsync(output, input, n * sizeof(float),
                       cudaMemcpyDeviceToDevice, (cudaStream_t)ctx.stream);
        return true;
    }

private:
    ModelGeometry geometry_;
};

// ============================================================================
// Step 4: 注册桥接层
// ============================================================================

// 实际集成后取消注释
/*
REGISTER_LAYER("strata_bridged_gdn", [](const ModelGeometry& g) {
    return std::make_unique<StrataBridgedGdnLayer>(g);
});
*/

} // namespace strata2::layers::qwen

// ============================================================================
// 使用示例
// ============================================================================

/*
// 在 ModelConfig 中使用桥接层
ModelConfig cfg;
cfg.geometry = ...;
cfg.layer_types = {
    "strata_bridged_gdn",   // 层 0
    "strata_bridged_gdn",   // 层 1
    "strata_bridged_gdn",   // 层 2
    "strata_bridged_qsa",   // 层 3
    // ...
};

ModelRunner runner(cfg);
runner.load(err);

// forward_one 会自动调用每一层的 forward()
// 而 forward() 内部调用原 Strata 的 gdn_layer()
runner.forward_one(tokens, n, logits, err);
*/

// ============================================================================
// 编译指南
// ============================================================================

/*
# 1. 添加原 Strata 的 include path
cmake .. -DSTRATA_ORIGINAL_PATH=/root/workspace/Strata/engine

# 2. 在 CMakeLists.txt 中链接原 Strata 的库
target_link_libraries(strata2_qwen
    strata2_core
    ${STRATA_ORIGINAL_PATH}/build/libstrata_core.a  # 原 Strata 的库
    CUDA::cudart
    CUDA::cublas
)

# 3. 确保原 Strata 的 kernel 可见
# 如果原 Strata 的 kernel 是 header-only，直接 include 即可
# 如果是编译好的 .a/.so，需要链接

# 4. 解决符号冲突（如果有）
# 原 Strata 和新框架可能有同名符号，使用 namespace 隔离
*/
