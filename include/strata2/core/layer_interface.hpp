// strata2/core/layer_interface.hpp
// ILayer：单层前向传播的统一接口。
// 新模型只需实现这个接口，无需修改核心循环。
#pragma once
#include "geometry.hpp"
#include "tensor_storage.hpp"
#include <cstdint>
#include <string>
#include <memory>
#include <functional>
#include <unordered_map>

namespace strata2::core {

struct LayerWeights {
    ITensorStorage* storage = nullptr;
    int64_t         layer_idx = -1;
};

struct LayerContext {
    void*               stream      = nullptr;
    const LayerWeights* weights     = nullptr;
    const ModelGeometry* geometry   = nullptr;
    int64_t             layer_idx   = -1;
    int64_t             token_pos   = 0;
    int64_t             batch_size  = 1;
};

class ILayer {
public:
    virtual ~ILayer() = default;

    virtual bool forward(const LayerContext& ctx,
                         const float* input,
                         float* output,
                         std::string& err) = 0;

    virtual uint64_t state_bytes(const ModelGeometry& g,
                                 int64_t max_tokens) const = 0;
    virtual bool     init_state(const ModelGeometry& g,
                                int64_t max_tokens,
                                void* state_buf,
                                void* stream,
                                std::string& err) = 0;
    virtual void     zero_state(void* state_buf,
                                const ModelGeometry& g,
                                void* stream) = 0;
    virtual void     release_state(void* state_buf) = 0;

    virtual uint64_t scratch_bytes(const ModelGeometry& g) const = 0;
    virtual const char* type_name() const = 0;
};

class LayerRegistry {
public:
    using CreateFn = std::function<std::unique_ptr<ILayer>(const ModelGeometry&)>;

    static LayerRegistry& instance();

    void register_layer(const std::string& type, CreateFn fn);
    std::unique_ptr<ILayer> create(const std::string& type,
                                   const ModelGeometry& g) const;
    bool has(const std::string& type) const;

private:
    std::unordered_map<std::string, CreateFn> registry_;
};

#define REGISTER_LAYER(type_str, create_lambda) \
    static bool _reg_##__LINE__ = []{ \
        strata2::core::LayerRegistry::instance().register_layer( \
            type_str, create_lambda); \
        return true; \
    }()

} // namespace strata2::core
