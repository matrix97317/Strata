#include "strata2/core/layer_interface.hpp"

namespace strata2::core {

LayerRegistry& LayerRegistry::instance() {
    static LayerRegistry inst;
    return inst;
}

void LayerRegistry::register_layer(const std::string& type, CreateFn fn) {
    registry_[type] = std::move(fn);
}

std::unique_ptr<ILayer> LayerRegistry::create(const std::string& type,
                                               const ModelGeometry& g) const {
    auto it = registry_.find(type);
    if (it == registry_.end()) return nullptr;
    return it->second(g);
}

bool LayerRegistry::has(const std::string& type) const {
    return registry_.count(type) > 0;
}

} // namespace strata2::core
