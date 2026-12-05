// include/strata2/core/weight_loader.hpp
#pragma once
#include <string>

namespace strata2::core {

class ITensorStorage;
struct ModelGeometry;

// 从 GGUF 文件加载权重到 storage
bool load_weights_from_gguf(const std::string& gguf_path,
                            ITensorStorage* storage,
                            const ModelGeometry& geom,
                            std::string& err);

} // namespace strata2::core
