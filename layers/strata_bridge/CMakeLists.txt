# Strata bridge layer - 桥接原始 Strata 的实现

add_library(strata2_bridge STATIC
    strata_bridge_layer.cpp
)

target_include_directories(strata2_bridge PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    # 未来添加原始 Strata 的 include 路径
    # ${STRATA_ORIGINAL_PATH}/include
)

target_link_libraries(strata2_bridge PUBLIC
    strata2_core
    CUDA::cudart
    # 未来添加原始 Strata 的库
    # ${STRATA_ORIGINAL_PATH}/build/libstrata_core.a
)
