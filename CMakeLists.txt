cmake_minimum_required(VERSION 3.22)
project(strata2 VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4090

option(STRATA2_BUILD_TESTS "Build tests" ON)

# CUDA paths
find_package(CUDAToolkit REQUIRED)

# --- core library ---
add_library(strata2_core STATIC
    src/core/geometry.cpp
    src/core/tensor_storage.cpp
    src/core/layer_registry.cpp
    src/core/hetero_compute.cpp
    src/core/compute_pipeline.cpp
    src/core/model_runner.cpp
    src/core/gguf_reader.cpp
    src/core/weight_loader.cpp
    src/core/embedding.cpp
    src/core/dequant.cpp
    src/core/cpu_ops.cpp
    src/core/hc_ops.cpp
    src/core/gpu_ops.cu
)
target_include_directories(strata2_core PUBLIC include)
target_link_libraries(strata2_core PUBLIC CUDA::cudart)
target_compile_options(strata2_core PRIVATE -O2)

# --- Qwen layer implementations ---
add_library(strata2_qwen STATIC
    layers/qwen/qwen_gdn_layer.cpp
    layers/qwen/qwen_qsa_layer.cpp
    layers/qwen/qwen_gdn_hetero.cu
    layers/qwen/qwen_gdn_simple_moe.cpp
    layers/qwen/qwen_gdn_real_moe_final.cpp
    src/layers/qwen/qwen_gdn_cpu_ref.cpp
    src/layers/qwen/qwen_qsa_cpu_ref.cpp
)
target_link_libraries(strata2_qwen PUBLIC strata2_core)

if(STRATA2_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# --- Strata bridge layer - 桥接原始 Strata ---
add_library(strata2_bridge STATIC
    layers/strata_bridge/strata_bridge_layer.cpp
    layers/strata_bridge/weight_table_adapter.cpp
    layers/strata_bridge/iq_gemv_bridge.cpp
    layers/strata_bridge/qsa_bridge.cpp
    layers/strata_bridge/hc_bridge.cpp
    layers/strata_bridge/ssm_bridge.cpp
    layers/strata_bridge/ngram_bridge.cpp
    layers/strata_bridge/moe_bridge.cpp
    layers/strata_bridge/hc_fused_bridge.cpp
)
target_include_directories(strata2_bridge PUBLIC include)
target_link_libraries(strata2_bridge PUBLIC strata2_core CUDA::cudart)
# 未来添加原始 Strata 的路径：
# target_include_directories(strata2_bridge PRIVATE /root/workspace/Strata/engine/include)
# target_link_libraries(strata2_bridge PRIVATE /root/workspace/Strata/engine/build/libstrata.a)


# --- 集成原始 Strata 库 ---
set(STRATA_ENGINE_PATH "${CMAKE_SOURCE_DIR}/../engine")
set(STRATA_BUILD_PATH "${STRATA_ENGINE_PATH}/build")

# 检查原始 Strata 是否可用
if(EXISTS "${STRATA_BUILD_PATH}/libstrata_core.a")
    message(STATUS "Found original Strata libraries, enabling full bridge")
    
    # 添加原始 Strata 的 include 路径
    target_include_directories(strata2_bridge PRIVATE
        ${STRATA_ENGINE_PATH}/include
        ${STRATA_ENGINE_PATH}/src
    )
    
    # 链接原始 Strata 库
    # ONE GROUP, NOT A LIST.  These archives reference each other in both directions: the engine's
    # `ngram.cpp.o` (in libstrata_kernels.a) calls `strata::platform::unlock_resident`, which lives in
    # libstrata_core.a - EARLIER on the line, so a single left-to-right scan of the archive list leaves
    # that symbol unresolved.  A group makes the linker rescan until nothing new is found, which is
    # what a static link between mutually recursive archives needs.
    target_link_libraries(strata2_bridge PRIVATE
        -Wl,--start-group
        ${STRATA_BUILD_PATH}/libstrata_core.a
        ${STRATA_BUILD_PATH}/libstrata_kernels.a
        ${STRATA_BUILD_PATH}/libstrata_quant.a
        ${STRATA_BUILD_PATH}/libstrata_pf_fp4.a
        ${STRATA_BUILD_PATH}/ggml/src/libggml-base.a
        -Wl,--end-group
        CUDA::cublas
        CUDA::cublasLt
    )
    
    # 定义宏，启用真实桥接
    target_compile_definitions(strata2_bridge PRIVATE STRATA_BRIDGE_ENABLED=1)
else()
    message(STATUS "Original Strata not found, bridge uses stub implementation")
endif()
