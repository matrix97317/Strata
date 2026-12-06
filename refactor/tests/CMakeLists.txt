cmake_minimum_required(VERSION 3.22)

include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

function(add_strata2_test name src)
  add_executable(${name} ${src})
  target_link_libraries(${name}
    strata2_core
    -Wl,--whole-archive strata2_qwen -Wl,--no-whole-archive
    GTest::gtest_main
    CUDA::cudart
  )
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_strata2_test(test_geometry        test_geometry.cpp)
add_strata2_test(test_tensor_storage  test_tensor_storage.cpp)
add_strata2_test(test_layer_interface test_layer_interface.cpp)
add_strata2_test(test_hetero_compute  test_hetero_compute.cpp)
add_strata2_test(test_compute_pipeline test_compute_pipeline.cpp)
add_strata2_test(test_qwen_layers     test_qwen_layers.cpp)
add_strata2_test(test_model_runner    test_model_runner.cpp)
add_strata2_test(test_gguf_reader      test_gguf_reader.cpp)
add_strata2_test(test_e2e_inference    test_e2e_inference.cpp)
add_strata2_test(test_weight_loading   test_weight_loading.cpp)
add_strata2_test(test_weight_parsing   test_weight_parsing.cpp)
add_strata2_test(test_dequant         test_dequant.cpp)
add_strata2_test(test_m1_integration  test_m1_integration.cpp)

# M2 tests
function(add_strata2_test_m2 name src)
  add_executable(${name} ${src})
  target_link_libraries(${name}
    strata2_core
    -Wl,--whole-archive strata2_qwen -Wl,--no-whole-archive
    GTest::gtest_main
    CUDA::cudart
  )
  target_include_directories(${name} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
  )
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_strata2_test_m2(test_m2_dequant        test_m2_dequant.cpp)
add_strata2_test_m2(test_m2_layer_forward  test_m2_layer_forward.cpp)

# M3 tests
function(add_strata2_test_m3 name src)
  add_executable(${name} ${src})
  target_link_libraries(${name}
    strata2_core
    -Wl,--whole-archive strata2_qwen -Wl,--no-whole-archive
    GTest::gtest_main
    CUDA::cudart
  )
  target_include_directories(${name} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
  )
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_strata2_test_m3(test_m3_e2e  test_m3_e2e.cpp)

# M-bridge: GPU kernel validation (requires STRATA_BRIDGE_ENABLED)
function(add_strata2_test_bridge name src)
  add_executable(${name} ${src})
  target_link_libraries(${name}
    strata2_core
    -Wl,--whole-archive strata2_qwen -Wl,--no-whole-archive
    strata2_bridge
    GTest::gtest_main
    CUDA::cudart
  )
  target_include_directories(${name} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    # The engine's headers: a bridge test that pins a kernel has to be able to call the ENGINE's
    # version of it (e.g. native_quantize_q8_1), or the test measures its own copy instead.
    ${CMAKE_SOURCE_DIR}/../engine/include
    ${CMAKE_SOURCE_DIR}/../engine/src
  )
  target_compile_definitions(${name} PRIVATE STRATA_BRIDGE_ENABLED=1)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_strata2_test_bridge(test_weight_parity test_weight_parity.cpp)
add_strata2_test_bridge(test_bridge_gemv test_bridge_gemv.cpp)
add_strata2_test_bridge(test_bridge_qsa  test_bridge_qsa.cpp)
add_strata2_test_bridge(test_m8_e2e  test_m8_e2e.cpp)
add_strata2_test_bridge(test_bridge_hc test_bridge_hc.cpp)
add_strata2_test_bridge(test_bridge_ssm test_bridge_ssm.cpp)
add_strata2_test_bridge(test_moe_input test_moe_input.cpp)
add_strata2_test_bridge(test_moe_bridge test_moe_bridge.cpp)
