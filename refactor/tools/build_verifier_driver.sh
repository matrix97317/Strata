#!/bin/sh
# Builds tools/verifier_driver.cpp against the engine's prebuilt static libraries.
# The engine sources are not modified and not compiled here; only its .a files are linked.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
D=${STRATA_ENGINE_BUILD:-$ROOT/../engine/build}
E=${STRATA_ENGINE_ROOT:-$ROOT/../engine}
CUDA=${STRATA_CUDA_ROOT:-/usr/local/cuda-12.8}
DEFS="-DSTRATA_CUBLASLT_MXFP8=1 -DSTRATA_HAVE_DFLASH2=1 -DSTRATA_HAVE_QWEN35=1 -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_PREFILL_FUSED=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=8 -DSTRATA_VERSION=\"0.1.70\""
INC="-I$CUDA/targets/x86_64-linux/include -I$E/include -I$E/third_party/strata-ggml/ggml/src/../include -isystem $CUDA/include"
c++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra $DEFS $INC -c "$HERE/verifier_driver.cpp" -o /tmp/vd.o
cd "$D"
/usr/bin/c++ -O3 -DNDEBUG /tmp/vd.o -o "${OUT:-/tmp/verifier_driver}" \
  -L"$CUDA/targets/x86_64-linux/lib/stubs" -L"$CUDA/targets/x86_64-linux/lib" \
  -Wl,-rpath,"$CUDA/lib64" \
  libstrata_engine.a libstrata_prefill.a libstrata_spec.a "$CUDA/lib64/libcudart.so" \
  libstrata_qwen35.a libstrata_prefill.a libstrata_engine.a "$CUDA/lib64/libcublas.so" \
  "$CUDA/lib64/libcublasLt.so" libstrata_pf_own.a /usr/lib/x86_64-linux-gnu/libcuda.so \
  libstrata_kernels.a libstrata_core.a -ldl libstrata_pf_fp4.a "$CUDA/lib64/libcudart.so" \
  libstrata_kernels_cpu.a ggml/src/libggml-cpu.a ggml/src/libggml-base.a -lm libstrata_quant.a \
  -lcudadevrt -lcudart_static -lrt -lpthread -ldl
echo BUILD_OK
