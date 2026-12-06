# Strata2

Strata2 is a readable entry point and precision oracle for the Strata inference engine. It reuses the engine's own kernels and CUDA graph verbatim — no kernel reimplementation. Its primary job is to give downstream callers a clean C++ and Python API into the engine's single-token decode path, with 22 ctest cases that guard bit-parity against the engine's golden output (cosine 1.000000000000, max_abs 0).

## Quick start

```sh
# Build the verifier driver (links the engine's prebuilt .a files, no recompile)
cd /root/workspace/Strata/refactor
sh tools/build_verifier_driver.sh

# Show model and hardware info
python3 py/strata2_cli.py info

# Generate tokens from a prompt
python3 py/strata2_cli.py generate "def fib(n):" --max-new 24

# Benchmark the decode path
python3 py/strata2_cli.py bench --prompt "def fib(n):" --gen 32
```

The engine has to be built first, once. See [docs/BUILD_ENGINE.md](docs/BUILD_ENGINE.md) for the configure and build commands, the artefacts Strata2 links against, and the three gotchas.
The pack and the expert profile it reads are made by the engine's tooling, not here: [docs/INPUTS.md](docs/INPUTS.md).

To run the C++ test suite:
```sh
cmake --build build -j && ctest --test-dir build
```

## How it works

- **Bridge layer calls engine functions directly.** `layers/strata_bridge/` holds thin C++ wrappers around `strata::core::*` and `strata::kernels::*`. No arithmetic is reimplemented here; every number comes from the engine.
- **`ModelRunner` wraps `StrataSession`, which wraps `Verifier`.** `StrataSession::init()` runs the same construction sequence as `tools/verifier_driver.cpp` (itself mirroring `engine/src/program/generate.cpp`). `StrataSession::forward()` calls `Verifier::run()` once per token at an advancing KV-cache position.
- **22 ctest cases guard bit-parity.** The bridge tests (`test_m8_e2e`, `test_bridge_gemv`, `test_bridge_qsa`, `test_bridge_hc`, `test_bridge_ssm`, `test_moe_bridge`) compare Strata2 output against engine reference values and must all pass before any change is merged.

## Repo layout

| Directory | Contents |
|-----------|----------|
| `src/` | Core C++ library: `model_runner`, `strata_session`, `dequant`, geometry, weight loader, ops |
| `include/` | Public headers (`strata2/core/`) |
| `layers/strata_bridge/` | Engine bridge: `WeightTable` adapter, kernel shims for QSA/GDN/MoE/HC/SSM |
| `tests/` | 22 ctest cases covering geometry, dequant, layers, bridge parity, and E2E |
| `tools/` | `verifier_driver.cpp` (the golden single-token probe) and its build script |
| `py/` | `strata2_cli.py` — tokenize, invoke the driver, decode and report |

## What it is not

- **Not a reimplementation of the engine's kernels.** All CUDA and CPU arithmetic runs inside the engine's own `.a` archives. Strata2 calls them, it does not duplicate them.
- **Not a multi-backend system.** There is one inference path: the engine's Verifier on the GPU the engine was built for.
- **Speed comes from the engine, not from Strata2.** The decode window, the expert cache, the CUDA graph capture, and the native kernel set are all the engine's. Strata2 adds only the construction glue and the Python CLI.
