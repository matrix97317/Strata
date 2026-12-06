# Building the Strata engine

Strata2 does not compile the engine's sources. It links the engine's prebuilt
static libraries. So the engine is built once, on its own, into `engine/build`,
and Strata2 compiles against that.

Everything below was run on the machine this checkout lives on: RTX 4090
(compute capability 8.9, 49 GB), CUDA 12.8 (V12.8.93), CMake 3.22.1.

## What you need

| | Value on this machine | Requirement |
|---|---|---|
| GPU | RTX 4090, compute capability 8.9 | sm_80 or newer. The build refuses anything older: the kernels use tf32 mma and bf16 math |
| CUDA | `/usr/local/cuda-12.8` | 12.x with nvcc |
| CMake | 3.22.1 | 3.22 or newer |
| Compiler | g++ | C++20 |
| Disk | the current build directory is 361 MB | a few GB free; `libstrata_kernels.a` alone is 84 MB |

## 1. Configure

```sh
cd /root/workspace/Strata

cmake -S engine -B engine/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native
```

- `STRATA_ENABLE_CUDA=ON` — without it you get the CPU-only build. It runs, it is
  tens of times slower, and Strata2 cannot use it.
- `CMAKE_CUDA_ARCHITECTURES=native` — builds for the card in the machine. Set an
  explicit value (`89` here) only when building for a different card.
- `-B engine/build` — keep this directory name. `refactor/CMakeLists.txt` and
  `tools/build_verifier_driver.sh` both look in `../engine/build`. Anywhere else,
  every Strata2 build needs environment variables.

## 2. Build

```sh
cmake --build engine/build --target strata -j$(nproc)
```

`--target strata` is enough. The `.a` archives are dependencies of that binary
and are built along with it; there is no separate library target to ask for.

A clean build's duration has not been measured on this machine, so no number is
given here.

## 3. Check that it worked

Fast, no model needed:

```sh
engine/build/strata 2>&1 | head -2
```

```
strata: sm_89 (Ada): 17 exact speed switches on by default (STRATA_SM89_PERF=0 turns them off ...)
```

That line means CUDA was compiled in and the architecture was read correctly.
Bare `strata` then prints the usage text and exits; that is expected.

A real run needs a pack and the model shards, and its command line is long
(`--pack`, `--native SHARD1`, two `--native-dense-gguf`, `--native-head-gguf`,
`--ple-gguf`). To check the whole path instead, ask the Terminal what it would
do — it prints the plan and changes nothing:

```sh
strata launch --plan --family qwen --model q2_0
```

## 4. What the build leaves behind

| Path | Size | Used by |
|---|---|---|
| `engine/build/strata` | 96 MB | the engine's own command line |
| `engine/build/libstrata_*.a` (10 archives) | 205 MB together | Strata2, at link time |
| `engine/build/ggml/src/libggml-cpu.a`, `libggml-base.a` | — | the same |
| `engine/include/`, `engine/third_party/strata-ggml` | — | Strata2, at compile time |

## 5. Feed it to Strata2

```sh
cd /root/workspace/Strata/refactor
sh tools/build_verifier_driver.sh
```

The script finds `../engine/build` on its own and finishes in seconds. When the
engine lives somewhere else, override the three paths it uses:

```sh
STRATA_ENGINE_BUILD=/path/to/engine/build \
STRATA_ENGINE_ROOT=/path/to/engine \
STRATA_CUDA_ROOT=/usr/local/cuda-12.8 \
sh tools/build_verifier_driver.sh
```

## 6. Three things that bite

**Do not pass the `generate` subcommand.** The usage text prints
`strata generate --pack DIR --tokens ...`, but this build's parser rejects the
word: `strata generate ...` exits 2 with `unknown argument: generate`. Pass the
flags alone; generate is the default subcommand.

**Leave `GGML_CUDA` off.** The cache on this machine has `GGML_CUDA:BOOL=OFF`.
CUDA work goes through Strata's own kernels (`strata_pf_own`,
`strata_kernels`); ggml serves the CPU side only. Turning it on puts two kernel
sets on the same code path.

**A change to the engine's sources breaks the contract with Strata2.**
`tools/build_verifier_driver.sh` says it in its first three lines: the engine's
sources are not modified and not compiled there, only its `.a` files are linked.
Strata2's bit-parity tests are a claim about *this* engine build. Change the
engine and that claim has to be measured again.

## Where the numbers come from

Sizes are `du -sh engine/build` and `ls -l` on the built files in this checkout.
Versions are `nvidia-smi`, `nvcc --version` and `cmake --version`. The
configuration quoted above is read from `engine/build/CMakeCache.txt` as this
machine has it. Build duration was not measured and is not claimed.
