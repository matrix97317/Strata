// layers/strata_bridge/ngram_bridge.cpp
// One call, no state: the engine's `ngram_rows` with the artifact's own constants.
#include "strata2/layers/ngram_bridge.hpp"

#ifdef STRATA_BRIDGE_ENABLED
#include "strata/kernels/ngram.hpp"

namespace strata2::bridge {

void ple_ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, uint32_t* out16) {
    // `ple_artifact_consts()` is the sixteen heads' vocab sizes and offsets as the artifact carries
    // them (20000003, 20000023, ... - NOT 20000003+10*i, which is what the reference's selftest uses).
    // Built once: it is a constant table and `ngram_rows` only reads it.
    static const strata::kernels::PleConsts consts = strata::kernels::ple_artifact_consts();
    strata::kernels::ngram_rows(tokens, prev, n_tokens, consts, out16);
}

}  // namespace strata2::bridge

#else  // no engine: a stub that is obviously wrong rather than quietly plausible

#include <cstdio>

namespace strata2::bridge {

void ple_ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, uint32_t* out16) {
    (void) tokens; (void) prev; (void) n_tokens;
    std::fprintf(stderr, "ple_ngram_rows: built without STRATA_BRIDGE_ENABLED, refusing to guess\n");
    for (int i = 0; i < n_tokens * 16; ++i) out16[i] = 0u;
}

}  // namespace strata2::bridge

#endif
