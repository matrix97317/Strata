// include/strata2/layers/ngram_bridge.hpp
// The engine's PLE n-gram hash, bridged.
//
// WHY THIS EXISTS.  The harness used to carry its own copy of the hash (`compute_ple_rows` in
// test_m8_e2e.cpp): three 64-bit multipliers, sixteen (vocab, offset) pairs, a `%` that must not be a
// mask, and an EOS cut that propagates FORWARD.  Every one of those has a rival reading that still
// produces an index in range, so a second copy is a second chance to be wrong, silently.  The engine
// already exports the function (`strata::kernels::ngram_rows`, engine/include/strata/kernels/ngram.hpp)
// and the bridge already links `libstrata_kernels.a`, so the harness calls it instead.
//
// Contract, copied from the engine's header because it is what a caller gets wrong:
//   tokens  (n_tokens,)    the ubatch's own tokens
//   prev    (n_tokens, 2)  predecessors OLDEST FIRST, `TOKEN_NULL` (-1) where there is none
//   out     (n_tokens,16)  row indices into the PLE table: heads 0..7 are the bigrams, 8..15 the trigrams
//
// Token id 0 is a REAL token; -1 is the null.  A token's own EOS does not cut its own context, only
// the predecessors are examined, and an EOS among them replaces that position AND every older one.
#pragma once
#include <cstdint>

namespace strata2::bridge {

void ple_ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, uint32_t* out16);

}  // namespace strata2::bridge
