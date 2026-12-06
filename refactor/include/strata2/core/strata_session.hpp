// include/strata2/core/strata_session.hpp
//
// StrataSession wraps the engine's Verifier for persistent multi-call inference.
// It mirrors the construction sequence in tools/verifier_driver.cpp, but init() is
// called once and forward() is called once per token position.
//
// Engine headers are NOT included here — they live only in strata_session.cpp.
#pragma once
#include "model_runner.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace strata2::core {

class StrataSession {
public:
    StrataSession();
    ~StrataSession();

    // Load all engine objects (WeightTable, Verifier, ExpertCache, etc.) from the
    // paths in cfg.  Expensive — call once at startup.
    bool init(const ModelConfig& cfg, std::string& err);

    // Run one forward pass for n_tokens tokens starting at KV-cache position pos.
    // On success, logits_out[0..n_vocab-1] holds the logits for the last token.
    // logits_out may be null if only the Verifier's own argmax is needed.
    bool forward(const int32_t* tokens, int64_t n_tokens, int64_t pos,
                 float* logits_out, std::string& err);

    bool loaded() const;
    int64_t n_vocab() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata2::core
