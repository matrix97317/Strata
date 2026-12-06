// End-to-end: does the Strata2 architecture actually run the Strata engine?
//
// Every other test in this directory either exercises Strata2's own arithmetic
// or calls engine functions through the bridge. This one goes through the
// architecture's own entry point:
//
//     ModelRunner::load()      -> StrataSession::init()    -> engine Verifier
//     ModelRunner::forward_one -> StrataSession::forward() -> Verifier::run()
//
// and judges the result against the engine's own dump, not against Strata2's.
// If the wiring breaks -- a step dropped from the construction sequence, a
// geometry field read wrong, a window width mismatch -- this test fails even
// when every bridge test still passes.
//
// Which file is the judge matters. There are two dumps on this machine:
//
//   /tmp/orig.logits      the engine's own output. 248,320 floats behind a
//                         6-value header (LOGS, count, ...). This is the judge.
//   /tmp/first_logits.f32 the bridge harness's output, no header. It differs
//                         from the engine in the last bits (cosine 0.99987),
//                         which is exactly the kind of difference Strata2
//                         exists to find -- so it cannot also be the standard.
//
// Inputs are the checked-out pack and model shards. When they are absent the
// test skips instead of failing, because a machine without the 58 GB model
// cannot answer the question either way. It never passes silently.

#include <gtest/gtest.h>

#include "strata2/core/model_runner.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kPack =
    "/root/autodl-tmp/packs/coder-iq1_m";
constexpr const char* kShard1 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
constexpr const char* kShard2 =
    "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf";
constexpr const char* kProfile =
    "/root/workspace/Strata/terminal/data/expert-profile-coder.bin";

// The engine's own logits for one token at position 0. S2_GOLDEN overrides,
// S2_TOKEN picks the token (default 1).
constexpr const char* kGolden = "/tmp/orig.logits";

// Header the engine puts in front of the logits: "LOGS", the value count, then
// three reserved words. Detected by size rather than assumed.
constexpr size_t kGoldenHeader = 6;

bool exists(const char* p) {
    std::FILE* f = std::fopen(p, "rb");
    if (f == nullptr) return false;
    std::fclose(f);
    return true;
}

const char* env_or(const char* name, const char* fallback) {
    const char* e = std::getenv(name);
    return (e != nullptr && *e != '\0') ? e : fallback;
}

bool read_f32(const char* path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const auto bytes = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    out.resize(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return f.good() || f.eof();
}

int64_t argmax_of(const std::vector<float>& v) {
    int64_t best = 0;
    for (int64_t i = 1; i < static_cast<int64_t>(v.size()); ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

}  // namespace

// ModelRunner is the architecture's entry point. If this test passes, the
// engine is adapted into Strata2 and the adaptation reproduces the engine's
// numbers; if it fails, it does not.
TEST(EngineAdaptation, ModelRunnerProducesTheEnginesLogits) {
    if (!exists(kPack) || !exists(kShard1) || !exists(kShard2) || !exists(kProfile))
        GTEST_SKIP() << "model inputs absent on this machine; cannot answer either way";

    const char* golden = env_or("S2_GOLDEN", kGolden);
    if (!exists(golden))
        GTEST_SKIP() << "no engine dump at " << golden
                     << " (S2_GOLDEN=<path> points at another dump)";

    std::vector<float> want;
    ASSERT_TRUE(read_f32(golden, want)) << "cannot read " << golden;

    const char* tok_env = env_or("S2_TOKEN", "1");
    const int32_t token = static_cast<int32_t>(std::atol(tok_env));

    strata2::core::ModelConfig cfg;
    cfg.pack_dir     = kPack;
    cfg.shard1_path  = kShard1;
    cfg.shard2_path  = kShard2;
    cfg.profile_path = kProfile;
    cfg.max_tokens   = 32768;  // as the golden run: the KV size decides how many
                               // expert slots are left, and that decides which
                               // experts run on CPU vs GPU

    strata2::core::ModelRunner runner(cfg);
    std::string err;
    ASSERT_TRUE(runner.load(err)) << "load failed: " << err;
    ASSERT_TRUE(runner.loaded());

    const int64_t n_vocab = runner.geometry().n_vocab;
    ASSERT_GT(n_vocab, 0);

    // The engine writes a 6-value header before the logits; a bare dump has none.
    if (static_cast<size_t>(n_vocab) + kGoldenHeader == want.size()) {
        want.erase(want.begin(), want.begin() + kGoldenHeader);
    }
    ASSERT_EQ(static_cast<size_t>(n_vocab), want.size())
        << "golden holds " << want.size() << " values, model says " << n_vocab;

    std::vector<float> got(static_cast<size_t>(n_vocab), 0.0f);
    ASSERT_TRUE(runner.forward_one(&token, 1, got.data(), err))
        << "forward_one failed: " << err;

    const double cos  = cosine(got, want);
    double       maxd = 0.0;
    size_t       worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        if (d > maxd) { maxd = d; worst = i; }
    }
    const int64_t a_got  = argmax_of(got);
    const int64_t a_want = argmax_of(want);

    std::printf("ENGINE_E2E token %d  cosine %.12f  max_abs %.3e (at %zu)  argmax %lld vs %lld\n",
                token, cos, maxd, worst, static_cast<long long>(a_got),
                static_cast<long long>(a_want));

    EXPECT_EQ(a_got, a_want) << "argmax differs: ModelRunner picked a different token";
    EXPECT_EQ(maxd, 0.0) << "not bit-identical; cosine " << cos;
}
