// tools/strata2_run.cpp - the Strata2 entry point, built on ModelRunner.
//
// The Python CLI used to shell out to tools/verifier_driver.cpp, which drives
// the engine's Verifier directly. That made the product path and the
// architecture two different things: the CLI exercised the driver, while
// ModelRunner - the entry Strata2 actually offers - was only reached by tests.
//
// This program closes that gap. It goes through the architecture:
//
//     ModelRunner::load()      -> StrataSession::init()    -> engine Verifier
//     ModelRunner::forward_one -> StrataSession::forward() -> Verifier::run()
//
// and prints the same report lines the driver printed, so py/strata2_cli.py
// reads it without a parser change.
//
// Two flags are the driver's, kept for compatibility: --native (the first GGUF
// shard) and --ple-gguf (the second). They map onto ModelConfig::shard1_path
// and shard2_path.

#include "strata2/core/model_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int32_t argmax_of(const std::vector<float>& v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > v[best]) best = static_cast<int32_t>(i);
    return best;
}

void usage() {
    std::fprintf(stderr,
        "strata2_run --pack DIR --native SHARD1 --ple-gguf SHARD2 --expert-profile PATH [options]\n"
        "\n"
        "  --gen N              generate N tokens greedily after the prompt\n"
        "  --prompt-tokens LIST the prompt as comma-separated token ids\n"
        "  --token ID           single-token probe at position 0 (when --gen is 0)\n"
        "  --max-context N      KV size (default 32768, as the golden run)\n"
        "  --out PATH           write the logits of the last position as f32\n");
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> out;
    const char* p = s;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        out.push_back(static_cast<int32_t>(v));
        p = end;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack, shard1, shard2, profile, out_path;
    std::vector<int32_t> prompt;
    int gen = 0;
    int32_t single_token = -1;
    int64_t max_context = 32768;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--pack") && i + 1 < argc)               pack = argv[++i];
        else if (!std::strcmp(a, "--native") && i + 1 < argc)        shard1 = argv[++i];
        else if (!std::strcmp(a, "--ple-gguf") && i + 1 < argc)      shard2 = argv[++i];
        else if (!std::strcmp(a, "--expert-profile") && i + 1 < argc) profile = argv[++i];
        else if (!std::strcmp(a, "--gen") && i + 1 < argc)           gen = std::atoi(argv[++i]);
        else if (!std::strcmp(a, "--prompt-tokens") && i + 1 < argc) prompt = parse_ids(argv[++i]);
        else if (!std::strcmp(a, "--token") && i + 1 < argc)         single_token = std::atoi(argv[++i]);
        else if (!std::strcmp(a, "--max-context") && i + 1 < argc)   max_context = std::atoll(argv[++i]);
        else if (!std::strcmp(a, "--out") && i + 1 < argc)           out_path = argv[++i];
        else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) { usage(); return 0; }
        else { std::fprintf(stderr, "unknown argument: %s\n", a); usage(); return 2; }
    }

    if (pack.empty() || shard1.empty()) {
        std::fprintf(stderr, "strata2_run: --pack and --native are required\n");
        usage();
        return 2;
    }

    const auto t_all = Clock::now();

    strata2::core::ModelConfig cfg;
    cfg.pack_dir     = pack;
    cfg.shard1_path  = shard1;
    cfg.shard2_path  = shard2;
    cfg.profile_path = profile;
    cfg.max_tokens   = max_context;

    strata2::core::ModelRunner runner(cfg);
    std::string err;
    const auto t_init = Clock::now();
    if (!runner.load(err)) {
        std::fprintf(stderr, "strata2_run: load failed: %s\n", err.c_str());
        return 1;
    }
    const double init_ms = ms_since(t_init);

    const int64_t n_vocab = runner.geometry().n_vocab;
    if (n_vocab <= 0) {
        std::fprintf(stderr, "strata2_run: geometry has no vocab\n");
        return 1;
    }
    std::vector<float> logits(static_cast<size_t>(n_vocab), 0.0f);

    // Generation: every prompt token goes through the architecture one at a
    // time (the decode window is 1 token wide), then N greedy steps.
    if (gen > 0) {
        std::vector<int32_t> produced;
        std::vector<double> gen_ms;

        int32_t last = prompt.empty() ? 1 : prompt.back();
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            if (!runner.forward_one(&prompt[i], 1, logits.data(), err)) {
                std::fprintf(stderr, "strata2_run: prompt forward failed: %s\n", err.c_str());
                return 1;
            }
        }
        if (prompt.empty() && single_token >= 0) last = single_token;

        for (int i = 0; i < gen; ++i) {
            const auto t0 = Clock::now();
            if (!runner.forward_one(&last, 1, logits.data(), err)) {
                std::fprintf(stderr, "strata2_run: forward failed: %s\n", err.c_str());
                return 1;
            }
            gen_ms.push_back(ms_since(t0));
            const int32_t next = argmax_of(logits);
            produced.push_back(next);
            last = next;
        }

        std::vector<double> s = gen_ms;
        std::sort(s.begin(), s.end());
        double sum = 0;
        for (double v : gen_ms) sum += v;
        const double median = s.empty() ? 0.0 : s[s.size() / 2];
        const double mean   = s.empty() ? 0.0 : sum / static_cast<double>(s.size());

        std::printf("GEN_TOKENS");
        for (int32_t t : produced) std::printf(" %d", t);
        std::printf("\n");
        std::printf("GEN_MS min %.2f median %.2f mean %.2f n %zu tok_s %.2f\n",
                    s.empty() ? 0.0 : s.front(), median, mean, s.size(),
                    median > 0.0 ? 1000.0 / median : 0.0);
        std::printf("ARGMAX %d\n", produced.empty() ? -1 : produced.back());
        std::printf("COLD_DRIVER_MS %.0f\n", ms_since(t_all));
        std::printf("INIT_MS %.0f\n", init_ms);
        return 0;
    }

    // Single-position probe: one token at position 0, as the golden run did.
    const int32_t tok = single_token >= 0 ? single_token
                                          : (prompt.empty() ? 1 : prompt.back());
    if (!runner.forward_one(&tok, 1, logits.data(), err)) {
        std::fprintf(stderr, "strata2_run: forward failed: %s\n", err.c_str());
        return 1;
    }

    if (!out_path.empty()) {
        std::FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "strata2_run: cannot write %s\n", out_path.c_str());
            return 1;
        }
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        std::fclose(f);
    }

    std::printf("ARGMAX %d\n", argmax_of(logits));
    std::printf("COLD_DRIVER_MS %.0f\n", ms_since(t_all));
    std::printf("INIT_MS %.0f\n", init_ms);
    return 0;
}
