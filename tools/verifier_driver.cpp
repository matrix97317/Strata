// refactor_mig/tools/verifier_driver.cpp
//
// MIGRATION PROBE, not a refactor: Strata2's entry point moved onto the engine's own inference path.
//
// This driver reproduces, with the engine's own public types and loaders, the construction sequence that
// src/program/generate.cpp runs for the golden command:
//
//   strata generate --pack <pack> --tokens 1 --max-new 1 --native <shard1> --ple-gguf <shard2>
//                   --expert-profile data/expert-profile-coder.bin --spec 4 --prefill 512
//                   --max-context 32768 --kv int8
//
// and then calls exactly one thing Strata2's host loop replaces with: Verifier::run(1, ...).
//
// Everything below except `main()` and the two small pieces generate.cpp keeps in its own file (the Drive
// struct and drive_pool_multi, which are a 10-line adapter over strata::core::expert_pool_dispatch_multi) is
// the engine's own code, called in the engine's own order. Line references are to
// /root/workspace/Strata/engine/src/program/generate.cpp @ 0.1.70.

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

[[noreturn]] void die(const char* what, const std::string& err) {
    std::fprintf(stderr, "verifier_driver: %s: %s\n", what, err.c_str());
    std::exit(1);
}

// ================================ generate.cpp:1585, 1632 ================================
// The pool's adapter plus the wall-clock it spent. generate.cpp keeps this in its own translation unit; it is
// 10 lines over ExpertDispatch, and ExpertDispatch itself (the part with the state) is the engine's.
struct Drive {
    strata::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
};

void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Drive* t = static_cast<Drive*>(user);
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out,
                                             strata::kernels::cpu::NativeArithmetic::Default);
    t->cpu_ms += ms_since(a);
    ++t->calls;
}

// The paths of the golden run (generate.cpp's Options, resolved).
struct Paths {
    std::string pack = "/root/autodl-tmp/packs/coder-iq1_m";
    std::string model_shard = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
                              "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf";
    std::string ple_gguf = "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
                           "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf";
    std::string profile = "/root/workspace/Strata/terminal/data/expert-profile-coder.bin";
    int64_t max_context = 32768;
    int64_t cache_slots = 12288;
    int vram_reserve_mib = 700;   // --vram-reserve-mib's default, as the golden run used it   // what `--expert-cache auto` chose on this card in the golden run
    int max_t = 6;                 // --spec 4 + the default --suffix-draft 3 -> spec = min(4+2, 8) (line 5042)
    int32_t token = 1;             // --tokens 1
    int64_t pos0 = 0;
    int warm_runs = 8;
    int gen = 0;                  // --gen N: greedy generation through the decode window
    std::vector<int32_t> prompt;  // --prompt-tokens a,b,c
    std::string out_path = "/tmp/mig_logits.f32";
};

}  // namespace

int main(int argc, char** argv) {
    Paths P;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) P.pack = argv[++i];
        else if (std::strcmp(argv[i], "--native") == 0 && i + 1 < argc) P.model_shard = argv[++i];
        else if (std::strcmp(argv[i], "--ple-gguf") == 0 && i + 1 < argc) P.ple_gguf = argv[++i];
        else if (std::strcmp(argv[i], "--expert-profile") == 0 && i + 1 < argc) P.profile = argv[++i];
        else if (std::strcmp(argv[i], "--max-context") == 0 && i + 1 < argc) P.max_context = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--expert-cache") == 0 && i + 1 < argc) P.cache_slots = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--max-t") == 0 && i + 1 < argc) P.max_t = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--token") == 0 && i + 1 < argc) P.token = (int32_t) std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warm-runs") == 0 && i + 1 < argc) P.warm_runs = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) P.out_path = argv[++i];
        else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) P.gen = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--prompt-tokens") == 0 && i + 1 < argc) {
            const std::string s(argv[++i]);
            size_t p = 0;
            while (p <= s.size()) {
                const size_t q = s.find(',', p);
                const std::string piece = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
                if (!piece.empty()) P.prompt.push_back((int32_t) std::stol(piece));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        else {
            std::fprintf(stderr, "usage: %s [--pack DIR] [--native SHARD1] [--ple-gguf SHARD2] "
                                 "[--expert-profile FILE] [--max-context N] [--expert-cache N] [--max-t N] "
                                 "[--token ID] [--warm-runs N] [--out FILE] [--gen N] [--prompt-tokens a,b,c]\n", argv[0]);
            return 2;
        }
    }
    const Clock::time_point t_all = Clock::now();
    std::string err;

    // ================================ generate.cpp:4448 — the card's exact switch set ================================
    // sm_89's 17 exact switches are environment variables the kernels read lazily at first use; setting them here,
    // before anything runs, is what makes this process identical to the engine's.
    {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 &&
                       n == n0;
            }
            if (same) {
                uint64_t main_vram = 0;
                cudaDeviceProp mp{};
                if (cudaGetDeviceProperties(&mp, 0) == cudaSuccess) main_vram = (uint64_t) mp.totalGlobalMem;
                strata::core::apply_nv_defaults(m0, n0, main_vram);
                strata::core::apply_spec_adapt_default(m0, n0);
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    // ================================ generate.cpp:5019 — --kv int8 ================================
    strata::core::qsa_set_kv_int8(true);
    strata::core::qsa_set_kv_q4(false);
    strata::core::qsa_set_kv_hybrid(false);
    strata::core::qsa_set_kv_resident(0);

    // ================================ generate.cpp:5112 — --native resolves the shards ================================
    std::vector<std::string> native_shards;
    try {
        native_shards = strata::gguf_split_paths(P.model_shard);
    } catch (const std::exception& e) {
        die("gguf_split_paths", e.what());
    }
    std::vector<std::string> native_dense_gguf = native_shards;   // line 5166; the PLE shard is one of them here
    const std::vector<std::string> native_head_shards = native_shards;   // line 5311 (native_head_gguf == preset)

    // ================================ generate.cpp:5161 — the native kernel set `--native` turns on ============
    const bool native_bf16 = true, native_flash_attn_short = false, gr_fp32_activations = false;

    // ================================ generate.cpp:5196 ================================
    strata::core::NativeDense::apply_hc_q8_default(native_dense_gguf);

    // ================================ generate.cpp:5388 — the experts' layout ================================
    {
        const strata::core::ModelGeometry& g0 = strata::core::kCompiledGeometry;
        if (!strata::kernels::cpu::expert_layout_load(P.pack, g0.n_layers, g0.n_expert, err))
            die("expert_layout_load", err);
    }
    const bool native_pack = strata::kernels::cpu::expert_layout().native;
    std::fprintf(stderr, "verifier_driver: expert layout: %s, largest blob %.2f MB\n",
                 native_pack ? "native (IQ)" : "canonical Q2_0",
                 (double) strata::kernels::cpu::expert_layout().max_blob / 1e6);
    if (!native_pack) die("the pack", "is not a native pack; the golden run's pack is");

    // ================================ generate.cpp:5638 — the geometry ================================
    strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    strata::kernels::PleConsts ple_consts_run = strata::kernels::ple_artifact_consts();
    int64_t K = g.n_expert_used;
    {
        // line 5661: the model file's own "<arch>.*" shape keys replace the compiled shape
        strata::GgufFile model_gguf(native_shards.front());
        if (!strata::core::geometry_from_gguf(model_gguf, g, K, err)) die("geometry_from_gguf", err);
        const std::string mismatch = strata::core::compiled_geometry_mismatch(g);
        if (!mismatch.empty()) die("compiled_geometry_mismatch", mismatch);
        // line 5676: the PLE hash constants the file carries, when it carries them
        const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
        auto arr = [&](const char* k, std::vector<uint64_t>& out) {
            const strata::MetaValue* v = model_gguf.get(p + k);
            if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
            for (const strata::MetaValue& e : v->items) out.push_back(e.u);
            return true;
        };
        std::vector<uint64_t> pm, pv, po;
        const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv),
                   a3 = arr("ple.head_offsets", po);
        if (a1 || a2 || a3) {
            std::string perr;
            if (!(a1 && a2 && a3) || !strata::kernels::ple_consts_from_arrays(pm, pv, po, 0, ple_consts_run, perr))
                die("the PLE hash constants in the model file are not usable",
                    (a1 && a2 && a3) ? perr : "one of the three arrays is missing");
        }
        // the rope configuration (generate.cpp:5700-5775) is left at the resolved defaults: the artifact carries no
        // rope.scaling.* keys and no --rope-* flag was passed, so the engine's own branch is the no-op one
        std::fprintf(stderr, "verifier_driver: geometry: %lld layers, %lld experts, top-%lld, n_embd %lld, hc %lld\n",
                     (long long) g.n_layers, (long long) g.n_expert, (long long) K, (long long) g.n_embd,
                     (long long) g.hc);
    }

    // ================================ generate.cpp:5782 — the native token embedding ================================
    strata::core::NativeEmbed native_embed;
    if (!native_embed.load(native_shards, g.n_embd, g.n_vocab, err)) die("NativeEmbed::load", err);
    strata::core::set_native_embed(&native_embed);
    std::fprintf(stderr, "verifier_driver: native embedding: %s %.0f MiB\n",
                 native_embed.in_vram() ? "in VRAM" : "in mapped host memory", (double) native_embed.bytes() / 1048576.0);

    // ================================ generate.cpp:5803 — what the native files serve, so it is not loaded twice =====
    std::set<std::string> skip;
    if (!strata::core::NativeDense::served_names(native_dense_gguf, /*include_ple_key=*/true, skip, err))
        die("NativeDense::served_names", err);
    skip.insert("output.weight");
    if (!strata::core::NativeDense::keep_unquantized_ple_key(P.pack, skip, err))
        die("keep_unquantized_ple_key", err);
    skip.insert("token_embd.weight");
    if (strata::core::NativeDense::hc_q8_requested()) strata::core::NativeDense::add_hc_skip(P.pack, skip);
    std::fprintf(stderr, "verifier_driver: %zu canonical tensors skipped (served natively)\n", skip.size());

    // ================================ generate.cpp:5994 — the weight arena ================================
    uint64_t pool_bytes = 0;
    if (!strata::core::WeightTable::pool_bytes(P.pack, pool_bytes, err, &skip)) die("WeightTable::pool_bytes", err);
    void* arena = nullptr;
    if (const cudaError_t ce = cudaMalloc(&arena, pool_bytes); ce != cudaSuccess)
        die("cudaMalloc(weight arena)", cudaGetErrorString(ce));
    strata::core::WeightTable wt;
    if (!wt.load(P.pack, arena, pool_bytes, err, &skip)) die("WeightTable::load", err);
    std::fprintf(stderr, "verifier_driver: %.0f MiB of weights\n", (double) pool_bytes / 1048576.0);

    // ================================ generate.cpp:6062 — the native dense projections ====================
    strata::core::NativeDense native_dense;
    if (!native_dense.load(native_dense_gguf, wt, err, /*include_ple_key=*/true)) die("NativeDense::load", err);
    std::fprintf(stderr, "verifier_driver: %zu native projection matrices, %.2f MiB\n", native_dense.tensor_count(),
                 (double) native_dense.weight_bytes() / 1048576.0);

    // ================================ generate.cpp:6104 — the kernel switches ================================
    strata::kernels::gr_set_fp32_activations(gr_fp32_activations);
    strata::kernels::gr_set_native_mmvf(true);
    strata::core::layer_set_fast_attn(true);
    strata::core::layer_set_publish_kernel(true);
    strata::core::layer_set_fused_gdn(true);
    strata::core::layer_set_fast_select(true);
    strata::core::layer_set_fused_gr(true);
    strata::core::layer_set_native_bf16(native_bf16);
    strata::core::layer_set_native_flash_attn_short(native_flash_attn_short);
    strata::kernels::ple_set_native_bf16(true);
    strata::kernels::shared_expert_set_native_bf16(true);
    strata::kernels::native_moe_combine_set_enabled(true);
    strata::kernels::native_gdn_set_enabled(true);
    strata::kernels::native_router_set_enabled(true);
    strata::kernels::native_qsa_set_enabled(true);
    strata::kernels::native_qsa_indexer_set_enabled(true);
    strata::kernels::native_rope_set_enabled(true);
    strata::kernels::ple_set_native_postops(true);

    // ================================ generate.cpp:6186 — the main stream ================================
    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess)
        die("cudaStreamCreateWithFlags", "failed");
    void* const main_cs = (void*) main_stream;

    // ================================ generate.cpp:6203 — the doorbell ================================
    strata::core::SessionState ss;
    strata::core::Doorbell db;
    if (strata::core::doorbell_init(g, K, db) == 0) die("doorbell_init", "failed");
    ss.db = &db;

    // ================================ generate.cpp:6288-6438 — the PLE ================================
    strata::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host((size_t) strata::kernels::NG_N_EMBD);
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    {
        strata::kernels::PleIoOptions pio;
        // the residency policy's own choice on this box ("--ple-io ram chosen by the residency policy"): mapped
        // and locked, which is what makes a token's 16 row reads a memory read rather than an SSD read
        pio.mode = strata::kernels::PleIo::Mmap;
        pio.lock = true;
        pio.keepalive_ms = 0;
        if (!ple_table.open(P.ple_gguf, err, pio)) die("PleTable::open", err);
        std::fprintf(stderr, "verifier_driver: PLE table %s, %.1f GiB\n",
                     ple_table.locked() ? "locked in RAM" : "mapped (not locked)",
                     (double) ple_table.table_bytes() / 1073741824.0);

        // generate.cpp:6226 wire_ple: the six layer-1 tensors, located by the sizes the WeightRef records
        auto wire_ple = [&](const strata::core::WeightTable& t) -> bool {
            const strata::core::WeightRef* wk = t.find("blk.1.ple_key.weight");
            const strata::core::WeightRef* wv = t.find("blk.1.ple_value.weight");
            const strata::core::WeightRef* wnk = t.find("blk.1.ple_norm_key.weight");
            const strata::core::WeightRef* wnq = t.find("blk.1.ple_norm_query.weight");
            const strata::core::WeightRef* wnc = t.find("blk.1.ple_norm_conv.weight");
            const strata::core::WeightRef* wc = t.find("blk.1.ple_conv1d.weight");
            if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
                std::fprintf(stderr, "verifier_driver: the pack has no blk.1.ple_* tensors\n");
                return false;
            }
            if (!wk->quantized()) {
                ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
            } else if (wk->data != nullptr) {
                ss.ple.w.key_codes = (const uint8_t*) wk->data;
                ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
            }
            if (wk->quantized()) {   // --native-ple-key (on with --native, line 5164)
                if (!wk->native_data ||
                    (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 && wk->native_type != 8) ||
                    !wk->native_q8_1) {
                    std::fprintf(stderr, "verifier_driver: native PLE key is absent or incompatible\n");
                    return false;
                }
                ss.ple.w.key_native_data = wk->native_data;
                ss.ple.w.key_native_type = wk->native_type;
                ss.ple.w.key_native_q8_1 = wk->native_q8_1;
            }
            ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
            ss.ple.w.norm_key = (const float*) wnk->data;
            ss.ple.w.norm_query = (const float*) wnq->data;
            ss.ple.w.norm_conv = (const float*) wnc->data;
            const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                             (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
            if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
                std::fprintf(stderr, "verifier_driver: blk.1.ple_conv1d.weight is not stored as F16\n");
                return false;
            }
            ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
            return true;
        };
        if (!wire_ple(wt)) die("wire_ple", "the PLE cannot be wired");
        ss.ple.consts = ple_consts_run;
        for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
            if (ple_consts_run.offset[h] + ple_consts_run.vocab[h] > ple_table.rows())
                die("the PLE hash constants",
                    "head " + std::to_string(h) + " reaches past the table's rows");
        }
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;
        ss.ple.emb_host = ple_emb_host.data();
        if (cudaMalloc((void**) &ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
            cudaMalloc((void**) &ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess)
            die("the PLE buffers", "cudaMalloc failed");
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
    }

    // ================================ generate.cpp:6749 — the profile ================================
    std::vector<std::pair<int32_t, int32_t>> profile;
    {
        int64_t pslots = 0;
        if (!strata::core::read_expert_profile(P.profile, g.n_layers, g.n_expert, profile, pslots, err))
            die("read_expert_profile", err);
        std::fprintf(stderr, "verifier_driver: profile: %zu ranked pairs\n", profile.size());
    }

    // ================================ generate.cpp:7734 — the session ================================
    void* sbuf = nullptr;
    if (cudaMalloc(&sbuf, strata::core::session_bytes(g, P.max_context, K, 0, -1)) != cudaSuccess)
        die("session_bytes", "cudaMalloc failed");
    if (strata::core::session_init(g, P.max_context, K, sbuf, ss, 0, -1) == 0) die("session_init", "failed");
    ss.ple.hist = ss.ple_hist;
    strata::core::session_zero(ss, g, nullptr, main_cs);
    if (cudaDeviceSynchronize() != cudaSuccess) die("session_zero", cudaGetErrorString(cudaGetLastError()));
    if (!ss.ple.ready()) die("the PLE run", "is not ready after construction");
    std::fprintf(stderr, "verifier_driver: session is up (%lld-token context); PLE on, table %llu rows\n",
                 (long long) P.max_context, (unsigned long long) ple_table.rows());

    // ================================ generate.cpp:8391 — the native head ================================
    const strata::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) die("the pack", "has no output.weight");
    const int64_t n_vocab = wo->ne1;
    strata::core::NativeHead native_head;
    if (!native_head.load(native_head_shards, g.n_embd, n_vocab, err, /*peer_device=*/-1))
        die("NativeHead::load", err);
    std::fprintf(stderr, "verifier_driver: native %s head, %llu bytes, %lld rows\n",
                 strata::ggml_type_name((uint32_t) native_head.type()),
                 (unsigned long long) native_head.weight_bytes(), (long long) n_vocab);

    // ================================ generate.cpp:8595 — where the experts live (the arena) ====================
    strata::core::ArenaExpertSource arena_src;
    strata::core::ExpertSource* srcp = nullptr;
    {
        // plan v0.3 P6 (generate.cpp:8746): a native pack takes its experts from the model's GGUF shards;
        // native_experts.txt beside them names the per-layer spans. This pack has no experts.bin of its own.
        arena_src.set_gguf(P.model_shard);
        strata::core::pin_reserve_take();
        const int arena_threads = 6;
        if (!arena_src.open(P.pack, g.n_layers, g.n_expert, arena_threads, err, /*max_pinned_bytes=*/0, {}))
            die("ArenaExpertSource::open", err);
        strata::core::pin_reserve_release_soft();
        std::fprintf(stderr, "verifier_driver: expert arena: %s; loaded %.2f GiB at %.2f GiB/s\n",
                     arena_src.note().c_str(),
                     (double) strata::kernels::cpu::expert_layout().total / (1024.0 * 1024.0 * 1024.0),
                     arena_src.load_gib_per_second());
        srcp = &arena_src;
    }

    // ================================ generate.cpp:9003 — the CPU expert pool ================================
    strata::kernels::cpu::ExpertPool pool(/*n_workers=*/0, /*pin=*/true, /*host_works=*/true,
                                          strata::kernels::cpu::PoolAffinity::All, /*tasks=*/0);
    std::fprintf(stderr, "verifier_driver: %d pool workers\n", pool.workers());

    // ================================ generate.cpp:9656 — the expert cache, and the profile fill ================
    strata::core::ExpertCache xcache;
    {
        // generate.cpp:9479 — a native pack's slots are SIZED (one per ranked pair, at its own layer's blob), so the
        // arena is the experts' own bytes rather than slots × the largest blob. `cap` is what is free beside the
        // VRAM reserve, which is what `--expert-cache auto` used on the golden run (12288 slots, 23.42 GiB).
        const int64_t slot_guard = (int64_t) strata::prefill::Prefill::slot_guard_bytes();
        std::vector<int64_t> sized_slots;
        {
            const uint64_t budget = (uint64_t) P.cache_slots * strata::core::ExpertCache::slot_stride(
                                        (int64_t) strata::core::nibble::slot_bytes(
                                            (int64_t) strata::kernels::cpu::expert_layout().n_layers - 1),
                                        slot_guard);
            const size_t free_b = strata::core::device_free_bytes();
            const size_t keep_free = (size_t) P.vram_reserve_mib << 20;
            const size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
            const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
            uint64_t used = 0;
            for (const auto& pr : profile) {
                const uint64_t b = (uint64_t) strata::core::ExpertCache::slot_stride(
                    (int64_t) strata::core::nibble::slot_bytes(pr.first), slot_guard);
                if (used + b > cap) break;
                used += b;
                sized_slots.push_back((int64_t) strata::core::nibble::slot_bytes(pr.first));
            }
        }
        if (!xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err)) die("ExpertCache::open_sized", err);
        std::fprintf(stderr, "verifier_driver: expert cache %lld slots, %.2f GiB of VRAM (sized per layer)\n",
                     (long long) xcache.slots(), xcache.gib());
        xcache.set_per_layer_admission(false);   // the profile ranks every pair; 12288 == the profile's size
        int64_t prefilled = 0, fill_bytes = 0;
        const Clock::time_point ft = Clock::now();
        for (size_t i = 0; i < profile.size() && prefilled < xcache.slots(); ++i) {
            const int32_t slot = xcache.admit(profile[i].first, profile[i].second);
            if (slot == strata::core::kNotResident) break;
            const uint8_t* b = srcp->blob_stable(profile[i].first, profile[i].second);
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[i].first);
            if (b == nullptr || !xcache.fill_slot_blocking(slot, b, err, blob))
                die("the profile fill", err);
            fill_bytes += blob;
            ++prefilled;
        }
        const double fs = ms_since(ft);
        if (prefilled == 0) die("the profile fill", "nothing was admitted");
        if (!xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                srcp->blob_stable(profile[0].first, profile[0].second), err,
                                (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[0].first)))
            die("ExpertCache::verify_slot", err);
        std::fprintf(stderr, "verifier_driver: pre-filled %lld of %lld slots in %.1f s (%.0f MB/s); slot 0 verified\n",
                     (long long) prefilled, (long long) xcache.slots(), fs / 1000.0, fs > 0 ? (double) fill_bytes / 1e6 / (fs / 1000.0) : 0.0);
    }

    // ================================ generate.cpp:10245-10420 — the dispatch's state ================================
    // The hit path (R4.2c, line 10380) is NOT built: it needs `parts_out`, which only the single-token token graph
    // uses. A verify window serves its CPU experts through h_ymiss_ and computes its residents in the window
    // itself, so on a fully resident cache the pool is never called at all (the golden run reports
    // "CPU experts 0.00 distinct / 0.00 routed per layer").
    Drive drive;
    drive.d.split_rows = true;
    drive.d.pool = &pool;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    drive.d.jobs.resize((size_t) K);
    drive.d.cache = &xcache;
    drive.d.cache_stream = main_cs;
    drive.d.cache_base = (const uint8_t*) xcache.device_slot(0);
    drive.d.cache_blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
    drive.d.cache_slot_off = xcache.slot_offsets();

    // ================================ generate.cpp:11001 — the residency table ================================
    std::vector<int32_t> host_res((size_t) (g.n_layers * g.n_expert), strata::core::kNotResident);
    int64_t resident = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const int32_t slot = xcache.slot_of(l, e);
            host_res[(size_t) (l * g.n_expert + e)] = slot;
            if (slot != strata::core::kNotResident) ++resident;
        }
    int32_t* d_res = nullptr;
    if (cudaMalloc((void**) &d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess)
        die("the device residency table", "cudaMalloc failed");
    if (cudaMemcpy(d_res, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        die("the device residency table", "upload failed");
    drive.d.host_res = host_res.data();
    std::fprintf(stderr, "verifier_driver: residency: %lld of %lld experts in VRAM%s\n", (long long) resident,
                 (long long) (g.n_layers * g.n_expert),
                 resident == g.n_layers * g.n_expert ? " (zero-doorbell graph)" : " (doorbell graph)");

    strata::core::VerifyHits vh;
    vh.d_res = d_res;
    vh.h_res = host_res.data();
    vh.cache_base = drive.d.cache_base;
    vh.blob = drive.d.cache_blob;
    vh.slot_off = xcache.slot_offsets();
    vh.n_slots = xcache.slots();

    // ================================ generate.cpp:6606, 13268, 13496 — the verifier ================================
    strata::core::Verifier::set_commit_async(true);   // single GPU, as !multi_gpu at line 6606
    strata::core::Verifier ver;
    if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, P.max_t, err))
        die("Verifier::init", err);
    ver.set_pcie_mode(2);   // the "auto" mode (the copy kernel), line 24538
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = 0;   // STRATA_VERIFY_DEVICE_HITS=1 -> pcie_frac 0.00, as the golden run reports

    const double init_ms = ms_since(t_all);
    std::fprintf(stderr, "verifier_driver: init done in %.0f ms (%.1f s of it the loads)\n", init_ms, init_ms / 1000.0);

    // ================================ the one call Strata2 replaces ================================
    std::vector<float> logits((size_t) n_vocab);
    std::vector<int32_t> out(1, -1);
    const int32_t tok = P.token;

    // ================================ --gen N: real generation ================================
    // Greedy decode through the same 1-token window the engine decodes with.  The prompt is fed one
    // window per token (slow, but exact: the decode window is the path being measured), then each
    // generated token is fed back at the next position.  The per-token time below covers the PLE's two
    // halves, the window, the whole-vocabulary readback and the argmax -- a whole token round.
    if (P.gen > 0) {
        std::vector<int32_t> produced;
        std::vector<double> gen_ms;
        int64_t pos = P.pos0;
        int32_t cur = tok;
        for (size_t i = 0; i + 1 < P.prompt.size(); ++i) {
            ss.ple_token = P.prompt[i];
            if (ss.ple.ready() && !strata::core::ple_issue_token(ss.ple, err)) die("ple_issue_token", err);
            if (ss.ple.ready() && !strata::core::ple_finish_token(ss.ple, main_cs, err)) die("ple_finish_token", err);
            if (!ver.run(1, &P.prompt[i], pos, &drive_pool_multi, &drive, out.data(), err))
                die("Verifier::run (prompt)", err);
            if (!ver.wait_commit(err)) die("Verifier::wait_commit", err);
            ++pos;
        }
        if (!P.prompt.empty()) cur = P.prompt.back();
        for (int i = 0; i < P.gen; ++i) {
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            const Clock::time_point t0 = Clock::now();
            ss.ple_token = cur;
            if (ss.ple.ready() && !strata::core::ple_issue_token(ss.ple, err)) die("ple_issue_token", err);
            if (ss.ple.ready() && !strata::core::ple_finish_token(ss.ple, main_cs, err)) die("ple_finish_token", err);
            if (!ver.run(1, &cur, pos, &drive_pool_multi, &drive, out.data(), err))
                die("Verifier::run (gen)", err);
            if (!ver.copy_logits(0, logits.data())) die("Verifier::copy_logits", "failed");
            if (!ver.wait_commit(err)) die("Verifier::wait_commit", err);
            if (drive.d.failed) die("the expert pool", drive.d.fail != nullptr ? drive.d.fail : "(no message)");
            gen_ms.push_back(ms_since(t0));
            int32_t nxt = out[0];
            if (nxt < 0) {   // fall back to the float logits if the head left no token
                double b = -1e30F;
                nxt = 0;
                for (size_t j = 0; j < logits.size(); ++j)
                    if (logits[j] > b) { b = logits[j]; nxt = (int32_t) j; }
            }
            produced.push_back(nxt);
            cur = nxt;
            ++pos;
        }
        std::printf("GEN_TOKENS");
        for (int32_t t : produced) std::printf(" %d", (int) t);
        std::printf("\n");
        if (!gen_ms.empty()) {
            std::vector<double> s = gen_ms;
            std::sort(s.begin(), s.end());
            double sum = 0;
            for (double v : s) sum += v;
            const double med = s[s.size() / 2];
            std::printf("GEN_MS min %.2f median %.2f mean %.2f n %zu tok_s %.2f\n",
                        s.front(), med, sum / (double) s.size(), s.size(), 1000.0 / med);
            std::fprintf(stderr,
                         "verifier_driver: generation %zu tokens, median %.2f ms/token -> %.2f tok/s "
                         "(prompt %zu tokens, pos %lld -> %lld)\n",
                         s.size(), med, 1000.0 / med, P.prompt.size(), (long long) P.pos0, (long long) pos);
        }
        std::printf("COLD_DRIVER_MS %.0f\n", ms_since(t_all));
        std::printf("INIT_MS %.0f\n", init_ms);
        return 0;
    }

    int32_t argmax_first = -1;
    {
        Drive& t = drive;
        t.d.layers = 0;
        t.d.experts = 0;
        t.d.failed = false;
        const Clock::time_point t0 = Clock::now();
        if (!ver.run(1, &tok, P.pos0, &drive_pool_multi, &t, out.data(), err)) die("Verifier::run (first)", err);
        if (t.d.failed) die("the expert pool", t.d.fail != nullptr ? t.d.fail : "(no message)");
        const double first_ms = ms_since(t0);
        if (!ver.copy_logits(0, logits.data())) die("Verifier::copy_logits", "failed");
        argmax_first = out[0];
        std::fprintf(stderr, "verifier_driver: run #1 (T=1, includes the graph capture): %.1f ms, argmax %d\n",
                     first_ms, out[0]);
        // DUMPED HERE, before any other window runs: the head's rows belong to the LAST window, so a later run()
        // would overwrite them. (A round that dumped after the warm loop compared position 100's logits against
        // the golden token-0 file - which is how this line came to exist.)
        if (std::FILE* f = std::fopen(P.out_path.c_str(), "wb")) {
            std::fwrite(logits.data(), sizeof(float), logits.size(), f);
            std::fclose(f);
            std::fprintf(stderr, "verifier_driver: %zu logits of position %lld -> %s\n", logits.size(),
                         (long long) P.pos0, P.out_path.c_str());
        } else {
            die("fopen", P.out_path);
        }
    }

    // the warm loop: the same window, the session state advancing as the engine's own loop would
    double best = 1e9, sum = 0;
    std::vector<double> each;
    for (int i = 0; i < P.warm_runs; ++i) {
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        const Clock::time_point t0 = Clock::now();
        if (!ver.run(1, &tok, P.pos0 + 1 + i, &drive_pool_multi, &drive, out.data(), err))
            die("Verifier::run (warm)", err);
        if (!ver.wait_commit(err)) die("Verifier::wait_commit", err);
        const double ms = ms_since(t0);
        each.push_back(ms);
        sum += ms;
        best = std::min(best, ms);
    }
    if (!each.empty()) {
        std::vector<double> s = each;
        std::sort(s.begin(), s.end());
        std::fprintf(stderr, "verifier_driver: warm run() over %zu runs: min %.2f ms, median %.2f ms, mean %.2f ms\n",
                     each.size(), s.front(), s[s.size() / 2], sum / (double) each.size());
        std::printf("WARM_RUN min_ms %.2f median_ms %.2f mean_ms %.2f\n", s.front(), s[s.size() / 2],
                    sum / (double) each.size());
    }

    // The engine's per-token ROUND, for the apples-to-apples figure: the PLE's two halves (which the engine's
    // driver calls outside any capture, line 24259/24274), the window, and the whole-vocabulary logits readback
    // that --dump-logits costs. run() alone is what Strata2 replaces; the rest is the driver's own per-token work.
    std::vector<float> scratch_logits((size_t) n_vocab);
    {
        std::vector<double> rounds;
        const int n = std::max(1, std::min(P.warm_runs, 6));
        for (int i = 0; i < n; ++i) {
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            const Clock::time_point t0 = Clock::now();
            ss.ple_token = tok;
            if (ss.ple.ready() && !strata::core::ple_issue_token(ss.ple, err)) die("ple_issue_token", err);
            if (ss.ple.ready() && !strata::core::ple_finish_token(ss.ple, main_cs, err)) die("ple_finish_token", err);
            if (!ver.run(1, &tok, P.pos0 + 100 + i, &drive_pool_multi, &drive, out.data(), err))
                die("Verifier::run (round)", err);
            if (!ver.copy_logits(0, scratch_logits.data())) die("Verifier::copy_logits", "failed");
            if (!ver.wait_commit(err)) die("Verifier::wait_commit", err);
            rounds.push_back(ms_since(t0));
        }
        std::sort(rounds.begin(), rounds.end());
        std::printf("ROUND median_ms %.2f\n", rounds[rounds.size() / 2]);
        std::fprintf(stderr,
                     "verifier_driver: whole token round (PLE half x2 + run() + the 248320-float readback) over %d "
                     "runs: median %.2f ms\n", n, rounds[rounds.size() / 2]);
        // and the readback alone: what a --dump-logits token pays on top of the window
        std::vector<double> rb;
        for (int i = 0; i < 5; ++i) {
            const Clock::time_point t0 = Clock::now();
            if (!ver.copy_logits(0, scratch_logits.data())) die("Verifier::copy_logits", "failed");
            rb.push_back(ms_since(t0));
        }
        std::sort(rb.begin(), rb.end());
        std::printf("COPY_LOGITS_median_ms %.2f\n", rb[rb.size() / 2]);
        std::fprintf(stderr, "verifier_driver: copy_logits alone: median %.2f ms\n", rb[rb.size() / 2]);
    }

    std::printf("ARGS token %d pos0 %lld max_t %d\n", (int) P.token, (long long) P.pos0, P.max_t);
    std::printf("ARGMAX %d\n", argmax_first);
    std::printf("POOL_CALLS %lld POOL_MS %.2f\n", (long long) drive.calls, drive.cpu_ms);

    const double all_ms = ms_since(t_all);
    std::printf("COLD_DRIVER_MS %.0f\n", all_ms);
    std::printf("INIT_MS %.0f\n", init_ms);
    std::fprintf(stderr, "verifier_driver: whole driver cold: %.0f ms\n", all_ms);
    return 0;
}
