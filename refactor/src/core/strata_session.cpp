// src/core/strata_session.cpp
//
// StrataSession: ModelRunner's real inference path. Every step below is the
// engine's own code, called in the engine's own order — the same sequence
// tools/verifier_driver.cpp runs (which itself mirrors the engine's
// src/program/generate.cpp for the golden command). Line references are to
// generate.cpp @ 0.1.70. Nothing here reimplements a kernel.
//
// Differences from the driver: init() is split from forward() so the heavy
// loads happen once, and forward() can be called repeatedly with an advancing
// position (the driver builds everything per invocation).

#include "strata2/core/strata_session.hpp"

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
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

namespace strata2::core {

// The engine's ExpertDispatch needs a user-data wrapper: 10 lines over
// expert_pool_dispatch_multi, exactly as generate.cpp keeps in its own file.
struct SessionDrive {
    strata::core::ExpertDispatch d;
    bool failed = false;
};

static void session_drive_pool(void* user, const float* x_f, const int32_t* ids,
                               int64_t n_tok, int64_t k, float* out, int64_t layer) {
    SessionDrive* t = static_cast<SessionDrive*>(user);
    t->d.layers = layer;
    std::string quiet;
    strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out,
                                              strata::kernels::cpu::NativeArithmetic::Default);
}

struct StrataSession::Impl {
    // Paths (from ModelConfig; the driver's Paths struct)
    std::string pack, model_shard, ple_gguf, profile;
    int64_t max_context = 32768;
    int64_t cache_slots = 12288;
    int vram_reserve_mib = 700;
    int max_t = 6;

    // Engine state, construction order preserved
    strata::core::ModelGeometry g;
    strata::kernels::PleConsts ple_consts_run;
    int64_t K = 0;
    int64_t n_vocab = 0;
    strata::core::NativeEmbed native_embed;
    strata::core::WeightTable wt;
    void* arena = nullptr;
    uint64_t arena_bytes = 0;
    strata::core::NativeDense native_dense;
    cudaStream_t main_stream = nullptr;
    void* main_cs = nullptr;
    strata::core::Doorbell db;
    strata::core::SessionState ss;
    strata::kernels::PleTable ple_table;
    std::vector<float> ple_emb_host;
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    int32_t ple_token = 0;
    int32_t ple_prev[2] = {-1, -1};   // last two tokens, oldest first (engine session.hpp)
    void* sbuf = nullptr;
    strata::core::NativeHead native_head;
    strata::core::ArenaExpertSource arena_src;
    strata::kernels::cpu::ExpertPool pool;
    strata::core::ExpertCache xcache;
    std::vector<int32_t> host_res;
    int32_t* d_res = nullptr;
    std::vector<std::pair<int32_t, int32_t>> profile_pairs;
    SessionDrive drive;
    std::unique_ptr<strata::core::Verifier> ver;
    std::vector<float> logits;
    std::vector<int32_t> out_tok;

    bool inited = false;
};

StrataSession::StrataSession() : impl_(std::make_unique<Impl>()) {}
StrataSession::~StrataSession() = default;

bool StrataSession::loaded() const { return impl_->inited; }
int64_t StrataSession::n_vocab() const { return impl_->n_vocab; }

static bool s_die(const char* what, const std::string& why, std::string& err) {
    err = std::string(what) + ": " + why;
    return false;
}


bool StrataSession::init(const ModelConfig& cfg, std::string& err) {
    Impl& I = *impl_;
    std::string e;

    // Paths come from ModelConfig: pack_dir carries the pack, and the scheduler/
    // storage configs are not used by the engine path (the engine picks its own).
    I.pack        = cfg.pack_dir.empty()
                        ? "/root/autodl-tmp/packs/coder-iq1_m" : cfg.pack_dir;
    I.model_shard = cfg.shard1_path.empty()
                        ? "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
                          "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf" : cfg.shard1_path;
    I.ple_gguf    = cfg.shard2_path.empty()
                        ? "/root/autodl-tmp/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
                          "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00002-of-00002.gguf" : cfg.shard2_path;
    I.profile     = cfg.profile_path.empty()
                        ? "/root/workspace/Strata/terminal/data/expert-profile-coder.bin" : cfg.profile_path;
    I.max_context = cfg.max_tokens > 0 ? cfg.max_tokens : 32768;

    // generate.cpp:4448 — the card's exact switch set (sm_89's 17 env-var switches)
    {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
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

    // generate.cpp:5019 — --kv int8
    strata::core::qsa_set_kv_int8(true);
    strata::core::qsa_set_kv_q4(false);
    strata::core::qsa_set_kv_hybrid(false);
    strata::core::qsa_set_kv_resident(0);

    // generate.cpp:5112 — --native resolves the shards
    std::vector<std::string> native_shards;
    try {
        native_shards = strata::gguf_split_paths(I.model_shard);
    } catch (const std::exception& ex) {
        return s_die("gguf_split_paths", ex.what(), err);
    }
    std::vector<std::string> native_dense_gguf = native_shards;
    const std::vector<std::string> native_head_shards = native_shards;

    // generate.cpp:5161 — the native kernel set
    const bool native_bf16 = true, native_flash_attn_short = false, gr_fp32_activations = false;

    // generate.cpp:5196
    strata::core::NativeDense::apply_hc_q8_default(native_dense_gguf);

    // generate.cpp:5388 — the experts' layout
    {
        const strata::core::ModelGeometry& g0 = strata::core::kCompiledGeometry;
        if (!strata::kernels::cpu::expert_layout_load(I.pack, g0.n_layers, g0.n_expert, e))
            return s_die("expert_layout_load", e, err);
    }
    if (!strata::kernels::cpu::expert_layout().native)
        return s_die("the pack", "is not a native pack; a native pack is required", err);

    // generate.cpp:5638 — the geometry
    I.g = strata::core::kCompiledGeometry;
    I.ple_consts_run = strata::kernels::ple_artifact_consts();
    I.K = I.g.n_expert_used;
    {
        strata::GgufFile model_gguf(native_shards.front());
        if (!strata::core::geometry_from_gguf(model_gguf, I.g, I.K, e))
            return s_die("geometry_from_gguf", e, err);
        const std::string mismatch = strata::core::compiled_geometry_mismatch(I.g);
        if (!mismatch.empty()) return s_die("compiled_geometry_mismatch", mismatch, err);
        const std::string p = std::string(strata::model_family_arch(I.g.family)) + ".";
        auto arr = [&](const char* k, std::vector<uint64_t>& out) {
            const strata::MetaValue* v = model_gguf.get(p + k);
            if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
            for (const strata::MetaValue& en : v->items) out.push_back(en.u);
            return true;
        };
        std::vector<uint64_t> pm, pv, po;
        const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv),
                   a3 = arr("ple.head_offsets", po);
        if (a1 || a2 || a3) {
            std::string perr;
            if (!(a1 && a2 && a3) || !strata::kernels::ple_consts_from_arrays(pm, pv, po, 0, I.ple_consts_run, perr))
                return s_die("the PLE hash constants",
                             (a1 && a2 && a3) ? perr : "one of the three arrays is missing", err);
        }
    }

    // generate.cpp:5782 — the native token embedding
    if (!I.native_embed.load(native_shards, I.g.n_embd, I.g.n_vocab, e))
        return s_die("NativeEmbed::load", e, err);
    strata::core::set_native_embed(&I.native_embed);

    // generate.cpp:5803 — what the native files serve (not loaded twice)
    std::set<std::string> skip;
    if (!strata::core::NativeDense::served_names(native_dense_gguf, /*include_ple_key=*/true, skip, e))
        return s_die("NativeDense::served_names", e, err);
    skip.insert("output.weight");
    if (!strata::core::NativeDense::keep_unquantized_ple_key(I.pack, skip, e))
        return s_die("keep_unquantized_ple_key", e, err);
    skip.insert("token_embd.weight");
    if (strata::core::NativeDense::hc_q8_requested()) strata::core::NativeDense::add_hc_skip(I.pack, skip);

    // generate.cpp:5994 — the weight arena
    uint64_t pool_bytes = 0;
    if (!strata::core::WeightTable::pool_bytes(I.pack, pool_bytes, e, &skip))
        return s_die("WeightTable::pool_bytes", e, err);
    if (cudaMalloc(&I.arena, pool_bytes) != cudaSuccess)
        return s_die("cudaMalloc(weight arena)", "failed", err);
    I.arena_bytes = pool_bytes;
    if (!I.wt.load(I.pack, I.arena, pool_bytes, e, &skip))
        return s_die("WeightTable::load", e, err);

    // generate.cpp:6062 — the native dense projections
    if (!I.native_dense.load(native_dense_gguf, I.wt, e, /*include_ple_key=*/true))
        return s_die("NativeDense::load", e, err);

    // generate.cpp:6104 — the kernel switches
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

    // generate.cpp:6186 — the main stream
    if (cudaStreamCreateWithFlags(&I.main_stream, cudaStreamNonBlocking) != cudaSuccess)
        return s_die("cudaStreamCreateWithFlags", "failed", err);
    I.main_cs = (void*) I.main_stream;

    // generate.cpp:6203 — the doorbell
    if (strata::core::doorbell_init(I.g, I.K, I.db) == 0)
        return s_die("doorbell_init", "failed", err);
    I.ss.db = &I.db;

    // generate.cpp:6288-6438 — the PLE
    {
        strata::kernels::PleIoOptions pio;
        pio.mode = strata::kernels::PleIo::Mmap;   // the residency policy's own choice
        pio.lock = true;
        pio.keepalive_ms = 0;
        if (!I.ple_table.open(I.ple_gguf, e, pio))
            return s_die("PleTable::open", e, err);

        // generate.cpp:6226 wire_ple: the six layer-1 tensors
        auto wire_ple = [&](const strata::core::WeightTable& t) -> bool {
            const strata::core::WeightRef* wk = t.find("blk.1.ple_key.weight");
            const strata::core::WeightRef* wv = t.find("blk.1.ple_value.weight");
            const strata::core::WeightRef* wnk = t.find("blk.1.ple_norm_key.weight");
            const strata::core::WeightRef* wnq = t.find("blk.1.ple_norm_query.weight");
            const strata::core::WeightRef* wnc = t.find("blk.1.ple_norm_conv.weight");
            const strata::core::WeightRef* wc = t.find("blk.1.ple_conv1d.weight");
            if (!wk || !wv || !wnk || !wnq || !wnc || !wc) return false;
            if (!wk->quantized()) {
                I.ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
            } else if (wk->data != nullptr) {
                I.ss.ple.w.key_codes = (const uint8_t*) wk->data;
                I.ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
            }
            if (wk->quantized()) {
                if (!wk->native_data ||
                    (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 && wk->native_type != 8) ||
                    !wk->native_q8_1)
                    return false;
                I.ss.ple.w.key_native_data = wk->native_data;
                I.ss.ple.w.key_native_type = wk->native_type;
                I.ss.ple.w.key_native_q8_1 = wk->native_q8_1;
            }
            I.ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
            I.ss.ple.w.norm_key = (const float*) wnk->data;
            I.ss.ple.w.norm_query = (const float*) wnq->data;
            I.ss.ple.w.norm_conv = (const float*) wnc->data;
            const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                             (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
            if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) return false;
            I.ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
            return true;
        };
        if (!wire_ple(I.wt))
            return s_die("wire_ple", "the PLE cannot be wired (pack lacks blk.1.ple_* or they are incompatible)", err);
        I.ss.ple.consts = I.ple_consts_run;
        for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
            if (I.ple_consts_run.offset[h] + I.ple_consts_run.vocab[h] > I.ple_table.rows())
                return s_die("the PLE hash constants",
                             "head " + std::to_string(h) + " reaches past the table's rows", err);
        }
        I.ss.ple.table = &I.ple_table;
        I.ss.ple.token = &I.ple_token;
        I.ss.ple.prev = I.ple_prev;
        I.ple_emb_host.resize((size_t) strata::kernels::NG_N_EMBD);
        I.ss.ple.emb_host = I.ple_emb_host.data();
        if (cudaMalloc((void**) &I.ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
            cudaMalloc((void**) &I.ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess)
            return s_die("the PLE buffers", "cudaMalloc failed", err);
        I.ss.ple.emb_dev = I.ple_emb_dev;
        I.ss.ple.scratch = I.ple_scratch;
    }

    // generate.cpp:6749 — the profile
    {
        int64_t pslots = 0;
        if (!strata::core::read_expert_profile(I.profile, I.g.n_layers, I.g.n_expert,
                                               I.profile_pairs, pslots, e))
            return s_die("read_expert_profile", e, err);
    }

    // generate.cpp:7734 — the session
    if (cudaMalloc(&I.sbuf, strata::core::session_bytes(I.g, I.max_context, I.K, 0, -1)) != cudaSuccess)
        return s_die("session_bytes", "cudaMalloc failed", err);
    if (strata::core::session_init(I.g, I.max_context, I.K, I.sbuf, I.ss, 0, -1) == 0)
        return s_die("session_init", "failed", err);
    I.ss.ple.hist = I.ss.ple_hist;
    strata::core::session_zero(I.ss, I.g, nullptr, I.main_cs);
    if (cudaDeviceSynchronize() != cudaSuccess)
        return s_die("session_zero", cudaGetErrorString(cudaGetLastError()), err);
    if (!I.ss.ple.ready())
        return s_die("the PLE run", "is not ready after construction", err);

    // generate.cpp:8391 — the native head
    {
        const strata::core::WeightRef* wo = I.wt.find("output.weight");
        if (wo == nullptr) return s_die("the pack", "has no output.weight", err);
        I.n_vocab = wo->ne1;
        if (!I.native_head.load(native_head_shards, I.g.n_embd, I.n_vocab, e, /*peer_device=*/-1))
            return s_die("NativeHead::load", e, err);
    }

    // generate.cpp:8595 — where the experts live (the arena)
    I.arena_src.set_gguf(I.model_shard);
    strata::core::pin_reserve_take();
    {
        const int arena_threads = 6;
        if (!I.arena_src.open(I.pack, I.g.n_layers, I.g.n_expert, arena_threads, e,
                              /*max_pinned_bytes=*/0, {}))
            return s_die("ArenaExpertSource::open", e, err);
    }
    strata::core::pin_reserve_release_soft();

    // generate.cpp:9003 — the CPU expert pool
    // (constructed in Impl as pool(0, true, true, All, 0))

    // generate.cpp:9656 — the expert cache, and the profile fill
    {
        const int64_t slot_guard = (int64_t) strata::prefill::Prefill::slot_guard_bytes();
        std::vector<int64_t> sized_slots;
        {
            const uint64_t budget = (uint64_t) I.cache_slots * strata::core::ExpertCache::slot_stride(
                                        (int64_t) strata::core::nibble::slot_bytes(
                                            (int64_t) strata::kernels::cpu::expert_layout().n_layers - 1),
                                        slot_guard);
            const size_t free_b = strata::core::device_free_bytes();
            const size_t keep_free = (size_t) I.vram_reserve_mib << 20;
            const size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
            const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
            uint64_t used = 0;
            for (const auto& pr : I.profile_pairs) {
                const uint64_t b = (uint64_t) strata::core::ExpertCache::slot_stride(
                    (int64_t) strata::core::nibble::slot_bytes(pr.first), slot_guard);
                if (used + b > cap) break;
                used += b;
                sized_slots.push_back((int64_t) strata::core::nibble::slot_bytes(pr.first));
            }
        }
        if (!I.xcache.open_sized(sized_slots, I.g.n_layers, I.g.n_expert, e))
            return s_die("ExpertCache::open_sized", e, err);
        I.xcache.set_per_layer_admission(false);
        int64_t prefilled = 0;
        for (size_t i = 0; i < I.profile_pairs.size() && prefilled < I.xcache.slots(); ++i) {
            const int32_t slot = I.xcache.admit(I.profile_pairs[i].first, I.profile_pairs[i].second);
            if (slot == strata::core::kNotResident) break;
            const uint8_t* b = I.arena_src.blob_stable(I.profile_pairs[i].first, I.profile_pairs[i].second);
            const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(I.profile_pairs[i].first);
            if (b == nullptr || !I.xcache.fill_slot_blocking(slot, b, e, blob))
                return s_die("the profile fill", e, err);
            ++prefilled;
        }
        if (prefilled == 0)
            return s_die("the profile fill", "nothing was admitted", err);
        if (!I.xcache.verify_slot(I.xcache.slot_of(I.profile_pairs[0].first, I.profile_pairs[0].second),
                                  I.arena_src.blob_stable(I.profile_pairs[0].first, I.profile_pairs[0].second), e,
                                  (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(I.profile_pairs[0].first)))
            return s_die("ExpertCache::verify_slot", e, err);
    }

    // generate.cpp:10245-10420 — the dispatch's state
    I.drive.d.split_rows = true;
    I.drive.d.pool = &I.pool;
    I.drive.d.src = &I.arena_src;
    I.drive.d.n_expert = I.g.n_expert;
    I.drive.d.jobs.resize((size_t) I.K);
    I.drive.d.cache = &I.xcache;
    I.drive.d.cache_stream = I.main_cs;
    I.drive.d.cache_base = (const uint8_t*) I.xcache.device_slot(0);
    I.drive.d.cache_blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
    I.drive.d.cache_slot_off = I.xcache.slot_offsets();

    // generate.cpp:11001 — the residency table
    I.host_res.assign((size_t) (I.g.n_layers * I.g.n_expert), strata::core::kNotResident);
    for (int64_t l = 0; l < I.g.n_layers; ++l)
        for (int64_t ex = 0; ex < I.g.n_expert; ++ex)
            I.host_res[(size_t) (l * I.g.n_expert + ex)] = I.xcache.slot_of(l, ex);
    if (cudaMalloc((void**) &I.d_res, I.host_res.size() * sizeof(int32_t)) != cudaSuccess)
        return s_die("the device residency table", "cudaMalloc failed", err);
    if (cudaMemcpy(I.d_res, I.host_res.data(), I.host_res.size() * sizeof(int32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        return s_die("the device residency table", "upload failed", err);
    I.drive.d.host_res = I.host_res.data();

    strata::core::VerifyHits vh;
    vh.d_res = I.d_res;
    vh.h_res = I.host_res.data();
    vh.cache_base = I.drive.d.cache_base;
    vh.blob = I.drive.d.cache_blob;
    vh.slot_off = I.xcache.slot_offsets();
    vh.n_slots = I.xcache.slots();

    // generate.cpp:6606, 13268, 13496 — the verifier
    strata::core::Verifier::set_commit_async(true);
    I.ver = std::make_unique<strata::core::Verifier>();
    if (!I.ver->init(I.wt, I.g, I.ss, vh, I.native_head.loaded() ? &I.native_head : nullptr, I.max_t, e))
        return s_die("Verifier::init", e, err);
    I.ver->set_pcie_mode(2);
    I.drive.d.plan = I.ver->plan_sink();
    I.drive.d.pcie_num = 0;

    I.logits.resize((size_t) I.n_vocab);
    I.out_tok.assign(1, -1);
    I.inited = true;
    return true;
}

bool StrataSession::forward(const int32_t* tokens, int64_t n_tokens, int64_t pos,
                            float* logits_out, std::string& err) {
    if (!impl_->inited) { err = "StrataSession not initialized"; return false; }
    Impl& I = *impl_;
    std::string e;

    // Feed every token through the 1-token window (exact, the decode path).
    for (int64_t t = 0; t < n_tokens; ++t) {
        I.ple_token = tokens[t];
        if (I.ss.ple.ready() && !strata::core::ple_issue_token(I.ss.ple, e))
            { err = "ple_issue_token: " + e; return false; }
        if (I.ss.ple.ready() && !strata::core::ple_finish_token(I.ss.ple, I.main_cs, e))
            { err = "ple_finish_token: " + e; return false; }
        I.drive.d.layers = 0;
        I.drive.d.experts = 0;
        I.drive.d.failed = false;
        if (!I.ver->run(1, &tokens[t], pos + t, session_drive_pool, &I.drive, I.out_tok.data(), e))
            { err = "Verifier::run: " + e; return false; }
        if (!I.ver->wait_commit(e))
            { err = "Verifier::wait_commit: " + e; return false; }
        if (I.drive.d.failed)
            { err = "the expert pool: " + std::string(I.drive.d.fail ? I.drive.d.fail : "(no message)"); return false; }
    }
    if (logits_out) {
        if (!I.ver->copy_logits(0, I.logits.data()))
            { err = "Verifier::copy_logits failed"; return false; }
        std::memcpy(logits_out, I.logits.data(), (size_t) I.n_vocab * sizeof(float));
    }
    return true;
}

} // namespace strata2::core
