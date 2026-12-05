// include/strata2/core/gguf_table.hpp
// THE SHARD'S TENSOR TABLE, PARSED ONCE, AND THE BYTES READ STRAIGHT FROM A KEPT-OPEN FILE.
//
// Why this exists (measured, not guessed -- S2_PROFILE=1 on test_m8_e2e, one token, 48 layers):
// every loader in this tree opened the shard, walked its header again and read its tensors with
//   `std::ifstream f(path); f.seekg(...); f.read(...)`
// and `qsa_load_layer_dev` did that TEN TIMES PER LAYER, once per tensor, because its `upload` helper
// opened and re-parsed the header inside itself.  The header of this artifact carries a 248k-entry
// tokenizer array, and one walk of it costs ~10 MB of reads; `qsa_bridge`'s walk cost far more still,
// because it skipped each tokenizer string with `seekg` instead of reading it, discarding the stream
// buffer once per token.  Twelve QSA layers therefore read 46.9 GB to upload 372 MB of weights:
// 5.17 s of a 12.27 s run, 42% of the run, spent re-reading a header that never changes.
//
// Nothing here changes a byte of what a kernel sees.  The same tensors are found by the same names,
// at the same absolute offsets, with the same element counts; the bytes are copied into the caller's
// buffer with one `pread` instead of a buffered stream.  Arithmetic is untouched.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <vector>

namespace strata2::core {

struct GgufEnt {
    std::string name;
    uint32_t    type   = 0;
    uint32_t    n_dims = 0;
    uint64_t    dims[4] = {0, 0, 0, 0};
    uint64_t    ne     = 1;   // product of dims, as every loader here computes it
    uint64_t    offset = 0;   // relative to `data_off`
};

struct GgufTable {
    std::vector<GgufEnt> tensors;
    uint64_t data_off = 0;
    bool ok = false;
    std::string err;
    const GgufEnt* find(const std::string& name) const {
        for (const auto& e : tensors) if (e.name == name) return &e;
        return nullptr;
    }
};

// ---- one open descriptor per shard -------------------------------------------------------------
// `pread` never moves a file position, so one descriptor serves every caller.  A shard is 30 GB and
// is opened a few thousand times per token by the loaders this replaces; this is the cheapest part of
// the fix but it is free.
struct ShardFile {
    int fd = -1;
    uint64_t size = 0;
    ~ShardFile() { if (fd >= 0) ::close(fd); }
};

inline std::map<std::string, ShardFile*>& shard_files() {
    static std::map<std::string, ShardFile*> m;
    return m;
}

inline ShardFile* shard_file(const std::string& path, std::string& err) {
    auto& m = shard_files();
    auto it = m.find(path);
    if (it != m.end()) return it->second;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = path + ": cannot open (" + std::strerror(errno) + ")"; return nullptr; }
    ShardFile* sf = new ShardFile();
    sf->fd = fd;
    struct stat st {};
    if (::fstat(fd, &st) == 0) sf->size = (uint64_t) st.st_size;
    m[path] = sf;
    return sf;
}

// `abs_off` already includes the shard's `data_off`, exactly as the callers below passed it.
inline bool gguf_read_at(const std::string& path, uint64_t abs_off, void* dst, uint64_t nb,
                         std::string& err) {
    if (nb == 0) return true;
    ShardFile* sf = shard_file(path, err);
    if (sf == nullptr) return false;
    if (sf->size != 0 && abs_off + nb > sf->size) {
        err = path + ": read past the end of the shard at " + std::to_string(abs_off) +
              " (" + std::to_string(nb) + " bytes, shard is " + std::to_string(sf->size) + ")";
        return false;
    }
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < nb) {
        const ssize_t n = ::pread(sf->fd, p + got, (size_t) (nb - got), (off_t) (abs_off + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = path + ": read failed at " + std::to_string(abs_off + got) + " (" +
                  std::strerror(errno) + ")";
            return false;
        }
        if (n == 0) {
            err = path + ": short read at " + std::to_string(abs_off + got);
            return false;
        }
        got += (uint64_t) n;
    }
    return true;
}

// ---- reads that are big enough to be worth more than one thread ---------------------------------
// One `pread` from the page cache runs at ~1.6-2 GB/s on this box (measured: `dd` of the 2 GB this
// model is read through, warm, single thread), and the loaders below move 4.7 GB per token.  The
// bytes are the same bytes at the same offsets: only the ORDER the kernel copies them in changes, and
// every destination range is disjoint, so nothing downstream can tell.  S2_READ_THREADS=1 is the A/B
// arm, and the default (8) is never more than the work allows.
struct GgufReadItem {
    void*    dst     = nullptr;
    uint64_t abs_off = 0;   // absolute, i.e. already including data_off
    uint64_t nb      = 0;
};

inline int gguf_read_threads() {
    static const int n = [] {
        const char* e = std::getenv("S2_READ_THREADS");
        const int v = (e && *e) ? std::atoi(e) : 8;
        return v < 1 ? 1 : (v > 64 ? 64 : v);
    }();
    return n;
}

inline bool gguf_read_items(const std::string& path, const GgufReadItem* items, size_t n_items,
                            std::string& err) {
    const int nthreads = gguf_read_threads();
    uint64_t total = 0;
    for (size_t i = 0; i < n_items; ++i) total += items[i].nb;
    // Lazily evaluated jobs: an item is cut into <= kChunk slices so one big tensor still fans out.
    const uint64_t kChunk = 8ull << 20;
    if (nthreads == 1 || total < (2ull << 20)) {
        for (size_t i = 0; i < n_items; ++i)
            if (!gguf_read_at(path, items[i].abs_off, items[i].dst, items[i].nb, err)) return false;
        return true;
    }
    struct Job { size_t item; uint64_t off; uint64_t nb; };
    std::vector<Job> jobs;
    jobs.reserve(n_items * 2);
    for (size_t i = 0; i < n_items; ++i) {
        uint64_t left = items[i].nb, off = 0;
        while (left > 0) {
            const uint64_t take = left < kChunk ? left : kChunk;
            jobs.push_back(Job{i, off, take});
            off += take; left -= take;
        }
    }
    std::atomic<size_t> next(0);
    std::atomic<int> failed(0);
    std::vector<std::thread> pool;
    const int nt = (int) (jobs.size() < (size_t) nthreads ? jobs.size() : (size_t) nthreads);
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&] {
            for (;;) {
                const size_t j = next.fetch_add(1);
                if (j >= jobs.size()) return;
                if (failed.load() != 0) return;
                const Job& job = jobs[j];
                std::string e;
                if (!gguf_read_at(path, items[job.item].abs_off + job.off,
                                  (uint8_t*) items[job.item].dst + job.off, job.nb, e)) {
                    if (failed.fetch_add(1) == 0) err = e;
                    return;
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    return failed.load() == 0;
}

// ---- the header, read through one 4 MB window and parsed from memory ---------------------------
namespace gguf_detail {

struct Reader {
    int fd = -1;
    uint64_t size = 0;
    uint64_t base = 0;          // absolute file offset of buf[0]
    size_t cur = 0;             // read cursor inside buf
    std::vector<uint8_t> buf;

    size_t avail() const { return buf.size() - cur; }
    // A 4 MB window, refilled when the cursor runs out: the whole 9.6 MB header costs ~3 preads.  The
    // first version of this erased from the front of the vector after EVERY field, which is quadratic
    // and made one parse cost 332 ms instead of 8; the cursor costs nothing.
    bool fill(size_t want) {
        if (avail() >= want) return true;
        if (cur > 0) { buf.erase(buf.begin(), buf.begin() + (std::ptrdiff_t) cur); base += cur; cur = 0; }
        const size_t window = 4u << 20;
        const size_t newlen = want > window ? want : window;
        buf.resize(newlen);
        size_t got = 0;
        while (got < newlen) {
            const ssize_t n = ::pread(fd, buf.data() + got, newlen - got, (off_t) (base + got));
            if (n < 0) { if (errno == EINTR) continue; buf.resize(got); return false; }
            if (n == 0) break;
            got += (size_t) n;
        }
        buf.resize(got);
        return got >= want;
    }
    bool take(void* dst, uint64_t n) {
        if (!fill((size_t) n)) return false;
        std::memcpy(dst, buf.data() + cur, (size_t) n);
        cur += (size_t) n;
        return true;
    }
    bool skip(uint64_t n) {
        while (n > 0) {
            if (avail() == 0 && !fill(1)) return false;
            const uint64_t step = n < avail() ? n : (uint64_t) avail();
            cur += (size_t) step;
            n -= step;
        }
        return true;
    }
    bool str(std::string& s) {
        uint64_t l = 0;
        if (!take(&l, 8)) return false;
        if (l == 0) { s.clear(); return true; }
        if (l > (64ull << 20)) return false;          // a name this long is a corrupt header
        s.resize((size_t) l);
        return take(&s[0], l);
    }
    bool skip_val() {
        uint32_t t = 0;
        if (!take(&t, 4)) return false;
        switch (t) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3:         return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: { std::string s; return str(s); }
            case 9: {
                uint32_t at = 0; uint64_t al = 0;
                if (!take(&at, 4)) return false;
                if (!take(&al, 8)) return false;
                if (at == 8) { for (uint64_t i = 0; i < al; ++i) { std::string s; if (!str(s)) return false; } return true; }
                const int es = (at <= 1) ? 1 : (at <= 3) ? 2 : (at <= 6) ? 4 : 8;
                return skip((uint64_t) es * al);
            }
            default: return false;
        }
    }
    uint64_t tell() const { return base + cur; }
};

}  // namespace gguf_detail

inline GgufTable parse_gguf_table(const std::string& path) {
    GgufTable out;
    ShardFile* sf = nullptr;
    { std::string e; sf = shard_file(path, e); if (sf == nullptr) { out.err = e; return out; } }
    gguf_detail::Reader r;
    r.fd = sf->fd;
    r.size = sf->size;
    r.buf.reserve(4u << 20);

    char magic[4];
    if (!r.take(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) { out.err = path + ": not GGUF"; return out; }
    uint32_t ver = 0;
    if (!r.take(&ver, 4)) { out.err = path + ": truncated version"; return out; }
    uint64_t tc = 0, kvc = 0;
    if (!r.take(&tc, 8) || !r.take(&kvc, 8)) { out.err = path + ": truncated counts"; return out; }
    for (uint64_t i = 0; i < kvc; ++i) {
        std::string k;
        if (!r.str(k)) { out.err = path + ": bad metadata key"; return out; }
        if (!r.skip_val()) { out.err = path + ": bad metadata value for " + k; return out; }
    }
    out.tensors.assign((size_t) tc, GgufEnt{});
    for (uint64_t i = 0; i < tc; ++i) {
        GgufEnt& e = out.tensors[(size_t) i];
        if (!r.str(e.name)) { out.err = path + ": bad tensor name"; return out; }
        if (!r.take(&e.n_dims, 4)) { out.err = path + ": bad tensor dims"; return out; }
        e.ne = 1;
        for (uint32_t d = 0; d < e.n_dims && d < 4; ++d) {
            if (!r.take(&e.dims[d], 8)) { out.err = path + ": bad tensor dim " + e.name; return out; }
            e.ne *= e.dims[d];
        }
        for (uint32_t d = e.n_dims; d < 4; ++d) e.dims[d] = 0;
        if (!r.take(&e.type, 4)) { out.err = path + ": bad tensor type " + e.name; return out; }
        if (!r.take(&e.offset, 8)) { out.err = path + ": bad tensor offset " + e.name; return out; }
    }
    out.data_off = (r.tell() + 31) & ~(uint64_t) 31;
    out.ok = true;
    return out;
}

// Parsed once per path and kept for the life of the process: the table is immutable and every
// caller below wants exactly the same numbers.  S2_GGUF_TABLE_CACHE=0 re-parses every time (A/B arm).
inline const GgufTable& gguf_table_cached(const std::string& path) {
    static const bool cache = [] {
        const char* e = std::getenv("S2_GGUF_TABLE_CACHE");
        return !(e && *e && *e != '0');
    }();
    if (cache) {
        static std::map<std::string, GgufTable> m;
        auto it = m.find(path);
        if (it != m.end()) return it->second;
        return m.emplace(path, parse_gguf_table(path)).first->second;
    }
    thread_local std::map<std::string, GgufTable> local;
    auto it = local.find(path);
    if (it != local.end()) local.erase(it);
    return local.emplace(path, parse_gguf_table(path)).first->second;
}

}  // namespace strata2::core
