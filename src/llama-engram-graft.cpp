#include "llama-engram-graft.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-vocab-regex.h"
#include "unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr uint32_t ENGRAM_NUM_HEADS     = 8;
constexpr uint32_t ENGRAM_MAX_NGRAM     = 4;
constexpr uint32_t ENGRAM_TOTAL_HEADS   = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_NUM_HEADS; // 24
constexpr uint32_t ENGRAM_HEAD_DIM      = 256;
constexpr uint32_t ENGRAM_SCALE_COLS    = 8; // 256 / 32
constexpr uint32_t ENGRAM_BRIDGE_BYTES     = 256;
constexpr uint32_t ENGRAM_PREFIX_TOKS      = 256;
constexpr uint32_t ENGRAM_DEFAULT_CACHE_MB = 256;
constexpr uint32_t ENGRAM_CACHE_WAYS       = 4;
constexpr uint32_t ENGRAM_EMPTY_ROW        = UINT32_MAX;

constexpr uint64_t CANONICAL_DS41_L1_MULTS[4] = {
    76632096046245ull,
    4839876093313ull,
    35959672319349ull,
    73987337458391ull,
};

struct SafetensorsEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end   = 0;
};

struct SafetensorsHeader {
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, std::string> metadata;
    std::unordered_map<std::string, SafetensorsEntry> tensors;
};

bool read_safetensors_header(const fs::path & path, SafetensorsHeader & out) {
    std::error_code ec;
    const uint64_t fsize = fs::file_size(path, ec);
    if (ec || fsize < 8) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char *>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (256ull << 20) || 8 + hdr_len > fsize) {
        return false;
    }
    std::string raw(hdr_len, '\0');
    ifs.read(raw.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) {
        return false;
    }
    json j = json::parse(raw, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return false;
    }
    out.data_base = 8 + hdr_len;
    out.file_size = fsize;
    out.metadata.clear();
    out.tensors.clear();
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") {
            if (it.value().is_object()) {
                for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
                    if (mit.value().is_string()) {
                        out.metadata[mit.key()] = mit.value().get<std::string>();
                    }
                }
            }
            continue;
        }
        const auto & v = it.value();
        if (!v.is_object() || !v.contains("dtype") || !v.contains("shape") || !v.contains("data_offsets")) {
            continue;
        }
        SafetensorsEntry e;
        e.dtype = v["dtype"].get<std::string>();
        for (const auto & d : v["shape"]) {
            e.shape.push_back(d.get<int64_t>());
        }
        e.off_begin = v["data_offsets"][0].get<uint64_t>();
        e.off_end   = v["data_offsets"][1].get<uint64_t>();
        out.tensors[it.key()] = std::move(e);
    }
    return true;
}

const SafetensorsEntry * find_alias(const SafetensorsHeader & hdr, std::initializer_list<const char *> names) {
    for (const char * name : names) {
        auto it = hdr.tensors.find(name);
        if (it != hdr.tensors.end()) {
            return &it->second;
        }
    }
    return nullptr;
}

bool read_file_slice(const fs::path & path, uint64_t offset, void * dst, size_t nbytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!ifs) {
        return false;
    }
    ifs.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(nbytes));
    return static_cast<bool>(ifs);
}

// Read-only OS mmap wrapper supporting > 4 GiB files without loading into RAM.
struct ReadOnlyMmap {
    const uint8_t * base = nullptr;
    uint64_t        size = 0;

#if defined(_WIN32)
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map  = nullptr;
#else
    int fd = -1;
#endif

    ~ReadOnlyMmap() { close(); }

    bool open(const fs::path & path) {
        close();
#if defined(_WIN32)
        const std::wstring wpath = path.wstring();
        h_file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(h_file, &li) || li.QuadPart <= 0) {
            close();
            return false;
        }
        size = static_cast<uint64_t>(li.QuadPart);
        h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            close();
            return false;
        }
        void * ptr = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
        if (!ptr) {
            close();
            return false;
        }
        base = static_cast<const uint8_t *>(ptr);
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close();
            return false;
        }
        size = static_cast<uint64_t>(st.st_size);
        void * ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            close();
            return false;
        }
        base = static_cast<const uint8_t *>(ptr);
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (base) {
            UnmapViewOfFile(base);
            base = nullptr;
        }
        if (h_map) {
            CloseHandle(h_map);
            h_map = nullptr;
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
        }
#else
        if (base) {
            munmap(const_cast<uint8_t *>(base), size);
            base = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0;
    }
};

// RFC 3629 causal byte-to-UTF-8 suffix window with incomplete-codepoint holdback.
struct CausalUtf8Bridge {
    uint32_t max_bytes = ENGRAM_BRIDGE_BYTES;
    std::string win;
    std::vector<uint8_t> pend;

    void reset() {
        win.clear();
        pend.clear();
    }

    static uint32_t exp_len(uint8_t lead) {
        if (lead <= 0x7Fu) return 1;
        if (lead >= 0xC2u && lead <= 0xDFu) return 2;
        if (lead >= 0xE0u && lead <= 0xEFu) return 3;
        if (lead >= 0xF0u && lead <= 0xF4u) return 4;
        return 0;
    }

    static bool valid_cont(const std::vector<uint8_t> & buf, uint8_t b) {
        if (b < 0x80u || b > 0xBFu) {
            return false;
        }
        if (buf.size() == 1) {
            const uint8_t lead = buf[0];
            if ((lead == 0xE0u && b < 0xA0u) || (lead == 0xEDu && b > 0x9Fu)) {
                return false;
            }
            if ((lead == 0xF0u && b < 0x90u) || (lead == 0xF4u && b > 0x8Fu)) {
                return false;
            }
        }
        return true;
    }

    bool step(const std::string & token_bytes, std::string & out_utf8) {
        for (unsigned char ub : token_bytes) {
            const uint8_t b = static_cast<uint8_t>(ub);
            if (pend.empty()) {
                const uint32_t n = exp_len(b);
                if (n == 1) {
                    win.push_back(static_cast<char>(b));
                } else if (n > 1) {
                    pend.push_back(b);
                } else {
                    win.clear();
                }
            } else {
                if (valid_cont(pend, b)) {
                    pend.push_back(b);
                    if (pend.size() == exp_len(pend[0])) {
                        for (uint8_t pb : pend) {
                            win.push_back(static_cast<char>(pb));
                        }
                        pend.clear();
                    }
                } else {
                    pend.clear();
                    win.clear();
                    const uint32_t n = exp_len(b);
                    if (n == 1) {
                        win.push_back(static_cast<char>(b));
                    } else if (n > 1) {
                        pend.push_back(b);
                    }
                }
            }
        }
        if (win.size() > max_bytes) {
            size_t cut = win.size() - max_bytes;
            while (cut < win.size() && (static_cast<uint8_t>(win[cut]) & 0xC0u) == 0x80u) {
                ++cut;
            }
            win.erase(0, cut);
        }
        if (!pend.empty() || win.empty()) {
            return false;
        }
        out_utf8 = win;
        return true;
    }
};

// Build GPT-2 ByteLevel unicode-codepoint -> byte lookup table (-1 if not in range).
std::array<int16_t, 512> build_bytelevel_u2b() {
    std::array<int16_t, 512> u2b;
    u2b.fill(-1);
    std::vector<uint8_t> bs;
    for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(static_cast<uint8_t>(b));
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(static_cast<uint8_t>(b));
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(static_cast<uint8_t>(b));
    std::vector<uint32_t> cs(bs.begin(), bs.end());
    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), static_cast<uint8_t>(b)) == bs.end()) {
            bs.push_back(static_cast<uint8_t>(b));
            cs.push_back(256u + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        if (cs[i] < u2b.size()) {
            u2b[cs[i]] = static_cast<int16_t>(bs[i]);
        }
    }
    return u2b;
}

// Build DeepSeek-V4.1 3-stage pre-tokenizer regexes (matches LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM).
std::vector<llama_vocab_regex> build_ds41_regexes() {
    using namespace llama_vocab_regex_dsl;

    const cset ascii_alpha = ranges("A-Za-z");
    const cset ascii_punct = ranges("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~");
    const cset crlf        = cset('\r') | '\n';
    const cset not_space   = ~space;
    const cset cjk         = range(0x4E00, 0x9FA5) | range(0x3040, 0x309F) | range(0x30A0, 0x30FF);

    const expr spaces =
        (star(space) + plus(crlf))
            | (plus(space) + not_ahead(not_space))
            | plus(space);

    const llama_vocab_regex num3(rep(N, 1, 3), unicode_split_digits);
    const llama_vocab_regex cjk_run(plus(cjk), unicode_split_cjk);
    const expr deepseek3 =
        (ascii_punct + plus(ascii_alpha))
            | (opt(none_of({crlf, L, P, S})) + plus(L | M))
            | (opt(' ') + plus(P | S) + star(crlf))
            | spaces;

    return { num3, cjk_run, llama_vocab_regex(deepseek3) };
}

bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (uint64_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

std::vector<uint32_t> compute_default_l1_primes(uint32_t bucket_base = 16000000u) {
    std::vector<uint32_t> primes;
    primes.reserve(ENGRAM_TOTAL_HEADS);
    for (uint32_t o = 0; o < ENGRAM_MAX_NGRAM - 1; ++o) {
        uint64_t cur = bucket_base - 1;
        for (uint32_t h = 0; h < ENGRAM_NUM_HEADS; ++h) {
            uint64_t cand = cur + 1;
            while (!is_prime_u64(cand) || std::find(primes.begin(), primes.end(), static_cast<uint32_t>(cand)) != primes.end()) {
                ++cand;
            }
            cur = cand;
            primes.push_back(static_cast<uint32_t>(cand));
        }
    }
    return primes;
}

fs::path locate_table_file(const fs::path & tables_dir, const json * manifest) {
    if (fs::is_regular_file(tables_dir)) {
        return tables_dir;
    }
    static const char * candidates[] = {
        "engram-tables/engram-L1.safetensors",
        "engram-layers.1/engram-L1.safetensors",
        "engram-L1.safetensors",
        "engram-table.safetensors",
        "model-00047-of-00048.safetensors",
    };
    for (const char * rel : candidates) {
        fs::path cand = tables_dir / rel;
        if (fs::is_regular_file(cand)) {
            return cand;
        }
    }
    std::error_code ec;
    if (fs::is_directory(tables_dir, ec)) {
        for (const auto & entry : fs::directory_iterator(tables_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".safetensors") continue;
            SafetensorsHeader hdr;
            if (read_safetensors_header(entry.path(), hdr) &&
                    hdr.tensors.count("layers.1.engram.embed.weight") &&
                    hdr.tensors.count("layers.1.engram.embed.scale")) {
                return entry.path();
            }
        }
    }
    if (manifest && manifest->contains("tables_in_place") && (*manifest)["tables_in_place"].is_object()) {
        const auto & tip = (*manifest)["tables_in_place"];
        if (tip.contains("1") && tip["1"].is_object() && tip["1"].contains("path")) {
            fs::path p = tip["1"]["path"].get<std::string>();
            if (fs::is_regular_file(p)) {
                return p;
            }
        }
    }
    return {};
}

struct RawRow {
    uint8_t w[ENGRAM_HEAD_DIM];
    uint8_t s[ENGRAM_SCALE_COLS];
};

// Flat 4-way set-associative raw-264B row cache (demand-paged data, zero per-row heap allocs).
struct RawRowCache {
    struct TagSet {
        uint32_t id[ENGRAM_CACHE_WAYS];
        uint32_t tick[ENGRAM_CACHE_WAYS];
    };

    std::vector<TagSet> tags;
    std::vector<RawRow> rows;
    uint32_t set_mask = 0;
    uint32_t clock    = 0;

    void init(size_t budget_mb) {
        tags.clear();
        rows.clear();
        set_mask = 0;
        clock    = 0;
        if (budget_mb == 0) {
            return;
        }
        const size_t budget_bytes = budget_mb * 1024ull * 1024ull;
        const size_t set_bytes    = ENGRAM_CACHE_WAYS * sizeof(RawRow);
        size_t n_sets = 1;
        while ((n_sets << 1) * set_bytes <= budget_bytes && (n_sets << 1) <= (1ull << 24)) {
            n_sets <<= 1;
        }
        tags.resize(n_sets);
        for (auto & ts : tags) {
            for (uint32_t w = 0; w < ENGRAM_CACHE_WAYS; ++w) {
                ts.id[w]   = ENGRAM_EMPTY_ROW;
                ts.tick[w] = 0;
            }
        }
        rows.resize(n_sets * ENGRAM_CACHE_WAYS);
        set_mask = static_cast<uint32_t>(n_sets - 1);
    }

    size_t capacity_rows() const { return rows.size(); }
    bool   enabled()       const { return !tags.empty(); }

    uint32_t set_index(uint32_t row_id) const {
        const uint32_t h = (row_id * 0x9E3779B1u) ^ (row_id >> 16);
        return h & set_mask;
    }

    const RawRow * find(uint32_t row_id) {
        if (tags.empty()) {
            return nullptr;
        }
        const uint32_t sidx = set_index(row_id);
        TagSet & ts = tags[sidx];
        for (uint32_t w = 0; w < ENGRAM_CACHE_WAYS; ++w) {
            if (ts.id[w] == row_id) {
                ts.tick[w] = ++clock;
                return &rows[static_cast<size_t>(sidx) * ENGRAM_CACHE_WAYS + w];
            }
        }
        return nullptr;
    }

    const RawRow * insert(uint32_t row_id, const uint8_t * w_src, const uint8_t * s_src) {
        if (tags.empty()) {
            return nullptr;
        }
        const uint32_t sidx = set_index(row_id);
        TagSet & ts = tags[sidx];
        uint32_t victim = 0;
        uint32_t best_tick = UINT32_MAX;
        for (uint32_t w = 0; w < ENGRAM_CACHE_WAYS; ++w) {
            if (ts.id[w] == row_id) {
                ts.tick[w] = ++clock;
                return &rows[static_cast<size_t>(sidx) * ENGRAM_CACHE_WAYS + w];
            }
            if (ts.id[w] == ENGRAM_EMPTY_ROW) {
                victim = w;
                break;
            }
            if (ts.tick[w] < best_tick) {
                best_tick = ts.tick[w];
                victim = w;
            }
        }
        ts.id[victim]   = row_id;
        ts.tick[victim] = ++clock;
        RawRow & dst = rows[static_cast<size_t>(sidx) * ENGRAM_CACHE_WAYS + victim];
        std::memcpy(dst.w, w_src, ENGRAM_HEAD_DIM);
        std::memcpy(dst.s, s_src, ENGRAM_SCALE_COLS);
        return &dst;
    }
};

// Persistent worker pool for parallelizing large prefill tokenization and dequantization.
struct EngramThreadPool {
    std::vector<std::thread> workers;
    std::mutex call_mtx;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(size_t, size_t)> task_fn;
    size_t   task_n     = 0;
    uint64_t generation = 0;
    size_t   active     = 0;
    bool     stop       = false;

    ~EngramThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void ensure_started(size_t n_threads) {
        if (!workers.empty() || n_threads <= 1) {
            return;
        }
        workers.reserve(n_threads);
        for (size_t tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid, n_threads]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(size_t, size_t)> fn;
                    size_t n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || generation != seen; });
                        if (stop) {
                            return;
                        }
                        seen = generation;
                        fn   = task_fn;
                        n    = task_n;
                    }
                    const size_t begin = (n * tid) / n_threads;
                    const size_t end   = (n * (tid + 1)) / n_threads;
                    if (begin < end) {
                        fn(begin, end);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--active == 0) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    void parallel_for(size_t n, size_t n_threads, const std::function<void(size_t, size_t)> & fn) {
        if (n == 0) {
            return;
        }
        if (n_threads <= 1 || n < 16) {
            fn(0, n);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mtx);
        ensure_started(n_threads);
        if (workers.empty()) {
            fn(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            task_fn = fn;
            task_n  = n;
            active  = workers.size();
            ++generation;
        }
        cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active == 0; });
        }
    }
};

#if defined(_WIN32)
using PrefetchVirtualMemoryFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
#endif

} // namespace

struct llama_engram_graft::Impl {
    // GPU/CPU backing for the 5 adapter weight tensors
    ggml_context * ctx_weights = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;

    // Zero-copy mmap of DeepSeek-V4.1 Layer-1 safetensors shard
    ReadOnlyMmap table_map;
    uint64_t w_off  = 0;
    uint64_t s_off  = 0;
    uint64_t n_rows = 0;

    // Exact FP8 E4M3FN and UE8M0 lookup tables
    std::array<float, 256> e4_lut{};
    std::array<float, 256> e8_lut{};

    // Layer-1 hash configuration
    std::array<uint32_t, ENGRAM_TOTAL_HEADS> primes{};
    std::array<uint32_t, ENGRAM_TOTAL_HEADS> offsets{};
    std::array<uint64_t, ENGRAM_MAX_NGRAM>   mult{};
    int32_t pad_id = 2;
    std::vector<int32_t> token_map;

    // Pure C++ donor ByteLevel BPE tokenizer (DeepSeek-V4.1)
    std::vector<llama_vocab_regex> donor_regexes;
    std::unordered_map<std::string, int32_t>  donor_vocab;
    std::unordered_map<std::string, uint32_t> donor_merges;
    std::vector<std::pair<std::string, int32_t>> donor_added_tokens;

    // Recipient (Muse-Glimmer) token ID -> raw bytes
    llama_token bos_id = -1;
    std::vector<std::string> recipient_id2b;
    std::vector<uint8_t>     recipient_valid;

    // Compact flat 4-way raw-264B row cache + worker pool for prefill
    mutable std::mutex cache_mtx;
    mutable RawRowCache raw_cache;
    mutable EngramThreadPool pool;
    size_t n_workers = 1;
#if defined(_WIN32)
    PrefetchVirtualMemoryFn pfn_prefetch_vm = nullptr;
#endif

    Impl() {
        for (int i = 0; i < 256; ++i) {
            const int s = (i >> 7) & 1;
            const int e = (i >> 3) & 0xF;
            const int m = i & 7;
            float d = 0.0f;
            if (e == 15 && m == 7) {
                d = 0.0f; // NaN sentinel -> 0.0
            } else if (e == 0) {
                d = std::ldexp(static_cast<float>(m), -9);
            } else {
                d = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            }
            e4_lut[i] = s ? -d : d;
            e8_lut[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
        }
        donor_regexes = build_ds41_regexes();

        size_t cache_mb = ENGRAM_DEFAULT_CACHE_MB;
        if (const char * env_mb = std::getenv("LLAMA_ENGRAM_CACHE_MB"); env_mb && env_mb[0]) {
            const long v = std::strtol(env_mb, nullptr, 10);
            if (v >= 0 && v <= 8192) {
                cache_mb = static_cast<size_t>(v);
            }
        }
        raw_cache.init(cache_mb);

        const unsigned hw = std::thread::hardware_concurrency();
        n_workers = std::min<size_t>(8u, std::max<size_t>(1u, hw > 0 ? hw : 4u));
        if (const char * env_th = std::getenv("LLAMA_ENGRAM_THREADS"); env_th && env_th[0]) {
            const long v = std::strtol(env_th, nullptr, 10);
            if (v >= 1 && v <= 32) {
                n_workers = static_cast<size_t>(v);
            }
        }

#if defined(_WIN32)
        if (HMODULE hk = GetModuleHandleW(L"kernel32.dll")) {
            pfn_prefetch_vm = reinterpret_cast<PrefetchVirtualMemoryFn>(
                    GetProcAddress(hk, "PrefetchVirtualMemory"));
        }
#endif
    }

    ~Impl() {
        if (buf_weights) {
            ggml_backend_buffer_free(buf_weights);
            buf_weights = nullptr;
        }
        if (ctx_weights) {
            ggml_free(ctx_weights);
            ctx_weights = nullptr;
        }
        table_map.close();
    }

    void bpe_encode_word(const std::string & word, std::vector<int32_t> & out) const {
        if (word.empty()) {
            return;
        }
        // Fast path: whole pre-tokenized word is already in vocab
        auto direct = donor_vocab.find(word);
        if (direct != donor_vocab.end()) {
            out.push_back(direct->second);
            return;
        }

        // Split UTF-8 ByteLevel string into single-codepoint symbols
        std::vector<std::string> syms;
        syms.reserve(word.size());
        size_t pos = 0;
        while (pos < word.size()) {
            const size_t len = unicode_len_utf8(word[pos]);
            const size_t clen = std::min(len, word.size() - pos);
            syms.emplace_back(word.data() + pos, clen);
            pos += clen;
        }

        while (syms.size() >= 2) {
            uint32_t best_rank = UINT32_MAX;
            size_t   best_idx  = 0;
            std::string key;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                key.clear();
                key.reserve(syms[i].size() + 1 + syms[i + 1].size());
                key.append(syms[i]);
                key.push_back(' ');
                key.append(syms[i + 1]);
                auto it = donor_merges.find(key);
                if (it != donor_merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx  = i;
                }
            }
            if (best_rank == UINT32_MAX) {
                break;
            }
            const std::string left  = syms[best_idx];
            const std::string right = syms[best_idx + 1];
            const std::string merged = left + right;
            // Merge all non-overlapping occurrences of (left, right) from left to right (matches HF BPE)
            std::vector<std::string> next_syms;
            next_syms.reserve(syms.size() - 1);
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == left && syms[i + 1] == right) {
                    next_syms.push_back(merged);
                    i += 2;
                } else {
                    next_syms.push_back(std::move(syms[i]));
                    ++i;
                }
            }
            syms = std::move(next_syms);
        }

        for (const auto & s : syms) {
            auto it = donor_vocab.find(s);
            if (it != donor_vocab.end()) {
                out.push_back(it->second);
            }
        }
    }

    void encode_utf8(const std::string & text, std::vector<int32_t> & out) const {
        out.clear();
        if (text.empty()) {
            return;
        }
        const auto words = llama_vocab_regex_split(text, donor_regexes, /*byte_encode=*/true);
        out.reserve(words.size() * 2);
        for (const auto & w : words) {
            bpe_encode_word(w, out);
        }
    }

    void dequant_raw_row(const uint8_t * w_ptr, const uint8_t * s_ptr, float * dst) const {
        for (uint32_t b = 0; b < ENGRAM_SCALE_COLS; ++b) {
            const float sc = e8_lut[s_ptr[b]];
            const uint8_t * wb = w_ptr + b * 32u;
            float * db = dst + b * 32u;
            for (uint32_t k = 0; k < 32u; ++k) {
                db[k] = e4_lut[wb[k]] * sc;
            }
        }
    }

    // Issue async kernel prefetch for all missing rows at full NVMe queue depth.
    void prefetch_rows(const std::vector<uint32_t> & row_ids) const {
        if (row_ids.empty() || !table_map.base) {
            return;
        }
#if defined(_WIN32)
        if (!pfn_prefetch_vm) {
            return;
        }
        constexpr size_t CHUNK_ROWS = 2048;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve(std::min(row_ids.size(), CHUNK_ROWS) * 2u);
        for (size_t base_i = 0; base_i < row_ids.size(); base_i += CHUNK_ROWS) {
            ranges.clear();
            const size_t end_i = std::min(row_ids.size(), base_i + CHUNK_ROWS);
            for (size_t i = base_i; i < end_i; ++i) {
                const uint32_t rid = row_ids[i];
                if (rid >= n_rows) continue;
                const uint8_t * wp = table_map.base + w_off + static_cast<uint64_t>(rid) * ENGRAM_HEAD_DIM;
                const uint8_t * sp = table_map.base + s_off + static_cast<uint64_t>(rid) * ENGRAM_SCALE_COLS;
                ranges.push_back({ const_cast<uint8_t *>(wp), ENGRAM_HEAD_DIM });
                ranges.push_back({ const_cast<uint8_t *>(sp), ENGRAM_SCALE_COLS });
            }
            if (!ranges.empty()) {
                pfn_prefetch_vm(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
            }
        }
#else
        const size_t pg = 4096u;
        for (uint32_t rid : row_ids) {
            if (rid >= n_rows) continue;
            const uintptr_t wp = reinterpret_cast<uintptr_t>(table_map.base + w_off + static_cast<uint64_t>(rid) * ENGRAM_HEAD_DIM);
            const uintptr_t sp = reinterpret_cast<uintptr_t>(table_map.base + s_off + static_cast<uint64_t>(rid) * ENGRAM_SCALE_COLS);
            const uintptr_t wa = wp & ~(pg - 1u);
            const uintptr_t sa = sp & ~(pg - 1u);
            madvise(reinterpret_cast<void *>(wa), (wp - wa) + ENGRAM_HEAD_DIM, MADV_WILLNEED);
            madvise(reinterpret_cast<void *>(sa), (sp - sa) + ENGRAM_SCALE_COLS, MADV_WILLNEED);
        }
#endif
    }

    void read_row_256(uint32_t row_id, float * dst) const {
        if (row_id >= n_rows || !table_map.base) {
            std::memset(dst, 0, ENGRAM_HEAD_DIM * sizeof(float));
            return;
        }
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            if (const RawRow * hit = raw_cache.find(row_id)) {
                dequant_raw_row(hit->w, hit->s, dst);
                return;
            }
        }
        const uint8_t * w_ptr = table_map.base + w_off + static_cast<uint64_t>(row_id) * ENGRAM_HEAD_DIM;
        const uint8_t * s_ptr = table_map.base + s_off + static_cast<uint64_t>(row_id) * ENGRAM_SCALE_COLS;
        dequant_raw_row(w_ptr, s_ptr, dst);
        {
            std::lock_guard<std::mutex> lock(cache_mtx);
            raw_cache.insert(row_id, w_ptr, s_ptr);
        }
    }
};

llama_engram_graft::llama_engram_graft() : impl(std::make_unique<Impl>()) {}
llama_engram_graft::~llama_engram_graft() = default;

bool llama_engram_graft::load(
        const llama_model & model,
        const char * graft_path,
        const char * tables_dir,
        float alpha,
        float tau_override) {
    ready = false;
    alpha_val = alpha;

    if (!graft_path || !graft_path[0]) {
        return false;
    }

    const fs::path adapter_p(graft_path);
    SafetensorsHeader ahdr;
    if (!read_safetensors_header(adapter_p, ahdr)) {
        LLAMA_LOG_ERROR("engram-graft: failed to read adapter safetensors header '%s'\n", graft_path);
        return false;
    }

    if (auto it = ahdr.metadata.find("insertion_layer"); it != ahdr.metadata.end()) {
        ins_layer = std::atoi(it->second.c_str());
    } else {
        ins_layer = 1;
    }
    if (auto it = ahdr.metadata.find("eps"); it != ahdr.metadata.end()) {
        const float parsed_eps = std::strtof(it->second.c_str(), nullptr);
        if (std::isfinite(parsed_eps) && parsed_eps > 0.0f) {
            rms_eps = parsed_eps;
        }
    }
    if (tau_override >= 0.0f) {
        tau_val = tau_override;
    } else if (auto it = ahdr.metadata.find("calibrated_tau"); it != ahdr.metadata.end()) {
        tau_val = std::strtof(it->second.c_str(), nullptr);
    } else {
        tau_val = 0.40f;
    }

    const auto * e_wval  = find_alias(ahdr, { "layer1.engram_graft.w_val.weight", "W_val", "W_proj" });
    const auto * e_wkey  = find_alias(ahdr, { "layer1.engram_graft.w_key.weight", "W_key", "W_k" });
    const auto * e_norme = find_alias(ahdr, { "layer1.engram_graft.norm_e.weight", "norm_e" });
    const auto * e_normh = find_alias(ahdr, { "layer1.engram_graft.norm_h.weight", "norm_h", "W_q" });
    const auto * e_normk = find_alias(ahdr, { "layer1.engram_graft.norm_k.weight", "norm_k" });
    const auto * e_bias  = find_alias(ahdr, { "layer1.engram_graft.gate_bias", "gate_bias", "b_g" });
    const auto * e_gamma = find_alias(ahdr, { "layer1.engram_graft.gamma", "gamma", "gamma_0" });

    if (!e_wval || !e_wkey || !e_norme || !e_normh || !e_normk || !e_bias || !e_gamma) {
        LLAMA_LOG_ERROR("engram-graft: missing required adapter tensors in '%s'\n", graft_path);
        return false;
    }
    if (e_wval->shape.size() != 2 || e_wkey->shape != e_wval->shape) {
        LLAMA_LOG_ERROR("engram-graft: invalid w_val/w_key shape in '%s'\n", graft_path);
        return false;
    }
    dim_model  = e_wval->shape[0];
    dim_engram = e_wval->shape[1];
    if (dim_model != model.hparams.n_embd || dim_engram != static_cast<int64_t>(ENGRAM_TOTAL_HEADS * ENGRAM_HEAD_DIM)) {
        LLAMA_LOG_ERROR("engram-graft: adapter dims [%lld, %lld] do not match model n_embd=%u / engram=6144\n",
                (long long) dim_model, (long long) dim_engram, model.hparams.n_embd);
        return false;
    }
    if (!read_file_slice(adapter_p, ahdr.data_base + e_gamma->off_begin, &gamma_val, sizeof(float)) ||
        !read_file_slice(adapter_p, ahdr.data_base + e_bias->off_begin,  &gate_bias_val, sizeof(float))) {
        LLAMA_LOG_ERROR("engram-graft: failed reading gamma/gate_bias scalars from '%s'\n", graft_path);
        return false;
    }

    // Allocate adapter weight tensors on the target layer's backend buffer (ROCm/CUDA/CPU)
    const size_t ctx_mem = ggml_tensor_overhead() * 8;
    struct ggml_init_params gparams = {
        /*.mem_size   =*/ ctx_mem,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    impl->ctx_weights = ggml_init(gparams);
    if (!impl->ctx_weights) {
        return false;
    }

    auto st_dtype_to_ggml = [](const std::string & dt) -> ggml_type {
        if (dt == "BF16") return GGML_TYPE_BF16;
        if (dt == "F16")  return GGML_TYPE_F16;
        if (dt == "F32")  return GGML_TYPE_F32;
        return GGML_TYPE_COUNT;
    };
    const ggml_type t_wkey  = st_dtype_to_ggml(e_wkey->dtype);
    const ggml_type t_wval  = st_dtype_to_ggml(e_wval->dtype);
    const ggml_type t_norme = st_dtype_to_ggml(e_norme->dtype);
    const ggml_type t_normh = st_dtype_to_ggml(e_normh->dtype);
    const ggml_type t_normk = st_dtype_to_ggml(e_normk->dtype);
    if (t_wkey == GGML_TYPE_COUNT || t_wval == GGML_TYPE_COUNT ||
        t_norme == GGML_TYPE_COUNT || t_normh == GGML_TYPE_COUNT || t_normk == GGML_TYPE_COUNT) {
        LLAMA_LOG_ERROR("engram-graft: unsupported tensor dtype in adapter '%s'\n", graft_path);
        return false;
    }

    w_key  = ggml_new_tensor_2d(impl->ctx_weights, t_wkey,  dim_engram, dim_model);
    w_val  = ggml_new_tensor_2d(impl->ctx_weights, t_wval,  dim_engram, dim_model);
    norm_e = ggml_new_tensor_1d(impl->ctx_weights, t_norme, dim_engram);
    norm_h = ggml_new_tensor_1d(impl->ctx_weights, t_normh, dim_model);
    norm_k = ggml_new_tensor_1d(impl->ctx_weights, t_normk, dim_model);
    ggml_set_name(w_key,  "engram_graft.w_key");
    ggml_set_name(w_val,  "engram_graft.w_val");
    ggml_set_name(norm_e, "engram_graft.norm_e");
    ggml_set_name(norm_h, "engram_graft.norm_h");
    ggml_set_name(norm_k, "engram_graft.norm_k");

    ggml_backend_buffer_type_t buft = model.select_buft(ins_layer);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    auto aligned = [&](size_t sz) { return ((sz + align - 1) / align) * align; };
    const size_t total_bytes =
            aligned(ggml_backend_buft_get_alloc_size(buft, w_key))  +
            aligned(ggml_backend_buft_get_alloc_size(buft, w_val))  +
            aligned(ggml_backend_buft_get_alloc_size(buft, norm_e)) +
            aligned(ggml_backend_buft_get_alloc_size(buft, norm_h)) +
            aligned(ggml_backend_buft_get_alloc_size(buft, norm_k)) + align;

    impl->buf_weights = ggml_backend_buft_alloc_buffer(buft, total_bytes);
    if (!impl->buf_weights) {
        LLAMA_LOG_ERROR("engram-graft: failed allocating %.2f MiB on %s\n",
                (double) total_bytes / (1024.0 * 1024.0), ggml_backend_buft_name(buft));
        return false;
    }

    uint8_t * base_ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(impl->buf_weights));
    size_t cur_off = 0;
    auto upload = [&](ggml_tensor * t, const SafetensorsEntry * entry) -> bool {
        const size_t nbytes = ggml_nbytes(t);
        if (entry->off_end - entry->off_begin != nbytes) {
            LLAMA_LOG_ERROR("engram-graft: tensor size mismatch for %s (%llu vs %zu)\n",
                    t->name, (unsigned long long)(entry->off_end - entry->off_begin), nbytes);
            return false;
        }
        std::vector<uint8_t> tmp(nbytes);
        if (!read_file_slice(adapter_p, ahdr.data_base + entry->off_begin, tmp.data(), nbytes)) {
            return false;
        }
        cur_off = aligned(cur_off);
        ggml_backend_tensor_alloc(impl->buf_weights, t, base_ptr + cur_off);
        ggml_backend_tensor_set(t, tmp.data(), 0, nbytes);
        cur_off += ggml_backend_buft_get_alloc_size(buft, t);
        return true;
    };

    if (!upload(w_key, e_wkey) || !upload(w_val, e_wval) ||
        !upload(norm_e, e_norme) || !upload(norm_h, e_normh) || !upload(norm_k, e_normk)) {
        LLAMA_LOG_ERROR("engram-graft: failed uploading adapter weights\n");
        return false;
    }

    // Build recipient (Muse-Glimmer) ByteLevel token ID -> raw bytes table
    const auto u2b = build_bytelevel_u2b();
    const uint32_t n_rec_vocab = model.vocab.n_tokens();
    impl->bos_id = model.vocab.token_bos();
    impl->recipient_id2b.resize(n_rec_vocab);
    impl->recipient_valid.assign(n_rec_vocab, 0);
    size_t n_mapped = 0;
    for (uint32_t tid = 0; tid < n_rec_vocab; ++tid) {
        const llama_token ltid = static_cast<llama_token>(tid);
        const llama_token_attr attr = model.vocab.token_get_attr(ltid);
        if (ltid == impl->bos_id ||
            (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNUSED | LLAMA_TOKEN_ATTR_UNKNOWN))) {
            continue;
        }
        const char * text = model.vocab.token_get_text(static_cast<llama_token>(tid));
        if (!text || !text[0]) {
            continue;
        }
        const auto cpts = unicode_cpts_from_utf8(text);
        std::string raw;
        raw.reserve(cpts.size());
        bool ok = true;
        for (uint32_t cpt : cpts) {
            if (cpt >= u2b.size() || u2b[cpt] < 0) {
                ok = false;
                break;
            }
            raw.push_back(static_cast<char>(static_cast<uint8_t>(u2b[cpt])));
        }
        if (ok && !raw.empty()) {
            impl->recipient_id2b[tid] = std::move(raw);
            impl->recipient_valid[tid] = 1;
            ++n_mapped;
        }
    }

    // Locate and parse engram-L1.json / engram.json and donor tokenizer.json
    if (!tables_dir || !tables_dir[0]) {
        LLAMA_LOG_ERROR("engram-graft: --engram-tables directory is required when --engram-graft is set\n");
        return false;
    }
    const fs::path tdir_in(tables_dir);
    const fs::path tdir = fs::is_regular_file(tdir_in) ? tdir_in.parent_path() : tdir_in;

    json manifest;
    bool have_manifest = false;
    for (const char * mname : { "engram-L1.json", "engram.json" }) {
        fs::path mp = tdir / mname;
        if (fs::is_regular_file(mp)) {
            std::ifstream mfs(mp);
            manifest = json::parse(mfs, nullptr, false);
            if (!manifest.is_discarded() && manifest.is_object()) {
                have_manifest = true;
                LLAMA_LOG_INFO("engram-graft: loaded manifest '%s'\n", mp.string().c_str());
                break;
            }
        }
    }

    if (have_manifest && manifest.contains("primes") && manifest.contains("multipliers") && manifest.contains("token_map")) {
        const auto & jp = manifest["primes"];
        const auto & jm = manifest["multipliers"];
        const auto & jt = manifest["token_map"];
        size_t l1_idx = 0;
        if (manifest.contains("layer_ids") && manifest["layer_ids"].is_array()) {
            bool found_l1 = false;
            const auto & jids = manifest["layer_ids"];
            for (size_t i = 0; i < jids.size(); ++i) {
                if (jids[i].is_number_integer() && jids[i].get<int>() == ins_layer) {
                    l1_idx = i;
                    found_l1 = true;
                    break;
                }
            }
            if (!found_l1) {
                LLAMA_LOG_ERROR("engram-graft: manifest layer_ids does not contain insertion_layer %d\n", ins_layer);
                return false;
            }
        }
        const size_t p_off = l1_idx * ENGRAM_TOTAL_HEADS;
        const size_t m_off = l1_idx * ENGRAM_MAX_NGRAM;
        if (jp.size() < p_off + ENGRAM_TOTAL_HEADS || jm.size() < m_off + ENGRAM_MAX_NGRAM || jt.empty()) {
            LLAMA_LOG_ERROR("engram-graft: malformed manifest primes/multipliers/token_map\n");
            return false;
        }
        for (uint32_t i = 0; i < ENGRAM_TOTAL_HEADS; ++i) {
            impl->primes[i] = jp[p_off + i].get<uint32_t>();
        }
        for (uint32_t i = 0; i < ENGRAM_MAX_NGRAM; ++i) {
            impl->mult[i] = jm[m_off + i].get<uint64_t>();
        }
        impl->pad_id = manifest.value("pad_id", 2);
        impl->token_map.resize(jt.size());
        for (size_t i = 0; i < jt.size(); ++i) {
            impl->token_map[i] = jt[i].get<int32_t>();
        }
    } else {
        LLAMA_LOG_WARN("engram-graft: engram-L1.json not found in '%s'; using canonical DS41 primes/multipliers (run make-engram-json.py for exact NFKC token_map)\n",
                tdir.string().c_str());
        const auto def_primes = compute_default_l1_primes();
        for (uint32_t i = 0; i < ENGRAM_TOTAL_HEADS; ++i) {
            impl->primes[i] = def_primes[i];
        }
        for (uint32_t i = 0; i < ENGRAM_MAX_NGRAM; ++i) {
            impl->mult[i] = CANONICAL_DS41_L1_MULTS[i];
        }
        impl->pad_id = 2;
    }

    uint32_t run_off = 0;
    for (uint32_t i = 0; i < ENGRAM_TOTAL_HEADS; ++i) {
        impl->offsets[i] = run_off;
        run_off += impl->primes[i];
    }

    // Load donor DeepSeek-V4.1 tokenizer.json for pure C++ BPE encoding
    const fs::path tok_path = tdir / "tokenizer.json";
    if (!fs::is_regular_file(tok_path)) {
        LLAMA_LOG_ERROR("engram-graft: donor tokenizer.json not found at '%s'\n", tok_path.string().c_str());
        return false;
    }
    {
        std::ifstream tfs(tok_path);
        json tj = json::parse(tfs, nullptr, false);
        if (tj.is_discarded() || !tj.is_object() || !tj.contains("model")) {
            LLAMA_LOG_ERROR("engram-graft: failed to parse donor tokenizer '%s'\n", tok_path.string().c_str());
            return false;
        }
        const auto & mdl = tj["model"];
        if (mdl.contains("vocab") && mdl["vocab"].is_object()) {
            impl->donor_vocab.reserve(mdl["vocab"].size());
            for (auto it = mdl["vocab"].begin(); it != mdl["vocab"].end(); ++it) {
                impl->donor_vocab[it.key()] = it.value().get<int32_t>();
            }
        }
        if (mdl.contains("merges") && mdl["merges"].is_array()) {
            const auto & merges = mdl["merges"];
            impl->donor_merges.reserve(merges.size());
            for (size_t rank = 0; rank < merges.size(); ++rank) {
                if (merges[rank].is_string()) {
                    impl->donor_merges[merges[rank].get<std::string>()] = static_cast<uint32_t>(rank);
                } else if (merges[rank].is_array() && merges[rank].size() == 2) {
                    impl->donor_merges[merges[rank][0].get<std::string>() + " " + merges[rank][1].get<std::string>()] =
                            static_cast<uint32_t>(rank);
                }
            }
        }
        if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
            for (const auto & at : tj["added_tokens"]) {
                if (at.is_object() && at.contains("id") && at.contains("content")) {
                    const int32_t aid = at["id"].get<int32_t>();
                    const std::string content = at["content"].get<std::string>();
                    impl->donor_added_tokens.emplace_back(content, aid);
                }
            }
        }
        // Fallback identity token_map if manifest was missing
        if (impl->token_map.empty()) {
            int32_t max_id = 0;
            for (const auto & kv : impl->donor_vocab) max_id = std::max(max_id, kv.second);
            for (const auto & at : impl->donor_added_tokens) max_id = std::max(max_id, at.second);
            impl->token_map.resize(static_cast<size_t>(max_id) + 1u);
            for (size_t i = 0; i < impl->token_map.size(); ++i) {
                impl->token_map[i] = static_cast<int32_t>(i);
            }
        }
    }

    // Open and mmap Layer-1 donor Engram table safetensors
    const fs::path table_path = locate_table_file(tdir_in, have_manifest ? &manifest : nullptr);
    if (table_path.empty()) {
        LLAMA_LOG_ERROR("engram-graft: Layer-1 Engram table safetensors not found under '%s'\n", tables_dir);
        return false;
    }
    SafetensorsHeader thdr;
    if (!read_safetensors_header(table_path, thdr)) {
        LLAMA_LOG_ERROR("engram-graft: failed to read table safetensors header '%s'\n", table_path.string().c_str());
        return false;
    }
    auto it_w = thdr.tensors.find("layers.1.engram.embed.weight");
    auto it_s = thdr.tensors.find("layers.1.engram.embed.scale");
    if (it_w == thdr.tensors.end() || it_s == thdr.tensors.end()) {
        LLAMA_LOG_ERROR("engram-graft: table '%s' missing layers.1.engram.embed.{weight,scale}\n", table_path.string().c_str());
        return false;
    }
    if (it_w->second.shape.size() != 2 || it_w->second.shape[1] != ENGRAM_HEAD_DIM ||
        it_s->second.shape.size() != 2 || it_s->second.shape[1] != ENGRAM_SCALE_COLS ||
        it_w->second.shape[0] != it_s->second.shape[0]) {
        LLAMA_LOG_ERROR("engram-graft: unexpected table shapes in '%s'\n", table_path.string().c_str());
        return false;
    }
    impl->w_off  = thdr.data_base + it_w->second.off_begin;
    impl->s_off  = thdr.data_base + it_s->second.off_begin;
    impl->n_rows = static_cast<uint64_t>(it_w->second.shape[0]);

    if (!impl->table_map.open(table_path)) {
        LLAMA_LOG_ERROR("engram-graft: failed to mmap table '%s'\n", table_path.string().c_str());
        return false;
    }

    ready = true;
    LLAMA_LOG_INFO("engram-graft: ready (layer=%d, d_engram=%lld, d_model=%lld, alpha=%.3f, tau=%.3f, gamma=%.4f, gate_bias=%.4f, "
            "adapter=%.2f MiB on %s, recipient_bytes=%zu, donor_vocab=%zu, donor_merges=%zu, cache_rows=%zu, table_rows=%llu via mmap '%s')\n",
            ins_layer, (long long) dim_engram, (long long) dim_model,
            alpha_val, tau_val, gamma_val, gate_bias_val,
            (double) total_bytes / (1024.0 * 1024.0), ggml_backend_buft_name(buft),
            n_mapped, impl->donor_vocab.size(), impl->donor_merges.size(),
            impl->raw_cache.capacity_rows(),
            (unsigned long long) impl->n_rows, table_path.filename().string().c_str());
    return true;
}

bool llama_engram_graft::encode_donor_ids(const std::string & utf8_win, std::vector<int32_t> & out_ids) const {
    if (!ready) {
        return false;
    }
    impl->encode_utf8(utf8_win, out_ids);
    return !out_ids.empty();
}

bool llama_engram_graft::hash_utf8_window(const std::string & utf8_win, uint32_t out_rows[24]) const {
    if (!ready) {
        return false;
    }
    std::vector<int32_t> ids;
    impl->encode_utf8(utf8_win, ids);
    if (ids.empty()) {
        return false;
    }
    const size_t tmap_sz = impl->token_map.size();
    const size_t pos = ids.size() - 1;
    uint64_t tok[ENGRAM_MAX_NGRAM] = { 0, 0, 0, 0 };
    bool blocked = false;
    for (uint32_t s = 0; s < ENGRAM_MAX_NGRAM; ++s) {
        const int32_t raw_id = (pos >= s) ? ids[pos - s] : ids[0];
        const int32_t comp   = (raw_id >= 0 && static_cast<size_t>(raw_id) < tmap_sz) ? impl->token_map[raw_id] : -1;
        blocked = blocked || (pos < s) || (comp < 0);
        tok[s]  = static_cast<uint64_t>(blocked ? impl->pad_id : comp);
    }

    uint64_t rolling = tok[0] * impl->mult[0];
    for (uint32_t i = 1; i < ENGRAM_MAX_NGRAM; ++i) {
        rolling ^= tok[i] * impl->mult[i];
        const int64_t sr = static_cast<int64_t>(rolling);
        const uint32_t b0 = (i - 1) * ENGRAM_NUM_HEADS;
        for (uint32_t h = 0; h < ENGRAM_NUM_HEADS; ++h) {
            const int64_t p = static_cast<int64_t>(impl->primes[b0 + h]);
            const int64_t rem = ((sr % p) + p) % p;
            out_rows[b0 + h] = static_cast<uint32_t>(rem) + impl->offsets[b0 + h];
        }
    }
    return true;
}

void llama_engram_graft::gather_6144(const uint32_t rows[24], float * dst) const {
    std::vector<uint32_t> misses;
    misses.reserve(ENGRAM_TOTAL_HEADS);
    {
        std::lock_guard<std::mutex> lock(impl->cache_mtx);
        for (uint32_t h = 0; h < ENGRAM_TOTAL_HEADS; ++h) {
            if (rows[h] < impl->n_rows && !impl->raw_cache.find(rows[h])) {
                misses.push_back(rows[h]);
            }
        }
    }
    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());
        impl->prefetch_rows(misses);
    }
    for (uint32_t h = 0; h < ENGRAM_TOTAL_HEADS; ++h) {
        impl->read_row_256(rows[h], dst + static_cast<size_t>(h) * ENGRAM_HEAD_DIM);
    }
}

void llama_engram_graft::eval_ubatch(
        const llama_ubatch & ubatch,
        const llama_kv_cache_context * kv_ctx,
        float * dst_embd,
        float * dst_mask) const {
    const uint32_t n_tokens = ubatch.n_tokens;
    std::memset(dst_embd, 0, static_cast<size_t>(n_tokens) * static_cast<size_t>(dim_engram) * sizeof(float));
    std::memset(dst_mask, 0, static_cast<size_t>(n_tokens) * sizeof(float));

    if (!ready || alpha_val == 0.0f || !ubatch.token || n_tokens == 0) {
        return;
    }

    // Group token indices by primary seq_id while preserving order in ubatch.
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_indices;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (ubatch.is_mixed() && ubatch.type[i]) {
            continue;
        }
        const llama_seq_id sid = ubatch.seq_id[i][0];
        seq_indices[sid].push_back(i);
    }

    struct WorkItem {
        uint32_t out_i = 0;
        std::string utf8_win;
        uint32_t hids[ENGRAM_TOTAL_HEADS]{};
        bool hashed = false;
    };

    std::vector<WorkItem> items;
    items.reserve(n_tokens);

    CausalUtf8Bridge bridge;
    std::string utf8_win;
    std::vector<llama_token> prefix_toks;

    // Stage 1: reconstruct causal UTF-8 windows for every token in ubatch.
    for (const auto & [sid, idxs] : seq_indices) {
        if (idxs.empty()) {
            continue;
        }
        llama_pos min_pos = ubatch.pos[idxs[0]];
        bool consecutive = true;
        for (size_t k = 1; k < idxs.size(); ++k) {
            const llama_pos p = ubatch.pos[idxs[k]];
            if (p < min_pos) min_pos = p;
            if (p != ubatch.pos[idxs[k - 1]] + 1) {
                consecutive = false;
            }
        }

        // Single O(kv_size) scan to fetch up to ENGRAM_PREFIX_TOKS historical tokens before min_pos.
        const llama_pos p_start = std::max<llama_pos>(0, min_pos - static_cast<llama_pos>(ENGRAM_PREFIX_TOKS));
        prefix_toks.clear();
        if (kv_ctx && min_pos > p_start) {
            kv_ctx->get_tokens_in_pos_range(sid, p_start, min_pos, prefix_toks);
        }

        auto feed_token = [&](llama_token tid, bool emit, uint32_t out_i) {
            if (tid < 0 || static_cast<size_t>(tid) >= impl->recipient_valid.size() || !impl->recipient_valid[tid]) {
                return;
            }
            if (bridge.step(impl->recipient_id2b[tid], utf8_win) && emit) {
                WorkItem item;
                item.out_i    = out_i;
                item.utf8_win = utf8_win;
                items.push_back(std::move(item));
            }
        };

        if (consecutive) {
            bridge.reset();
            for (llama_token pt : prefix_toks) {
                feed_token(pt, false, 0);
            }
            for (uint32_t i : idxs) {
                feed_token(ubatch.token[i], true, i);
            }
        } else {
            // Non-consecutive / tree-verify fallback: reconstruct exact causal suffix per position.
            std::unordered_map<llama_pos, llama_token> pos_tok;
            for (size_t k = 0; k < prefix_toks.size(); ++k) {
                if (prefix_toks[k] != LLAMA_TOKEN_NULL) {
                    pos_tok[p_start + static_cast<llama_pos>(k)] = prefix_toks[k];
                }
            }
            for (uint32_t i : idxs) {
                pos_tok[ubatch.pos[i]] = ubatch.token[i];
                bridge.reset();
                const llama_pos cur_p = ubatch.pos[i];
                const llama_pos w0 = std::max<llama_pos>(0, cur_p - static_cast<llama_pos>(ENGRAM_PREFIX_TOKS));
                for (llama_pos p = w0; p <= cur_p; ++p) {
                    auto it = pos_tok.find(p);
                    if (it != pos_tok.end()) {
                        feed_token(it->second, p == cur_p, i);
                    }
                }
            }
        }
    }

    if (items.empty()) {
        return;
    }

    // Stage 2: donor BPE tokenization + 24-head hashing (parallel on prefill batches).
    impl->pool.parallel_for(items.size(), impl->n_workers, [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
            items[k].hashed = hash_utf8_window(items[k].utf8_win, items[k].hids);
        }
    });

    // Stage 3: collect unique cache-miss row IDs across the entire ubatch and async prefetch.
    std::vector<uint32_t> misses;
    misses.reserve(items.size() * ENGRAM_TOTAL_HEADS);
    {
        std::lock_guard<std::mutex> lock(impl->cache_mtx);
        for (const auto & item : items) {
            if (!item.hashed) continue;
            for (uint32_t h = 0; h < ENGRAM_TOTAL_HEADS; ++h) {
                const uint32_t rid = item.hids[h];
                if (rid < impl->n_rows && !impl->raw_cache.find(rid)) {
                    misses.push_back(rid);
                }
            }
        }
    }

    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());
        impl->prefetch_rows(misses);

        // Populate raw-264B cache from prefetched mmap pages.
        if (impl->raw_cache.enabled() && impl->table_map.base) {
            std::lock_guard<std::mutex> lock(impl->cache_mtx);
            for (uint32_t rid : misses) {
                const uint8_t * wp = impl->table_map.base + impl->w_off + static_cast<uint64_t>(rid) * ENGRAM_HEAD_DIM;
                const uint8_t * sp = impl->table_map.base + impl->s_off + static_cast<uint64_t>(rid) * ENGRAM_SCALE_COLS;
                impl->raw_cache.insert(rid, wp, sp);
            }
        }
    }

    // Stage 4: dequantize all 24 heads per valid token into dst_embd.
    if (impl->raw_cache.enabled()) {
        std::lock_guard<std::mutex> lock(impl->cache_mtx);
        for (const auto & item : items) {
            if (!item.hashed) continue;
            float * dst_tok = dst_embd + static_cast<size_t>(item.out_i) * static_cast<size_t>(dim_engram);
            for (uint32_t h = 0; h < ENGRAM_TOTAL_HEADS; ++h) {
                const uint32_t rid = item.hids[h];
                float * dst_head = dst_tok + static_cast<size_t>(h) * ENGRAM_HEAD_DIM;
                if (rid >= impl->n_rows || !impl->table_map.base) {
                    std::memset(dst_head, 0, ENGRAM_HEAD_DIM * sizeof(float));
                    continue;
                }
                if (const RawRow * hit = impl->raw_cache.find(rid)) {
                    impl->dequant_raw_row(hit->w, hit->s, dst_head);
                } else {
                    const uint8_t * wp = impl->table_map.base + impl->w_off + static_cast<uint64_t>(rid) * ENGRAM_HEAD_DIM;
                    const uint8_t * sp = impl->table_map.base + impl->s_off + static_cast<uint64_t>(rid) * ENGRAM_SCALE_COLS;
                    impl->dequant_raw_row(wp, sp, dst_head);
                }
            }
            dst_mask[item.out_i] = 1.0f;
        }
    } else {
        for (const auto & item : items) {
            if (!item.hashed) continue;
            float * dst_tok = dst_embd + static_cast<size_t>(item.out_i) * static_cast<size_t>(dim_engram);
            for (uint32_t h = 0; h < ENGRAM_TOTAL_HEADS; ++h) {
                const uint32_t rid = item.hids[h];
                float * dst_head = dst_tok + static_cast<size_t>(h) * ENGRAM_HEAD_DIM;
                if (rid >= impl->n_rows || !impl->table_map.base) {
                    std::memset(dst_head, 0, ENGRAM_HEAD_DIM * sizeof(float));
                    continue;
                }
                const uint8_t * wp = impl->table_map.base + impl->w_off + static_cast<uint64_t>(rid) * ENGRAM_HEAD_DIM;
                const uint8_t * sp = impl->table_map.base + impl->s_off + static_cast<uint64_t>(rid) * ENGRAM_SCALE_COLS;
                impl->dequant_raw_row(wp, sp, dst_head);
            }
            dst_mask[item.out_i] = 1.0f;
        }
    }
}
