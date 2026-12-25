#include "llama-narmer-orbital.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(LLAMA_USE_NARMER_FFI)
#include "narmer.h"
#endif

static uint32_t orbital_getenv_u32(const char * name, uint32_t fallback) {
    const char * val = std::getenv(name);
    if (!val || !val[0]) {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(val, &end, 10);
    return (end == val) ? fallback : static_cast<uint32_t>(parsed);
}

llama_narmer_orbital_config llama_narmer_orbital_config::from_env(bool narmer_enabled) {
    llama_narmer_orbital_config cfg;
    const char * en = std::getenv("LLAMA_NARMER_TIER2");
    if (en && en[0]) {
        cfg.enabled = (std::strcmp(en, "0") != 0 && std::strcmp(en, "false") != 0);
    } else {
        cfg.enabled = narmer_enabled;
    }
    cfg.recalled_cap = orbital_getenv_u32("LLAMA_NARMER_RECALLED", cfg.recalled_cap);
    cfg.max_records  = orbital_getenv_u32("LLAMA_NARMER_RECALL_K", cfg.max_records);
    const char * sa = std::getenv("LLAMA_NARMER_STORE_ALL");
    if (sa && sa[0]) {
        cfg.store_all = (std::strcmp(sa, "0") != 0 && std::strcmp(sa, "false") != 0);
    }
    return cfg;
}

#if defined(LLAMA_USE_NARMER_FFI)

struct llama_narmer_orbital::Impl {
    NmConfig  ncfg{};
    NmSession * session = nullptr;
    bool       configured = false;

    bool create_session() {
        if (session) {
            nm_session_destroy(session);
            session = nullptr;
        }
        if (!configured) {
            return false;
        }
        const NmStatus st = nm_session_create(&ncfg, nullptr, &session);
        if (st != NM_OK || !session) {
            LOG_WRN("narmer tier-2: nm_session_create failed (%d)\n", (int) st);
            session = nullptr;
            return false;
        }
        return true;
    }

    ~Impl() {
        if (session) {
            nm_session_destroy(session);
            session = nullptr;
        }
    }
};

namespace {

struct RecallCollectCtx {
    std::string out;
    size_t max_chars = 0;
};

extern "C" {
static int32_t narmer_collect_cb(
        void * user_ctx,
        uint64_t /* record_id */,
        const char * prev_span,
        const char * statement,
        uint64_t /* true_pos */,
        int32_t /* timestamp_day */,
        NmEmitTokenFn /* emit_token */,
        void * /* emitter_ctx */) {
    auto * ctx = static_cast<RecallCollectCtx *>(user_ctx);
    if (!ctx) {
        return NM_OK;
    }
    if (ctx->max_chars > 0 && ctx->out.size() >= ctx->max_chars) {
        return NM_OK;
    }
    ctx->out += "[Recalled record]\n";
    if (prev_span && prev_span[0]) {
        ctx->out += prev_span;
        ctx->out += "\n";
    }
    if (statement && statement[0]) {
        ctx->out += statement;
        ctx->out += "\n";
    }
    ctx->out += "---\n";
    if (ctx->max_chars > 0 && ctx->out.size() > ctx->max_chars) {
        ctx->out.resize(ctx->max_chars);
    }
    return NM_OK;
}
} // extern "C"

} // namespace

llama_narmer_orbital::llama_narmer_orbital(const llama_narmer_orbital_config & cfg) :
    impl(std::make_unique<Impl>()), cfg(cfg) {}

llama_narmer_orbital::~llama_narmer_orbital() = default;

bool llama_narmer_orbital::init(
        uint32_t layers,
        uint32_t kv_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        uint32_t rope_layout,
        float    freq_base,
        float    freq_scale,
        uint32_t anchor_cap,
        uint32_t gist_cap,
        uint32_t recalled_cap,
        uint32_t bridge_cap,
        uint32_t window_cap) {
    if (!impl) {
        return false;
    }
    NmConfig c{};
    if (nm_config_default(&c) != NM_OK) {
        return false;
    }
    c.mode               = NM_MODE_FIELD_AND_ORBITAL;
    c.num_global_layers  = layers;
    c.num_kv_heads       = kv_heads;
    c.head_dim           = head_dim;
    c.rotary_dim         = rotary_dim;
    c.rope_layout        = rope_layout;
    c.rope_theta         = freq_base;
    c.rope_scale         = freq_scale > 0.0f ? freq_scale : 1.0f;
    c.anchor_cap         = anchor_cap;
    c.gist_cap           = gist_cap;
    c.recalled_cap       = recalled_cap;
    c.bridge_cap         = bridge_cap;
    c.window_cap         = window_cap;
    c.frame_span         = gist_cap + recalled_cap + bridge_cap + window_cap + 1;
    c.orbital_store_all  = cfg.store_all;
    c.recall_max_records = std::max<uint32_t>(1u, cfg.max_records);
    c.recall_context_turns = 2;
    c.recall_kv_cache_cap = 0;
    c.orbital_ram_budget_bytes  = 64u * 1024u * 1024u;
    c.orbital_disk_budget_bytes = 128u * 1024u * 1024u;
    c.gist_residency     = NM_RESIDENCY_SYSMEM;
    c.orbital_residency  = NM_RESIDENCY_SYSMEM;
    impl->ncfg       = c;
    impl->configured = true;
    if (!impl->create_session()) {
        return false;
    }
    LOG_INF("narmer tier-2: narmer-ffi session ready (layers=%u, kv_heads=%u, head_dim=%u, "
            "recalled_cap=%u, max_records=%u)\n",
            layers, kv_heads, head_dim, recalled_cap, c.recall_max_records);
    return true;
}

bool llama_narmer_orbital::ready() const {
    return impl && impl->session != nullptr;
}

void llama_narmer_orbital::reset() {
    if (impl && impl->configured) {
        impl->create_session();
    }
}

void llama_narmer_orbital::set_true_len(uint64_t true_len) {
    if (!ready()) {
        return;
    }
    if (nm_session_set_true_len(impl->session, true_len) != NM_OK) {
        LOG_WRN("narmer tier-2: nm_session_set_true_len(%llu) failed\n",
                (unsigned long long) true_len);
    }
}

bool llama_narmer_orbital::commit_turn(const std::string & text, int role, uint64_t true_pos) {
    if (!ready() || text.empty()) {
        return false;
    }
    size_t stored = 0;
    const NmStatus st = nm_session_commit_turn_memory_with_role(
            impl->session, text.c_str(), static_cast<uint32_t>(role), true_pos, 0,
            nullptr, 0, false, &stored);
    if (st != NM_OK) {
        LOG_WRN("narmer tier-2: commit_turn(role=%d) failed (%d)\n", role, (int) st);
        return false;
    }
    return true;
}

size_t llama_narmer_orbital::commit_system_overflow(const std::string & text, uint64_t pos) {
    if (!ready() || text.empty()) {
        return 0;
    }
    size_t stored = 0;
    const NmStatus st = nm_session_commit_system_overflow(impl->session, text.c_str(), pos, &stored);
    if (st != NM_OK) {
        LOG_WRN("narmer tier-2: commit_system_overflow failed (%d)\n", (int) st);
        return 0;
    }
    return stored;
}

std::string llama_narmer_orbital::tool_directory(size_t max_chars) const {
    if (!ready() || max_chars == 0) {
        return "";
    }
    size_t len = 0;
    if (nm_session_tool_directory(impl->session, max_chars, nullptr, 0, &len) != NM_OK || len == 0) {
        return "";
    }
    std::string out(len + 1, '\0');
    if (nm_session_tool_directory(impl->session, max_chars, out.data(), out.size(), &len) != NM_OK) {
        return "";
    }
    out.resize(len);
    return out;
}

std::string llama_narmer_orbital::query_recall(const std::string & query, uint32_t max_tokens) {
    if (!ready() || query.empty() || max_tokens == 0) {
        return "";
    }
    RecallCollectCtx ctx;
    ctx.max_chars = static_cast<size_t>(max_tokens) * 4u;
    NmTurnPrep prep{};
    const NmStatus st = nm_session_begin_turn(
            impl->session, query.c_str(), narmer_collect_cb, &ctx, &prep);
    if (st != NM_OK) {
        LOG_WRN("narmer tier-2: begin_turn failed (%d)\n", (int) st);
        return "";
    }
    LOG_DBG("narmer tier-2: query selected %zu records (%zu rehydrated tokens)\n",
            prep.recalled_records, prep.rehydrated_tokens);
    return ctx.out;
}

#else

struct llama_narmer_orbital::Impl {};

llama_narmer_orbital::llama_narmer_orbital(const llama_narmer_orbital_config & cfg) : cfg(cfg) {}
llama_narmer_orbital::~llama_narmer_orbital() = default;
bool llama_narmer_orbital::init(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float,
                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
    LOG_WRN("narmer tier-2: built without LLAMA_USE_NARMER_FFI\n");
    return false;
}
bool llama_narmer_orbital::ready() const { return false; }
void llama_narmer_orbital::reset() {}
void llama_narmer_orbital::set_true_len(uint64_t) {}
bool llama_narmer_orbital::commit_turn(const std::string &, int, uint64_t) { return false; }
size_t llama_narmer_orbital::commit_system_overflow(const std::string &, uint64_t) { return 0; }
std::string llama_narmer_orbital::tool_directory(size_t) const { return ""; }
std::string llama_narmer_orbital::query_recall(const std::string &, uint32_t) { return ""; }

#endif
