#pragma once

#include <cstdint>
#include <memory>
#include <string>

struct llama_narmer_orbital_config {
    bool     enabled       = false;
    uint32_t recalled_cap  = 1024;
    uint32_t max_records   = 12;
    bool     store_all     = true;

    static llama_narmer_orbital_config from_env(bool narmer_enabled);
};

// Tier-2 orbital memory wrapper around narmer-ffi (nm_session_* C ABI).
// The session is used only for structure-aware record storage and recall.
// K/V rehydration into the llama.cpp fixed frame is driven by the server.
class llama_narmer_orbital {
public:
    explicit llama_narmer_orbital(const llama_narmer_orbital_config & cfg);
    ~llama_narmer_orbital();

    llama_narmer_orbital(const llama_narmer_orbital &) = delete;
    llama_narmer_orbital & operator=(const llama_narmer_orbital &) = delete;

    const llama_narmer_orbital_config & config() const { return cfg; }

    bool init(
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
            uint32_t window_cap);

    bool ready() const;
    void reset();
    void set_true_len(uint64_t true_len);

    // role: NmRecordRole numeric value (0=user, 1=assistant, 2=tool, 3=document, 4=system, 5=tool_schema)
    bool commit_turn(const std::string & text, int role, uint64_t true_pos);
    size_t commit_system_overflow(const std::string & text, uint64_t pos);
    std::string tool_directory(size_t max_chars) const;

    // Runs nm_session_begin_turn and collects selected records as a recall block.
    std::string query_recall(const std::string & query, uint32_t max_tokens);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    llama_narmer_orbital_config cfg;
};
