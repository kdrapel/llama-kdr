#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_narmer_orbital_config {
    bool     enabled       = false;
    uint32_t recalled_cap  = 1024;  // max tokens to inject into [recalled]
    uint32_t max_records   = 6;     // max recalled chunks per turn
    uint32_t max_chars     = 640;   // target chunk size in chars
    uint32_t overlap_chars = 64;    // line/char overlap between adjacent chunks
    float    mmr_lambda    = 0.85f;
    float    bm25_k1       = 1.2f;
    float    bm25_b        = 0.65f;

    static llama_narmer_orbital_config from_env(bool narmer_enabled);
};

struct llama_narmer_chunk {
    uint64_t    id        = 0;
    uint64_t    pos_start = 0; // approximate token offset in original prompt
    std::string breadcrumb;
    std::string text;
    uint32_t    est_toks  = 0;
    uint32_t    term_len  = 0;
    std::vector<std::string> unique_terms;
};

class llama_narmer_orbital {
public:
    explicit llama_narmer_orbital(const llama_narmer_orbital_config & cfg);

    const llama_narmer_orbital_config & config() const { return cfg; }

    void clear();

    // Index a block of text (e.g. prompt body outside [anchor] and [tail]).
    // Returns number of chunks added.
    size_t ingest_text(const std::string & text, uint64_t base_token_pos, uint64_t total_tokens_in_text);

    // Select top-K relevant chunks for query_text within cfg.recalled_cap tokens,
    // sorted chronologically and formatted as a compact recall block.
    std::string recall_block(const std::string & query_text, uint32_t max_tokens = 0) const;

    size_t num_chunks() const { return chunks.size(); }

private:
    struct posting {
        uint32_t doc_id;
        uint16_t tf;
    };

    void index_chunk(const std::string & text, const std::string & breadcrumb, uint64_t pos_start);

    llama_narmer_orbital_config cfg;
    std::vector<llama_narmer_chunk> chunks;
    std::unordered_map<std::string, std::vector<posting>> inv_index;
    uint64_t total_term_len = 0;
};
