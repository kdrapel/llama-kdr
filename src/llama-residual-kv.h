#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

// bit 15 marks an uncompressed reference token; low 15 bits hold ref_idx (max 32767 refs).
constexpr uint16_t LLAMA_RESIDUAL_KV_REF_FLAG = 0x8000u;
constexpr uint16_t LLAMA_RESIDUAL_KV_REF_MASK = 0x7FFFu;

struct llama_residual_kv_config {
    bool     enabled    = false;
    bool     compact    = true;  // true = shared 1-layer scratch + compact window ring (real VRAM savings)
    uint32_t bits       = 2;     // 2 or 4 bits per residual element
    uint32_t stride     = 16;    // base reference stride
    float    alpha      = 0.5f;  // dynamic-stride growth factor (0 = fixed stride, >0 = logarithmic)
    uint32_t sink_cap   = 128;   // leading tokens always kept uncompressed as references
    uint32_t window_cap = 512;   // recent uncompressed window kept outside residual store
    uint32_t group_size = 32;    // quantization group size (must divide head_dim)
    uint32_t max_tokens = 0;     // 0 = set from kv_size
    uint32_t max_refs   = 0;     // 0 = auto-computed from stride/alpha/max_tokens

    static llama_residual_kv_config from_env();
};

class llama_residual_kv_store {
public:
    llama_residual_kv_store(
            const llama_residual_kv_config & cfg,
            uint32_t n_layers,
            uint32_t n_kv_heads,
            uint32_t head_dim,
            uint32_t max_tokens);
    ~llama_residual_kv_store();

    llama_residual_kv_store(const llama_residual_kv_store &) = delete;
    llama_residual_kv_store & operator=(const llama_residual_kv_store &) = delete;

    bool     is_ready() const { return ready; }
    bool     is_compact() const { return ready && cfg.compact; }
    uint32_t num_layers() const { return n_layers; }
    uint32_t num_kv_heads() const { return n_kv_heads; }
    uint32_t get_head_dim() const { return head_dim; }
    uint32_t get_max_tokens() const { return max_tokens; }
    uint32_t get_max_refs() const { return max_refs; }
    uint32_t get_ref_count() const { return ref_count; }
    uint32_t get_window_cap() const { return cfg.window_cap; }
    uint32_t get_window_alloc() const { return win_alloc; }
    uint32_t get_compressed_end() const { return compressed_end; }
    uint32_t get_bits() const { return cfg.bits; }
    float    get_alpha() const { return cfg.alpha; }
    uint32_t get_bytes_per_res_row() const { return bytes_per_res_row; }
    size_t   bytes_used() const { return total_bytes; }

    void clear();

    // Dynamic-stride scheduling from arXiv:2602.08005: returns true if token_idx becomes a reference.
    bool should_be_reference(uint32_t token_idx) const;

    // Compact mode (Phase 2B): record the contiguous cell range written by the current ubatch.
    void set_pending_write(uint32_t cell_start, uint32_t n_cells);

    // Compact mode (Phase 2B): called right after layer's cpy_v completes and before flash_attn_ext runs.
    // Saves newly written tokens to the layer's window ring, restores older window tokens, and
    // reconstructs compressed history [0, compressed_end) into the shared scratch buffer.
    bool on_layer_kv_written(
            uint32_t layer_idx,
            uint16_t * d_scratch_k,
            uint16_t * d_scratch_v,
            void * stream = nullptr);

    // Compact mode (Phase 2B): compress [compressed_end, target_end) from per-layer window rings.
    bool compress_from_window(uint32_t target_end, void * stream = nullptr);

    // In-place compress + reconstruct on llama_kv_cache FP16 layer tensors [kv_size, n_kv_heads * head_dim].
    bool roundtrip_layers_kv_inplace(
            const std::vector<uint16_t *> & k_layers,
            const std::vector<uint16_t *> & v_layers,
            uint32_t cell_start,
            uint32_t n_cells,
            void * stream = nullptr);

    // Compress n_tokens consecutive FP16 K/V rows with layout [n_layers, n_kv_heads, n_tokens, head_dim].
    // k_dev and v_dev must be device pointers when LLAMA_USE_RESIDUAL_KV is defined.
    bool compress_batch(
            const uint16_t * k_dev,
            const uint16_t * v_dev,
            uint32_t token_start,
            uint32_t n_tokens,
            void * stream = nullptr);

    // Reconstruct n_tokens consecutive FP16 K/V rows starting at token_start into k_out_dev/v_out_dev.
    bool reconstruct_range(
            uint16_t * k_out_dev,
            uint16_t * v_out_dev,
            uint32_t token_start,
            uint32_t n_tokens,
            void * stream = nullptr) const;

    // Run a GPU self-test verifying 2-bit and 4-bit residual reconstruction quality on synthetic data.
    static bool self_test();

private:
    llama_residual_kv_config cfg;
    uint32_t n_layers          = 0;
    uint32_t n_kv_heads        = 0;
    uint32_t head_dim          = 0;
    uint32_t max_tokens        = 0;
    uint32_t max_refs          = 0;
    uint32_t n_groups          = 0;
    uint32_t bytes_per_res_row = 0;
    uint32_t ref_count         = 0;
    uint32_t next_ref_pos      = 0;
    uint32_t win_alloc         = 0;
    uint32_t compressed_end    = 0;
    uint32_t pending_start     = 0;
    uint32_t pending_n         = 0;
    size_t   total_bytes       = 0;
    bool     ready             = false;

    // Device buffers:
    //   ref_k / ref_v : [n_layers * n_kv_heads, max_refs, head_dim] FP16
    //   ref_k_norm    : [n_layers * n_kv_heads, max_refs] FP32
    //   res_k / res_v : [n_layers * n_kv_heads, max_tokens, bytes_per_res_row] uint8
    //   ref_ids       : [n_layers * n_kv_heads, max_tokens] uint16
    //   d_win_k / v   : compact mode per-layer uncompressed ring [win_alloc, n_kv_heads * head_dim] FP16
    uint16_t * d_ref_k      = nullptr;
    uint16_t * d_ref_v      = nullptr;
    float    * d_ref_k_norm = nullptr;
    uint8_t  * d_res_k      = nullptr;
    uint8_t  * d_res_v      = nullptr;
    uint16_t * d_ref_ids    = nullptr;
    std::vector<uint16_t *> d_win_k;
    std::vector<uint16_t *> d_win_v;
    uint8_t  * d_tmp_flags = nullptr;
    uint16_t * d_tmp_slots = nullptr;
    uint32_t   d_tmp_cap   = 0;

    bool ensure_tmp_buffers(uint32_t n_cells);
};
