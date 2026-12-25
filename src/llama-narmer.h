#pragma once

#include <cstdint>
#include <vector>

struct ggml_tensor;

struct llama_narmer_config {
    bool     enabled          = false;
    uint32_t anchor_cap       = 256;
    bool     anchor_auto      = true;
    uint32_t gist_cap         = 512;
    uint32_t recalled_cap     = 1024;
    uint32_t bridge_cap       = 128;
    uint32_t window_cap       = 2048;
    uint32_t ubatch_headroom  = 2048;
    float    lambda_mass      = 0.08f;
    float    lambda_read      = 0.25f;
    float    lambda_topic     = 0.04f;
    float    lambda_focus     = 0.0f;
    float    sharpness_ratio  = 4.0f;
    float    mass_bias_alpha  = 1.0f;
    float    mass_bias_max    = 6.0f;

    uint32_t frame_cap() const {
        return anchor_cap + gist_cap + recalled_cap + bridge_cap + window_cap;
    }

    uint32_t recalled_band_start() const {
        return anchor_cap + gist_cap;
    }

    uint32_t tail_base_slot() const {
        return anchor_cap + gist_cap + recalled_cap + bridge_cap;
    }

    uint32_t total_cells() const {
        // pad to 256 like llama_kv_cache_iswa SWA cache; reserve room for auto-sized anchor
        const uint32_t raw    = frame_cap() + ubatch_headroom;
        const uint32_t padded = ((raw + 255u) / 256u) * 256u;
        return anchor_auto ? std::max<uint32_t>(padded, 16384u) : padded;
    }

    static llama_narmer_config from_env(uint32_t n_ubatch);
};

class llama_narmer_field {
public:
    llama_narmer_field(
            const llama_narmer_config & cfg,
            uint32_t n_layers,
            uint32_t n_kv_heads,
            uint32_t head_dim,
            uint32_t rotary_dim,
            uint32_t rope_layout,
            float    freq_base,
            float    freq_scale);
    ~llama_narmer_field();

    llama_narmer_field(const llama_narmer_field &) = delete;
    llama_narmer_field & operator=(const llama_narmer_field &) = delete;

    const llama_narmer_config & config() const { return cfg; }

    void set_anchor_cap(uint32_t new_anchor_cap, uint32_t kv_size);

    uint32_t gist_count() const { return active_wells; }
    uint32_t num_layers() const { return n_layers; }
    uint32_t num_kv_heads() const { return n_kv_heads; }
    uint32_t get_head_dim() const { return head_dim; }
    uint32_t get_rotary_dim() const { return rotary_dim; }
    uint32_t get_rope_layout() const { return rope_layout; }
    float    get_freq_base() const { return freq_base; }
    float    get_freq_scale() const { return freq_scale; }

    uint32_t recalled_count() const { return recalled_n; }
    int32_t  recalled_pos_start() const { return recalled_pos0; }
    void     set_swa_window(uint32_t n_swa) { swa_window = n_swa; }
    uint32_t get_swa_window() const { return swa_window; }
    void     set_recalled(uint32_t n, int32_t pos_start);
    void     clear_recalled();
    int32_t  gist_pos_limit(int32_t window_min_pos) const;

    // Copy K/V rows from decoded scratch slots into the fixed recalled band.
    bool copy_slots_to_band(
            const std::vector<ggml_tensor *> & k_tensors,
            const std::vector<ggml_tensor *> & v_tensors,
            const std::vector<uint32_t> & src_slots,
            uint32_t band_start,
            uint32_t n);
    uint64_t total_merges() const { return n_merges; }
    bool     is_ready() const { return ready; }

    // mean additive attention bias across (layer, kv_head) for a physical slot
    float slot_attn_bias(uint32_t slot) const {
        return slot < host_slot_bias.size() ? host_slot_bias[slot] : 0.0f;
    }

    void reset();

    // Evict [evict_slot_start, evict_slot_start + evict_count) into the well pool,
    // merge to gist_cap wells, shift [evict_slot_start + evict_count, tail_end) left
    // preserving their true positions (delta_pos = 0), and materialize gist wells into
    // [anchor_cap, anchor_cap + new_gist_count) with forward-RoPE positions ending at
    // window_min_pos - 1.
    bool compact(
            const std::vector<ggml_tensor *> & k_tensors,
            const std::vector<ggml_tensor *> & v_tensors,
            uint32_t evict_slot_start,
            uint32_t evict_count,
            uint32_t tail_end,
            const float * evict_stored_pos,
            uint64_t evict_true_pos_start,
            int32_t  window_min_pos);

private:
    bool ensure_device_buffers(
            const std::vector<ggml_tensor *> & k_tensors,
            const std::vector<ggml_tensor *> & v_tensors);
    void release_device_buffers();

    llama_narmer_config cfg;
    uint32_t n_layers    = 0;
    uint32_t n_kv_heads  = 0;
    uint32_t num_heads   = 0;
    uint32_t head_dim    = 0;
    uint32_t rotary_dim  = 0;
    uint32_t rope_layout = 0;
    uint32_t well_stride = 0;
    uint32_t kv_cells    = 0;

    float    freq_base   = 10000.0f;
    float    freq_scale  = 1.0f;

    uint32_t active_wells = 0;
    uint32_t recalled_n    = 0;
    int32_t  recalled_pos0 = -1;
    uint32_t swa_window    = 0;
    uint64_t n_merges     = 0;
    bool     ready        = false;
    bool     alloc_done   = false;

    std::vector<float> host_slot_bias;

    // device pointers (managed when LLAMA_USE_NARMER is defined)
    void ** d_layer_k_ptrs = nullptr;
    void ** d_layer_v_ptrs = nullptr;
    float * d_inv_freq     = nullptr;
    float * d_k_pre        = nullptr;
    float * d_v_wells      = nullptr;
    float * d_k_norm       = nullptr;
    float * d_mass         = nullptr;
    double * d_true_pos    = nullptr;
    float * d_read_ema     = nullptr;
    uint16_t * d_topics    = nullptr;
    void * d_row_best      = nullptr;
    void * d_global_best   = nullptr;
    float * d_attn_bias    = nullptr;
    float * d_stored_pos   = nullptr;
    float * d_delta_pos    = nullptr;
    void * d_shift_stage   = nullptr;
    size_t shift_stage_bytes = 0;
    std::vector<void *> last_k_ptrs;
    std::vector<void *> last_v_ptrs;
};
