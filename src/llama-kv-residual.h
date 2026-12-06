#pragma once

#include "llama.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// ResidualKV / DeltaKV configuration and modular Pre-RoPE K + V reference+delta store.

struct llama_kv_residual_config {
    enum llama_kv_compression_level level              = LLAMA_KV_COMPRESSION_NONE;
    int32_t                         ref_stride         = 16;
    int32_t                         residual_bits      = 4;
    enum ggml_type                  anchor_type        = GGML_TYPE_F16;
    enum ggml_type                  ggml_residual_type = GGML_TYPE_Q4_0;
    bool                            pre_rope_k         = true;

    bool enabled() const {
        return level != LLAMA_KV_COMPRESSION_NONE;
    }
};

LLAMA_API llama_kv_residual_config llama_kv_residual_config_from_params(
        enum llama_kv_compression_level level,
        int32_t                         ref_stride_override    = 0,
        int32_t                         residual_bits_override = 0);

LLAMA_API const char * llama_kv_residual_level_name(enum llama_kv_compression_level level);

// Block size (elements per quantized residual block)
static constexpr int32_t LLAMA_KV_RESIDUAL_BLOCK_SIZE = 32;

LLAMA_API size_t llama_kv_residual_block_bytes(int32_t residual_bits);
LLAMA_API size_t llama_kv_residual_row_bytes(int64_t n_embd, int32_t residual_bits);

// Encode delta = x - anchor into quantized residual blocks (n_embd must be divisible by 32)
LLAMA_API void llama_kv_residual_encode_row(
        const float * x,
        const float * anchor,
        uint8_t *     dst,
        int64_t       n_embd,
        int32_t       residual_bits);

// Reconstruct dst = anchor + decode(src)
LLAMA_API void llama_kv_residual_decode_row(
        const float *   anchor,
        const uint8_t * src,
        float *         dst,
        int64_t         n_embd,
        int32_t         residual_bits);

// Apply standard or NeoX RoPE in-place to a reconstructed pre-RoPE K vector [n_embd_head * n_head_kv]
LLAMA_API void llama_kv_residual_apply_rope(
        float * k_vec,
        int32_t n_embd_head,
        int32_t n_head_kv,
        int32_t n_rot,
        int32_t pos,
        float   freq_base,
        bool    neox);

class LLAMA_API llama_kv_residual_cache {
public:
    llama_kv_residual_cache(
            const llama_kv_residual_config & cfg,
            int32_t                          n_layer,
            int32_t                          n_ctx,
            int32_t                          n_embd_k,
            int32_t                          n_embd_v);

    const llama_kv_residual_config & config() const { return cfg_; }
    int32_t n_layer()   const { return n_layer_; }
    int32_t n_ctx()     const { return n_ctx_; }
    int32_t n_anchors() const { return n_anchors_; }
    int32_t n_embd_k()  const { return n_embd_k_; }
    int32_t n_embd_v()  const { return n_embd_v_; }

    // Append a token at cell_idx with logical position pos.
    // When cfg.pre_rope_k is true, k_in must be pre-RoPE.
    void append_token(
            int32_t       layer,
            int32_t       cell_idx,
            int32_t       pos,
            const float * k_in,
            const float * v_in);

    // Full reconstruction for cells [0, n_kv)
    void reconstruct_k_full(
            int32_t layer,
            int32_t n_kv,
            float * dst_k,
            bool    apply_rope  = false,
            int32_t n_embd_head = 0,
            int32_t n_head_kv   = 0,
            int32_t n_rot       = 0,
            float   freq_base   = 10000.0f,
            bool    neox        = true) const;

    void reconstruct_v_full(
            int32_t layer,
            int32_t n_kv,
            float * dst_v) const;

    // On-demand reconstruction for active/selected token indices (e.g. QSA kv_rows)
    void reconstruct_k_selected(
            int32_t         layer,
            const int32_t * row_idxs,
            int32_t         n_rows,
            float *         dst_k,
            bool            apply_rope  = false,
            int32_t         n_embd_head = 0,
            int32_t         n_head_kv   = 0,
            int32_t         n_rot       = 0,
            float           freq_base   = 10000.0f,
            bool            neox        = true) const;

    void reconstruct_v_selected(
            int32_t         layer,
            const int32_t * row_idxs,
            int32_t         n_rows,
            float *         dst_v) const;

    size_t memory_bytes() const;
    size_t f16_equivalent_bytes() const;
    double compression_ratio_vs_f16() const;

private:
    struct layer_store {
        std::vector<ggml_fp16_t> anchors_k; // [n_anchors * n_embd_k]
        std::vector<ggml_fp16_t> anchors_v; // [n_anchors * n_embd_v]
        std::vector<uint8_t>     deltas_k;  // [n_ctx * row_bytes_k]
        std::vector<uint8_t>     deltas_v;  // [n_ctx * row_bytes_v]
    };

    void decode_anchor(const std::vector<ggml_fp16_t> & anchors, int32_t anchor_idx, int32_t n_embd, float * dst) const;
    void reconstruct_one_k(
            int32_t layer,
            int32_t cell_idx,
            float * dst,
            bool    apply_rope,
            int32_t n_embd_head,
            int32_t n_head_kv,
            int32_t n_rot,
            float   freq_base,
            bool    neox) const;
    void reconstruct_one_v(int32_t layer, int32_t cell_idx, float * dst) const;

    llama_kv_residual_config cfg_;
    int32_t                  n_layer_     = 0;
    int32_t                  n_ctx_       = 0;
    int32_t                  n_anchors_   = 0;
    int32_t                  n_embd_k_    = 0;
    int32_t                  n_embd_v_    = 0;
    size_t                   row_bytes_k_ = 0;
    size_t                   row_bytes_v_ = 0;

    std::vector<int32_t>     positions_; // [n_ctx]
    std::vector<layer_store> layers_;    // [n_layer]
};
