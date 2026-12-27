#include "llama-residual-kv.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(LLAMA_USE_RESIDUAL_KV)
extern "C" {
int  residual_kv_hip_alloc(void ** ptr, size_t bytes);
void residual_kv_hip_free(void * ptr);
int  residual_kv_hip_memset(void * ptr, int val, size_t bytes);
int  residual_kv_hip_memcpy_h2d(void * dst, const void * src, size_t bytes);
int  residual_kv_hip_memcpy_d2h(void * dst, const void * src, size_t bytes);
int  residual_kv_hip_memcpy_d2d(void * dst, const void * src, size_t bytes, void * stream);
int  residual_kv_hip_sync();
int  residual_kv_hip_compress_strided(
        const uint16_t * k_in, const uint16_t * v_in,
        uint16_t * ref_k, uint16_t * ref_v, float * ref_k_norm,
        uint8_t * res_k, uint8_t * res_v, uint16_t * ref_ids,
        const uint8_t * is_ref_flags, const uint16_t * ref_slot_map,
        uint32_t head_slot_base, uint32_t n_heads, uint32_t head_dim,
        uint32_t head_stride, uint32_t tok_stride,
        uint32_t max_tokens, uint32_t max_refs,
        uint32_t token_start, uint32_t n_tokens, uint32_t ref_count_base,
        uint32_t bits, uint32_t group_size, uint32_t bytes_per_res_row,
        void * stream);
int  residual_kv_hip_reconstruct_strided(
        const uint16_t * ref_k, const uint16_t * ref_v,
        const uint8_t * res_k, const uint8_t * res_v, const uint16_t * ref_ids,
        uint16_t * k_out, uint16_t * v_out,
        uint32_t head_slot_base, uint32_t n_heads, uint32_t head_dim,
        uint32_t head_stride, uint32_t tok_stride,
        uint32_t max_tokens, uint32_t max_refs,
        uint32_t token_start, uint32_t n_tokens,
        uint32_t bits, uint32_t group_size, uint32_t bytes_per_res_row,
        void * stream);
int  residual_kv_hip_compress(
        const uint16_t * k_in, const uint16_t * v_in,
        uint16_t * ref_k, uint16_t * ref_v, float * ref_k_norm,
        uint8_t * res_k, uint8_t * res_v, uint16_t * ref_ids,
        const uint8_t * is_ref_flags, const uint16_t * ref_slot_map,
        uint32_t n_heads_total, uint32_t head_dim,
        uint32_t max_tokens, uint32_t max_refs,
        uint32_t token_start, uint32_t n_tokens, uint32_t ref_count_base,
        uint32_t bits, uint32_t group_size, uint32_t bytes_per_res_row,
        void * stream);
int  residual_kv_hip_reconstruct(
        const uint16_t * ref_k, const uint16_t * ref_v,
        const uint8_t * res_k, const uint8_t * res_v, const uint16_t * ref_ids,
        uint16_t * k_out, uint16_t * v_out,
        uint32_t n_heads_total, uint32_t head_dim,
        uint32_t max_tokens, uint32_t max_refs,
        uint32_t token_start, uint32_t n_tokens,
        uint32_t bits, uint32_t group_size, uint32_t bytes_per_res_row,
        void * stream);
}
#endif

static uint32_t rkv_getenv_u32(const char * name, uint32_t fallback) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) {
        return fallback;
    }
    char * end = nullptr;
    unsigned long x = std::strtoul(v, &end, 10);
    return (end != v) ? static_cast<uint32_t>(x) : fallback;
}

static float rkv_getenv_f32(const char * name, float fallback) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) {
        return fallback;
    }
    char * end = nullptr;
    float x = std::strtof(v, &end);
    return (end != v) ? x : fallback;
}

llama_residual_kv_config llama_residual_kv_config::from_env() {
    llama_residual_kv_config cfg;
    const char * en = std::getenv("LLAMA_RESIDUAL_KV");
    if (en && en[0] && std::strcmp(en, "0") != 0 && std::strcmp(en, "false") != 0) {
        cfg.enabled = true;
    }
    const char * cm = std::getenv("LLAMA_RESIDUAL_KV_COMPACT");
    if (cm && cm[0] && (std::strcmp(cm, "0") == 0 || std::strcmp(cm, "false") == 0)) {
        cfg.compact = false;
    }
    const uint32_t bits = rkv_getenv_u32("LLAMA_RESIDUAL_KV_BITS", cfg.bits);
    cfg.bits       = (bits == 4u) ? 4u : 2u;
    cfg.stride     = std::max<uint32_t>(1u, rkv_getenv_u32("LLAMA_RESIDUAL_KV_STRIDE", cfg.stride));
    cfg.alpha      = std::max<float>(0.0f, rkv_getenv_f32("LLAMA_RESIDUAL_KV_ALPHA", cfg.alpha));
    cfg.sink_cap   = rkv_getenv_u32("LLAMA_RESIDUAL_KV_SINK", cfg.sink_cap);
    cfg.window_cap = rkv_getenv_u32("LLAMA_RESIDUAL_KV_WINDOW", cfg.window_cap);
    cfg.group_size = rkv_getenv_u32("LLAMA_RESIDUAL_KV_GROUP", cfg.group_size);
    return cfg;
}

static uint32_t rkv_count_refs_upper_bound(const llama_residual_kv_config & cfg, uint32_t max_tokens) {
    uint32_t count = std::min(cfg.sink_cap, max_tokens);
    uint32_t pos   = cfg.sink_cap;
    while (pos < max_tokens) {
        ++count;
        const float rel = float(pos - cfg.sink_cap);
        const float dyn = (cfg.alpha > 0.0f)
            ? float(cfg.stride) * (1.0f + cfg.alpha * std::log2(1.0f + rel / float(cfg.stride)))
            : float(cfg.stride);
        pos += std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dyn)));
    }
    return std::min<uint32_t>(std::max<uint32_t>(count, 1u), LLAMA_RESIDUAL_KV_REF_MASK);
}

llama_residual_kv_store::llama_residual_kv_store(
        const llama_residual_kv_config & cfg_in,
        uint32_t n_layers_in,
        uint32_t n_kv_heads_in,
        uint32_t head_dim_in,
        uint32_t max_tokens_in) :
    cfg(cfg_in),
    n_layers(n_layers_in),
    n_kv_heads(n_kv_heads_in),
    head_dim(head_dim_in),
    max_tokens(max_tokens_in) {
    if (n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || max_tokens == 0) {
        return;
    }
    if (cfg.group_size != 32 || (head_dim % cfg.group_size) != 0) {
        LLAMA_LOG_WARN("%s: unsupported group_size=%u for head_dim=%u (requires 32)\n",
                __func__, cfg.group_size, head_dim);
        return;
    }

    n_groups = head_dim / cfg.group_size;
    // half2 (4 bytes) per group for (min, scale) + packed 2-bit or 4-bit codes.
    bytes_per_res_row = n_groups * (4u + (cfg.group_size * cfg.bits) / 8u);
    max_refs = (cfg.max_refs > 0)
        ? std::min<uint32_t>(cfg.max_refs, LLAMA_RESIDUAL_KV_REF_MASK)
        : rkv_count_refs_upper_bound(cfg, max_tokens);

#if defined(LLAMA_USE_RESIDUAL_KV)
    const size_t n_heads_total = size_t(n_layers) * n_kv_heads;
    const size_t ref_bytes     = n_heads_total * max_refs * head_dim * sizeof(uint16_t);
    const size_t norm_bytes    = n_heads_total * max_refs * sizeof(float);
    const size_t res_bytes     = n_heads_total * max_tokens * bytes_per_res_row;
    const size_t id_bytes      = n_heads_total * max_tokens * sizeof(uint16_t);

    if (residual_kv_hip_alloc((void **) &d_ref_k, ref_bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_ref_v, ref_bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_ref_k_norm, norm_bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_res_k, res_bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_res_v, res_bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_ref_ids, id_bytes) != 0) {
        LLAMA_LOG_ERROR("%s: HIP allocation failed\n", __func__);
        return;
    }
    total_bytes = 2 * ref_bytes + norm_bytes + 2 * res_bytes + id_bytes;

    if (cfg.compact) {
        win_alloc = std::min<uint32_t>(max_tokens, cfg.window_cap + 2048u);
        const size_t win_layer_bytes = size_t(win_alloc) * n_kv_heads * head_dim * sizeof(uint16_t);
        d_win_k.assign(n_layers, nullptr);
        d_win_v.assign(n_layers, nullptr);
        for (uint32_t il = 0; il < n_layers; ++il) {
            if (residual_kv_hip_alloc((void **) &d_win_k[il], win_layer_bytes) != 0 ||
                residual_kv_hip_alloc((void **) &d_win_v[il], win_layer_bytes) != 0) {
                LLAMA_LOG_ERROR("%s: HIP window ring allocation failed at layer %u\n", __func__, il);
                return;
            }
            total_bytes += 2 * win_layer_bytes;
        }
    }

    clear();
    ready = true;
    LLAMA_LOG_INFO("%s: ready (compact=%d, layers=%u, kv_heads=%u, hd=%u, bits=%u, stride=%u, alpha=%.2f, max_refs=%u, win=%u, vram=%.2f MiB)\n",
            __func__, (int) cfg.compact, n_layers, n_kv_heads, head_dim, cfg.bits, cfg.stride, cfg.alpha,
            max_refs, win_alloc, double(total_bytes) / (1024.0 * 1024.0));
#endif
}

llama_residual_kv_store::~llama_residual_kv_store() {
#if defined(LLAMA_USE_RESIDUAL_KV)
    residual_kv_hip_free(d_ref_k);
    residual_kv_hip_free(d_ref_v);
    residual_kv_hip_free(d_ref_k_norm);
    residual_kv_hip_free(d_res_k);
    residual_kv_hip_free(d_res_v);
    residual_kv_hip_free(d_ref_ids);
    for (auto * p : d_win_k) {
        residual_kv_hip_free(p);
    }
    for (auto * p : d_win_v) {
        residual_kv_hip_free(p);
    }
#endif
}

void llama_residual_kv_store::clear() {
    ref_count      = 0;
    next_ref_pos   = 0;
    compressed_end = 0;
    pending_start  = 0;
    pending_n      = 0;
#if defined(LLAMA_USE_RESIDUAL_KV)
    const size_t n_heads_total = size_t(n_layers) * n_kv_heads;
    if (d_ref_ids) {
        residual_kv_hip_memset(d_ref_ids, 0, n_heads_total * max_tokens * sizeof(uint16_t));
    }
#endif
}

void llama_residual_kv_store::set_pending_write(uint32_t cell_start, uint32_t n_cells) {
    pending_start = cell_start;
    pending_n     = n_cells;
}

bool llama_residual_kv_store::on_layer_kv_written(
        uint32_t layer_idx,
        uint16_t * d_scratch_k,
        uint16_t * d_scratch_v,
        void * stream) {
#if defined(LLAMA_USE_RESIDUAL_KV)
    if (!ready || !cfg.compact || layer_idx >= n_layers || !d_scratch_k || !d_scratch_v) {
        return false;
    }

    const size_t row_elems = size_t(n_kv_heads) * head_dim;
    const size_t row_bytes = row_elems * sizeof(uint16_t);
    uint16_t * wk = d_win_k[layer_idx];
    uint16_t * wv = d_win_v[layer_idx];

    // 1. Save newly written cells [pending_start, pending_start + pending_n) into window ring.
    if (pending_n > 0) {
        uint32_t rem = pending_n;
        uint32_t pos = pending_start;
        while (rem > 0) {
            const uint32_t slot  = pos % win_alloc;
            const uint32_t chunk = std::min(rem, win_alloc - slot);
            const size_t bytes   = size_t(chunk) * row_bytes;
            residual_kv_hip_memcpy_d2d(wk + size_t(slot) * row_elems, d_scratch_k + size_t(pos) * row_elems, bytes, stream);
            residual_kv_hip_memcpy_d2d(wv + size_t(slot) * row_elems, d_scratch_v + size_t(pos) * row_elems, bytes, stream);
            pos += chunk;
            rem -= chunk;
        }
    }

    // 2. Restore older uncompressed window cells [compressed_end, pending_start) into shared scratch.
    if (pending_start > compressed_end) {
        uint32_t rem = pending_start - compressed_end;
        uint32_t pos = compressed_end;
        while (rem > 0) {
            const uint32_t slot  = pos % win_alloc;
            const uint32_t chunk = std::min(rem, win_alloc - slot);
            const size_t bytes   = size_t(chunk) * row_bytes;
            residual_kv_hip_memcpy_d2d(d_scratch_k + size_t(pos) * row_elems, wk + size_t(slot) * row_elems, bytes, stream);
            residual_kv_hip_memcpy_d2d(d_scratch_v + size_t(pos) * row_elems, wv + size_t(slot) * row_elems, bytes, stream);
            pos += chunk;
            rem -= chunk;
        }
    }

    // 3. Reconstruct compressed history [0, compressed_end) into shared scratch for flash_attn_ext.
    if (compressed_end > 0) {
        const uint32_t tok_stride  = n_kv_heads * head_dim;
        const uint32_t head_stride = head_dim;
        const int rc = residual_kv_hip_reconstruct_strided(
                d_ref_k, d_ref_v, d_res_k, d_res_v, d_ref_ids,
                d_scratch_k, d_scratch_v,
                layer_idx * n_kv_heads, n_kv_heads, head_dim,
                head_stride, tok_stride,
                max_tokens, max_refs, 0, compressed_end,
                cfg.bits, cfg.group_size, bytes_per_res_row, stream);
        if (rc != 0) {
            LLAMA_LOG_ERROR("%s: reconstruct failed at layer %u (rc=%d)\n", __func__, layer_idx, rc);
            return false;
        }
    }

    // Ensure D2D window copies and reconstruction on stream 0 finish before flash_attn_ext on ggml's stream.
    if (stream == nullptr) {
        residual_kv_hip_sync();
    }

    return true;
#else
    (void) layer_idx; (void) d_scratch_k; (void) d_scratch_v; (void) stream;
    return false;
#endif
}

bool llama_residual_kv_store::compress_from_window(uint32_t target_end, void * stream) {
#if defined(LLAMA_USE_RESIDUAL_KV)
    if (!ready || !cfg.compact || target_end <= compressed_end || target_end > max_tokens) {
        return true;
    }

    uint32_t cur = compressed_end;
    while (cur < target_end) {
        const uint32_t slot    = cur % win_alloc;
        const uint32_t n_cells = std::min(target_end - cur, win_alloc - slot);

        std::vector<uint8_t>  h_flags(n_cells, 0);
        std::vector<uint16_t> h_slots(n_cells, 0);
        const uint32_t base_refs = ref_count;
        uint32_t local_refs = 0;

        for (uint32_t i = 0; i < n_cells; ++i) {
            const uint32_t tok = cur + i;
            const bool is_ref = should_be_reference(tok) && (base_refs + local_refs < max_refs);
            if (is_ref) {
                h_flags[i] = 1;
                h_slots[i] = static_cast<uint16_t>(base_refs + local_refs);
                ++local_refs;
                if (tok < cfg.sink_cap) {
                    next_ref_pos = tok + 1u;
                } else {
                    const float rel = float(tok - cfg.sink_cap);
                    const float dyn = (cfg.alpha > 0.0f)
                        ? float(cfg.stride) * (1.0f + cfg.alpha * std::log2(1.0f + rel / float(cfg.stride)))
                        : float(cfg.stride);
                    next_ref_pos = tok + std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dyn)));
                }
            } else {
                h_slots[i] = static_cast<uint16_t>(local_refs);
            }
        }

        uint8_t  * d_flags = nullptr;
        uint16_t * d_slots = nullptr;
        if (residual_kv_hip_alloc((void **) &d_flags, n_cells) != 0 ||
            residual_kv_hip_alloc((void **) &d_slots, n_cells * sizeof(uint16_t)) != 0) {
            residual_kv_hip_free(d_flags);
            residual_kv_hip_free(d_slots);
            return false;
        }
        residual_kv_hip_memcpy_h2d(d_flags, h_flags.data(), n_cells);
        residual_kv_hip_memcpy_h2d(d_slots, h_slots.data(), n_cells * sizeof(uint16_t));

        const uint32_t tok_stride  = n_kv_heads * head_dim;
        const uint32_t head_stride = head_dim;
        const size_t   slot_offset = size_t(slot) * tok_stride;
        int rc = 0;
        for (uint32_t il = 0; il < n_layers; ++il) {
            rc = residual_kv_hip_compress_strided(
                    d_win_k[il] + slot_offset, d_win_v[il] + slot_offset,
                    d_ref_k, d_ref_v, d_ref_k_norm,
                    d_res_k, d_res_v, d_ref_ids,
                    d_flags, d_slots,
                    il * n_kv_heads, n_kv_heads, head_dim,
                    head_stride, tok_stride,
                    max_tokens, max_refs, cur, n_cells, base_refs,
                    cfg.bits, cfg.group_size, bytes_per_res_row, stream);
            if (rc != 0) {
                break;
            }
        }

        residual_kv_hip_sync();
        residual_kv_hip_free(d_flags);
        residual_kv_hip_free(d_slots);

        if (rc != 0) {
            LLAMA_LOG_ERROR("%s: HIP compress failed at [%u, %u) rc=%d\n", __func__, cur, cur + n_cells, rc);
            return false;
        }
        ref_count = base_refs + local_refs;
        cur += n_cells;
    }

    compressed_end = target_end;
    return true;
#else
    (void) target_end; (void) stream;
    return false;
#endif
}

bool llama_residual_kv_store::should_be_reference(uint32_t token_idx) const {
    if (token_idx < cfg.sink_cap) {
        return true;
    }
    return token_idx >= next_ref_pos;
}

bool llama_residual_kv_store::compress_batch(
        const uint16_t * k_dev,
        const uint16_t * v_dev,
        uint32_t token_start,
        uint32_t n_tokens,
        void * stream) {
#if defined(LLAMA_USE_RESIDUAL_KV)
    if (!ready || !k_dev || !v_dev || n_tokens == 0 || token_start + n_tokens > max_tokens) {
        return false;
    }

    std::vector<uint8_t>  h_flags(n_tokens, 0);
    std::vector<uint16_t> h_slots(n_tokens, 0);
    const uint32_t base_refs = ref_count;
    uint32_t local_refs = 0;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t tok = token_start + i;
        const bool is_ref = should_be_reference(tok) && (base_refs + local_refs < max_refs);
        if (is_ref) {
            h_flags[i] = 1;
            h_slots[i] = static_cast<uint16_t>(base_refs + local_refs);
            ++local_refs;
            if (tok < cfg.sink_cap) {
                next_ref_pos = tok + 1u;
            } else {
                const float rel = float(tok - cfg.sink_cap);
                const float dyn = (cfg.alpha > 0.0f)
                    ? float(cfg.stride) * (1.0f + cfg.alpha * std::log2(1.0f + rel / float(cfg.stride)))
                    : float(cfg.stride);
                next_ref_pos = tok + std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dyn)));
            }
        } else {
            // For non-reference tokens, ref_slot_map carries count of preceding refs in this batch.
            h_slots[i] = static_cast<uint16_t>(local_refs);
        }
    }

    uint8_t  * d_flags = nullptr;
    uint16_t * d_slots = nullptr;
    if (residual_kv_hip_alloc((void **) &d_flags, n_tokens) != 0 ||
        residual_kv_hip_alloc((void **) &d_slots, n_tokens * sizeof(uint16_t)) != 0) {
        residual_kv_hip_free(d_flags);
        residual_kv_hip_free(d_slots);
        return false;
    }

    residual_kv_hip_memcpy_h2d(d_flags, h_flags.data(), n_tokens);
    residual_kv_hip_memcpy_h2d(d_slots, h_slots.data(), n_tokens * sizeof(uint16_t));

    const int rc = residual_kv_hip_compress(
            k_dev, v_dev,
            d_ref_k, d_ref_v, d_ref_k_norm,
            d_res_k, d_res_v, d_ref_ids,
            d_flags, d_slots,
            n_layers * n_kv_heads, head_dim, max_tokens, max_refs,
            token_start, n_tokens, base_refs,
            cfg.bits, cfg.group_size, bytes_per_res_row,
            stream);

    residual_kv_hip_sync();
    residual_kv_hip_free(d_flags);
    residual_kv_hip_free(d_slots);

    if (rc != 0) {
        LLAMA_LOG_ERROR("%s: HIP kernel error %d\n", __func__, rc);
        return false;
    }
    ref_count = base_refs + local_refs;
    return true;
#else
    (void) k_dev; (void) v_dev; (void) token_start; (void) n_tokens; (void) stream;
    return false;
#endif
}

bool llama_residual_kv_store::roundtrip_layers_kv_inplace(
        const std::vector<uint16_t *> & k_layers,
        const std::vector<uint16_t *> & v_layers,
        uint32_t cell_start,
        uint32_t n_cells,
        void * stream) {
#if defined(LLAMA_USE_RESIDUAL_KV)
    if (!ready || n_cells == 0 || cell_start + n_cells > max_tokens) {
        return false;
    }
    if (k_layers.size() != n_layers || v_layers.size() != n_layers) {
        return false;
    }

    std::vector<uint8_t>  h_flags(n_cells, 0);
    std::vector<uint16_t> h_slots(n_cells, 0);
    const uint32_t base_refs = ref_count;
    uint32_t local_refs = 0;

    for (uint32_t i = 0; i < n_cells; ++i) {
        const uint32_t tok = cell_start + i;
        const bool is_ref = should_be_reference(tok) && (base_refs + local_refs < max_refs);
        if (is_ref) {
            h_flags[i] = 1;
            h_slots[i] = static_cast<uint16_t>(base_refs + local_refs);
            ++local_refs;
            if (tok < cfg.sink_cap) {
                next_ref_pos = tok + 1u;
            } else {
                const float rel = float(tok - cfg.sink_cap);
                const float dyn = (cfg.alpha > 0.0f)
                    ? float(cfg.stride) * (1.0f + cfg.alpha * std::log2(1.0f + rel / float(cfg.stride)))
                    : float(cfg.stride);
                next_ref_pos = tok + std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(dyn)));
            }
        } else {
            h_slots[i] = static_cast<uint16_t>(local_refs);
        }
    }

    uint8_t  * d_flags = nullptr;
    uint16_t * d_slots = nullptr;
    if (residual_kv_hip_alloc((void **) &d_flags, n_cells) != 0 ||
        residual_kv_hip_alloc((void **) &d_slots, n_cells * sizeof(uint16_t)) != 0) {
        residual_kv_hip_free(d_flags);
        residual_kv_hip_free(d_slots);
        return false;
    }
    residual_kv_hip_memcpy_h2d(d_flags, h_flags.data(), n_cells);
    residual_kv_hip_memcpy_h2d(d_slots, h_slots.data(), n_cells * sizeof(uint16_t));

    const uint32_t tok_stride  = n_kv_heads * head_dim;
    const uint32_t head_stride = head_dim;
    const size_t   cell_offset = size_t(cell_start) * tok_stride;
    int rc = 0;
    for (uint32_t il = 0; il < n_layers; ++il) {
        uint16_t * kl = k_layers[il] + cell_offset;
        uint16_t * vl = v_layers[il] + cell_offset;
        rc = residual_kv_hip_compress_strided(
                kl, vl,
                d_ref_k, d_ref_v, d_ref_k_norm,
                d_res_k, d_res_v, d_ref_ids,
                d_flags, d_slots,
                il * n_kv_heads, n_kv_heads, head_dim,
                head_stride, tok_stride,
                max_tokens, max_refs, cell_start, n_cells, base_refs,
                cfg.bits, cfg.group_size, bytes_per_res_row, stream);
        if (rc != 0) {
            break;
        }
        rc = residual_kv_hip_reconstruct_strided(
                d_ref_k, d_ref_v, d_res_k, d_res_v, d_ref_ids,
                kl, vl,
                il * n_kv_heads, n_kv_heads, head_dim,
                head_stride, tok_stride,
                max_tokens, max_refs, cell_start, n_cells,
                cfg.bits, cfg.group_size, bytes_per_res_row, stream);
        if (rc != 0) {
            break;
        }
    }

    residual_kv_hip_sync();
    residual_kv_hip_free(d_flags);
    residual_kv_hip_free(d_slots);

    if (rc != 0) {
        LLAMA_LOG_ERROR("%s: HIP kernel error %d\n", __func__, rc);
        return false;
    }
    ref_count = base_refs + local_refs;
    return true;
#else
    (void) k_layers; (void) v_layers; (void) cell_start; (void) n_cells; (void) stream;
    return false;
#endif
}

bool llama_residual_kv_store::reconstruct_range(
        uint16_t * k_out_dev,
        uint16_t * v_out_dev,
        uint32_t token_start,
        uint32_t n_tokens,
        void * stream) const {
#if defined(LLAMA_USE_RESIDUAL_KV)
    if (!ready || !k_out_dev || !v_out_dev || n_tokens == 0 || token_start + n_tokens > max_tokens) {
        return false;
    }
    const int rc = residual_kv_hip_reconstruct(
            d_ref_k, d_ref_v, d_res_k, d_res_v, d_ref_ids,
            k_out_dev, v_out_dev,
            n_layers * n_kv_heads, head_dim, max_tokens, max_refs,
            token_start, n_tokens,
            cfg.bits, cfg.group_size, bytes_per_res_row,
            stream);
    return rc == 0;
#else
    (void) k_out_dev; (void) v_out_dev; (void) token_start; (void) n_tokens; (void) stream;
    return false;
#endif
}

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        x = sign;
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

bool llama_residual_kv_store::self_test() {
#if defined(LLAMA_USE_RESIDUAL_KV)
    const uint32_t n_layers = 1, n_heads = 2, hd = 128, n_toks = 128;
    const size_t total = size_t(n_layers) * n_heads * n_toks * hd;

    std::mt19937 rng(42);
    std::normal_distribution<float> base_dist(0.0f, 1.0f);
    std::normal_distribution<float> delta_dist(0.0f, 0.15f);

    // 2 distinct latent archetypes with shared high-norm direction + small token variation.
    std::vector<float> arch_k(2 * hd), arch_v(2 * hd);
    for (size_t i = 0; i < 2 * hd; ++i) {
        arch_k[i] = base_dist(rng) * 3.0f;
        arch_v[i] = base_dist(rng) * 2.0f;
    }

    std::vector<uint16_t> h_k(total), h_v(total);
    std::vector<float>    f_k(total), f_v(total);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t t = 0; t < n_toks; ++t) {
            const uint32_t a = (t < 64) ? (t % 2) : ((t / 8) % 2);
            for (uint32_t d = 0; d < hd; ++d) {
                const size_t idx = (size_t(h) * n_toks + t) * hd + d;
                f_k[idx] = arch_k[a * hd + d] + delta_dist(rng);
                f_v[idx] = arch_v[a * hd + d] + delta_dist(rng);
                h_k[idx] = f32_to_f16_bits(f_k[idx]);
                h_v[idx] = f32_to_f16_bits(f_v[idx]);
            }
        }
    }

    uint16_t * d_k = nullptr, * d_v = nullptr, * d_ko = nullptr, * d_vo = nullptr;
    const size_t bytes = total * sizeof(uint16_t);
    if (residual_kv_hip_alloc((void **) &d_k, bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_v, bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_ko, bytes) != 0 ||
        residual_kv_hip_alloc((void **) &d_vo, bytes) != 0) {
        return false;
    }
    residual_kv_hip_memcpy_h2d(d_k, h_k.data(), bytes);
    residual_kv_hip_memcpy_h2d(d_v, h_v.data(), bytes);

    // Baseline raw 2-bit group-32 MSE (without reference subtraction).
    double raw2_mse = 0.0;
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t t = 0; t < n_toks; ++t) {
            for (uint32_t g = 0; g < hd / 32; ++g) {
                const size_t base = (size_t(h) * n_toks + t) * hd + g * 32;
                float mn = f_k[base], mx = f_k[base];
                for (uint32_t i = 1; i < 32; ++i) {
                    mn = std::min(mn, f_k[base + i]);
                    mx = std::max(mx, f_k[base + i]);
                }
                const float sc = (mx > mn) ? (mx - mn) / 3.0f : 0.0f;
                for (uint32_t i = 0; i < 32; ++i) {
                    const float q = (sc > 0.0f) ? std::round((f_k[base + i] - mn) / sc) : 0.0f;
                    const float err = f_k[base + i] - (mn + std::clamp(q, 0.0f, 3.0f) * sc);
                    raw2_mse += double(err) * err;
                }
            }
        }
    }
    raw2_mse /= double(total);

    bool ok = true;
    for (uint32_t bits : { 2u, 4u }) {
        llama_residual_kv_config cfg;
        cfg.enabled = true;
        cfg.bits    = bits;
        cfg.stride  = 16;
        cfg.sink_cap = 4;

        llama_residual_kv_store store(cfg, n_layers, n_heads, hd, n_toks);
        if (!store.is_ready() ||
            !store.compress_batch(d_k, d_v, 0, n_toks) ||
            !store.reconstruct_range(d_ko, d_vo, 0, n_toks)) {
            ok = false;
            continue;
        }
        residual_kv_hip_sync();

        std::vector<uint16_t> ho_k(total), ho_v(total);
        residual_kv_hip_memcpy_d2h(ho_k.data(), d_ko, bytes);
        residual_kv_hip_memcpy_d2h(ho_v.data(), d_vo, bytes);

        double mse_k = 0.0, dot_k = 0.0, n0_k = 0.0, n1_k = 0.0;
        for (size_t i = 0; i < total; ++i) {
            const double a = f16_bits_to_f32(h_k[i]);
            const double b = f16_bits_to_f32(ho_k[i]);
            mse_k += (a - b) * (a - b);
            dot_k += a * b;
            n0_k  += a * a;
            n1_k  += b * b;
        }
        mse_k /= double(total);
        const double cos_k = dot_k / std::sqrt(n0_k * n1_k + 1e-12);
        LLAMA_LOG_INFO("residual-kv self-test (%u-bit): cos=%.6f, mse=%.6f (raw 2-bit mse=%.6f, refs=%u)\n",
                bits, cos_k, mse_k, raw2_mse, store.get_ref_count());
        if (bits == 4 && cos_k <= 0.99) ok = false;
        if (bits == 2 && (cos_k <= 0.96 || mse_k >= raw2_mse)) ok = false;
    }

    residual_kv_hip_free(d_k);
    residual_kv_hip_free(d_v);
    residual_kv_hip_free(d_ko);
    residual_kv_hip_free(d_vo);
    return ok;
#else
    return false;
#endif
}
