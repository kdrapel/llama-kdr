#include "llama-kv-residual.h"

#include <algorithm>
#include <cmath>
#include <cstring>

llama_kv_residual_config llama_kv_residual_config_from_params(
        enum llama_kv_compression_level level,
        int32_t                         ref_stride_override,
        int32_t                         residual_bits_override) {
    llama_kv_residual_config cfg;
    cfg.level      = level;
    cfg.pre_rope_k = true;

    switch (level) {
        case LLAMA_KV_COMPRESSION_NONE:
            cfg.ref_stride         = 1;
            cfg.residual_bits      = 0;
            cfg.anchor_type        = GGML_TYPE_F16;
            cfg.ggml_residual_type = GGML_TYPE_F16;
            break;
        case LLAMA_KV_COMPRESSION_LIGHT:
            cfg.ref_stride         = 16;
            cfg.residual_bits      = 4;
            cfg.anchor_type        = GGML_TYPE_F16;
            cfg.ggml_residual_type = GGML_TYPE_Q4_0;
            break;
        case LLAMA_KV_COMPRESSION_MEDIUM:
            cfg.ref_stride         = 16;
            cfg.residual_bits      = 3;
            cfg.anchor_type        = GGML_TYPE_F16;
            cfg.ggml_residual_type = GGML_TYPE_IQ4_NL;
            break;
        case LLAMA_KV_COMPRESSION_AGGRESSIVE:
            cfg.ref_stride         = 32;
            cfg.residual_bits      = 2;
            cfg.anchor_type        = GGML_TYPE_Q8_0;
            cfg.ggml_residual_type = GGML_TYPE_Q4_0;
            break;
    }

    if (ref_stride_override > 0) {
        cfg.ref_stride = ref_stride_override;
    }
    if (residual_bits_override == 2 || residual_bits_override == 3 || residual_bits_override == 4) {
        cfg.residual_bits = residual_bits_override;
    }
    return cfg;
}

const char * llama_kv_residual_level_name(enum llama_kv_compression_level level) {
    switch (level) {
        case LLAMA_KV_COMPRESSION_NONE:       return "none";
        case LLAMA_KV_COMPRESSION_LIGHT:      return "light";
        case LLAMA_KV_COMPRESSION_MEDIUM:     return "medium";
        case LLAMA_KV_COMPRESSION_AGGRESSIVE: return "aggressive";
    }
    return "unknown";
}

size_t llama_kv_residual_block_bytes(int32_t residual_bits) {
    const size_t payload_bytes = (size_t(LLAMA_KV_RESIDUAL_BLOCK_SIZE) * size_t(residual_bits) + 7) / 8;
    return sizeof(ggml_fp16_t) + payload_bytes;
}

size_t llama_kv_residual_row_bytes(int64_t n_embd, int32_t residual_bits) {
    GGML_ASSERT(n_embd % LLAMA_KV_RESIDUAL_BLOCK_SIZE == 0);
    return size_t(n_embd / LLAMA_KV_RESIDUAL_BLOCK_SIZE) * llama_kv_residual_block_bytes(residual_bits);
}

void llama_kv_residual_encode_row(
        const float * x,
        const float * anchor,
        uint8_t *     dst,
        int64_t       n_embd,
        int32_t       residual_bits) {
    GGML_ASSERT(n_embd % LLAMA_KV_RESIDUAL_BLOCK_SIZE == 0);
    GGML_ASSERT(residual_bits == 2 || residual_bits == 3 || residual_bits == 4);

    const int64_t n_blocks    = n_embd / LLAMA_KV_RESIDUAL_BLOCK_SIZE;
    const size_t  block_bytes = llama_kv_residual_block_bytes(residual_bits);

    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t base = b * LLAMA_KV_RESIDUAL_BLOCK_SIZE;
        float delta[LLAMA_KV_RESIDUAL_BLOCK_SIZE];
        float amax = 0.0f;
        for (int i = 0; i < LLAMA_KV_RESIDUAL_BLOCK_SIZE; ++i) {
            delta[i] = x[base + i] - anchor[base + i];
            amax = std::max(amax, std::fabs(delta[i]));
        }

        uint8_t * out = dst + size_t(b) * block_bytes;
        uint8_t * qs  = out + sizeof(ggml_fp16_t);

        if (residual_bits == 4) {
            const float d  = amax / 7.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
            std::memcpy(out, &d16, sizeof(d16));

            for (int i = 0; i < 16; ++i) {
                const int q0 = std::clamp(int(std::lrintf(delta[2*i + 0] * id)), -7, 7) + 8;
                const int q1 = std::clamp(int(std::lrintf(delta[2*i + 1] * id)), -7, 7) + 8;
                qs[i] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        } else if (residual_bits == 3) {
            const float d  = amax / 3.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
            std::memcpy(out, &d16, sizeof(d16));
            std::memset(qs, 0, 12);

            for (int i = 0; i < LLAMA_KV_RESIDUAL_BLOCK_SIZE; ++i) {
                const uint32_t q   = uint32_t(std::clamp(int(std::lrintf(delta[i] * id)), -3, 3) + 4);
                const int      bit = i * 3;
                const int      by  = bit >> 3;
                const int      sh  = bit & 7;
                qs[by] |= uint8_t((q << sh) & 0xFF);
                if (sh > 5) {
                    qs[by + 1] |= uint8_t(q >> (8 - sh));
                }
            }
        } else {
            // 2-bit mid-riser symmetric levels: {-1.5, -0.5, +0.5, +1.5}
            const float d  = amax / 1.5f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
            std::memcpy(out, &d16, sizeof(d16));

            for (int i = 0; i < 8; ++i) {
                uint8_t packed = 0;
                for (int j = 0; j < 4; ++j) {
                    const float v = delta[4*i + j] * id;
                    const uint8_t q = v < -1.0f ? 0 : (v < 0.0f ? 1 : (v < 1.0f ? 2 : 3));
                    packed |= uint8_t(q << (2 * j));
                }
                qs[i] = packed;
            }
        }
    }
}

void llama_kv_residual_decode_row(
        const float *   anchor,
        const uint8_t * src,
        float *         dst,
        int64_t         n_embd,
        int32_t         residual_bits) {
    GGML_ASSERT(n_embd % LLAMA_KV_RESIDUAL_BLOCK_SIZE == 0);
    GGML_ASSERT(residual_bits == 2 || residual_bits == 3 || residual_bits == 4);

    const int64_t n_blocks    = n_embd / LLAMA_KV_RESIDUAL_BLOCK_SIZE;
    const size_t  block_bytes = llama_kv_residual_block_bytes(residual_bits);

    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t   base = b * LLAMA_KV_RESIDUAL_BLOCK_SIZE;
        const uint8_t * in   = src + size_t(b) * block_bytes;
        ggml_fp16_t d16 = 0;
        std::memcpy(&d16, in, sizeof(d16));
        const float     d  = ggml_fp16_to_fp32(d16);
        const uint8_t * qs = in + sizeof(ggml_fp16_t);

        if (residual_bits == 4) {
            for (int i = 0; i < 16; ++i) {
                const int q0 = int(qs[i] & 0x0F) - 8;
                const int q1 = int((qs[i] >> 4) & 0x0F) - 8;
                dst[base + 2*i + 0] = anchor[base + 2*i + 0] + d * float(q0);
                dst[base + 2*i + 1] = anchor[base + 2*i + 1] + d * float(q1);
            }
        } else if (residual_bits == 3) {
            for (int i = 0; i < LLAMA_KV_RESIDUAL_BLOCK_SIZE; ++i) {
                const int bit = i * 3;
                const int by  = bit >> 3;
                const int sh  = bit & 7;
                uint32_t q = uint32_t(qs[by] >> sh);
                if (sh > 5) {
                    q |= uint32_t(qs[by + 1]) << (8 - sh);
                }
                const int qi = int(q & 0x07) - 4;
                dst[base + i] = anchor[base + i] + d * float(qi);
            }
        } else {
            static constexpr float lut2[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
            for (int i = 0; i < 8; ++i) {
                const uint8_t packed = qs[i];
                for (int j = 0; j < 4; ++j) {
                    const uint8_t q = (packed >> (2 * j)) & 0x03;
                    dst[base + 4*i + j] = anchor[base + 4*i + j] + d * lut2[q];
                }
            }
        }
    }
}

void llama_kv_residual_apply_rope(
        float * k_vec,
        int32_t n_embd_head,
        int32_t n_head_kv,
        int32_t n_rot,
        int32_t pos,
        float   freq_base,
        bool    neox) {
    if (n_rot <= 0) {
        n_rot = n_embd_head;
    }
    const int32_t half = n_rot / 2;
    const float   theta_scale = std::pow(freq_base, -2.0f / float(n_rot));

    for (int32_t h = 0; h < n_head_kv; ++h) {
        float * kh = k_vec + size_t(h) * size_t(n_embd_head);
        float inv_freq = 1.0f;
        for (int32_t i = 0; i < half; ++i) {
            const float angle = float(pos) * inv_freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const int32_t i0 = neox ? i        : 2 * i;
            const int32_t i1 = neox ? i + half : 2 * i + 1;
            const float x0 = kh[i0];
            const float x1 = kh[i1];
            kh[i0] = x0 * c - x1 * s;
            kh[i1] = x0 * s + x1 * c;
            inv_freq *= theta_scale;
        }
    }
}

llama_kv_residual_cache::llama_kv_residual_cache(
        const llama_kv_residual_config & cfg,
        int32_t                          n_layer,
        int32_t                          n_ctx,
        int32_t                          n_embd_k,
        int32_t                          n_embd_v) :
    cfg_(cfg),
    n_layer_(n_layer),
    n_ctx_(n_ctx),
    n_anchors_((n_ctx + cfg.ref_stride - 1) / cfg.ref_stride),
    n_embd_k_(n_embd_k),
    n_embd_v_(n_embd_v),
    row_bytes_k_(cfg.enabled() ? llama_kv_residual_row_bytes(n_embd_k, cfg.residual_bits) : size_t(n_embd_k) * sizeof(ggml_fp16_t)),
    row_bytes_v_(cfg.enabled() ? llama_kv_residual_row_bytes(n_embd_v, cfg.residual_bits) : size_t(n_embd_v) * sizeof(ggml_fp16_t)),
    positions_(size_t(n_ctx), 0),
    layers_(size_t(n_layer)) {
    for (int32_t il = 0; il < n_layer_; ++il) {
        auto & ls = layers_[il];
        ls.anchors_k.resize(size_t(n_anchors_) * size_t(n_embd_k_), 0);
        ls.anchors_v.resize(size_t(n_anchors_) * size_t(n_embd_v_), 0);
        ls.deltas_k.resize(size_t(n_ctx_) * row_bytes_k_, 0);
        ls.deltas_v.resize(size_t(n_ctx_) * row_bytes_v_, 0);
    }
}

void llama_kv_residual_cache::decode_anchor(
        const std::vector<ggml_fp16_t> & anchors,
        int32_t                          anchor_idx,
        int32_t                          n_embd,
        float *                          dst) const {
    const ggml_fp16_t * src = anchors.data() + size_t(anchor_idx) * size_t(n_embd);
    for (int32_t i = 0; i < n_embd; ++i) {
        dst[i] = ggml_fp16_to_fp32(src[i]);
    }
}

void llama_kv_residual_cache::append_token(
        int32_t       layer,
        int32_t       cell_idx,
        int32_t       pos,
        const float * k_in,
        const float * v_in) {
    GGML_ASSERT(layer >= 0 && layer < n_layer_);
    GGML_ASSERT(cell_idx >= 0 && cell_idx < n_ctx_);

    positions_[cell_idx] = pos;
    auto & ls = layers_[layer];

    if (!cfg_.enabled()) {
        auto * dk = reinterpret_cast<ggml_fp16_t *>(ls.deltas_k.data() + size_t(cell_idx) * row_bytes_k_);
        auto * dv = reinterpret_cast<ggml_fp16_t *>(ls.deltas_v.data() + size_t(cell_idx) * row_bytes_v_);
        for (int32_t i = 0; i < n_embd_k_; ++i) { dk[i] = ggml_fp32_to_fp16(k_in[i]); }
        for (int32_t i = 0; i < n_embd_v_; ++i) { dv[i] = ggml_fp32_to_fp16(v_in[i]); }
        return;
    }

    const int32_t anchor_idx = cell_idx / cfg_.ref_stride;
    const bool    is_anchor  = (cell_idx % cfg_.ref_stride) == 0;

    if (is_anchor) {
        ggml_fp16_t * ak = ls.anchors_k.data() + size_t(anchor_idx) * size_t(n_embd_k_);
        ggml_fp16_t * av = ls.anchors_v.data() + size_t(anchor_idx) * size_t(n_embd_v_);
        for (int32_t i = 0; i < n_embd_k_; ++i) { ak[i] = ggml_fp32_to_fp16(k_in[i]); }
        for (int32_t i = 0; i < n_embd_v_; ++i) { av[i] = ggml_fp32_to_fp16(v_in[i]); }
        std::memset(ls.deltas_k.data() + size_t(cell_idx) * row_bytes_k_, 0, row_bytes_k_);
        std::memset(ls.deltas_v.data() + size_t(cell_idx) * row_bytes_v_, 0, row_bytes_v_);
        return;
    }

    std::vector<float> ak_f32(static_cast<size_t>(n_embd_k_));
    std::vector<float> av_f32(static_cast<size_t>(n_embd_v_));
    decode_anchor(ls.anchors_k, anchor_idx, n_embd_k_, ak_f32.data());
    decode_anchor(ls.anchors_v, anchor_idx, n_embd_v_, av_f32.data());

    llama_kv_residual_encode_row(k_in, ak_f32.data(), ls.deltas_k.data() + size_t(cell_idx) * row_bytes_k_, n_embd_k_, cfg_.residual_bits);
    llama_kv_residual_encode_row(v_in, av_f32.data(), ls.deltas_v.data() + size_t(cell_idx) * row_bytes_v_, n_embd_v_, cfg_.residual_bits);
}

void llama_kv_residual_cache::reconstruct_one_k(
        int32_t layer,
        int32_t cell_idx,
        float * dst,
        bool    apply_rope,
        int32_t n_embd_head,
        int32_t n_head_kv,
        int32_t n_rot,
        float   freq_base,
        bool    neox) const {
    const auto & ls = layers_[layer];

    if (!cfg_.enabled()) {
        const auto * dk = reinterpret_cast<const ggml_fp16_t *>(ls.deltas_k.data() + size_t(cell_idx) * row_bytes_k_);
        for (int32_t i = 0; i < n_embd_k_; ++i) { dst[i] = ggml_fp16_to_fp32(dk[i]); }
    } else {
        const int32_t anchor_idx = cell_idx / cfg_.ref_stride;
        if ((cell_idx % cfg_.ref_stride) == 0) {
            decode_anchor(ls.anchors_k, anchor_idx, n_embd_k_, dst);
        } else {
            std::vector<float> ak_f32(static_cast<size_t>(n_embd_k_));
            decode_anchor(ls.anchors_k, anchor_idx, n_embd_k_, ak_f32.data());
            llama_kv_residual_decode_row(ak_f32.data(), ls.deltas_k.data() + size_t(cell_idx) * row_bytes_k_, dst, n_embd_k_, cfg_.residual_bits);
        }
    }

    if (apply_rope && cfg_.pre_rope_k) {
        llama_kv_residual_apply_rope(dst, n_embd_head, n_head_kv, n_rot, positions_[cell_idx], freq_base, neox);
    }
}

void llama_kv_residual_cache::reconstruct_one_v(int32_t layer, int32_t cell_idx, float * dst) const {
    const auto & ls = layers_[layer];

    if (!cfg_.enabled()) {
        const auto * dv = reinterpret_cast<const ggml_fp16_t *>(ls.deltas_v.data() + size_t(cell_idx) * row_bytes_v_);
        for (int32_t i = 0; i < n_embd_v_; ++i) { dst[i] = ggml_fp16_to_fp32(dv[i]); }
        return;
    }

    const int32_t anchor_idx = cell_idx / cfg_.ref_stride;
    if ((cell_idx % cfg_.ref_stride) == 0) {
        decode_anchor(ls.anchors_v, anchor_idx, n_embd_v_, dst);
    } else {
        std::vector<float> av_f32(static_cast<size_t>(n_embd_v_));
        decode_anchor(ls.anchors_v, anchor_idx, n_embd_v_, av_f32.data());
        llama_kv_residual_decode_row(av_f32.data(), ls.deltas_v.data() + size_t(cell_idx) * row_bytes_v_, dst, n_embd_v_, cfg_.residual_bits);
    }
}

void llama_kv_residual_cache::reconstruct_k_full(
        int32_t layer,
        int32_t n_kv,
        float * dst_k,
        bool    apply_rope,
        int32_t n_embd_head,
        int32_t n_head_kv,
        int32_t n_rot,
        float   freq_base,
        bool    neox) const {
    GGML_ASSERT(n_kv >= 0 && n_kv <= n_ctx_);
    for (int32_t c = 0; c < n_kv; ++c) {
        reconstruct_one_k(layer, c, dst_k + size_t(c) * size_t(n_embd_k_), apply_rope, n_embd_head, n_head_kv, n_rot, freq_base, neox);
    }
}

void llama_kv_residual_cache::reconstruct_v_full(int32_t layer, int32_t n_kv, float * dst_v) const {
    GGML_ASSERT(n_kv >= 0 && n_kv <= n_ctx_);
    for (int32_t c = 0; c < n_kv; ++c) {
        reconstruct_one_v(layer, c, dst_v + size_t(c) * size_t(n_embd_v_));
    }
}

void llama_kv_residual_cache::reconstruct_k_selected(
        int32_t         layer,
        const int32_t * row_idxs,
        int32_t         n_rows,
        float *         dst_k,
        bool            apply_rope,
        int32_t         n_embd_head,
        int32_t         n_head_kv,
        int32_t         n_rot,
        float           freq_base,
        bool            neox) const {
    for (int32_t i = 0; i < n_rows; ++i) {
        const int32_t c = row_idxs[i];
        GGML_ASSERT(c >= 0 && c < n_ctx_);
        reconstruct_one_k(layer, c, dst_k + size_t(i) * size_t(n_embd_k_), apply_rope, n_embd_head, n_head_kv, n_rot, freq_base, neox);
    }
}

void llama_kv_residual_cache::reconstruct_v_selected(
        int32_t         layer,
        const int32_t * row_idxs,
        int32_t         n_rows,
        float *         dst_v) const {
    for (int32_t i = 0; i < n_rows; ++i) {
        const int32_t c = row_idxs[i];
        GGML_ASSERT(c >= 0 && c < n_ctx_);
        reconstruct_one_v(layer, c, dst_v + size_t(i) * size_t(n_embd_v_));
    }
}

size_t llama_kv_residual_cache::memory_bytes() const {
    size_t total = positions_.size() * sizeof(int32_t);
    for (const auto & ls : layers_) {
        if (cfg_.enabled()) {
            total += ls.anchors_k.size() * sizeof(ggml_fp16_t);
            total += ls.anchors_v.size() * sizeof(ggml_fp16_t);
        }
        total += ls.deltas_k.size();
        total += ls.deltas_v.size();
    }
    return total;
}

size_t llama_kv_residual_cache::f16_equivalent_bytes() const {
    return size_t(n_layer_) * size_t(n_ctx_) * size_t(n_embd_k_ + n_embd_v_) * sizeof(ggml_fp16_t);
}

double llama_kv_residual_cache::compression_ratio_vs_f16() const {
    const size_t cur = memory_bytes();
    return cur > 0 ? double(f16_equivalent_bytes()) / double(cur) : 1.0;
}
