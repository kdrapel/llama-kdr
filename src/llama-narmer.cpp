#include "llama-narmer.h"
#include "llama-impl.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

static uint32_t getenv_u32(const char * name, uint32_t fallback) {
    const char * val = std::getenv(name);
    if (!val || !val[0]) {
        return fallback;
    }
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(val, &end, 10);
    if (end == val) {
        return fallback;
    }
    return static_cast<uint32_t>(parsed);
}

static float getenv_f32(const char * name, float fallback) {
    const char * val = std::getenv(name);
    if (!val || !val[0]) {
        return fallback;
    }
    char * end = nullptr;
    const float parsed = std::strtof(val, &end);
    if (end == val) {
        return fallback;
    }
    return parsed;
}

llama_narmer_config llama_narmer_config::from_env(uint32_t n_ubatch) {
    llama_narmer_config cfg;
    const char * en = std::getenv("LLAMA_NARMER");
    cfg.enabled = (en && en[0] && std::strcmp(en, "0") != 0 && std::strcmp(en, "false") != 0);
    if (!cfg.enabled) {
        return cfg;
    }

    const char * env_anc = std::getenv("LLAMA_NARMER_ANCHOR");
    cfg.anchor_auto     = !(env_anc && env_anc[0]);
    cfg.anchor_cap      = getenv_u32("LLAMA_NARMER_ANCHOR", cfg.anchor_cap);
    cfg.gist_cap        = getenv_u32("LLAMA_NARMER_GIST",   cfg.gist_cap);
    cfg.recalled_cap    = getenv_u32("LLAMA_NARMER_RECALLED", cfg.recalled_cap);
    cfg.bridge_cap      = getenv_u32("LLAMA_NARMER_BRIDGE", cfg.bridge_cap);
    cfg.window_cap      = getenv_u32("LLAMA_NARMER_WINDOW", cfg.window_cap);
    cfg.ubatch_headroom = std::max(n_ubatch, 2048u);
    cfg.lambda_mass     = getenv_f32("LLAMA_NARMER_LAMBDA_MASS", cfg.lambda_mass);
    cfg.lambda_read     = getenv_f32("LLAMA_NARMER_LAMBDA_READ", cfg.lambda_read);
    cfg.lambda_topic    = getenv_f32("LLAMA_NARMER_LAMBDA_TOPIC", cfg.lambda_topic);
    cfg.mass_bias_alpha = getenv_f32("LLAMA_NARMER_BIAS_ALPHA", cfg.mass_bias_alpha);
    cfg.mass_bias_max   = getenv_f32("LLAMA_NARMER_BIAS_MAX", cfg.mass_bias_max);

    if (cfg.gist_cap < 16u) {
        cfg.gist_cap = 16u;
    }
    if (cfg.recalled_cap < 16u) {
        cfg.recalled_cap = 16u;
    }
    if (cfg.bridge_cap < 16u) {
        cfg.bridge_cap = 16u;
    }
    // keep fused merge fast-path active when possible (NM_FUSED_MAX_WELLS == 1024)
    if (cfg.gist_cap + cfg.bridge_cap > 1024u) {
        LLAMA_LOG_WARN("%s: gist_cap (%u) + bridge_cap (%u) > 1024, using fallback merge path\n",
                __func__, cfg.gist_cap, cfg.bridge_cap);
    }

    return cfg;
}

#if defined(LLAMA_USE_NARMER)

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime.h>

struct NmMergeParams {
    float   lambda_mass;
    float   lambda_read;
    float   lambda_topic;
    float   lambda_focus;
    float   sharpness_mass_ratio;
    int32_t focus_topic;
};

struct NmPairResult {
    float    cost;
    uint32_t i;
    uint32_t j;
};

extern "C" {
hipError_t nm_hip_launch_ingest_kv_cache_batched(
    const void* const* layer_k_ptrs,
    const void* const* layer_v_ptrs,
    const float* stored_pos_arr,
    const float* inv_freq,
    float* k_pre_wells,
    float* v_wells,
    float* k_norm_wells,
    float* mass_wells,
    double* true_pos_wells,
    float* read_ema_wells,
    uint16_t* topic_wells,
    uint32_t num_global_layers,
    uint32_t num_kv_heads,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t kv_dtype,
    uint32_t src_slot_start,
    uint32_t count,
    float stored_pos_start,
    uint64_t true_pos_start,
    uint32_t well_stride,
    uint32_t dst_well_offset,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    hipStream_t stream
);

hipError_t nm_hip_launch_merge_to_budget_batched(
    float* k_pre,
    float* v_gist,
    float* k_norm,
    float* mass,
    double* true_pos,
    float* read_ema,
    uint16_t* topics,
    NmPairResult* row_best,
    NmPairResult* global_best,
    uint32_t num_heads,
    uint32_t n_start,
    uint32_t target_cap,
    uint32_t head_dim,
    NmMergeParams params,
    hipStream_t stream
);

hipError_t nm_hip_launch_materialize_wells_to_kv_cache_batched(
    const float* k_pre_wells,
    const float* v_wells,
    const float* mass_wells,
    const float* delta_pos,
    const float* inv_freq,
    void* const* layer_k_ptrs,
    void* const* layer_v_ptrs,
    float* attn_bias_out,
    uint32_t num_global_layers,
    uint32_t num_kv_heads,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t kv_dtype,
    uint32_t well_stride,
    uint32_t src_well_offset,
    uint32_t dst_slot_start,
    uint32_t n_slots,
    uint32_t bias_stride,
    float dst_pos_start,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha,
    float mass_bias_max,
    hipStream_t stream
);
}

static bool hip_check(hipError_t err, const char * what) {
    if (err != hipSuccess) {
        LLAMA_LOG_ERROR("narmer: %s failed: %s\n", what, hipGetErrorString(err));
        return false;
    }
    return true;
}

llama_narmer_field::llama_narmer_field(
        const llama_narmer_config & cfg,
        uint32_t n_layers,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        uint32_t rope_layout,
        float    freq_base,
        float    freq_scale) :
    cfg(cfg),
    n_layers(n_layers),
    n_kv_heads(n_kv_heads),
    num_heads(n_layers * n_kv_heads),
    head_dim(head_dim),
    rotary_dim(rotary_dim),
    rope_layout(rope_layout),
    well_stride(cfg.gist_cap + cfg.bridge_cap),
    kv_cells(cfg.total_cells()),
    freq_base(freq_base),
    freq_scale(freq_scale),
    host_slot_bias(kv_cells, 0.0f) {
    ready = (num_heads > 0 && head_dim > 0 && rotary_dim > 0 && well_stride >= cfg.gist_cap);
    if (ready) {
        LLAMA_LOG_INFO("narmer: Tier-1 enabled (layers=%u, kv_heads=%u, head_dim=%u, rot=%u, layout=%u, "
                "anchor=%u, gist=%u, recalled=%u, bridge=%u, window=%u, total_cells=%u, freq_base=%.1f, freq_scale=%.4f)\n",
                n_layers, n_kv_heads, head_dim, rotary_dim, rope_layout,
                cfg.anchor_cap, cfg.gist_cap, cfg.recalled_cap, cfg.bridge_cap, cfg.window_cap,
                cfg.total_cells(), freq_base, freq_scale);
    }
}

llama_narmer_field::~llama_narmer_field() {
    release_device_buffers();
}

void llama_narmer_field::reset() {
    active_wells = 0;
    recalled_n   = 0;
    recalled_pos0 = -1;
    n_merges = 0;
    std::fill(host_slot_bias.begin(), host_slot_bias.end(), 0.0f);
}

void llama_narmer_field::set_recalled(uint32_t n, int32_t pos_start) {
    recalled_n    = n;
    recalled_pos0 = n > 0 ? pos_start : -1;
    const uint32_t band_start = cfg.recalled_band_start();
    for (uint32_t i = 0; i < n && band_start + i < host_slot_bias.size(); ++i) {
        host_slot_bias[band_start + i] = 0.0f;
    }
}

void llama_narmer_field::clear_recalled() {
    recalled_n    = 0;
    recalled_pos0 = -1;
}

int32_t llama_narmer_field::gist_pos_limit(int32_t window_min_pos) const {
    int32_t limit = window_min_pos - static_cast<int32_t>(cfg.recalled_cap) - 1;
    if (recalled_n > 0 && recalled_pos0 >= 0) {
        limit = std::min(limit, recalled_pos0 - 1);
    }
    return limit;
}

void llama_narmer_field::set_anchor_cap(uint32_t new_anchor_cap, uint32_t kv_size) {
    if (!cfg.anchor_auto || active_wells > 0 || n_merges > 0) {
        return;
    }
    // leave room for gist + recalled + bridge + at least 512 exact window + ubatch headroom
    const uint32_t reserved = cfg.gist_cap + cfg.recalled_cap + cfg.bridge_cap + 512u + cfg.ubatch_headroom;
    const uint32_t max_anc  = (kv_size > reserved) ? std::min<uint32_t>(12288u, kv_size - reserved) : 256u;
    const uint32_t clamped  = std::max<uint32_t>(256u, std::min(new_anchor_cap, max_anc));
    if (clamped != cfg.anchor_cap) {
        cfg.anchor_cap = clamped;
        LLAMA_LOG_INFO("narmer: auto-sized anchor_cap = %u\n", cfg.anchor_cap);
    }
}

void llama_narmer_field::release_device_buffers() {
    if (d_layer_k_ptrs) (void)hipFree(d_layer_k_ptrs);
    if (d_layer_v_ptrs) (void)hipFree(d_layer_v_ptrs);
    if (d_inv_freq)     (void)hipFree(d_inv_freq);
    if (d_k_pre)        (void)hipFree(d_k_pre);
    if (d_v_wells)      (void)hipFree(d_v_wells);
    if (d_k_norm)       (void)hipFree(d_k_norm);
    if (d_mass)         (void)hipFree(d_mass);
    if (d_true_pos)     (void)hipFree(d_true_pos);
    if (d_read_ema)     (void)hipFree(d_read_ema);
    if (d_topics)       (void)hipFree(d_topics);
    if (d_row_best)     (void)hipFree(d_row_best);
    if (d_global_best)  (void)hipFree(d_global_best);
    if (d_attn_bias)    (void)hipFree(d_attn_bias);
    if (d_stored_pos)   (void)hipFree(d_stored_pos);
    if (d_delta_pos)    (void)hipFree(d_delta_pos);
    if (d_shift_stage)  (void)hipFree(d_shift_stage);

    d_layer_k_ptrs = nullptr;
    d_layer_v_ptrs = nullptr;
    d_inv_freq     = nullptr;
    d_k_pre        = nullptr;
    d_v_wells      = nullptr;
    d_k_norm       = nullptr;
    d_mass         = nullptr;
    d_true_pos     = nullptr;
    d_read_ema     = nullptr;
    d_topics       = nullptr;
    d_row_best     = nullptr;
    d_global_best  = nullptr;
    d_attn_bias    = nullptr;
    d_stored_pos   = nullptr;
    d_delta_pos    = nullptr;
    d_shift_stage  = nullptr;
    shift_stage_bytes = 0;
    last_k_ptrs.clear();
    last_v_ptrs.clear();
    alloc_done = false;
}

bool llama_narmer_field::ensure_device_buffers(
        const std::vector<ggml_tensor *> & k_tensors,
        const std::vector<ggml_tensor *> & v_tensors) {
    if (!alloc_done) {
        const size_t total_wells = static_cast<size_t>(num_heads) * well_stride;
        const size_t vec_bytes   = total_wells * head_dim * sizeof(float);
        const size_t half_rot    = rotary_dim / 2u;
        const size_t total_cells = kv_cells;

        bool ok = true;
        ok = ok && hip_check(hipMalloc(&d_layer_k_ptrs, n_layers * sizeof(void *)), "alloc d_layer_k_ptrs");
        ok = ok && hip_check(hipMalloc(&d_layer_v_ptrs, n_layers * sizeof(void *)), "alloc d_layer_v_ptrs");
        ok = ok && hip_check(hipMalloc(&d_inv_freq,     half_rot * sizeof(float)), "alloc d_inv_freq");
        ok = ok && hip_check(hipMalloc(&d_k_pre,        vec_bytes), "alloc d_k_pre");
        ok = ok && hip_check(hipMalloc(&d_v_wells,      vec_bytes), "alloc d_v_wells");
        ok = ok && hip_check(hipMalloc(&d_k_norm,       total_wells * sizeof(float)), "alloc d_k_norm");
        ok = ok && hip_check(hipMalloc(&d_mass,         total_wells * sizeof(float)), "alloc d_mass");
        ok = ok && hip_check(hipMalloc(&d_true_pos,     total_wells * sizeof(double)), "alloc d_true_pos");
        ok = ok && hip_check(hipMalloc(&d_read_ema,     total_wells * sizeof(float)), "alloc d_read_ema");
        ok = ok && hip_check(hipMalloc(&d_topics,       total_wells * sizeof(uint16_t)), "alloc d_topics");
        ok = ok && hip_check(hipMalloc(&d_row_best,     total_wells * sizeof(NmPairResult)), "alloc d_row_best");
        ok = ok && hip_check(hipMalloc(&d_global_best,  num_heads * sizeof(NmPairResult)), "alloc d_global_best");
        ok = ok && hip_check(hipMalloc(&d_attn_bias,    static_cast<size_t>(num_heads) * total_cells * sizeof(float)), "alloc d_attn_bias");
        ok = ok && hip_check(hipMalloc(&d_stored_pos,   cfg.bridge_cap * sizeof(float)), "alloc d_stored_pos");
        ok = ok && hip_check(hipMalloc(&d_delta_pos,    cfg.gist_cap * sizeof(float)), "alloc d_delta_pos");

        if (!ok) {
            release_device_buffers();
            return false;
        }

        // upload RoPE inv_freq matching llama.cpp (freq_scale multiplies position)
        std::vector<float> inv_freq(half_rot);
        for (size_t k = 0; k < half_rot; ++k) {
            inv_freq[k] = freq_scale * std::pow(freq_base, -2.0f * static_cast<float>(k) / static_cast<float>(rotary_dim));
        }
        if (!hip_check(hipMemcpy(d_inv_freq, inv_freq.data(), half_rot * sizeof(float), hipMemcpyHostToDevice), "upload inv_freq")) {
            release_device_buffers();
            return false;
        }
        (void)hipMemset(d_attn_bias, 0, static_cast<size_t>(num_heads) * total_cells * sizeof(float));

        const size_t pool_mib = (2 * vec_bytes + total_wells * (3 * sizeof(float) + sizeof(double) + sizeof(uint16_t) + sizeof(NmPairResult))) / (1024u * 1024u);
        LLAMA_LOG_INFO("narmer: allocated GPU well pool (%zu MiB, well_stride=%u, heads=%u)\n",
                pool_mib, well_stride, num_heads);
        alloc_done = true;
    }

    bool ptrs_changed = (last_k_ptrs.size() != n_layers || last_v_ptrs.size() != n_layers);
    if (!ptrs_changed) {
        for (uint32_t i = 0; i < n_layers; ++i) {
            if (last_k_ptrs[i] != k_tensors[i]->data || last_v_ptrs[i] != v_tensors[i]->data) {
                ptrs_changed = true;
                break;
            }
        }
    }
    if (ptrs_changed) {
        last_k_ptrs.resize(n_layers);
        last_v_ptrs.resize(n_layers);
        for (uint32_t i = 0; i < n_layers; ++i) {
            last_k_ptrs[i] = k_tensors[i]->data;
            last_v_ptrs[i] = v_tensors[i]->data;
        }
        if (!hip_check(hipMemcpy(d_layer_k_ptrs, last_k_ptrs.data(), n_layers * sizeof(void *), hipMemcpyHostToDevice), "upload k_ptrs") ||
            !hip_check(hipMemcpy(d_layer_v_ptrs, last_v_ptrs.data(), n_layers * sizeof(void *), hipMemcpyHostToDevice), "upload v_ptrs")) {
            return false;
        }
    }

    return true;
}

bool llama_narmer_field::compact(
        const std::vector<ggml_tensor *> & k_tensors,
        const std::vector<ggml_tensor *> & v_tensors,
        uint32_t evict_slot_start,
        uint32_t evict_count,
        uint32_t tail_end,
        const float * evict_stored_pos,
        uint64_t evict_true_pos_start,
        int32_t  window_min_pos) {
    if (!ready || k_tensors.size() != n_layers || v_tensors.size() != n_layers) {
        return false;
    }

    const uint32_t kv_slot_stride = n_kv_heads * head_dim;
    const uint32_t kv_head_stride = head_dim;
    const uint32_t kv_dtype_f16   = 2u; // NM_KV_DTYPE_F16

    // Ensure all prior GGML/HIP backend work finished writing KV tensors
    if (!hip_check(hipDeviceSynchronize(), "pre-compact sync")) {
        return false;
    }

    if (!ensure_device_buffers(k_tensors, v_tensors)) {
        return false;
    }

    // process eviction in chunks of <= well_stride - active_wells
    uint32_t processed = 0;
    while (processed < evict_count) {
        const uint32_t max_chunk = (active_wells < well_stride) ? (well_stride - active_wells) : 0u;
        if (max_chunk == 0u) {
            return false;
        }
        const uint32_t chunk = std::min(evict_count - processed, max_chunk);

        if (chunk > cfg.bridge_cap) {
            // d_stored_pos is sized for bridge_cap; clamp chunk to bridge_cap
            const uint32_t c = cfg.bridge_cap;
            if (!hip_check(hipMemcpy(d_stored_pos, evict_stored_pos + processed, c * sizeof(float), hipMemcpyHostToDevice), "upload stored_pos")) {
                return false;
            }
            if (!hip_check(nm_hip_launch_ingest_kv_cache_batched(
                    d_layer_k_ptrs, d_layer_v_ptrs, d_stored_pos, d_inv_freq,
                    d_k_pre, d_v_wells, d_k_norm, d_mass, d_true_pos, d_read_ema, d_topics,
                    n_layers, n_kv_heads, kv_slot_stride, kv_head_stride, kv_dtype_f16,
                    evict_slot_start + processed, c, 0.0f, evict_true_pos_start + processed,
                    well_stride, active_wells, head_dim, rotary_dim, rope_layout, nullptr),
                    "ingest_kv_cache_batched")) {
                return false;
            }
            active_wells += c;
            processed    += c;
        } else {
            if (!hip_check(hipMemcpy(d_stored_pos, evict_stored_pos + processed, chunk * sizeof(float), hipMemcpyHostToDevice), "upload stored_pos")) {
                return false;
            }
            if (!hip_check(nm_hip_launch_ingest_kv_cache_batched(
                    d_layer_k_ptrs, d_layer_v_ptrs, d_stored_pos, d_inv_freq,
                    d_k_pre, d_v_wells, d_k_norm, d_mass, d_true_pos, d_read_ema, d_topics,
                    n_layers, n_kv_heads, kv_slot_stride, kv_head_stride, kv_dtype_f16,
                    evict_slot_start + processed, chunk, 0.0f, evict_true_pos_start + processed,
                    well_stride, active_wells, head_dim, rotary_dim, rope_layout, nullptr),
                    "ingest_kv_cache_batched")) {
                return false;
            }
            active_wells += chunk;
            processed    += chunk;
        }

        if (active_wells > cfg.gist_cap) {
            NmMergeParams mp;
            mp.lambda_mass          = cfg.lambda_mass;
            mp.lambda_read          = cfg.lambda_read;
            mp.lambda_topic         = cfg.lambda_topic;
            mp.lambda_focus         = cfg.lambda_focus;
            mp.sharpness_mass_ratio = cfg.sharpness_ratio;
            mp.focus_topic          = -1;

            if (!hip_check(nm_hip_launch_merge_to_budget_batched(
                    d_k_pre, d_v_wells, d_k_norm, d_mass, d_true_pos, d_read_ema, d_topics,
                    reinterpret_cast<NmPairResult *>(d_row_best),
                    reinterpret_cast<NmPairResult *>(d_global_best),
                    num_heads, active_wells, cfg.gist_cap, head_dim, mp, nullptr),
                    "merge_to_budget_batched")) {
                return false;
            }
            n_merges += (active_wells - cfg.gist_cap);
            active_wells = cfg.gist_cap;
        }
    }

    // Shift exact tail [evict_slot_start + evict_count, tail_end) left to evict_slot_start
    // preserving true positions (delta_pos = 0). Stage through a single-layer temp buffer
    // to avoid overlapping D2D copy races.
    const uint32_t tail_src = evict_slot_start + evict_count;
    const uint32_t tail_cnt = (tail_end > tail_src) ? (tail_end - tail_src) : 0u;
    if (tail_cnt > 0u) {
        const size_t row_bytes  = static_cast<size_t>(kv_slot_stride) * sizeof(uint16_t);
        const size_t copy_bytes = static_cast<size_t>(tail_cnt) * row_bytes;
        if (copy_bytes > shift_stage_bytes) {
            if (d_shift_stage) (void)hipFree(d_shift_stage);
            if (!hip_check(hipMalloc(&d_shift_stage, copy_bytes), "alloc d_shift_stage")) {
                d_shift_stage = nullptr;
                shift_stage_bytes = 0;
                return false;
            }
            shift_stage_bytes = copy_bytes;
        }
        const uint32_t dst_slot = cfg.tail_base_slot();
        for (uint32_t i = 0; i < n_layers; ++i) {
            uint8_t * kb = static_cast<uint8_t *>(k_tensors[i]->data);
            uint8_t * vb = static_cast<uint8_t *>(v_tensors[i]->data);
            if (!hip_check(hipMemcpyAsync(d_shift_stage, kb + tail_src * row_bytes, copy_bytes, hipMemcpyDeviceToDevice, nullptr), "stage k copy") ||
                !hip_check(hipMemcpyAsync(kb + dst_slot * row_bytes, d_shift_stage, copy_bytes, hipMemcpyDeviceToDevice, nullptr), "dest k copy") ||
                !hip_check(hipMemcpyAsync(d_shift_stage, vb + tail_src * row_bytes, copy_bytes, hipMemcpyDeviceToDevice, nullptr), "stage v copy") ||
                !hip_check(hipMemcpyAsync(vb + dst_slot * row_bytes, d_shift_stage, copy_bytes, hipMemcpyDeviceToDevice, nullptr), "dest v copy")) {
                return false;
            }
        }
    }

    // Materialize active_wells into [anchor_cap, anchor_cap + active_wells) with forward-RoPE
    // positions ending at gist_pos_limit so the recalled band stays clear.
    const uint32_t bias_stride = kv_cells;
    if (active_wells > 0) {
        const int32_t gist_limit = gist_pos_limit(window_min_pos);
        std::vector<float> delta_pos(active_wells);
        for (uint32_t w = 0; w < active_wells; ++w) {
            const int32_t target_pos = std::max<int32_t>(
                    static_cast<int32_t>(cfg.anchor_cap + w),
                    gist_limit + 1 - static_cast<int32_t>(active_wells - w));
            delta_pos[w] = static_cast<float>(target_pos);
        }
        if (!hip_check(hipMemcpy(d_delta_pos, delta_pos.data(), active_wells * sizeof(float), hipMemcpyHostToDevice), "upload delta_pos")) {
            return false;
        }

        if (!hip_check(nm_hip_launch_materialize_wells_to_kv_cache_batched(
                d_k_pre, d_v_wells, d_mass, d_delta_pos, d_inv_freq,
                d_layer_k_ptrs, d_layer_v_ptrs, d_attn_bias,
                n_layers, n_kv_heads, kv_slot_stride, kv_head_stride, kv_dtype_f16,
                well_stride, 0u, cfg.anchor_cap, active_wells, bias_stride, 0.0f,
                head_dim, rotary_dim, rope_layout, cfg.mass_bias_alpha, cfg.mass_bias_max, nullptr),
                "materialize_wells_to_kv_cache_batched")) {
            return false;
        }

        // Compute mean attn_bias across all (layer, kv_head) for each gist slot
        std::vector<float> all_bias(static_cast<size_t>(num_heads) * bias_stride);
        if (!hip_check(hipMemcpy(all_bias.data(), d_attn_bias, all_bias.size() * sizeof(float), hipMemcpyDeviceToHost), "download attn_bias")) {
            return false;
        }
        if (!hip_check(hipDeviceSynchronize(), "post-compact sync")) {
            return false;
        }

        std::fill(host_slot_bias.begin(), host_slot_bias.end(), 0.0f);
        const float inv_h = 1.0f / static_cast<float>(num_heads);
        for (uint32_t w = 0; w < active_wells; ++w) {
            const uint32_t slot = cfg.anchor_cap + w;
            float sum = 0.0f;
            for (uint32_t h = 0; h < num_heads; ++h) {
                sum += all_bias[static_cast<size_t>(h) * bias_stride + slot];
            }
            host_slot_bias[slot] = sum * inv_h;
        }
    }

    return true;
}

bool llama_narmer_field::copy_slots_to_band(
        const std::vector<ggml_tensor *> & k_tensors,
        const std::vector<ggml_tensor *> & v_tensors,
        const std::vector<uint32_t> & src_slots,
        uint32_t band_start,
        uint32_t n) {
    if (!ready || n == 0 || src_slots.size() < n || k_tensors.size() != n_layers || v_tensors.size() != n_layers) {
        return false;
    }
    if (!ensure_device_buffers(k_tensors, v_tensors)) {
        return false;
    }
    if (!hip_check(hipDeviceSynchronize(), "pre-recall sync")) {
        return false;
    }

    const uint32_t kv_slot_stride = n_kv_heads * head_dim;
    const size_t row_bytes = static_cast<size_t>(kv_slot_stride) * sizeof(uint16_t);
    const size_t stage_bytes = static_cast<size_t>(n) * row_bytes;
    if (stage_bytes > shift_stage_bytes) {
        if (d_shift_stage) (void)hipFree(d_shift_stage);
        if (!hip_check(hipMalloc(&d_shift_stage, stage_bytes), "alloc recall stage")) {
            d_shift_stage = nullptr;
            shift_stage_bytes = 0;
            return false;
        }
        shift_stage_bytes = stage_bytes;
    }

    uint8_t * stage = static_cast<uint8_t *>(d_shift_stage);
    for (uint32_t l = 0; l < n_layers; ++l) {
        uint8_t * kb = static_cast<uint8_t *>(k_tensors[l]->data) + static_cast<size_t>(band_start) * row_bytes;
        uint8_t * vb = static_cast<uint8_t *>(v_tensors[l]->data) + static_cast<size_t>(band_start) * row_bytes;

        const uint8_t * src_k = static_cast<const uint8_t *>(k_tensors[l]->data);
        const uint8_t * src_v = static_cast<const uint8_t *>(v_tensors[l]->data);
        for (uint32_t i = 0; i < n; ++i) {
            if (!hip_check(hipMemcpyAsync(stage + static_cast<size_t>(i) * row_bytes,
                    src_k + static_cast<size_t>(src_slots[i]) * row_bytes, row_bytes, hipMemcpyDeviceToDevice, nullptr), "stage recall k")) {
                return false;
            }
        }
        if (!hip_check(hipMemcpyAsync(kb, stage, stage_bytes, hipMemcpyDeviceToDevice, nullptr), "write recall k")) {
            return false;
        }
        if (!hip_check(hipDeviceSynchronize(), "recall k sync")) {
            return false;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (!hip_check(hipMemcpyAsync(stage + static_cast<size_t>(i) * row_bytes,
                    src_v + static_cast<size_t>(src_slots[i]) * row_bytes, row_bytes, hipMemcpyDeviceToDevice, nullptr), "stage recall v")) {
                return false;
            }
        }
        if (!hip_check(hipMemcpyAsync(vb, stage, stage_bytes, hipMemcpyDeviceToDevice, nullptr), "write recall v")) {
            return false;
        }
        if (!hip_check(hipDeviceSynchronize(), "recall v sync")) {
            return false;
        }
    }
    return true;
}

#else

llama_narmer_field::llama_narmer_field(
        const llama_narmer_config & cfg,
        uint32_t n_layers,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        uint32_t rope_layout,
        float    freq_base,
        float    freq_scale) :
    cfg(cfg),
    n_layers(n_layers),
    n_kv_heads(n_kv_heads),
    num_heads(n_layers * n_kv_heads),
    head_dim(head_dim),
    rotary_dim(rotary_dim),
    rope_layout(rope_layout),
    well_stride(cfg.gist_cap + cfg.bridge_cap),
    kv_cells(cfg.total_cells()),
    freq_base(freq_base),
    freq_scale(freq_scale),
    host_slot_bias(kv_cells, 0.0f) {
    LLAMA_LOG_WARN("narmer: built without LLAMA_USE_NARMER (HIP), ignoring LLAMA_NARMER=1\n");
}

llama_narmer_field::~llama_narmer_field() = default;
void llama_narmer_field::reset() { active_wells = 0; recalled_n = 0; recalled_pos0 = -1; n_merges = 0; }
void llama_narmer_field::set_anchor_cap(uint32_t, uint32_t) {}
void llama_narmer_field::set_recalled(uint32_t n, int32_t pos_start) { recalled_n = n; recalled_pos0 = n > 0 ? pos_start : -1; }
void llama_narmer_field::clear_recalled() { recalled_n = 0; recalled_pos0 = -1; }
int32_t llama_narmer_field::gist_pos_limit(int32_t window_min_pos) const { return window_min_pos - static_cast<int32_t>(cfg.recalled_cap) - 1; }
void llama_narmer_field::release_device_buffers() {}
bool llama_narmer_field::ensure_device_buffers(const std::vector<ggml_tensor *> &, const std::vector<ggml_tensor *> &) { return false; }
bool llama_narmer_field::compact(const std::vector<ggml_tensor *> &, const std::vector<ggml_tensor *> &, uint32_t, uint32_t, uint32_t, const float *, uint64_t, int32_t) { return false; }
bool llama_narmer_field::copy_slots_to_band(const std::vector<ggml_tensor *> &, const std::vector<ggml_tensor *> &, const std::vector<uint32_t> &, uint32_t, uint32_t) { return false; }

#endif
