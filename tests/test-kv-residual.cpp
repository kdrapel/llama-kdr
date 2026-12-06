#include "llama-kv-residual.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static double relative_rmse(const std::vector<float> & ref, const std::vector<float> & est) {
    double mse = 0.0;
    double msr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = double(est[i]) - double(ref[i]);
        mse += diff * diff;
        msr += double(ref[i]) * double(ref[i]);
    }
    return msr > 0.0 ? std::sqrt(mse / msr) : 0.0;
}

static void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    // 1. Verify preset configs and overrides
    const auto cfg_none = llama_kv_residual_config_from_params(LLAMA_KV_COMPRESSION_NONE);
    const auto cfg_light = llama_kv_residual_config_from_params(LLAMA_KV_COMPRESSION_LIGHT);
    const auto cfg_med   = llama_kv_residual_config_from_params(LLAMA_KV_COMPRESSION_MEDIUM);
    const auto cfg_agg   = llama_kv_residual_config_from_params(LLAMA_KV_COMPRESSION_AGGRESSIVE);

    require(!cfg_none.enabled(), "none preset must be disabled");
    require(cfg_light.enabled() && cfg_light.ref_stride == 16 && cfg_light.residual_bits == 4 && cfg_light.pre_rope_k, "light preset mismatch");
    require(cfg_med.enabled()   && cfg_med.ref_stride   == 16 && cfg_med.residual_bits   == 3 && cfg_med.pre_rope_k,   "medium preset mismatch");
    require(cfg_agg.enabled()   && cfg_agg.ref_stride   == 32 && cfg_agg.residual_bits   == 2 && cfg_agg.pre_rope_k,   "aggressive preset mismatch");

    const auto cfg_custom = llama_kv_residual_config_from_params(LLAMA_KV_COMPRESSION_LIGHT, 8, 3);
    require(cfg_custom.ref_stride == 8 && cfg_custom.residual_bits == 3, "override mismatch");

    // 2. Generate synthetic correlated pre-RoPE K and V sequences (Qwen4 QSA head geometry: 2 heads x 256 = 512)
    const int32_t n_layer     = 2;
    const int32_t n_ctx       = 64;
    const int32_t n_embd_head = 256;
    const int32_t n_head_kv   = 2;
    const int32_t n_embd      = n_embd_head * n_head_kv;
    const int32_t n_rot       = 256;
    const float   freq_base   = 1000000.0f;

    std::mt19937 rng(42);
    std::normal_distribution<float> base_dist(0.0f, 1.0f);
    std::normal_distribution<float> delta_dist(0.0f, 0.12f);

    std::vector<float> ref_k_pre(size_t(n_ctx) * size_t(n_embd));
    std::vector<float> ref_k_post(size_t(n_ctx) * size_t(n_embd));
    std::vector<float> ref_v(size_t(n_ctx) * size_t(n_embd));

    std::vector<float> cur_k(static_cast<size_t>(n_embd));
    std::vector<float> cur_v(static_cast<size_t>(n_embd));
    for (int32_t d = 0; d < n_embd; ++d) {
        cur_k[d] = base_dist(rng);
        cur_v[d] = base_dist(rng);
    }

    for (int32_t t = 0; t < n_ctx; ++t) {
        if (t > 0) {
            for (int32_t d = 0; d < n_embd; ++d) {
                cur_k[d] = 0.96f * cur_k[d] + delta_dist(rng);
                cur_v[d] = 0.96f * cur_v[d] + delta_dist(rng);
            }
        }
        for (int32_t d = 0; d < n_embd; ++d) {
            ref_k_pre[size_t(t) * size_t(n_embd) + d]  = cur_k[d];
            ref_k_post[size_t(t) * size_t(n_embd) + d] = cur_k[d];
            ref_v[size_t(t) * size_t(n_embd) + d]      = cur_v[d];
        }
        llama_kv_residual_apply_rope(
                ref_k_post.data() + size_t(t) * size_t(n_embd),
                n_embd_head, n_head_kv, n_rot, t, freq_base, true);
    }

    // 3. Test all compression levels: shape, memory ratio, reconstruction accuracy, full vs on-demand equivalence
    const llama_kv_residual_config configs[4] = { cfg_none, cfg_light, cfg_med, cfg_agg };
    const double min_cos_k[4] = { 0.9999, 0.995, 0.985, 0.920 };
    const double min_cos_v[4] = { 0.9999, 0.995, 0.985, 0.920 };
    double prev_ratio = 0.0;

    const std::vector<int32_t> sel_rows = { 0, 3, 15, 16, 17, 31, 32, 47, 63 };

    for (int ci = 0; ci < 4; ++ci) {
        const auto & cfg = configs[ci];
        llama_kv_residual_cache cache(cfg, n_layer, n_ctx, n_embd, n_embd);

        require(cache.n_layer() == n_layer && cache.n_ctx() == n_ctx, "cache dimensions mismatch");
        require(cache.n_embd_k() == n_embd && cache.n_embd_v() == n_embd, "cache embd mismatch");

        for (int32_t t = 0; t < n_ctx; ++t) {
            cache.append_token(0, t, t,
                    ref_k_pre.data() + size_t(t) * size_t(n_embd),
                    ref_v.data()     + size_t(t) * size_t(n_embd));
        }

        std::vector<float> rec_k_full(size_t(n_ctx) * size_t(n_embd));
        std::vector<float> rec_v_full(size_t(n_ctx) * size_t(n_embd));
        cache.reconstruct_k_full(0, n_ctx, rec_k_full.data(), true, n_embd_head, n_head_kv, n_rot, freq_base, true);
        cache.reconstruct_v_full(0, n_ctx, rec_v_full.data());

        const double cos_k  = cosine_similarity(ref_k_post, rec_k_full);
        const double cos_v  = cosine_similarity(ref_v, rec_v_full);
        const double rmse_k = relative_rmse(ref_k_post, rec_k_full);
        const double rmse_v = relative_rmse(ref_v, rec_v_full);
        const double ratio  = cache.compression_ratio_vs_f16();

        std::printf("level=%-10s stride=%2d bits=%d | ratio=%.2fx | cos_k=%.5f rmse_k=%.4f | cos_v=%.5f rmse_v=%.4f\n",
                llama_kv_residual_level_name(cfg.level), cfg.ref_stride, cfg.residual_bits,
                ratio, cos_k, rmse_k, cos_v, rmse_v);

        require(cos_k >= min_cos_k[ci], "K reconstruction cosine similarity below threshold");
        require(cos_v >= min_cos_v[ci], "V reconstruction cosine similarity below threshold");
        require(ratio >= prev_ratio,    "compression ratio must increase with compression level");
        prev_ratio = ratio;

        // Verify on-demand selected reconstruction matches full reconstruction bit-for-bit
        std::vector<float> rec_k_sel(sel_rows.size() * size_t(n_embd));
        std::vector<float> rec_v_sel(sel_rows.size() * size_t(n_embd));
        cache.reconstruct_k_selected(0, sel_rows.data(), int32_t(sel_rows.size()), rec_k_sel.data(), true, n_embd_head, n_head_kv, n_rot, freq_base, true);
        cache.reconstruct_v_selected(0, sel_rows.data(), int32_t(sel_rows.size()), rec_v_sel.data());

        for (size_t i = 0; i < sel_rows.size(); ++i) {
            const int32_t r = sel_rows[i];
            for (int32_t d = 0; d < n_embd; ++d) {
                const float kf = rec_k_full[size_t(r) * size_t(n_embd) + d];
                const float ks = rec_k_sel[i * size_t(n_embd) + d];
                const float vf = rec_v_full[size_t(r) * size_t(n_embd) + d];
                const float vs = rec_v_sel[i * size_t(n_embd) + d];
                require(kf == ks && vf == vs, "selected reconstruction differs from full reconstruction");
            }
        }
    }

    std::printf("test-kv-residual: ALL PASSED\n");
    return 0;
}
