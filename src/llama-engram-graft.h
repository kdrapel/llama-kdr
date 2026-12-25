#pragma once

#include "ggml.h"
#include "llama-batch.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;
class llama_kv_cache_context;

// Layer-1 sparse Engram graft (bline-engram-graft-v1):
// Maps recipient ByteLevel BPE tokens through an RFC 3629 causal UTF-8 suffix window
// into DeepSeek-V4.1 24-head 2/3/4-gram hashes, gathers FP8 E4M3 + UE8M0 rows via
// zero-copy mmap, and exposes adapter projection/norm tensors for Layer-1 residual injection.
class llama_engram_graft {
public:
    llama_engram_graft();
    ~llama_engram_graft();

    llama_engram_graft(const llama_engram_graft &) = delete;
    llama_engram_graft & operator=(const llama_engram_graft &) = delete;

    bool load(
            const llama_model & model,
            const char * graft_path,
            const char * tables_dir,
            float alpha,
            float tau_override);

    bool    is_ready()        const { return ready; }
    bool    is_active()       const { return ready && alpha_val != 0.0f; }
    int32_t insertion_layer() const { return ins_layer; }
    int64_t d_engram()        const { return dim_engram; }
    int64_t d_model()         const { return dim_model; }
    float   eps()             const { return rms_eps; }
    float   alpha()           const { return alpha_val; }
    float   tau()             const { return tau_val; }
    float   gamma()           const { return gamma_val; }
    float   gate_bias()       const { return gate_bias_val; }

    // Adapter tensors resident on the target layer device (typically GPU VRAM).
    ggml_tensor * w_key  = nullptr; // [d_engram, d_model] BF16
    ggml_tensor * w_val  = nullptr; // [d_engram, d_model] BF16
    ggml_tensor * norm_e = nullptr; // [d_engram] F32
    ggml_tensor * norm_h = nullptr; // [d_model]  F32
    ggml_tensor * norm_k = nullptr; // [d_model]  F32

    // Fill engram_embd ([d_engram, n_tokens] F32) and engram_mask ([1, n_tokens] F32) for ubatch.
    void eval_ubatch(
            const llama_ubatch & ubatch,
            const llama_kv_cache_context * kv_ctx,
            float * dst_embd,
            float * dst_mask) const;

    // Exposed for unit/parity testing.
    bool encode_donor_ids(const std::string & utf8_win, std::vector<int32_t> & out_ids) const;
    bool hash_utf8_window(const std::string & utf8_win, uint32_t out_rows[24]) const;
    void gather_6144(const uint32_t rows[24], float * dst) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;

    bool    ready         = false;
    int32_t ins_layer     = 1;
    int64_t dim_engram    = 6144;
    int64_t dim_model     = 6656;
    float   rms_eps       = 1e-5f;
    float   alpha_val     = 1.0f;
    float   tau_val       = 0.4f;
    float   gamma_val     = 0.0f;
    float   gate_bias_val = 0.0f;
};
