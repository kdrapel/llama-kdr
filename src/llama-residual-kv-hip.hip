#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

static constexpr uint16_t RKV_REF_FLAG = 0x8000u;
static constexpr uint16_t RKV_REF_MASK = 0x7FFFu;
static constexpr uint32_t RKV_THREADS  = 128;

// Layout per residual row of head_dim elements (group_size = 32):
//   [n_groups * sizeof(half2)] for (min, scale) pairs
//   [n_groups * (group_size * bits / 8)] for packed 2-bit or 4-bit codes
//
// Addressing for k/v input/output buffers:
//   head_dim * head_stride + tok_off * tok_stride + d
// For packed [n_heads, n_tokens, head_dim]:
//   head_stride = n_tokens * head_dim, tok_stride = head_dim
// For llama_kv_cache [kv_size, n_kv_heads * head_dim] starting at cell_start:
//   head_stride = head_dim, tok_stride = n_kv_heads * head_dim

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, 32);
    }
    return val;
}

static __device__ __forceinline__ float block_reduce_sum(float val, float * shared) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[threadIdx.x] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

// Pass 1: write all uncompressed reference tokens for this batch so Pass 2 is race-free.
__global__ void residual_kv_write_refs_kernel(
        const __half   * __restrict__ k_in,
        const __half   * __restrict__ v_in,
        __half         * __restrict__ ref_k,
        __half         * __restrict__ ref_v,
        float          * __restrict__ ref_k_norm,
        uint16_t       * __restrict__ ref_ids,
        const uint8_t  * __restrict__ is_ref_flags,
        const uint16_t * __restrict__ ref_slot_map,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t head_stride,
        uint32_t tok_stride,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens) {
    const uint32_t tok_off = blockIdx.x;
    const uint32_t h_local = blockIdx.y;
    if (tok_off >= n_tokens || h_local >= n_heads || !is_ref_flags[tok_off]) {
        return;
    }

    const uint16_t rslot = ref_slot_map[tok_off];
    if (rslot >= max_refs) {
        return;
    }

    const uint32_t head_slot = head_slot_base + h_local;
    const uint32_t tok_idx   = token_start + tok_off;
    const uint32_t tid       = threadIdx.x;

    const __half * k_row = k_in + size_t(h_local) * head_stride + size_t(tok_off) * tok_stride;
    const __half * v_row = v_in + size_t(h_local) * head_stride + size_t(tok_off) * tok_stride;
    __half * rk_dst = ref_k + (size_t(head_slot) * max_refs + rslot) * head_dim;
    __half * rv_dst = ref_v + (size_t(head_slot) * max_refs + rslot) * head_dim;

    extern __shared__ float smem[];
    float k_norm_sq = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        const __half kh = k_row[d];
        rk_dst[d] = kh;
        rv_dst[d] = v_row[d];
        const float kf = __half2float(kh);
        k_norm_sq += kf * kf;
    }
    const float k_norm = sqrtf(block_reduce_sum(k_norm_sq, smem) + 1e-12f);

    if (tid == 0) {
        ref_k_norm[size_t(head_slot) * max_refs + rslot] = k_norm;
        ref_ids[size_t(head_slot) * max_tokens + tok_idx] = uint16_t(RKV_REF_FLAG | (rslot & RKV_REF_MASK));
    }
}

// Pass 2: match every non-reference token against refs written before it and quantize residuals.
__global__ void residual_kv_compress_nonrefs_kernel(
        const __half   * __restrict__ k_in,
        const __half   * __restrict__ v_in,
        const __half   * __restrict__ ref_k,
        const __half   * __restrict__ ref_v,
        const float    * __restrict__ ref_k_norm,
        uint8_t        * __restrict__ res_k,
        uint8_t        * __restrict__ res_v,
        uint16_t       * __restrict__ ref_ids,
        const uint8_t  * __restrict__ is_ref_flags,
        const uint16_t * __restrict__ ref_slot_map,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t head_stride,
        uint32_t tok_stride,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens,
        uint32_t ref_count_base,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row) {
    const uint32_t tok_off = blockIdx.x;
    const uint32_t h_local = blockIdx.y;
    if (tok_off >= n_tokens || h_local >= n_heads || is_ref_flags[tok_off]) {
        return;
    }

    const uint32_t head_slot = head_slot_base + h_local;
    const uint32_t tok_idx   = token_start + tok_off;
    const uint32_t tid       = threadIdx.x;
    const uint32_t n_groups  = head_dim / group_size;

    const __half * k_row = k_in + size_t(h_local) * head_stride + size_t(tok_off) * tok_stride;
    const __half * v_row = v_in + size_t(h_local) * head_stride + size_t(tok_off) * tok_stride;

    extern __shared__ float smem[];
    float * s_k      = smem;
    float * s_v      = smem + head_dim;
    float * s_reduce = smem + 2 * head_dim;

    float k_norm_sq = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        const float kf = __half2float(k_row[d]);
        const float vf = __half2float(v_row[d]);
        s_k[d] = kf;
        s_v[d] = vf;
        k_norm_sq += kf * kf;
    }
    const float k_norm = sqrtf(block_reduce_sum(k_norm_sq, s_reduce) + 1e-12f);

    const __half * rk_base = ref_k + size_t(head_slot) * max_refs * head_dim;
    const __half * rv_base = ref_v + size_t(head_slot) * max_refs * head_dim;
    const float  * rn_base = ref_k_norm + size_t(head_slot) * max_refs;

    const uint32_t n_search = min(ref_count_base + ref_slot_map[tok_off], max_refs);
    uint32_t best_ref = 0;
    float best_sim = -2.0f;

    for (uint32_t r = 0; r < n_search; ++r) {
        const __half * rk = rk_base + size_t(r) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            dot += s_k[d] * __half2float(rk[d]);
        }
        const float dot_sum = block_reduce_sum(dot, s_reduce);
        const float sim = dot_sum / (k_norm * rn_base[r] + 1e-12f);
        if (sim > best_sim) {
            best_sim = sim;
            best_ref = r;
        }
    }

    if (tid == 0) {
        ref_ids[size_t(head_slot) * max_tokens + tok_idx] = uint16_t(best_ref & RKV_REF_MASK);
    }

    const __half * rk_best = rk_base + size_t(best_ref) * head_dim;
    const __half * rv_best = rv_base + size_t(best_ref) * head_dim;
    uint8_t * res_k_row = res_k + (size_t(head_slot) * max_tokens + tok_idx) * bytes_per_res_row;
    uint8_t * res_v_row = res_v + (size_t(head_slot) * max_tokens + tok_idx) * bytes_per_res_row;

    __half2 * meta_k  = reinterpret_cast<__half2 *>(res_k_row);
    __half2 * meta_v  = reinterpret_cast<__half2 *>(res_v_row);
    uint8_t * codes_k = res_k_row + n_groups * sizeof(__half2);
    uint8_t * codes_v = res_v_row + n_groups * sizeof(__half2);

    const uint32_t qmax = (1u << bits) - 1u;
    const uint32_t code_bytes_per_group = (group_size * bits) / 8u;
    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5u;
    const uint32_t nwarps = blockDim.x >> 5u;

    for (uint32_t g = wid; g < n_groups; g += nwarps) {
        const uint32_t d = g * group_size + lane;
        const float dk = s_k[d] - __half2float(rk_best[d]);
        const float dv = s_v[d] - __half2float(rv_best[d]);

        float min_k = dk, max_k = dk;
        float min_v = dv, max_v = dv;
        for (int off = 16; off > 0; off >>= 1) {
            min_k = fminf(min_k, __shfl_xor(min_k, off, 32));
            max_k = fmaxf(max_k, __shfl_xor(max_k, off, 32));
            min_v = fminf(min_v, __shfl_xor(min_v, off, 32));
            max_v = fmaxf(max_v, __shfl_xor(max_v, off, 32));
        }

        const float scale_k = (max_k > min_k) ? ((max_k - min_k) / float(qmax)) : 0.0f;
        const float scale_v = (max_v > min_v) ? ((max_v - min_v) / float(qmax)) : 0.0f;
        const float inv_k   = (scale_k > 0.0f) ? (1.0f / scale_k) : 0.0f;
        const float inv_v   = (scale_v > 0.0f) ? (1.0f / scale_v) : 0.0f;

        if (lane == 0) {
            meta_k[g] = __halves2half2(__float2half(min_k), __float2half(scale_k));
            meta_v[g] = __halves2half2(__float2half(min_v), __float2half(scale_v));
        }

        const uint32_t qk = min(qmax, (uint32_t) max(0, __float2int_rn((dk - min_k) * inv_k)));
        const uint32_t qv = min(qmax, (uint32_t) max(0, __float2int_rn((dv - min_v) * inv_v)));

        uint8_t * ck = codes_k + g * code_bytes_per_group;
        uint8_t * cv = codes_v + g * code_bytes_per_group;

        if (bits == 2) {
            const uint32_t qk0 = __shfl(qk, (lane & ~3u) + 0, 32);
            const uint32_t qk1 = __shfl(qk, (lane & ~3u) + 1, 32);
            const uint32_t qk2 = __shfl(qk, (lane & ~3u) + 2, 32);
            const uint32_t qk3 = __shfl(qk, (lane & ~3u) + 3, 32);
            const uint32_t qv0 = __shfl(qv, (lane & ~3u) + 0, 32);
            const uint32_t qv1 = __shfl(qv, (lane & ~3u) + 1, 32);
            const uint32_t qv2 = __shfl(qv, (lane & ~3u) + 2, 32);
            const uint32_t qv3 = __shfl(qv, (lane & ~3u) + 3, 32);
            if ((lane & 3u) == 0) {
                ck[lane >> 2u] = uint8_t(qk0 | (qk1 << 2) | (qk2 << 4) | (qk3 << 6));
                cv[lane >> 2u] = uint8_t(qv0 | (qv1 << 2) | (qv2 << 4) | (qv3 << 6));
            }
        } else {
            const uint32_t qk0 = __shfl(qk, (lane & ~1u) + 0, 32);
            const uint32_t qk1 = __shfl(qk, (lane & ~1u) + 1, 32);
            const uint32_t qv0 = __shfl(qv, (lane & ~1u) + 0, 32);
            const uint32_t qv1 = __shfl(qv, (lane & ~1u) + 1, 32);
            if ((lane & 1u) == 0) {
                ck[lane >> 1u] = uint8_t(qk0 | (qk1 << 4));
                cv[lane >> 1u] = uint8_t(qv0 | (qv1 << 4));
            }
        }
    }
}

__global__ void residual_kv_reconstruct_kernel(
        const __half   * __restrict__ ref_k,
        const __half   * __restrict__ ref_v,
        const uint8_t  * __restrict__ res_k,
        const uint8_t  * __restrict__ res_v,
        const uint16_t * __restrict__ ref_ids,
        __half         * __restrict__ k_out,
        __half         * __restrict__ v_out,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t head_stride,
        uint32_t tok_stride,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row) {
    const uint32_t tok_off = blockIdx.x;
    const uint32_t h_local = blockIdx.y;
    if (tok_off >= n_tokens || h_local >= n_heads) {
        return;
    }

    const uint32_t head_slot = head_slot_base + h_local;
    const uint32_t tok_idx   = token_start + tok_off;
    const uint32_t tid       = threadIdx.x;
    const uint32_t n_groups  = head_dim / group_size;

    const uint16_t raw_id  = ref_ids[size_t(head_slot) * max_tokens + tok_idx];
    const uint32_t ref_idx = raw_id & RKV_REF_MASK;
    const bool     is_ref  = (raw_id & RKV_REF_FLAG) != 0;

    const __half * rk = ref_k + (size_t(head_slot) * max_refs + ref_idx) * head_dim;
    const __half * rv = ref_v + (size_t(head_slot) * max_refs + ref_idx) * head_dim;
    __half * ko = k_out + size_t(h_local) * head_stride + size_t(tok_off) * tok_stride;
    __half * vo = v_out + size_t(h_local) * head_stride + size_t(tok_off) * tok_stride;

    if (is_ref) {
        if ((head_dim & 7u) == 0u) {
            const uint32_t n_vec = head_dim >> 3u;
            const uint4 * rkv = reinterpret_cast<const uint4 *>(rk);
            const uint4 * rvv = reinterpret_cast<const uint4 *>(rv);
            uint4 * kov = reinterpret_cast<uint4 *>(ko);
            uint4 * vov = reinterpret_cast<uint4 *>(vo);
            for (uint32_t i = tid; i < n_vec; i += blockDim.x) {
                kov[i] = rkv[i];
                vov[i] = rvv[i];
            }
        } else {
            for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
                ko[d] = rk[d];
                vo[d] = rv[d];
            }
        }
        return;
    }

    const uint8_t * res_k_row = res_k + (size_t(head_slot) * max_tokens + tok_idx) * bytes_per_res_row;
    const uint8_t * res_v_row = res_v + (size_t(head_slot) * max_tokens + tok_idx) * bytes_per_res_row;
    const __half2 * meta_k  = reinterpret_cast<const __half2 *>(res_k_row);
    const __half2 * meta_v  = reinterpret_cast<const __half2 *>(res_v_row);
    const uint8_t * codes_k = res_k_row + n_groups * sizeof(__half2);
    const uint8_t * codes_v = res_v_row + n_groups * sizeof(__half2);

    const uint32_t code_bytes_per_group = (group_size * bits) / 8u;
    const uint32_t lane   = tid & 31u;
    const uint32_t wid    = tid >> 5u;
    const uint32_t nwarps = blockDim.x >> 5u;

    for (uint32_t g = wid; g < n_groups; g += nwarps) {
        const float2 mk = __half22float2(meta_k[g]);
        const float2 mv = __half22float2(meta_v[g]);
        const uint8_t * ck = codes_k + g * code_bytes_per_group;
        const uint8_t * cv = codes_v + g * code_bytes_per_group;

        uint32_t qk, qv;
        if (bits == 2) {
            qk = (ck[lane >> 2u] >> ((lane & 3u) * 2u)) & 0x3u;
            qv = (cv[lane >> 2u] >> ((lane & 3u) * 2u)) & 0x3u;
        } else {
            qk = (ck[lane >> 1u] >> ((lane & 1u) * 4u)) & 0xFu;
            qv = (cv[lane >> 1u] >> ((lane & 1u) * 4u)) & 0xFu;
        }

        const uint32_t d = g * group_size + lane;
        const float dk = mk.x + float(qk) * mk.y;
        const float dv = mv.x + float(qv) * mv.y;
        ko[d] = __float2half(__half2float(rk[d]) + dk);
        vo[d] = __float2half(__half2float(rv[d]) + dv);
    }
}

// Fused single-launch per-layer prepare kernel for compact ResidualKV (1 warp per (token, head)):
//   [0, compressed_end)                       -> reconstruct ref+res into scratch
//   [compressed_end, pending_start)           -> restore window ring into scratch
//   [pending_start, pending_start+pending_n)  -> save new scratch tokens into window ring
__global__ void residual_kv_prepare_layer_kernel(
        const __half   * __restrict__ ref_k,
        const __half   * __restrict__ ref_v,
        const uint8_t  * __restrict__ res_k,
        const uint8_t  * __restrict__ res_v,
        const uint16_t * __restrict__ ref_ids,
        __half         * __restrict__ scratch_k,
        __half         * __restrict__ scratch_v,
        __half         * __restrict__ win_k,
        __half         * __restrict__ win_v,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t win_alloc,
        uint32_t compressed_end,
        uint32_t pending_start,
        uint32_t total_end,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row) {
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wid     = threadIdx.x >> 5u;
    const uint32_t nwarps  = blockDim.x >> 5u;
    const uint32_t tok_idx = blockIdx.x * nwarps + wid;
    const uint32_t h_local = blockIdx.y;
    if (tok_idx >= total_end || h_local >= n_heads) {
        return;
    }

    const uint32_t tok_stride = n_heads * head_dim;
    const size_t   sc_off     = size_t(tok_idx) * tok_stride + size_t(h_local) * head_dim;

    // Region 3: save newly written scratch tokens into window ring.
    if (tok_idx >= pending_start) {
        const size_t w_off = size_t(tok_idx % win_alloc) * tok_stride + size_t(h_local) * head_dim;
        if ((head_dim & 7u) == 0u) {
            const uint32_t n_vec = head_dim >> 3u;
            const uint4 * sk = reinterpret_cast<const uint4 *>(scratch_k + sc_off);
            const uint4 * sv = reinterpret_cast<const uint4 *>(scratch_v + sc_off);
            uint4 * wk = reinterpret_cast<uint4 *>(win_k + w_off);
            uint4 * wv = reinterpret_cast<uint4 *>(win_v + w_off);
            for (uint32_t i = lane; i < n_vec; i += 32u) {
                wk[i] = sk[i];
                wv[i] = sv[i];
            }
        } else {
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                win_k[w_off + d] = scratch_k[sc_off + d];
                win_v[w_off + d] = scratch_v[sc_off + d];
            }
        }
        return;
    }

    // Region 2: restore older uncompressed window tokens into scratch.
    if (tok_idx >= compressed_end) {
        const size_t w_off = size_t(tok_idx % win_alloc) * tok_stride + size_t(h_local) * head_dim;
        if ((head_dim & 7u) == 0u) {
            const uint32_t n_vec = head_dim >> 3u;
            const uint4 * wk = reinterpret_cast<const uint4 *>(win_k + w_off);
            const uint4 * wv = reinterpret_cast<const uint4 *>(win_v + w_off);
            uint4 * sk = reinterpret_cast<uint4 *>(scratch_k + sc_off);
            uint4 * sv = reinterpret_cast<uint4 *>(scratch_v + sc_off);
            for (uint32_t i = lane; i < n_vec; i += 32u) {
                sk[i] = wk[i];
                sv[i] = wv[i];
            }
        } else {
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                scratch_k[sc_off + d] = win_k[w_off + d];
                scratch_v[sc_off + d] = win_v[w_off + d];
            }
        }
        return;
    }

    // Region 1: reconstruct compressed history [0, compressed_end) into scratch.
    const uint32_t head_slot = head_slot_base + h_local;
    const uint16_t raw_id    = ref_ids[size_t(head_slot) * max_tokens + tok_idx];
    const uint32_t ref_idx   = raw_id & RKV_REF_MASK;
    const bool     is_ref    = (raw_id & RKV_REF_FLAG) != 0;

    const __half * rk = ref_k + (size_t(head_slot) * max_refs + ref_idx) * head_dim;
    const __half * rv = ref_v + (size_t(head_slot) * max_refs + ref_idx) * head_dim;
    __half * ko = scratch_k + sc_off;
    __half * vo = scratch_v + sc_off;

    if (is_ref) {
        if ((head_dim & 7u) == 0u) {
            const uint32_t n_vec = head_dim >> 3u;
            const uint4 * rkv = reinterpret_cast<const uint4 *>(rk);
            const uint4 * rvv = reinterpret_cast<const uint4 *>(rv);
            uint4 * kov = reinterpret_cast<uint4 *>(ko);
            uint4 * vov = reinterpret_cast<uint4 *>(vo);
            for (uint32_t i = lane; i < n_vec; i += 32u) {
                kov[i] = rkv[i];
                vov[i] = rvv[i];
            }
        } else {
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                ko[d] = rk[d];
                vo[d] = rv[d];
            }
        }
        return;
    }

    const uint32_t n_groups = head_dim / group_size;
    const uint8_t * res_k_row = res_k + (size_t(head_slot) * max_tokens + tok_idx) * bytes_per_res_row;
    const uint8_t * res_v_row = res_v + (size_t(head_slot) * max_tokens + tok_idx) * bytes_per_res_row;
    const __half2 * meta_k  = reinterpret_cast<const __half2 *>(res_k_row);
    const __half2 * meta_v  = reinterpret_cast<const __half2 *>(res_v_row);
    const uint8_t * codes_k = res_k_row + n_groups * sizeof(__half2);
    const uint8_t * codes_v = res_v_row + n_groups * sizeof(__half2);
    const uint32_t code_bytes_per_group = (group_size * bits) / 8u;

    for (uint32_t g = 0; g < n_groups; ++g) {
        const float2 mk = __half22float2(meta_k[g]);
        const float2 mv = __half22float2(meta_v[g]);
        const uint8_t * ck = codes_k + g * code_bytes_per_group;
        const uint8_t * cv = codes_v + g * code_bytes_per_group;

        uint32_t qk, qv;
        if (bits == 2) {
            qk = (ck[lane >> 2u] >> ((lane & 3u) * 2u)) & 0x3u;
            qv = (cv[lane >> 2u] >> ((lane & 3u) * 2u)) & 0x3u;
        } else {
            qk = (ck[lane >> 1u] >> ((lane & 1u) * 4u)) & 0xFu;
            qv = (cv[lane >> 1u] >> ((lane & 1u) * 4u)) & 0xFu;
        }

        const uint32_t d = g * group_size + lane;
        ko[d] = __float2half(__half2float(rk[d]) + (mk.x + float(qk) * mk.y));
        vo[d] = __float2half(__half2float(rv[d]) + (mv.x + float(qv) * mv.y));
    }
}

extern "C" {

int residual_kv_hip_prepare_layer(
        const uint16_t * ref_k,
        const uint16_t * ref_v,
        const uint8_t  * res_k,
        const uint8_t  * res_v,
        const uint16_t * ref_ids,
        uint16_t       * scratch_k,
        uint16_t       * scratch_v,
        uint16_t       * win_k,
        uint16_t       * win_v,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t win_alloc,
        uint32_t compressed_end,
        uint32_t pending_start,
        uint32_t total_end,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row,
        void * stream) {
    if (total_end == 0 || n_heads == 0) {
        return 0;
    }
    constexpr uint32_t warps_per_block = 4u;
    const dim3 block(warps_per_block * 32u, 1, 1);
    const dim3 grid((total_end + warps_per_block - 1u) / warps_per_block, n_heads, 1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
            residual_kv_prepare_layer_kernel,
            grid, block, 0, s,
            reinterpret_cast<const __half *>(ref_k),
            reinterpret_cast<const __half *>(ref_v),
            res_k,
            res_v,
            ref_ids,
            reinterpret_cast<__half *>(scratch_k),
            reinterpret_cast<__half *>(scratch_v),
            reinterpret_cast<__half *>(win_k),
            reinterpret_cast<__half *>(win_v),
            head_slot_base,
            n_heads,
            head_dim,
            max_tokens,
            max_refs,
            win_alloc,
            compressed_end,
            pending_start,
            total_end,
            bits,
            group_size,
            bytes_per_res_row);
    return (int) hipGetLastError();
}

} // extern "C"

extern "C" {

int residual_kv_hip_alloc(void ** ptr, size_t bytes) {
    return (int) hipMalloc(ptr, bytes);
}

void residual_kv_hip_free(void * ptr) {
    if (ptr) {
        (void) hipFree(ptr);
    }
}

int residual_kv_hip_memset(void * ptr, int val, size_t bytes) {
    return (int) hipMemset(ptr, val, bytes);
}

int residual_kv_hip_memcpy_h2d(void * dst, const void * src, size_t bytes) {
    return (int) hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
}

int residual_kv_hip_memcpy_d2h(void * dst, const void * src, size_t bytes) {
    return (int) hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
}

int residual_kv_hip_memcpy_d2d(void * dst, const void * src, size_t bytes, void * stream) {
    if (bytes == 0) {
        return 0;
    }
    return (int) hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream));
}

int residual_kv_hip_sync() {
    return (int) hipDeviceSynchronize();
}

int residual_kv_hip_compress_strided(
        const uint16_t * k_in,
        const uint16_t * v_in,
        uint16_t       * ref_k,
        uint16_t       * ref_v,
        float          * ref_k_norm,
        uint8_t        * res_k,
        uint8_t        * res_v,
        uint16_t       * ref_ids,
        const uint8_t  * is_ref_flags,
        const uint16_t * ref_slot_map,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t head_stride,
        uint32_t tok_stride,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens,
        uint32_t ref_count_base,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row,
        void * stream) {
    if (n_tokens == 0 || n_heads == 0) {
        return 0;
    }
    const dim3 grid(n_tokens, n_heads, 1);
    const dim3 block(RKV_THREADS, 1, 1);
    hipStream_t s = static_cast<hipStream_t>(stream);

    // Pass 1: write reference tokens.
    hipLaunchKernelGGL(
            residual_kv_write_refs_kernel,
            grid, block, 8 * sizeof(float), s,
            reinterpret_cast<const __half *>(k_in),
            reinterpret_cast<const __half *>(v_in),
            reinterpret_cast<__half *>(ref_k),
            reinterpret_cast<__half *>(ref_v),
            ref_k_norm,
            ref_ids,
            is_ref_flags,
            ref_slot_map,
            head_slot_base,
            n_heads,
            head_dim,
            head_stride,
            tok_stride,
            max_tokens,
            max_refs,
            token_start,
            n_tokens);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return (int) err;
    }

    // Pass 2: compress non-reference tokens against committed refs.
    const size_t smem = (2 * size_t(head_dim) + 8) * sizeof(float);
    hipLaunchKernelGGL(
            residual_kv_compress_nonrefs_kernel,
            grid, block, smem, s,
            reinterpret_cast<const __half *>(k_in),
            reinterpret_cast<const __half *>(v_in),
            reinterpret_cast<const __half *>(ref_k),
            reinterpret_cast<const __half *>(ref_v),
            ref_k_norm,
            res_k,
            res_v,
            ref_ids,
            is_ref_flags,
            ref_slot_map,
            head_slot_base,
            n_heads,
            head_dim,
            head_stride,
            tok_stride,
            max_tokens,
            max_refs,
            token_start,
            n_tokens,
            ref_count_base,
            bits,
            group_size,
            bytes_per_res_row);
    return (int) hipGetLastError();
}

int residual_kv_hip_reconstruct_strided(
        const uint16_t * ref_k,
        const uint16_t * ref_v,
        const uint8_t  * res_k,
        const uint8_t  * res_v,
        const uint16_t * ref_ids,
        uint16_t       * k_out,
        uint16_t       * v_out,
        uint32_t head_slot_base,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t head_stride,
        uint32_t tok_stride,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row,
        void * stream) {
    if (n_tokens == 0 || n_heads == 0) {
        return 0;
    }
    const dim3 grid(n_tokens, n_heads, 1);
    const dim3 block(RKV_THREADS, 1, 1);
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
            residual_kv_reconstruct_kernel,
            grid, block, 0, s,
            reinterpret_cast<const __half *>(ref_k),
            reinterpret_cast<const __half *>(ref_v),
            res_k,
            res_v,
            ref_ids,
            reinterpret_cast<__half *>(k_out),
            reinterpret_cast<__half *>(v_out),
            head_slot_base,
            n_heads,
            head_dim,
            head_stride,
            tok_stride,
            max_tokens,
            max_refs,
            token_start,
            n_tokens,
            bits,
            group_size,
            bytes_per_res_row);
    return (int) hipGetLastError();
}

int residual_kv_hip_compress(
        const uint16_t * k_in,
        const uint16_t * v_in,
        uint16_t       * ref_k,
        uint16_t       * ref_v,
        float          * ref_k_norm,
        uint8_t        * res_k,
        uint8_t        * res_v,
        uint16_t       * ref_ids,
        const uint8_t  * is_ref_flags,
        const uint16_t * ref_slot_map,
        uint32_t n_heads_total,
        uint32_t head_dim,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens,
        uint32_t ref_count_base,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row,
        void * stream) {
    return residual_kv_hip_compress_strided(
            k_in, v_in, ref_k, ref_v, ref_k_norm, res_k, res_v, ref_ids,
            is_ref_flags, ref_slot_map,
            0, n_heads_total, head_dim, n_tokens * head_dim, head_dim,
            max_tokens, max_refs, token_start, n_tokens, ref_count_base,
            bits, group_size, bytes_per_res_row, stream);
}

int residual_kv_hip_reconstruct(
        const uint16_t * ref_k,
        const uint16_t * ref_v,
        const uint8_t  * res_k,
        const uint8_t  * res_v,
        const uint16_t * ref_ids,
        uint16_t       * k_out,
        uint16_t       * v_out,
        uint32_t n_heads_total,
        uint32_t head_dim,
        uint32_t max_tokens,
        uint32_t max_refs,
        uint32_t token_start,
        uint32_t n_tokens,
        uint32_t bits,
        uint32_t group_size,
        uint32_t bytes_per_res_row,
        void * stream) {
    return residual_kv_hip_reconstruct_strided(
            ref_k, ref_v, res_k, res_v, ref_ids, k_out, v_out,
            0, n_heads_total, head_dim, n_tokens * head_dim, head_dim,
            max_tokens, max_refs, token_start, n_tokens,
            bits, group_size, bytes_per_res_row, stream);
}

} // extern "C"
