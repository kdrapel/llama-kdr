#include "fitq.cuh"
#include "common-arch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "mma.cuh"
#include "ggml-fitq.h"

#if defined(GGML_USE_HIP)
#ifndef CUDA_R_8I
#define CUDA_R_8I HIPBLAS_R_8I
#endif
#ifndef CUDA_R_32I
#define CUDA_R_32I HIPBLAS_R_32I
#endif
#ifndef CUBLAS_COMPUTE_32I
#if defined(HIPBLAS_V2)
#define CUBLAS_COMPUTE_32I HIPBLAS_COMPUTE_32I
#else
#define CUBLAS_COMPUTE_32I HIPBLAS_R_32I
#endif
#endif
#endif

#include <cstring>
#include <type_traits>

static __global__ void fitq_hadamard_kernel(
        const float    * x,
        const uint32_t * __restrict__ signs,
        float          * dst,
        int64_t          n,
        int32_t          block_size,
        int32_t          mode,
        float            inv_sqrt_b) {
    extern __shared__ float smem[];

    const int64_t b0  = (int64_t) blockIdx.x * block_size;
    const int64_t row = (int64_t) blockIdx.y;
    const int tid = threadIdx.x;

    const float * xr = x + row * n + b0;
    float       * dr = dst + row * n + b0;

    float v = xr[tid];
    if (mode == 0) {
        const int64_t idx = b0 + tid;
        if ((signs[idx >> 5] >> (idx & 31)) & 1u) {
            v = -v;
        }
    }
    smem[tid] = v;
    __syncthreads();

    for (int len = 1; len < block_size; len <<= 1) {
        if ((tid & len) == 0) {
            const float u = smem[tid];
            const float w = smem[tid + len];
            smem[tid]       = u + w;
            smem[tid + len] = u - w;
        }
        __syncthreads();
    }

    float out = smem[tid] * inv_sqrt_b;
    if (mode == 1) {
        const int64_t idx = b0 + tid;
        if ((signs[idx >> 5] >> (idx & 31)) & 1u) {
            out = -out;
        }
    }
    dr[tid] = out;
}

static __device__ __forceinline__ uint32_t fitq_extract_fine_step(
        const uint32_t * pw, int f_bits, int t) {
    if (f_bits == 0) {
        return 0u;
    }
    if (f_bits == 1) {
        return (pw[t >> 3] >> (t & 7)) & 0x01010101u;
    }
    if (f_bits == 2) {
        return (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        const uint32_t u0 = pw[3 * g + 0];
        const uint32_t u1 = pw[3 * g + 1];
        const uint32_t u2 = pw[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    return (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
}

static __global__ void fitq_mul_mat_kernel(
        const uint32_t * streams,
        const float    * s_row,
        const float    * x,
        float          * dst,
        int64_t          ntN,
        int64_t          ntK,
        int64_t          N,
        int64_t          K,
        struct ggml_fitq_code_info c,
        float            unit) {
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    __shared__ uint32_t w_s[48];
    __shared__ uint8_t  tile_q[256];
    __shared__ float    xt_s[16];

    const int64_t ot = (int64_t) blockIdx.x;
    const int64_t m  = (int64_t) blockIdx.y;
    const int t = threadIdx.x; // 0..63

    const int n_steps = 256 / c.V;
    const int wc      = (n_steps * c.kS_c + 31) / 32;
    const int B       = n_steps * c.kS_c;
    const int nq      = c.V / 4;
    const uint64_t st_mask = (1ull << c.L) - 1ull;

    const float * xm = x + m * K;
    float acc = 0.0f;

    for (int64_t it = 0; it < ntK; ++it) {
        const uint32_t * tile_w = streams + (it * ntN + ot) * c.W;
        if (t < c.W) {
            w_s[t] = tile_w[t];
        }
        if (t < 16) {
            xt_s[t] = xm[it * 16 + t];
        }
        __syncthreads();

        if (t < n_steps) {
            int start_bit = (t + 1) * c.kS_c - c.L;
            if (start_bit < 0) start_bit += B;

            uint32_t st = 0u;
            if (start_bit + c.L <= B) {
                const int wi = start_bit >> 5;
                const int sh = start_bit & 31;
                const uint64_t hi = (uint64_t) w_s[wi];
                const uint64_t lo = (wi + 1 < wc) ? (uint64_t) w_s[wi + 1] : 0ull;
                st = (uint32_t)(((hi << 32) | lo) >> (64 - sh - c.L)) & (uint32_t) st_mask;
            } else {
                for (int i = 0; i < c.L; ++i) {
                    int pos = start_bit + i;
                    if (pos >= B) pos -= B;
                    st = (st << 1) | (uint32_t) ggml_fitq_get_bit_msb(w_s, pos);
                }
            }

            const uint32_t fw_t = fitq_extract_fine_step(w_s + wc, c.f_bits, t);
            const int ph = t & 3;
            const uint32_t A  = st * K0[ph];
            const uint32_t Bw = st * K1[ph];

            for (int q = 0; q < nq; ++q) {
                uint32_t cw = 0u;
                if (c.mode_id == 1) {
                    const uint32_t X = (q == 0) ? A : Bw;
                    cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
                } else if (c.mode_id == 2) {
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                } else if (c.mode_id == 3) {
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
                } else if (c.mode_id == 16) {
                    cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
                } else if (c.mode_id == 17) {
                    const uint32_t S = A - ((A >> 1) & 0x55555555u);
                    cw = (S >> (2 * q)) & 0x03030303u;
                } else if (c.mode_id == 19) {
                    cw = (A >> (2 * q)) & 0x03030303u;
                }
                for (int e = 0; e < 4; ++e) {
                    const int v = 4 * q + e;
                    const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                    const uint32_t fv = (c.f_bits > 0 && v < 4) ? ((fw_t >> (8 * v)) & 0xFFu) : 0u;
                    tile_q[t * c.V + v] = (uint8_t)((uint32_t) c.sc * cv + (uint32_t) c.delta * fv);
                }
            }
        }
        __syncthreads();

        if (t < 16) {
            const uint8_t * qr = tile_q + t * 16;
            float sum = 0.0f;
            for (int col = 0; col < 16; ++col) {
                sum += ((float) qr[col] - c.centre) * xt_s[col];
            }
            acc += sum;
        }
        __syncthreads();
    }

    if (t < 16) {
        const int64_t out_row = ot * 16 + t;
        dst[m * N + out_row] = acc * unit * s_row[out_row];
    }
}

static __global__ void fitq_get_rows_kernel(
        const uint8_t * q,
        const half    * scales,
        const int32_t * ids,
        float         * dst,
        int64_t         d) {
    const int64_t t = (int64_t) blockIdx.x;
    const int64_t r = (int64_t) ids[t];
    const float sc = __half2float(scales[r]);

    const uint8_t * qr = q + r * d;
    float         * dr = dst + t * d;

    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) {
        dr[j] = ((float) qr[j] - 128.0f) * sc;
    }
}

static __global__ void fitq_hadamard_128_kernel(
        const float    * x,
        const uint32_t * __restrict__ signs,
        float          * dst,
        int64_t          n,
        int64_t          m_total,
        int32_t          mode,
        float            inv_sqrt_128) {
    __shared__ float smem[128];

    const int64_t b0   = (int64_t) blockIdx.x * 128;
    const int64_t row0 = (int64_t) blockIdx.y * 4;
    const int tid      = threadIdx.x;
    const int64_t idx  = b0 + tid;
    const bool sign_bit = ((signs[idx >> 5] >> (idx & 31)) & 1u) != 0u;

    for (int dr = 0; dr < 4; ++dr) {
        const int64_t row = row0 + dr;
        if (row >= m_total) {
            break;
        }
        float v = x[row * n + idx];
        if (mode == 0 && sign_bit) {
            v = -v;
        }

        for (int len = 1; len < 32; len <<= 1) {
            const float other = ggml_cuda_shfl_xor(v, len, 32);
            v = (tid & len) ? (other - v) : (v + other);
        }
        smem[tid] = v;
        __syncthreads();

        if ((tid & 32) == 0) {
            const float u = smem[tid];
            const float w = smem[tid + 32];
            smem[tid]      = u + w;
            smem[tid + 32] = u - w;
        }
        __syncthreads();

        const float u64 = smem[tid & 63];
        const float w64 = smem[(tid & 63) + 64];
        float out = ((tid & 64) ? (u64 - w64) : (u64 + w64)) * inv_sqrt_128;
        if (mode == 1 && sign_bit) {
            out = -out;
        }
        dst[row * n + idx] = out;
        if (dr < 3) {
            __syncthreads();
        }
    }
}

void ggml_cuda_op_fitq_hadamard(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x     = dst->src[0];
    const ggml_tensor * signs = dst->src[1];

    const int32_t block_size = ggml_get_op_params_i32(dst, 0);
    const int32_t mode       = ggml_get_op_params_i32(dst, 1);

    const int64_t n = x->ne[0];
    const int64_t m = ggml_nrows(x);
    const float inv_sqrt_b = 1.0f / sqrtf((float) block_size);

    if (block_size == 128) {
        dim3 grid((uint32_t)(n / 128), (uint32_t)((m + 3) / 4), 1);
        fitq_hadamard_128_kernel<<<grid, 128, 0, ctx.stream()>>>(
            (const float *) x->data,
            (const uint32_t *) signs->data,
            (float *) dst->data,
            n, m, mode, inv_sqrt_b);
        return;
    }

    dim3 grid((uint32_t)(n / block_size), (uint32_t) m, 1);
    dim3 block((uint32_t) block_size, 1, 1);
    const size_t smem = (size_t) block_size * sizeof(float);
    fitq_hadamard_kernel<<<grid, block, smem, ctx.stream()>>>(
        (const float *) x->data,
        (const uint32_t *) signs->data,
        (float *) dst->data,
        n, block_size, mode, inv_sqrt_b);
}

static __global__ void fitq_quantize_a8_block128_kernel(
        const float * x,
        int8_t      * a8,
        float       * scales,
        float       * sum_scaled_a,
        int64_t       K) {
    __shared__ float s_x[128];
    __shared__ float s_max[128];
    __shared__ int32_t s_sum[128];

    const int64_t b  = (int64_t) blockIdx.x;
    const int64_t nb = (int64_t) gridDim.x;
    const int64_t m  = (int64_t) blockIdx.y;
    const int tid = threadIdx.x;

    const float v = x[m * K + b * 128 + tid];
    s_x[tid]   = v;
    s_max[tid] = fabsf(v);
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads();
    }

    const float amax  = fmaxf(s_max[0], 1e-8f);
    const float s_inv = 127.0f / amax;
    const float scale = amax / 127.0f;

    int q = (int) rintf(s_x[tid] * s_inv);
    q = max(-127, min(127, q));
    a8[m * K + b * 128 + tid] = (int8_t) q;
    s_sum[tid] = q;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        scales[m * nb + b] = scale;
        atomicAdd(&sum_scaled_a[m], scale * (float) s_sum[0]);
    }
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int BM, int OT_PER_BLOCK>
static __global__ void fitq_mul_mat_v4_kernel(
        const uint32_t * streams,
        const float    * s_row,
        const int8_t   * a8,
        const float    * scales,
        const float    * sum_scaled_a,
        float          * dst,
        int64_t          ntN,
        int64_t          ntK,
        int64_t          N,
        int64_t          K,
        int64_t          M,
        float            centre,
        float            unit) {
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    constexpr int B  = 64 * KS_C;
    constexpr int WC = (B + 31) / 32;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);

    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    __shared__ uint4    w_s4[8][12];
    uint32_t (*w_s)[48] = reinterpret_cast<uint32_t (*)[48]>(w_s4);

    const int64_t ot0 = (int64_t) blockIdx.x * OT_PER_BLOCK;
    const int64_t m0  = (int64_t) blockIdx.y * BM;
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31; // 0..31

    const int t0   = lane;          // 0..31
    const int t1   = lane + 32;     // 32..63
    const int row0 = lane >> 2;     // 0..7
    const int row1 = row0 + 8;      // 8..15
    const int col  = (lane & 3) * 4;

    int start_bit0 = (t0 + 1) * KS_C - L_BITS;
    if (start_bit0 < 0) start_bit0 += B;
    const bool wraps0 = (start_bit0 + L_BITS > B);
    const int wi0     = start_bit0 >> 5;
    const int n_hi0   = wraps0 ? (B - start_bit0) : L_BITS;
    const int n_lo0   = L_BITS - n_hi0;
    const int rshift0 = 64 - (start_bit0 & 31) - n_hi0;
    const uint32_t hi_mask0 = (n_hi0 == 32) ? 0xFFFFFFFFu : ((1u << n_hi0) - 1u);

    int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    if (start_bit1 < 0) start_bit1 += B;
    const bool wraps1 = (start_bit1 + L_BITS > B);
    const int wi1     = start_bit1 >> 5;
    const int n_hi1   = wraps1 ? (B - start_bit1) : L_BITS;
    const int n_lo1   = L_BITS - n_hi1;
    const int rshift1 = 64 - (start_bit1 & 31) - n_hi1;
    const uint32_t hi_mask1 = (n_hi1 == 32) ? 0xFFFFFFFFu : ((1u << n_hi1) - 1u);

    const int ph = lane & 3;
    const uint32_t k0 = K0[ph];
    const uint32_t k1 = K1[ph];

    const int64_t nb = ntK / 8;

    auto decode_step = [&](const uint32_t * w_tile, int t, int wi, int rshift, uint32_t hi_mask, int n_lo) -> uint32_t {
        const uint64_t hi = (uint64_t) w_tile[wi];
        const uint64_t lo = (wi + 1 < WC) ? (uint64_t) w_tile[wi + 1] : 0ull;
        uint32_t st = (uint32_t)(((hi << 32) | lo) >> rshift) & hi_mask;
        if (n_lo > 0) {
            st = (st << n_lo) | (w_tile[0] >> (32 - n_lo));
        }

        const uint32_t A = st * k0;
        uint32_t cw = 0u;
        if constexpr (MODE_ID == 1) {
            cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (MODE_ID == 2) {
            const uint32_t Bw = st * k1;
            cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
        } else {
            const uint32_t Bw = st * k1;
            cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
        }

        uint32_t fw_t = 0u;
        if constexpr (F_BITS > 0) {
            fw_t = fitq_extract_fine_step(w_tile + WC, F_BITS, t);
        }

        uint32_t q_packed = (uint32_t) SC * cw + (uint32_t) DELTA * fw_t;
        if constexpr (SIGNED_SHIFT) {
            q_packed ^= 0x80808080u;
        }
        return q_packed;
    };

    float acc0[OT_PER_BLOCK][BM];
    float acc1[OT_PER_BLOCK][BM];
    for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
        for (int b = 0; b < BM; ++b) {
            acc0[oi][b] = 0.0f;
            acc1[oi][b] = 0.0f;
        }
    }

    for (int64_t b_k = 0; b_k < nb; ++b_k) {
        const int64_t it = b_k * 8 + warp_id;
        uint32_t q0[OT_PER_BLOCK];
        uint32_t q1[OT_PER_BLOCK];

        for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
            const uint32_t * tile_w = streams + (it * ntN + ot0 + oi) * W_WORDS;
            if constexpr (W_WORDS % 4 == 0) {
                if (lane < W_WORDS / 4) {
                    w_s4[warp_id][lane] = ((const uint4 *) tile_w)[lane];
                }
            } else {
                if (lane < W_WORDS) {
                    w_s[warp_id][lane] = tile_w[lane];
                }
                if (W_WORDS > 32 && lane + 32 < W_WORDS) {
                    w_s[warp_id][lane + 32] = tile_w[lane + 32];
                }
            }
            __syncwarp();
            q0[oi] = decode_step(w_s[warp_id], t0, wi0, rshift0, hi_mask0, n_lo0);
            q1[oi] = decode_step(w_s[warp_id], t1, wi1, rshift1, hi_mask1, n_lo1);
            __syncwarp();
        }

        const int64_t k_off = it * 16 + col;
        for (int b = 0; b < BM; ++b) {
            if (m0 + b < M) {
                const int32_t a_packed = *(const int32_t *)(a8 + (m0 + b) * K + k_off);
                const float sc = scales[(m0 + b) * nb + b_k];
                for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
                    const int32_t d0 = ggml_cuda_dp4a((int32_t) q0[oi], a_packed, 0);
                    const int32_t d1 = ggml_cuda_dp4a((int32_t) q1[oi], a_packed, 0);
                    acc0[oi][b] += sc * (float) d0;
                    acc1[oi][b] += sc * (float) d1;
                }
            }
        }
    }

    __shared__ float red[16][8];
    for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
        const int64_t ot = ot0 + oi;
        for (int b = 0; b < BM; ++b) {
            if (m0 + b < M) {
                float v0 = acc0[oi][b];
                float v1 = acc1[oi][b];
                v0 += ggml_cuda_shfl_xor(v0, 1);
                v0 += ggml_cuda_shfl_xor(v0, 2);
                v1 += ggml_cuda_shfl_xor(v1, 1);
                v1 += ggml_cuda_shfl_xor(v1, 2);
                if ((lane & 3) == 0) {
                    red[row0][warp_id] = v0;
                    red[row1][warp_id] = v1;
                }
                __syncthreads();
                if (threadIdx.x < 16) {
                    const int r = threadIdx.x;
                    float sum = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        sum += red[r][i];
                    }
                    const int64_t out_row = ot * 16 + r;
                    dst[(m0 + b) * N + out_row] = (sum - centre_adj * sum_scaled_a[m0 + b]) * unit * s_row[out_row];
                }
                __syncthreads();
            }
        }
    }
}

template <int BLOCK_SIZE>
static __global__ void fitq_quantize_a8_token_kernel(
        const float * __restrict__ x,
        int8_t      * __restrict__ a8,
        float       * __restrict__ scale_x,
        int32_t     * __restrict__ sum_a,
        int64_t       K) {
    constexpr int N_WARPS = BLOCK_SIZE / 32;
    __shared__ float s_max[N_WARPS];
    __shared__ int32_t s_sum[N_WARPS];

    const int64_t m   = (int64_t) blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const float * xr  = x + m * K;
    int8_t      * ar  = a8 + m * K;

    const float4 * xr4 = (const float4 *) xr;
    char4        * ar4 = (char4 *) ar;
    const int64_t K4   = K >> 2;

    float local_max = 0.0f;
    for (int64_t i = tid; i < K4; i += BLOCK_SIZE) {
        const float4 v = xr4[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, ggml_cuda_shfl_xor(local_max, offset));
    }
    if (lane == 0) {
        s_max[warp_id] = local_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < N_WARPS) ? s_max[lane] : 0.0f;
        for (int offset = N_WARPS / 2; offset > 0; offset >>= 1) {
            v = fmaxf(v, ggml_cuda_shfl_xor(v, offset));
        }
        if (lane == 0) {
            s_max[0] = v;
        }
    }
    __syncthreads();

    const float amax  = fmaxf(s_max[0], 1e-8f);
    const float s_inv = 127.0f / amax;
    const float scale = amax / 127.0f;

    int32_t local_sum = 0;
    for (int64_t i = tid; i < K4; i += BLOCK_SIZE) {
        const float4 v = xr4[i];
        const int qx = max(-127, min(127, (int) rintf(v.x * s_inv)));
        const int qy = max(-127, min(127, (int) rintf(v.y * s_inv)));
        const int qz = max(-127, min(127, (int) rintf(v.z * s_inv)));
        const int qw = max(-127, min(127, (int) rintf(v.w * s_inv)));
        ar4[i] = make_char4((int8_t) qx, (int8_t) qy, (int8_t) qz, (int8_t) qw);
        local_sum += qx + qy + qz + qw;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += ggml_cuda_shfl_xor(local_sum, offset);
    }
    if (lane == 0) {
        s_sum[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        int32_t s = (lane < N_WARPS) ? s_sum[lane] : 0;
        for (int offset = N_WARPS / 2; offset > 0; offset >>= 1) {
            s += ggml_cuda_shfl_xor(s, offset);
        }
        if (lane == 0) {
            scale_x[m] = scale;
            sum_a[m]   = s;
        }
    }
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS>
static __global__ void fitq_dequant_i8_v4_kernel(
        const uint32_t * __restrict__ streams,
        int8_t         * __restrict__ w_i8,
        int64_t          ntN,
        int64_t          /*ntK*/,
        int64_t          ot_start,
        int64_t          cur_ntN,
        int64_t          K) {
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    constexpr int B  = 64 * KS_C;
    constexpr int WC = B / 32;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);

    __shared__ uint4    w_s4[8][12];
    __shared__ uint32_t out_s[16][32];
    uint32_t (*w_s)[48] = reinterpret_cast<uint32_t (*)[48]>(w_s4);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int64_t it  = (int64_t) blockIdx.y * 8 + warp_id;

    const int t0   = lane;
    const int t1   = lane + 32;
    const int row0 = lane >> 2;
    const int ph   = lane & 3;
    const uint32_t k0 = K0[ph];
    const uint32_t k1 = K1[ph];
    const int scol = warp_id * 4 + ph;

    int start_bit0 = (t0 + 1) * KS_C - L_BITS;
    if (start_bit0 < 0) start_bit0 += B;
    const int wi0      = start_bit0 >> 5;
    const int wi0_next = (wi0 + 1 < WC) ? (wi0 + 1) : 0;
    const int sh0      = start_bit0 & 31;

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int sh1        = start_bit1 & 31;

    auto decode_to_smem = [&](int t, int row, int wi, int wi_next, int sh) {
        const uint32_t hi32 = w_s[warp_id][wi];
        const uint32_t lo32 = w_s[warp_id][wi_next];
        const uint32_t u32  = (sh == 0) ? hi32 : ((hi32 << sh) | (lo32 >> (32 - sh)));
        const uint32_t st   = (L_BITS == 32) ? u32 : (u32 >> (32 - L_BITS));

        const uint32_t A = st * k0;
        uint32_t cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if constexpr (MODE_ID == 2) {
            const uint32_t Bw = st * k1;
            cw += (Bw & 0x0F0F0F0Fu);
        } else if constexpr (MODE_ID == 3) {
            const uint32_t Bw = st * k1;
            cw += (Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu);
        }

        uint32_t fw_t = 0u;
        if constexpr (F_BITS > 0) {
            fw_t = fitq_extract_fine_step(w_s[warp_id] + WC, F_BITS, t);
        }

        uint32_t q_packed = (uint32_t) SC * cw + (uint32_t) DELTA * fw_t;
        if constexpr (SIGNED_SHIFT) {
            q_packed ^= 0x80808080u;
        }
        out_s[row][scol] = q_packed;
    };

    const int64_t k_base = (int64_t) blockIdx.y * 128;

    for (int oi = 0; oi < 4; ++oi) {
        const int64_t ot_local = (int64_t) blockIdx.x * 4 + oi;
        if (ot_local >= cur_ntN) {
            break;
        }
        const int64_t ot = ot_start + ot_local;
        const uint32_t * tile_w = streams + (it * ntN + ot) * W_WORDS;
        if constexpr (W_WORDS % 4 == 0) {
            if (lane < W_WORDS / 4) {
                w_s4[warp_id][lane] = ((const uint4 *) tile_w)[lane];
            }
        } else {
            if (lane < W_WORDS) {
                w_s[warp_id][lane] = tile_w[lane];
            }
            if (W_WORDS > 32 && lane + 32 < W_WORDS) {
                w_s[warp_id][lane + 32] = tile_w[lane + 32];
            }
        }
        __syncwarp();

        decode_to_smem(t0, row0,     wi0, wi0_next, sh0);
        decode_to_smem(t1, row0 + 8, wi1, wi1_next, sh1);
        __syncthreads();

        // 128 contiguous bytes written per warp per row
        const int64_t r0 = ot_local * 16 + warp_id;
        ((uint32_t *)(w_i8 + r0       * K + k_base))[lane] = out_s[warp_id][lane];
        ((uint32_t *)(w_i8 + (r0 + 8) * K + k_base))[lane] = out_s[warp_id + 8][lane];
        if (oi < 3) {
            __syncthreads();
        }
    }
}

static __global__ void fitq_i32_epilogue_kernel(
        const int32_t * __restrict__ acc_i32,
        const float   * __restrict__ s_row,
        const float   * __restrict__ scale_x,
        const int32_t * __restrict__ sum_a,
        float         * __restrict__ dst,
        int64_t         N,
        int64_t         M,
        int64_t         ot_start,
        int64_t         cur_N,
        float           centre_adj,
        float           unit) {
    const int64_t r4 = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t m0 = (int64_t) blockIdx.y * 4;
    const int64_t cur_N4 = cur_N >> 2;
    if (r4 >= cur_N4) {
        return;
    }
    const float4 s4 = ((const float4 *)(s_row + ot_start * 16))[r4];
    for (int dm = 0; dm < 4; ++dm) {
        const int64_t m = m0 + dm;
        if (m >= M) {
            break;
        }
        const int4 a4 = ((const int4 *)(acc_i32 + m * cur_N))[r4];
        const float c_sub = centre_adj * (float) sum_a[m];
        const float sc_u  = scale_x[m] * unit;
        float4 out4;
        out4.x = ((float) a4.x - c_sub) * sc_u * s4.x;
        out4.y = ((float) a4.y - c_sub) * sc_u * s4.y;
        out4.z = ((float) a4.z - c_sub) * sc_u * s4.z;
        out4.w = ((float) a4.w - c_sub) * sc_u * s4.w;
        ((float4 *)(dst + m * N + ot_start * 16))[r4] = out4;
    }
}

static __global__ void fitq_i32_epilogue_had128_kernel(
        const int32_t  * __restrict__ acc_i32,
        const float    * __restrict__ s_row,
        const float    * __restrict__ scale_x,
        const int32_t  * __restrict__ sum_a,
        const uint32_t * __restrict__ out_signs,
        float          * __restrict__ dst,
        int64_t          N,
        int64_t          M,
        int64_t          ot_start,
        int64_t          cur_N,
        float            centre_adj,
        float            unit,
        float            inv_sqrt_128) {
    __shared__ float smem[128];

    const int tid = threadIdx.x;
    const int64_t local_col = (int64_t) blockIdx.x * 128 + tid;
    const int64_t g_col     = ot_start * 16 + local_col;
    const int64_t m0        = (int64_t) blockIdx.y * 4;

    const float sr = s_row[g_col];
    const bool sign_bit = ((out_signs[g_col >> 5] >> (g_col & 31)) & 1u) != 0u;

    for (int dm = 0; dm < 4; ++dm) {
        const int64_t m = m0 + dm;
        if (m >= M) {
            break;
        }
        const float c_sub = centre_adj * (float) sum_a[m];
        const float sc_u  = scale_x[m] * unit * inv_sqrt_128;
        float v = ((float) acc_i32[m * cur_N + local_col] - c_sub) * sc_u * sr;

        for (int len = 1; len < 32; len <<= 1) {
            const float other = ggml_cuda_shfl_xor(v, len, 32);
            v = (tid & len) ? (other - v) : (v + other);
        }
        smem[tid] = v;
        __syncthreads();

        if ((tid & 32) == 0) {
            const float u = smem[tid];
            const float w = smem[tid + 32];
            smem[tid]      = u + w;
            smem[tid + 32] = u - w;
        }
        __syncthreads();

        const float u64 = smem[tid & 63];
        const float w64 = smem[(tid & 63) + 64];
        float out = (tid & 64) ? (u64 - w64) : (u64 + w64);
        if (sign_bit) {
            out = -out;
        }
        dst[m * N + g_col] = out;
        if (dm < 3) {
            __syncthreads();
        }
    }
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int BM, int NWARPS, bool FUSE_HAD128>
static __global__ void __launch_bounds__(32 * NWARPS, 2) fitq_mul_mat_v4_mma_kernel(
        const uint32_t * __restrict__ streams,
        const float    * __restrict__ s_row,
        const int8_t   * __restrict__ a8,
        const float    * __restrict__ scale_x,
        const int32_t  * __restrict__ sum_a,
        const uint32_t * __restrict__ out_signs,
        float          * __restrict__ dst,
        int64_t          ntN,
        int64_t          ntK,
        int64_t          N,
        int64_t          K,
        int64_t          M,
        float            centre,
        float            unit,
        float            inv_sqrt_128) {
#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    using namespace ggml_cuda_mma;

#if defined(AMD_WMMA_AVAILABLE)
    constexpr data_layout input_layout = get_input_data_layout();
    typedef tile<16,  8, int, input_layout>        tile_A;
    typedef tile<16,  8, int, input_layout>        tile_B;
    typedef tile<16, 16, int, DATA_LAYOUT_J_MAJOR> tile_C;
#else
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;
#endif
    constexpr int WM_COUNT  = NWARPS / 4;          // 2 for 8 warps (BM=64), 4 for 16 warps (BM=128)
    constexpr int WARP_M    = BM / WM_COUNT;       // always 32 tokens per warp!
    constexpr int NB_TILES  = WARP_M / tile_C::J;  // always 2 on AMD, 4 on NVIDIA (32 acc regs!)
    constexpr int WS_STRIDE = 8;                   // BK=32 -> 8 ints (swizzled, 16 KB double-buffered)
    constexpr int AS_STRIDE = 8;

    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    constexpr int B  = 64 * KS_C;
    constexpr int WC = B / 32;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    __shared__ union {
        struct {
            int ws[2][128][WS_STRIDE];
            int as[2][BM][AS_STRIDE];
        } mm;
        float epi[16][129];
    } smem;

    const int lane     = threadIdx.x; // 0..31
    const int warp_id  = threadIdx.y; // 0..NWARPS-1
    const int tid_flat = warp_id * 32 + lane;
    const int wn       = warp_id / WM_COUNT; // 0..3 (32 rows of N per warp)
    const int wm       = warp_id % WM_COUNT; // 0..WM_COUNT-1 (32 tokens of M per warp)

    const int64_t ot0 = (int64_t) blockIdx.x * 8;
    const int64_t n0  = ot0 * 16;
    const int64_t m0  = (int64_t) blockIdx.y * BM;

    const int t0   = lane;
    const int t1   = lane + 32;
    const int row0 = lane >> 2;
    const int ph   = lane & 3;
    const uint32_t k0_c = K0[ph];
    const uint32_t k1_c = K1[ph];

    int start_bit0 = (t0 + 1) * KS_C - L_BITS;
    if (start_bit0 < 0) start_bit0 += B;
    const int wi0      = start_bit0 >> 5;
    const int wi0_next = (wi0 + 1 < WC) ? (wi0 + 1) : 0;
    const int sh0      = start_bit0 & 31;

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int sh1        = start_bit1 & 31;

    auto decode_step = [&](auto is_t1_tag, uint32_t w_lo, uint32_t w_hi, int t, int wi, int wi_next, int sh) -> int {
        constexpr bool IS_T1 = decltype(is_t1_tag)::value;
        const uint32_t hi32 = ggml_cuda_shfl(w_lo, wi, 32);
        const uint32_t lo32 = ggml_cuda_shfl(w_lo, wi_next, 32);
        const uint32_t u32  = (sh == 0) ? hi32 : ((hi32 << sh) | (lo32 >> (32 - sh)));
        const uint32_t st   = (L_BITS == 32) ? u32 : (u32 >> (32 - L_BITS));

        const uint32_t A = st * k0_c;
        uint32_t cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if constexpr (MODE_ID == 2) {
            const uint32_t Bw = st * k1_c;
            cw += (Bw & 0x0F0F0F0Fu);
        } else if constexpr (MODE_ID == 3) {
            const uint32_t Bw = st * k1_c;
            cw += (Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu);
        }

        auto shfl_w = [&](int idx) -> uint32_t {
            if constexpr (W_WORDS <= 32) {
                return ggml_cuda_shfl(w_lo, idx, 32);
            } else {
                const uint32_t a = ggml_cuda_shfl(w_lo, idx & 31, 32);
                const uint32_t b = ggml_cuda_shfl(w_hi, idx & 31, 32);
                return (idx < 32) ? a : b;
            }
        };

        uint32_t fw_t = 0u;
        if constexpr (F_BITS == 1) {
            fw_t = (shfl_w(WC + (t >> 3)) >> (t & 7)) & 0x01010101u;
        } else if constexpr (F_BITS == 2) {
            if constexpr (!IS_T1 && WC + 7 < 32) {
                fw_t = (ggml_cuda_shfl(w_lo, WC + (t >> 2), 32) >> (2 * (t & 3))) & 0x03030303u;
            } else {
                fw_t = (shfl_w(WC + (t >> 2)) >> (2 * (t & 3))) & 0x03030303u;
            }
        } else if constexpr (F_BITS == 3) {
            const int g = t >> 3;
            const int s = t & 7;
            const uint32_t u0 = shfl_w(WC + 3 * g + 0);
            const uint32_t u1 = shfl_w(WC + 3 * g + 1);
            const uint32_t u2 = shfl_w(WC + 3 * g + 2);
            switch (s) {
                case 0: fw_t = u0 & 0x07070707u; break;
                case 1: fw_t = (u0 >> 3) & 0x07070707u; break;
                case 2: fw_t = u1 & 0x07070707u; break;
                case 3: fw_t = (u1 >> 3) & 0x07070707u; break;
                case 4: fw_t = u2 & 0x07070707u; break;
                case 5: fw_t = (u2 >> 3) & 0x07070707u; break;
                case 6: fw_t = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u); break;
                default: fw_t = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u); break;
            }
        } else if constexpr (F_BITS == 4) {
            if constexpr (WC == 16 && !IS_T1) {
                fw_t = (ggml_cuda_shfl(w_lo, 16 + (t >> 1), 32) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            } else if constexpr (WC == 16 && IS_T1) {
                fw_t = (ggml_cuda_shfl(w_hi, (t >> 1) - 16, 32) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            } else {
                fw_t = (shfl_w(WC + (t >> 1)) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            }
        }

        uint32_t q_packed = (uint32_t) SC * cw + (uint32_t) DELTA * fw_t;
        if constexpr (SIGNED_SHIFT) {
            q_packed ^= 0x80808080u;
        }
        return (int) q_packed;
    };

    tile_C C[2][NB_TILES];

    // 16 warps (512 threads): 1 FITQ tile per warp, 1 uint2 (8B) activation load per thread
    //  8 warps (256 threads): 2 FITQ tiles per warp, 1 uint2 (8B) activation load per thread
    constexpr int W_ITERS = 16 / NWARPS; // 1 for 16 warps, 2 for 8 warps
    const int w_ot     = (NWARPS == 16) ? (warp_id >> 1) : warp_id;
    const int w_it0    = (NWARPS == 16) ? (warp_id & 1)  : 0;
    const int w_r0     = w_ot * 16 + row0;
    const int w_r1     = w_r0 + 8;
    const int w_swz0   = ((w_r0 >> 2) & 1) << 2;
    const int w_swz1   = ((w_r1 >> 2) & 1) << 2;

    const int a_ar     = tid_flat >> 2; // 0..BM-1 (64 for 8 warps, 128 for 16 warps)
    const int a_col8   = tid_flat & 3;  // 0..3 (uint2 index within 32B row)
    const int a_col8_s = a_col8 ^ (((a_ar >> 2) & 1) << 1);
    const int64_t a_row = m0 + a_ar;
    const bool a_valid  = (a_row < M);

    const uint32_t * tile_w = streams + (w_it0 * ntN + ot0 + w_ot) * W_WORDS;
    const int64_t tile_it_stride = ntN * W_WORDS;

    // Prologue: load and decode first K-tile (it0 = 0) into smem buffer 0
    #pragma unroll
    for (int it_l = 0; it_l < W_ITERS; ++it_l) {
        const uint32_t * tw = tile_w + it_l * tile_it_stride;
        const uint32_t w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
        const uint32_t w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
        const int c_col = (w_it0 + it_l) * 4 + ph;
        smem.mm.ws[0][w_r0][c_col ^ w_swz0] = decode_step(std::false_type{}, w_lo, w_hi, t0, wi0, wi0_next, sh0);
        smem.mm.ws[0][w_r1][c_col ^ w_swz1] = decode_step(std::true_type{},  w_lo, w_hi, t1, wi1, wi1_next, sh1);
    }
    {
        uint2 v2 = make_uint2(0u, 0u);
        if (a_valid) {
            v2 = ((const uint2 *)(a8 + a_row * K))[a_col8];
        }
        ((uint2 *)(&smem.mm.as[0][a_ar][0]))[a_col8_s] = v2;
    }
    __syncthreads();

    int buf = 0;
    for (int64_t it0 = 0; it0 < ntK; it0 += 2) {
        const int64_t it_nxt = it0 + 2;
        const bool has_nxt = (it_nxt < ntK);
        const int next_buf = buf ^ 1;

        // Issue non-blocking global loads for next K-tile into registers before MMA
        uint32_t w_lo_nxt[W_ITERS];
        uint32_t w_hi_nxt[W_ITERS];
        uint2    a_nxt = make_uint2(0u, 0u);
        if (has_nxt) {
            #pragma unroll
            for (int it_l = 0; it_l < W_ITERS; ++it_l) {
                const uint32_t * tw = tile_w + (it_nxt + it_l) * tile_it_stride;
                w_lo_nxt[it_l] = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
                w_hi_nxt[it_l] = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
            }
            if (a_valid) {
                a_nxt = ((const uint2 *)(a8 + a_row * K + it_nxt * 16))[a_col8];
            }
        }

        // Execute MMA on current smem buffer while next global loads are in flight
        tile_A A[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            load_ldmatrix_swizzled<WS_STRIDE>(A[i], &smem.mm.ws[buf][0][0], (wn * 32 + i * 16) * WS_STRIDE);
        }
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            tile_B Bt;
            load_ldmatrix_swizzled<AS_STRIDE>(Bt, &smem.mm.as[buf][0][0], (wm * WARP_M + j * tile_C::J) * AS_STRIDE);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                mma(C[i][j], A[i], Bt);
            }
        }

        // Decode next FITQ tiles and commit next activation tile to smem[next_buf]
        if (has_nxt) {
            #pragma unroll
            for (int it_l = 0; it_l < W_ITERS; ++it_l) {
                const int c_col = (w_it0 + it_l) * 4 + ph;
                smem.mm.ws[next_buf][w_r0][c_col ^ w_swz0] = decode_step(std::false_type{}, w_lo_nxt[it_l], w_hi_nxt[it_l], t0, wi0, wi0_next, sh0);
                smem.mm.ws[next_buf][w_r1][c_col ^ w_swz1] = decode_step(std::true_type{},  w_lo_nxt[it_l], w_hi_nxt[it_l], t1, wi1, wi1_next, sh1);
            }
            ((uint2 *)(&smem.mm.as[next_buf][a_ar][0]))[a_col8_s] = a_nxt;
        }
        __syncthreads();
        buf = next_buf;
    }

    constexpr int N_GRPS = (32 * NWARPS) / 128; // 2 for 8 warps, 4 for 16 warps
    const int grp  = tid_flat >> 7; // 0..N_GRPS-1
    const int t128 = tid_flat & 127;
    const float u_scale = FUSE_HAD128 ? (unit * inv_sqrt_128) : unit;
    const float sr_t128 = s_row[n0 + t128] * u_scale;
    const bool sign_bit = FUSE_HAD128 ? (((out_signs[(n0 + t128) >> 5] >> ((n0 + t128) & 31)) & 1u) != 0u) : false;

    for (int mc = 0; mc < BM; mc += 16) {
        if (m0 + mc >= M) {
            break;
        }
        if (wm == (mc / WARP_M)) {
            const int mc_local = mc % WARP_M;
            #pragma unroll
            for (int j = 0; j < NB_TILES; ++j) {
                const int j_base = j * tile_C::J;
                if (j_base + tile_C::J <= mc_local || j_base >= mc_local + 16) {
                    continue;
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const int dm_w = j_base + tile_C::get_j(l);
                        if (dm_w >= mc_local && dm_w < mc_local + 16) {
                            const int dr = dm_w - mc_local;
                            if (m0 + mc + dr < M) {
                                const int r = wn * 32 + i * 16 + tile_C::get_i(l);
                                smem.epi[dr][r] = (float) C[i][j].x[l];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (FUSE_HAD128) {
            for (int dr = grp; dr < 16; dr += N_GRPS) {
                const int64_t m = m0 + mc + dr;
                if (m < M) {
                    const float c_sub = centre_adj * (float) sum_a[m];
                    float v = (smem.epi[dr][t128] - c_sub) * scale_x[m] * sr_t128;
                    for (int len = 1; len < 32; len <<= 1) {
                        const float other = ggml_cuda_shfl_xor(v, len, 32);
                        v = (t128 & len) ? (other - v) : (v + other);
                    }
                    smem.epi[dr][t128] = v;
                }
                __syncthreads();

                if (m < M && (t128 & 32) == 0) {
                    const float u = smem.epi[dr][t128];
                    const float w = smem.epi[dr][t128 + 32];
                    smem.epi[dr][t128]      = u + w;
                    smem.epi[dr][t128 + 32] = u - w;
                }
                __syncthreads();

                if (m < M) {
                    const float u64 = smem.epi[dr][t128 & 63];
                    const float w64 = smem.epi[dr][(t128 & 63) + 64];
                    float out = (t128 & 64) ? (u64 - w64) : (u64 + w64);
                    if (sign_bit) {
                        out = -out;
                    }
                    dst[m * N + n0 + t128] = out;
                }
                __syncthreads();
            }
        } else {
            for (int dr = grp; dr < 16; dr += N_GRPS) {
                const int64_t m = m0 + mc + dr;
                if (m < M) {
                    const float c_sub = centre_adj * (float) sum_a[m];
                    dst[m * N + n0 + t128] = (smem.epi[dr][t128] - c_sub) * scale_x[m] * sr_t128;
                }
            }
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(streams, s_row, a8, scale_x, sum_a, out_signs, dst, ntN, ntK, N, K, M, centre, unit, inv_sqrt_128);
    NO_DEVICE_CODE;
#endif
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int OT_PER_BLOCK, bool FUSE_HAD128>
static __global__ void fitq_mul_mat_v4_m1_kernel(
        const uint32_t * __restrict__ streams,
        const float    * __restrict__ s_row,
        const int8_t   * __restrict__ a8,
        const float    * __restrict__ scale_x,
        const int32_t  * __restrict__ sum_a,
        const uint32_t * __restrict__ out_signs,
        float          * __restrict__ dst,
        int64_t          ntN,
        int64_t          ntK,
        float            centre,
        float            unit,
        float            inv_sqrt_128) {
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    constexpr int B  = 64 * KS_C;
    constexpr int WC = B / 32;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);

    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    const int64_t ot0 = (int64_t) blockIdx.x * OT_PER_BLOCK;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    const int t0   = lane;
    const int t1   = lane + 32;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int col  = (lane & 3) * 4;

    int start_bit0 = (t0 + 1) * KS_C - L_BITS;
    if (start_bit0 < 0) start_bit0 += B;
    const int wi0      = start_bit0 >> 5;
    const int wi0_next = (wi0 + 1 < WC) ? (wi0 + 1) : 0;
    const int sh0      = start_bit0 & 31;

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int sh1        = start_bit1 & 31;

    const int ph = lane & 3;
    const uint32_t k0 = K0[ph];
    const uint32_t k1 = K1[ph];

    auto decode_step = [&](auto is_t1_tag, uint32_t w_lo, uint32_t w_hi, int t, int wi, int wi_next, int sh) -> uint32_t {
        constexpr bool IS_T1 = decltype(is_t1_tag)::value;
        const uint32_t hi32 = ggml_cuda_shfl(w_lo, wi, 32);
        const uint32_t lo32 = ggml_cuda_shfl(w_lo, wi_next, 32);
        const uint32_t u32  = (sh == 0) ? hi32 : ((hi32 << sh) | (lo32 >> (32 - sh)));
        const uint32_t st   = (L_BITS == 32) ? u32 : (u32 >> (32 - L_BITS));

        const uint32_t A = st * k0;
        uint32_t cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if constexpr (MODE_ID == 2) {
            const uint32_t Bw = st * k1;
            cw += (Bw & 0x0F0F0F0Fu);
        } else if constexpr (MODE_ID == 3) {
            const uint32_t Bw = st * k1;
            cw += (Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu);
        }

        auto shfl_w = [&](int idx) -> uint32_t {
            if constexpr (W_WORDS <= 32) {
                return ggml_cuda_shfl(w_lo, idx, 32);
            } else {
                const uint32_t a = ggml_cuda_shfl(w_lo, idx & 31, 32);
                const uint32_t b = ggml_cuda_shfl(w_hi, idx & 31, 32);
                return (idx < 32) ? a : b;
            }
        };

        uint32_t fw_t = 0u;
        if constexpr (F_BITS == 1) {
            fw_t = (shfl_w(WC + (t >> 3)) >> (t & 7)) & 0x01010101u;
        } else if constexpr (F_BITS == 2) {
            if constexpr (!IS_T1 && WC + 7 < 32) {
                fw_t = (ggml_cuda_shfl(w_lo, WC + (t >> 2), 32) >> (2 * (t & 3))) & 0x03030303u;
            } else {
                fw_t = (shfl_w(WC + (t >> 2)) >> (2 * (t & 3))) & 0x03030303u;
            }
        } else if constexpr (F_BITS == 3) {
            const int g = t >> 3;
            const int s = t & 7;
            const uint32_t u0 = shfl_w(WC + 3 * g + 0);
            const uint32_t u1 = shfl_w(WC + 3 * g + 1);
            const uint32_t u2 = shfl_w(WC + 3 * g + 2);
            switch (s) {
                case 0: fw_t = u0 & 0x07070707u; break;
                case 1: fw_t = (u0 >> 3) & 0x07070707u; break;
                case 2: fw_t = u1 & 0x07070707u; break;
                case 3: fw_t = (u1 >> 3) & 0x07070707u; break;
                case 4: fw_t = u2 & 0x07070707u; break;
                case 5: fw_t = (u2 >> 3) & 0x07070707u; break;
                case 6: fw_t = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u); break;
                default: fw_t = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u); break;
            }
        } else if constexpr (F_BITS == 4) {
            if constexpr (WC == 16 && !IS_T1) {
                fw_t = (ggml_cuda_shfl(w_lo, 16 + (t >> 1), 32) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            } else if constexpr (WC == 16 && IS_T1) {
                fw_t = (ggml_cuda_shfl(w_hi, (t >> 1) - 16, 32) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            } else {
                fw_t = (shfl_w(WC + (t >> 1)) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
            }
        }

        uint32_t q_packed = (uint32_t) SC * cw + (uint32_t) DELTA * fw_t;
        if constexpr (SIGNED_SHIFT) {
            q_packed ^= 0x80808080u;
        }
        return q_packed;
    };

    int32_t acc0[OT_PER_BLOCK];
    int32_t acc1[OT_PER_BLOCK];
    #pragma unroll
    for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
        acc0[oi] = 0;
        acc1[oi] = 0;
    }

    const uint32_t * tile_w = streams + ((int64_t) warp_id * ntN + ot0) * W_WORDS;
    const int64_t tile_stride = (int64_t) 32 * ntN * W_WORDS;
    const int8_t * a8_p = a8 + (int64_t) warp_id * 16 + col;

    for (int64_t it = warp_id; it < ntK; it += 32, tile_w += tile_stride, a8_p += 32 * 16) {
        const int32_t a_packed = *(const int32_t *) a8_p;
        #pragma unroll
        for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
            const uint32_t * tw = tile_w + oi * W_WORDS;
            const uint32_t w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
            const uint32_t w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
            const uint32_t q0 = decode_step(std::false_type{}, w_lo, w_hi, t0, wi0, wi0_next, sh0);
            const uint32_t q1 = decode_step(std::true_type{},  w_lo, w_hi, t1, wi1, wi1_next, sh1);
            acc0[oi] = ggml_cuda_dp4a((int32_t) q0, a_packed, acc0[oi]);
            acc1[oi] = ggml_cuda_dp4a((int32_t) q1, a_packed, acc1[oi]);
        }
    }

    __shared__ int32_t red[16][33];
    __shared__ float out128[FUSE_HAD128 ? 128 : 1];
    const float c_sub = centre_adj * (float) sum_a[0];
    const float sc_u  = scale_x[0] * (FUSE_HAD128 ? (unit * inv_sqrt_128) : unit);

    for (int oi = 0; oi < OT_PER_BLOCK; ++oi) {
        int32_t v0 = acc0[oi];
        int32_t v1 = acc1[oi];
        v0 += ggml_cuda_shfl_xor(v0, 1);
        v0 += ggml_cuda_shfl_xor(v0, 2);
        v1 += ggml_cuda_shfl_xor(v1, 1);
        v1 += ggml_cuda_shfl_xor(v1, 2);

        if ((lane & 3) == 0) {
            red[row0][warp_id] = v0;
            red[row1][warp_id] = v1;
        }
        __syncthreads();

        if (threadIdx.x < 16) {
            const int r = threadIdx.x;
            int32_t sum = 0;
            for (int i = 0; i < 32; ++i) {
                sum += red[r][i];
            }
            const int64_t out_row = (ot0 + oi) * 16 + r;
            const float val = ((float) sum - c_sub) * sc_u * s_row[out_row];
            if constexpr (FUSE_HAD128) {
                out128[oi * 16 + r] = val;
            } else {
                dst[out_row] = val;
            }
        }
        if (oi + 1 < OT_PER_BLOCK || FUSE_HAD128) {
            __syncthreads();
        }
    }

    if constexpr (FUSE_HAD128) {
        if (threadIdx.x < 128) {
            const int tid = threadIdx.x;
            float v = out128[tid];
            for (int len = 1; len < 32; len <<= 1) {
                const float other = ggml_cuda_shfl_xor(v, len, 32);
                v = (tid & len) ? (other - v) : (v + other);
            }
            out128[tid] = v;
        }
        __syncthreads();

        if (threadIdx.x < 128 && (threadIdx.x & 32) == 0) {
            const int tid = threadIdx.x;
            const float u = out128[tid];
            const float w = out128[tid + 32];
            out128[tid]      = u + w;
            out128[tid + 32] = u - w;
        }
        __syncthreads();

        if (threadIdx.x < 128) {
            const int tid = threadIdx.x;
            const float u64 = out128[tid & 63];
            const float w64 = out128[(tid & 63) + 64];
            float out = (tid & 64) ? (u64 - w64) : (u64 + w64);
            const int64_t g_col = ot0 * 16 + tid;
            if ((out_signs[g_col >> 5] >> (g_col & 31)) & 1u) {
                out = -out;
            }
            dst[g_col] = out;
        }
    }
}

void ggml_cuda_op_fitq_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * streams   = dst->src[0];
    const ggml_tensor * s_row     = dst->src[1];
    const ggml_tensor * x         = dst->src[2];
    const ggml_tensor * out_signs = dst->src[3];

    const int32_t code_id   = ggml_get_op_params_i32(dst, 0);
    const int32_t unit_bits = ggml_get_op_params_i32(dst, 1);
    const int32_t rot_out   = ggml_get_op_params_i32(dst, 2);
    float unit = 0.0f;
    memcpy(&unit, &unit_bits, sizeof(unit));

    const struct ggml_fitq_code_info ci = ggml_fitq_get_code_info(code_id);
    const int64_t ntN = streams->ne[1];
    const int64_t ntK = streams->ne[2];
    const int64_t N   = ntN * 16;
    const int64_t K   = ntK * 16;
    const int64_t M   = ggml_nrows(x);

    const uint32_t * w_ptr  = (const uint32_t *) streams->data;
    const float    * s_ptr  = (const float *) s_row->data;
    const float    * x_ptr  = (const float *) x->data;
    const uint32_t * os_ptr = (out_signs != nullptr && rot_out > 1) ? (const uint32_t *) out_signs->data : nullptr;
    float          * d_ptr  = (float *) dst->data;

    auto apply_out_hadamard = [&]() {
        if (os_ptr == nullptr) {
            return;
        }
        const float inv_sqrt_b = 1.0f / sqrtf((float) rot_out);
        if (rot_out == 128) {
            dim3 h_grid((uint32_t)(N / 128), (uint32_t)((M + 3) / 4), 1);
            fitq_hadamard_128_kernel<<<h_grid, 128, 0, ctx.stream()>>>(
                d_ptr, os_ptr, d_ptr, N, M, 1, inv_sqrt_b);
        } else {
            dim3 h_grid((uint32_t)(N / rot_out), (uint32_t) M, 1);
            dim3 h_block((uint32_t) rot_out, 1, 1);
            fitq_hadamard_kernel<<<h_grid, h_block, (size_t) rot_out * sizeof(float), ctx.stream()>>>(
                d_ptr, os_ptr, d_ptr, N, rot_out, 1, inv_sqrt_b);
        }
    };

    // Prefill path: fused zero-LDS dequant + portable INT8 MMA (Tensor Cores / WMMA) + fused Hadamard epilogue
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (ci.V == 4 && M >= 16 && (K % 128 == 0) && (ntN % 8 == 0) && (turing_mma_available(cc) || amd_wmma_available(cc))) {
        ggml_cuda_pool_alloc<int8_t>  a8(ctx.pool(), (size_t)(K * M));
        ggml_cuda_pool_alloc<float>   scale_x(ctx.pool(), (size_t) M);
        ggml_cuda_pool_alloc<int32_t> sum_a(ctx.pool(), (size_t) M);

        fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
            x_ptr, a8.get(), scale_x.get(), sum_a.get(), K);

        const bool fuse_had128 = (os_ptr != nullptr && rot_out == 128);
        const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);

        auto launch_mma_cfg = [&](auto tag, auto bm_tag, auto nw_tag, auto had_tag) {
            constexpr int  CID = decltype(tag)::value;
            constexpr int  BM  = decltype(bm_tag)::value;
            constexpr int  NW  = decltype(nw_tag)::value;
            constexpr bool HAD = decltype(had_tag)::value;
            dim3 grid((uint32_t)(ntN / 8), (uint32_t)((M + BM - 1) / BM), 1);
            dim3 block(32, NW, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_mma_kernel<1, 32,  7, 0, 1, 0, 14, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_mma_kernel<2, 32,  8, 0, 1, 0, 16, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_mma_kernel<2, 32, 10, 0, 1, 0, 20, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_mma_kernel<1, 32,  8, 1, 1, 8, 24, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_mma_kernel<1, 24,  6, 2, 1, 4, 28, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_mma_kernel<2, 32,  8, 2, 1, 4, 32, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_mma_kernel<2, 32, 10, 2, 1, 4, 36, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_mma_kernel<2, 32,  8, 3, 4, 7, 40, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_mma_kernel<2, 24,  6, 4, 3, 4, 44, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_mma_kernel<3, 32,  8, 4, 3, 4, 48, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, N, K, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (!HAD) {
                apply_out_hadamard();
            }
        };

        auto launch_mma = [&](auto tag) {
            if (M >= 96) {
                if (fuse_had128) launch_mma_cfg(tag, std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{}, std::true_type{});
                else             launch_mma_cfg(tag, std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{}, std::false_type{});
            } else {
                if (fuse_had128) launch_mma_cfg(tag, std::integral_constant<int,  64>{}, std::integral_constant<int,  8>{}, std::true_type{});
                else             launch_mma_cfg(tag, std::integral_constant<int,  64>{}, std::integral_constant<int,  8>{}, std::false_type{});
            }
        };

        switch (code_id) {
            case GGML_FITQ_CODE_FQ1P75: launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ1P75>{}); return;
            case GGML_FITQ_CODE_FQ2:    launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ2>{});    return;
            case GGML_FITQ_CODE_FQ2P5:  launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ2P5>{});  return;
            case GGML_FITQ_CODE_FQ3:    launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ3>{});    return;
            case GGML_FITQ_CODE_FQ3P5:  launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ3P5>{});  return;
            case GGML_FITQ_CODE_FQ4:    launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ4>{});    return;
            case GGML_FITQ_CODE_FQ4P5:  launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ4P5>{});  return;
            case GGML_FITQ_CODE_FQ5:    launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ5>{});    return;
            case GGML_FITQ_CODE_FQ5P5:  launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ5P5>{});  return;
            case GGML_FITQ_CODE_FQ6:    launch_mma(std::integral_constant<int, GGML_FITQ_CODE_FQ6>{});    return;
            default: break;
        }
    }

    // Fallback prefill path: chunked dequant to INT8 + cublasGemmEx
    if (ci.V == 4 && M >= 16 && (K % 128 == 0)) {
        ggml_cuda_pool_alloc<int8_t>  a8(ctx.pool(), (size_t)(K * M));
        ggml_cuda_pool_alloc<float>   scale_x(ctx.pool(), (size_t) M);
        ggml_cuda_pool_alloc<int32_t> sum_a(ctx.pool(), (size_t) M);

        fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
            x_ptr, a8.get(), scale_x.get(), sum_a.get(), K);

        const int64_t max_chunk_bytes = 8ll * 1024 * 1024; // 8 MiB L2-resident sweet spot
        int64_t ntN_chunk = max_chunk_bytes / (16 * K);
        ntN_chunk = std::max<int64_t>(32, (ntN_chunk / 16) * 16);
        ntN_chunk = std::min<int64_t>(ntN, ntN_chunk);
        ggml_cuda_pool_alloc<int8_t>  w_i8(ctx.pool(), (size_t)(ntN_chunk * 16 * K));
        ggml_cuda_pool_alloc<int32_t> acc_i32(ctx.pool(), (size_t)(ntN_chunk * 16 * M));

        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), ctx.stream()));
        const int32_t alpha_i = 1;
        const int32_t beta_i  = 0;

        auto dequant_chunk = [&](auto tag, int64_t ot_start, int64_t cur_ntN) {
            constexpr int CID = decltype(tag)::value;
            dim3 grid((uint32_t)((cur_ntN + 3) / 4), (uint32_t)(ntK / 8), 1);
            dim3 block(256, 1, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_dequant_i8_v4_kernel<1, 32,  7, 0, 1, 0, 14><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_dequant_i8_v4_kernel<2, 32,  8, 0, 1, 0, 16><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_dequant_i8_v4_kernel<2, 32, 10, 0, 1, 0, 20><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_dequant_i8_v4_kernel<1, 32,  8, 1, 1, 8, 24><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_dequant_i8_v4_kernel<1, 24,  6, 2, 1, 4, 28><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_dequant_i8_v4_kernel<2, 32,  8, 2, 1, 4, 32><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_dequant_i8_v4_kernel<2, 32, 10, 2, 1, 4, 36><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_dequant_i8_v4_kernel<2, 32,  8, 3, 4, 7, 40><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_dequant_i8_v4_kernel<2, 24,  6, 4, 3, 4, 44><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_dequant_i8_v4_kernel<3, 32,  8, 4, 3, 4, 48><<<grid, block, 0, ctx.stream()>>>(w_ptr, w_i8.get(), ntN, ntK, ot_start, cur_ntN, K);
        };

        auto run_gemm = [&](auto tag) {
            constexpr int CID = decltype(tag)::value;
            const bool signed_shift = (CID == GGML_FITQ_CODE_FQ5 || CID == GGML_FITQ_CODE_FQ5P5 || CID == GGML_FITQ_CODE_FQ6);
            const float centre_adj = signed_shift ? (ci.centre - 128.0f) : ci.centre;
            const bool fuse_had128 = (os_ptr != nullptr && rot_out == 128 && (N % 128 == 0));
            const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
            for (int64_t ot_start = 0; ot_start < ntN; ot_start += ntN_chunk) {
                const int64_t cur_ntN = std::min<int64_t>(ntN_chunk, ntN - ot_start);
                const int64_t cur_N   = cur_ntN * 16;
                dequant_chunk(tag, ot_start, cur_ntN);
                CUBLAS_CHECK(cublasGemmEx(
                    ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    (int) cur_N, (int) M, (int) K,
                    &alpha_i, w_i8.get(),    CUDA_R_8I,  (int) K,
                              a8.get(),      CUDA_R_8I,  (int) K,
                    &beta_i,  acc_i32.get(), CUDA_R_32I, (int) cur_N,
                    CUBLAS_COMPUTE_32I,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                if (fuse_had128 && (cur_N % 128 == 0)) {
                    dim3 e_grid((uint32_t)(cur_N / 128), (uint32_t)((M + 3) / 4), 1);
                    fitq_i32_epilogue_had128_kernel<<<e_grid, 128, 0, ctx.stream()>>>(
                        acc_i32.get(), s_ptr, scale_x.get(), sum_a.get(), os_ptr, d_ptr, N, M, ot_start, cur_N, centre_adj, unit, inv_sqrt_128);
                } else {
                    dim3 e_grid((uint32_t)((cur_N / 4 + 255) / 256), (uint32_t)((M + 3) / 4), 1);
                    fitq_i32_epilogue_kernel<<<e_grid, 256, 0, ctx.stream()>>>(
                        acc_i32.get(), s_ptr, scale_x.get(), sum_a.get(), d_ptr, N, M, ot_start, cur_N, centre_adj, unit);
                }
            }
            if (!fuse_had128) {
                apply_out_hadamard();
            }
        };

        switch (code_id) {
            case GGML_FITQ_CODE_FQ1P75: run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ1P75>{}); return;
            case GGML_FITQ_CODE_FQ2:    run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ2>{});    return;
            case GGML_FITQ_CODE_FQ2P5:  run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ2P5>{});  return;
            case GGML_FITQ_CODE_FQ3:    run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ3>{});    return;
            case GGML_FITQ_CODE_FQ3P5:  run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ3P5>{});  return;
            case GGML_FITQ_CODE_FQ4:    run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ4>{});    return;
            case GGML_FITQ_CODE_FQ4P5:  run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ4P5>{});  return;
            case GGML_FITQ_CODE_FQ5:    run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ5>{});    return;
            case GGML_FITQ_CODE_FQ5P5:  run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ5P5>{});  return;
            case GGML_FITQ_CODE_FQ6:    run_gemm(std::integral_constant<int, GGML_FITQ_CODE_FQ6>{});    return;
            default: break;
        }
    }

    // M == 1 decode path: whole-token A8 + pure int32 dp4a accumulation
    if (ci.V == 4 && M == 1 && (K % 128 == 0)) {
        ggml_cuda_pool_alloc<int8_t>  a8(ctx.pool(), (size_t) K);
        ggml_cuda_pool_alloc<float>   scale_x(ctx.pool(), 1);
        ggml_cuda_pool_alloc<int32_t> sum_a(ctx.pool(), 1);

        fitq_quantize_a8_token_kernel<1024><<<1, 1024, 0, ctx.stream()>>>(
            x_ptr, a8.get(), scale_x.get(), sum_a.get(), K);

        const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
        auto launch_m1_cfg = [&](auto tag, auto otp_tag, auto had_tag) {
            constexpr int  CID = decltype(tag)::value;
            constexpr int  OTP = decltype(otp_tag)::value;
            constexpr bool HAD = decltype(had_tag)::value;
            dim3 grid((uint32_t)(ntN / OTP), 1, 1);
            dim3 block(1024, 1, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_m1_kernel<1, 32,  7, 0, 1, 0, 14, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_m1_kernel<2, 32,  8, 0, 1, 0, 16, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_m1_kernel<2, 32, 10, 0, 1, 0, 20, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_m1_kernel<1, 32,  8, 1, 1, 8, 24, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_m1_kernel<1, 24,  6, 2, 1, 4, 28, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_m1_kernel<2, 32,  8, 2, 1, 4, 32, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_m1_kernel<2, 32, 10, 2, 1, 4, 36, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_m1_kernel<2, 32,  8, 3, 4, 7, 40, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_m1_kernel<2, 24,  6, 4, 3, 4, 44, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_m1_kernel<3, 32,  8, 4, 3, 4, 48, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scale_x.get(), sum_a.get(), os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (!HAD) {
                apply_out_hadamard();
            }
        };

        auto launch_m1 = [&](auto tag) {
            if (ntN >= 64 && (ntN % 2 == 0)) {
                launch_m1_cfg(tag, std::integral_constant<int, 2>{}, std::false_type{});
            } else {
                launch_m1_cfg(tag, std::integral_constant<int, 1>{}, std::false_type{});
            }
        };

        switch (code_id) {
            case GGML_FITQ_CODE_FQ1P75: launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ1P75>{}); return;
            case GGML_FITQ_CODE_FQ2:    launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ2>{});    return;
            case GGML_FITQ_CODE_FQ2P5:  launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ2P5>{});  return;
            case GGML_FITQ_CODE_FQ3:    launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ3>{});    return;
            case GGML_FITQ_CODE_FQ3P5:  launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ3P5>{});  return;
            case GGML_FITQ_CODE_FQ4:    launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ4>{});    return;
            case GGML_FITQ_CODE_FQ4P5:  launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ4P5>{});  return;
            case GGML_FITQ_CODE_FQ5:    launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ5>{});    return;
            case GGML_FITQ_CODE_FQ5P5:  launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ5P5>{});  return;
            case GGML_FITQ_CODE_FQ6:    launch_m1(std::integral_constant<int, GGML_FITQ_CODE_FQ6>{});    return;
            default: break;
        }
    }

    if (ci.V == 4 && (K % 128 == 0)) {
        const int64_t nb = K / 128;
        ggml_cuda_pool_alloc<int8_t> a8(ctx.pool(), (size_t)(K * M));
        ggml_cuda_pool_alloc<float>  scales(ctx.pool(), (size_t)(nb * M));
        ggml_cuda_pool_alloc<float>  sum_scaled_a(ctx.pool(), (size_t) M);

        CUDA_CHECK(cudaMemsetAsync(sum_scaled_a.get(), 0, (size_t) M * sizeof(float), ctx.stream()));

        dim3 q_grid((uint32_t) nb, (uint32_t) M, 1);
        dim3 q_block(128, 1, 1);
        fitq_quantize_a8_block128_kernel<<<q_grid, q_block, 0, ctx.stream()>>>(
            x_ptr, a8.get(), scales.get(), sum_scaled_a.get(), K);

        auto launch_cfg = [&](auto tag, auto bm_tag, auto ot_tag) {
            constexpr int CID = decltype(tag)::value;
            constexpr int BM  = decltype(bm_tag)::value;
            constexpr int OTP = decltype(ot_tag)::value;
            dim3 grid((uint32_t)(ntN / OTP), (uint32_t)((M + BM - 1) / BM), 1);
            dim3 block(256, 1, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_kernel<1, 32,  7, 0, 1, 0, 14, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_kernel<2, 32,  8, 0, 1, 0, 16, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_kernel<2, 32, 10, 0, 1, 0, 20, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_kernel<1, 32,  8, 1, 1, 8, 24, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_kernel<1, 24,  6, 2, 1, 4, 28, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_kernel<2, 32,  8, 2, 1, 4, 32, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_kernel<2, 32, 10, 2, 1, 4, 36, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_kernel<2, 32,  8, 3, 4, 7, 40, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_kernel<2, 24,  6, 4, 3, 4, 44, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_kernel<3, 32,  8, 4, 3, 4, 48, BM, OTP><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8.get(), scales.get(), sum_scaled_a.get(), d_ptr, ntN, ntK, N, K, M, ci.centre, unit);
            apply_out_hadamard();
        };

        auto launch = [&](auto tag) {
            if (M >= 16)     launch_cfg(tag, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
            else if (M >= 8) launch_cfg(tag, std::integral_constant<int,  8>{}, std::integral_constant<int, 1>{});
            else if (M >= 4) launch_cfg(tag, std::integral_constant<int,  4>{}, std::integral_constant<int, 1>{});
            else             launch_cfg(tag, std::integral_constant<int,  1>{}, std::integral_constant<int, 1>{});
        };

        switch (code_id) {
            case GGML_FITQ_CODE_FQ1P75: launch(std::integral_constant<int, GGML_FITQ_CODE_FQ1P75>{}); return;
            case GGML_FITQ_CODE_FQ2:    launch(std::integral_constant<int, GGML_FITQ_CODE_FQ2>{});    return;
            case GGML_FITQ_CODE_FQ2P5:  launch(std::integral_constant<int, GGML_FITQ_CODE_FQ2P5>{});  return;
            case GGML_FITQ_CODE_FQ3:    launch(std::integral_constant<int, GGML_FITQ_CODE_FQ3>{});    return;
            case GGML_FITQ_CODE_FQ3P5:  launch(std::integral_constant<int, GGML_FITQ_CODE_FQ3P5>{});  return;
            case GGML_FITQ_CODE_FQ4:    launch(std::integral_constant<int, GGML_FITQ_CODE_FQ4>{});    return;
            case GGML_FITQ_CODE_FQ4P5:  launch(std::integral_constant<int, GGML_FITQ_CODE_FQ4P5>{});  return;
            case GGML_FITQ_CODE_FQ5:    launch(std::integral_constant<int, GGML_FITQ_CODE_FQ5>{});    return;
            case GGML_FITQ_CODE_FQ5P5:  launch(std::integral_constant<int, GGML_FITQ_CODE_FQ5P5>{});  return;
            case GGML_FITQ_CODE_FQ6:    launch(std::integral_constant<int, GGML_FITQ_CODE_FQ6>{});    return;
            default: break;
        }
    }

    dim3 grid((uint32_t) ntN, (uint32_t) M, 1);
    dim3 block(64, 1, 1);

    fitq_mul_mat_kernel<<<grid, block, 0, ctx.stream()>>>(
        w_ptr, s_ptr, x_ptr, d_ptr, ntN, ntK, N, K, ci, unit);
    apply_out_hadamard();
}

void ggml_cuda_op_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q      = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * ids    = dst->src[2];

    const int64_t d        = q->ne[0];
    const int64_t n_tokens = ids->ne[0];

    dim3 grid((uint32_t) n_tokens, 1, 1);
    dim3 block(256, 1, 1);

    fitq_get_rows_kernel<<<grid, block, 0, ctx.stream()>>>(
        (const uint8_t *) q->data,
        (const half *) scales->data,
        (const int32_t *) ids->data,
        (float *) dst->data,
        d);
}
