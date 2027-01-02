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
#include <mutex>
#include <type_traits>
#include <vector>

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

static __device__ __forceinline__ float4 fitq_hadamard_128_warp(float4 v, int lane, float inv_sqrt_128) {
    // H_4 on bits 0..1 (len = 1, 2) in registers
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float b0 = v.z + v.w;
    const float b1 = v.z - v.w;
    v.x = a0 + b0;
    v.y = a1 + b1;
    v.z = a0 - b0;
    v.w = a1 - b1;
    // H_32 on bits 2..6 (len = 4..64) across the 32 lanes of one warp
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float ox = ggml_cuda_shfl_xor(v.x, d, 32);
        const float oy = ggml_cuda_shfl_xor(v.y, d, 32);
        const float oz = ggml_cuda_shfl_xor(v.z, d, 32);
        const float ow = ggml_cuda_shfl_xor(v.w, d, 32);
        const bool hi = (lane & d) != 0;
        v.x = hi ? (ox - v.x) : (v.x + ox);
        v.y = hi ? (oy - v.y) : (v.y + oy);
        v.z = hi ? (oz - v.z) : (v.z + oz);
        v.w = hi ? (ow - v.w) : (v.w + ow);
    }
    v.x *= inv_sqrt_128;
    v.y *= inv_sqrt_128;
    v.z *= inv_sqrt_128;
    v.w *= inv_sqrt_128;
    return v;
}

static __global__ void fitq_hadamard_128_kernel(
        const float    * x,
        const uint32_t * __restrict__ signs,
        float          * dst,
        int64_t          n,
        int64_t          m_total,
        int32_t          mode,
        float            inv_sqrt_128) {
    const int64_t b    = (int64_t) blockIdx.x;
    const int warp_id  = threadIdx.x >> 5; // 0..3 (4 rows in parallel, zero smem, zero barriers)
    const int lane     = threadIdx.x & 31;
    const int64_t row  = (int64_t) blockIdx.y * 4 + warp_id;
    if (row >= m_total) {
        return;
    }

    const uint32_t sb = (signs[b * 4 + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
    float4 v = ((const float4 *)(x + row * n + b * 128))[lane];
    if (mode == 0) {
        if (sb & 1u) v.x = -v.x;
        if (sb & 2u) v.y = -v.y;
        if (sb & 4u) v.z = -v.z;
        if (sb & 8u) v.w = -v.w;
    }
    v = fitq_hadamard_128_warp(v, lane, inv_sqrt_128);
    if (mode == 1) {
        if (sb & 1u) v.x = -v.x;
        if (sb & 2u) v.y = -v.y;
        if (sb & 4u) v.z = -v.z;
        if (sb & 8u) v.w = -v.w;
    }
    ((float4 *)(dst + row * n + b * 128))[lane] = v;
}

template <int BLOCK_SIZE, int MAX_ITERS>
static __global__ void fitq_hadamard_a8_128_reg_kernel(
        const float    * __restrict__ x,
        const uint32_t * __restrict__ signs,
        int8_t         * __restrict__ dst_a8,
        int64_t          n,
        float            inv_sqrt_128) {
    constexpr int N_WARPS = BLOCK_SIZE / 32;
    __shared__ float   s_max[N_WARPS];
    __shared__ int32_t s_sum[N_WARPS];

    const int64_t m   = (int64_t) blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float4 * xr4 = (const float4 *)(x + m * n);
    int8_t       * ar  = dst_a8 + m * (n + 16);
    char4        * ar4 = (char4 *) ar;
    const int64_t nb   = n >> 7;

    float4 reg[MAX_ITERS];
    float local_max = 0.0f;

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int64_t b = (int64_t) warp_id + (int64_t) it * N_WARPS;
        if (b < nb) {
            float4 v = xr4[b * 32 + lane];
            const uint32_t sb = (signs[b * 4 + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
            if (sb & 1u) v.x = -v.x;
            if (sb & 2u) v.y = -v.y;
            if (sb & 4u) v.z = -v.z;
            if (sb & 8u) v.w = -v.w;
            v = fitq_hadamard_128_warp(v, lane, inv_sqrt_128);
            reg[it] = v;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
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
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        const int64_t b = (int64_t) warp_id + (int64_t) it * N_WARPS;
        if (b < nb) {
            const float4 v = reg[it];
            const int qx = max(-127, min(127, (int) rintf(v.x * s_inv)));
            const int qy = max(-127, min(127, (int) rintf(v.y * s_inv)));
            const int qz = max(-127, min(127, (int) rintf(v.z * s_inv)));
            const int qw = max(-127, min(127, (int) rintf(v.w * s_inv)));
            ar4[b * 32 + lane] = make_char4((int8_t) qx, (int8_t) qy, (int8_t) qz, (int8_t) qw);
            local_sum += qx + qy + qz + qw;
        }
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
            *(float   *)(ar + n)     = scale;
            *(int32_t *)(ar + n + 4) = s;
        }
    }
}

template <int BLOCK_SIZE>
static __global__ void fitq_hadamard_a8_128_2pass_kernel(
        const float    * __restrict__ x,
        const uint32_t * __restrict__ signs,
        int8_t         * __restrict__ dst_a8,
        int64_t          n,
        float            inv_sqrt_128) {
    constexpr int N_WARPS = BLOCK_SIZE / 32;
    __shared__ float   s_max[N_WARPS];
    __shared__ int32_t s_sum[N_WARPS];

    const int64_t m   = (int64_t) blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float4 * xr4 = (const float4 *)(x + m * n);
    int8_t       * ar  = dst_a8 + m * (n + 16);
    char4        * ar4 = (char4 *) ar;
    const int64_t nb   = n >> 7;

    float local_max = 0.0f;
    for (int64_t b = warp_id; b < nb; b += N_WARPS) {
        float4 v = xr4[b * 32 + lane];
        const uint32_t sb = (signs[b * 4 + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
        if (sb & 1u) v.x = -v.x;
        if (sb & 2u) v.y = -v.y;
        if (sb & 4u) v.z = -v.z;
        if (sb & 8u) v.w = -v.w;
        v = fitq_hadamard_128_warp(v, lane, inv_sqrt_128);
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
    for (int64_t b = warp_id; b < nb; b += N_WARPS) {
        float4 v = xr4[b * 32 + lane];
        const uint32_t sb = (signs[b * 4 + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
        if (sb & 1u) v.x = -v.x;
        if (sb & 2u) v.y = -v.y;
        if (sb & 4u) v.z = -v.z;
        if (sb & 8u) v.w = -v.w;
        v = fitq_hadamard_128_warp(v, lane, inv_sqrt_128);
        const int qx = max(-127, min(127, (int) rintf(v.x * s_inv)));
        const int qy = max(-127, min(127, (int) rintf(v.y * s_inv)));
        const int qz = max(-127, min(127, (int) rintf(v.z * s_inv)));
        const int qw = max(-127, min(127, (int) rintf(v.w * s_inv)));
        ar4[b * 32 + lane] = make_char4((int8_t) qx, (int8_t) qy, (int8_t) qz, (int8_t) qw);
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
            *(float   *)(ar + n)     = scale;
            *(int32_t *)(ar + n + 4) = s;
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

    if (mode == 2 && block_size == 128) {
        const int64_t nb = n >> 7;
        const float    * xp = (const float *) x->data;
        const uint32_t * sp = (const uint32_t *) signs->data;
        int8_t         * dp = (int8_t *) dst->data;
        if (m <= 16) {
            if (nb <= 32)       fitq_hadamard_a8_128_reg_kernel<1024, 1><<<(uint32_t) m, 1024, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else if (nb <= 64)  fitq_hadamard_a8_128_reg_kernel<1024, 2><<<(uint32_t) m, 1024, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else if (nb <= 160) fitq_hadamard_a8_128_reg_kernel<1024, 5><<<(uint32_t) m, 1024, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else if (nb <= 288) fitq_hadamard_a8_128_reg_kernel<1024, 9><<<(uint32_t) m, 1024, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else                fitq_hadamard_a8_128_2pass_kernel<1024><<<(uint32_t) m, 1024, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
        } else {
            if (nb <= 32)       fitq_hadamard_a8_128_reg_kernel<256,  4><<<(uint32_t) m, 256, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else if (nb <= 56)  fitq_hadamard_a8_128_reg_kernel<256,  7><<<(uint32_t) m, 256, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else if (nb <= 160) fitq_hadamard_a8_128_reg_kernel<512, 10><<<(uint32_t) m, 512, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
            else                fitq_hadamard_a8_128_2pass_kernel<512><<<(uint32_t) m, 512, 0, ctx.stream()>>>(xp, sp, dp, n, inv_sqrt_b);
        }
        return;
    }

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

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int N_GRPS, int K_WARPS, int OT_PER_WARP, int BM, bool FUSE_HAD128>
static __global__ void __launch_bounds__(N_GRPS * K_WARPS * 32, (N_GRPS * K_WARPS <= 16) ? 2 : 1) fitq_mul_mat_v4_small_m_kernel(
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
        int64_t          a_stride,
        int64_t          M,
        float            centre,
        float            unit,
        float            inv_sqrt_128) {
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    constexpr int B  = 64 * KS_C;
    constexpr int WC = B / 32;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    constexpr int OT_PER_BLOCK = N_GRPS * OT_PER_WARP;

    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    const int64_t ot0 = (int64_t) blockIdx.x * OT_PER_BLOCK;
    const int64_t m0  = (int64_t) blockIdx.y * BM;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = (N_GRPS > 1) ? (warp_id / K_WARPS) : 0;
    const int kw      = (N_GRPS > 1) ? (warp_id % K_WARPS) : warp_id;

    const int t0   = lane;
    const int t1   = lane + 32;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int col  = (lane & 3) * 4;

    int start_bit0 = (t0 + 1) * KS_C - L_BITS;
    if (start_bit0 < 0) start_bit0 += B;
    const int wi0      = start_bit0 >> 5;
    const int wi0_next = (wi0 + 1 < WC) ? (wi0 + 1) : 0;
    const int rsh0     = 64 - L_BITS - (start_bit0 & 31);

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int rsh1       = 64 - L_BITS - (start_bit1 & 31);

    const int ph = lane & 3;
    const uint32_t k0 = K0[ph];
    const uint32_t k1 = K1[ph];

    auto decode_step = [&](auto is_t1_tag, uint32_t w_lo, uint32_t w_hi, int t, int wi, int wi_next, int rsh) -> uint32_t {
        constexpr bool IS_T1 = decltype(is_t1_tag)::value;
        const uint32_t hi32 = ggml_cuda_shfl(w_lo, wi, 32);
        const uint32_t lo32 = ggml_cuda_shfl(w_lo, wi_next, 32);
#if defined(GGML_USE_HIP)
        uint32_t st;
        if constexpr (L_BITS == 32) {
            st = (rsh == 32) ? hi32 : __builtin_amdgcn_alignbit(hi32, lo32, rsh);
        } else if constexpr (L_BITS == 24) {
            st = ((rsh >= 32) ? (hi32 >> (rsh - 32)) : __builtin_amdgcn_alignbit(hi32, lo32, rsh)) & 0xFFFFFFu;
        } else {
            const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
            st = (uint32_t)(pair >> rsh) & ((1u << L_BITS) - 1u);
        }
#else
        const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
        uint32_t st = (uint32_t)(pair >> rsh);
        if constexpr (L_BITS < 32) {
            st &= (1u << L_BITS) - 1u;
        }
#endif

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

    int32_t acc0[OT_PER_WARP][BM];
    int32_t acc1[OT_PER_WARP][BM];
    #pragma unroll
    for (int oi = 0; oi < OT_PER_WARP; ++oi) {
        #pragma unroll
        for (int b = 0; b < BM; ++b) {
            acc0[oi][b] = 0;
            acc1[oi][b] = 0;
        }
    }

    const int64_t ot_grp = ot0 + grp * OT_PER_WARP;
    const uint32_t * tile_w = streams + ((int64_t) kw * ntN + ot_grp) * W_WORDS;
    const int64_t tile_stride = (int64_t) K_WARPS * ntN * W_WORDS;
    const int8_t * a8_base = a8 + m0 * a_stride + (int64_t) kw * 16 + col;

    int32_t a_off[BM];
    #pragma unroll
    for (int b = 0; b < BM; ++b) {
        const int64_t m = (m0 + b < M) ? (m0 + b) : (M - 1);
        a_off[b] = (int32_t)((m - m0) * a_stride);
    }

    for (int64_t it = kw; it < ntK; it += K_WARPS, tile_w += tile_stride, a8_base += K_WARPS * 16) {
        uint32_t w_lo[OT_PER_WARP];
        uint32_t w_hi[OT_PER_WARP];
        #pragma unroll
        for (int oi = 0; oi < OT_PER_WARP; ++oi) {
            const uint32_t * tw = tile_w + oi * W_WORDS;
            w_lo[oi] = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
            w_hi[oi] = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
        }
        uint32_t q0[OT_PER_WARP];
        uint32_t q1[OT_PER_WARP];
        #pragma unroll
        for (int oi = 0; oi < OT_PER_WARP; ++oi) {
            q0[oi] = decode_step(std::false_type{}, w_lo[oi], w_hi[oi], t0, wi0, wi0_next, rsh0);
            q1[oi] = decode_step(std::true_type{},  w_lo[oi], w_hi[oi], t1, wi1, wi1_next, rsh1);
        }
        #pragma unroll
        for (int b = 0; b < BM; ++b) {
            const int32_t a_packed = *(const int32_t *)(a8_base + a_off[b]);
            #pragma unroll
            for (int oi = 0; oi < OT_PER_WARP; ++oi) {
                acc0[oi][b] = ggml_cuda_dp4a((int32_t) q0[oi], a_packed, acc0[oi][b]);
                acc1[oi][b] = ggml_cuda_dp4a((int32_t) q1[oi], a_packed, acc1[oi][b]);
            }
        }
    }

    __shared__ int32_t red[BM][OT_PER_BLOCK * 16][K_WARPS + 1];

    #pragma unroll
    for (int oi = 0; oi < OT_PER_WARP; ++oi) {
        const int base_r = (grp * OT_PER_WARP + oi) * 16;
        #pragma unroll
        for (int b = 0; b < BM; ++b) {
            int32_t v0 = acc0[oi][b];
            int32_t v1 = acc1[oi][b];
            v0 += ggml_cuda_shfl_xor(v0, 1);
            v0 += ggml_cuda_shfl_xor(v0, 2);
            v1 += ggml_cuda_shfl_xor(v1, 1);
            v1 += ggml_cuda_shfl_xor(v1, 2);
            if ((lane & 3) == 0) {
                red[b][base_r + row0][kw] = v0;
                red[b][base_r + row1][kw] = v1;
            }
        }
    }
    __syncthreads();

    if constexpr (FUSE_HAD128) {
        if (warp_id < BM) {
            const int64_t m = m0 + warp_id;
            if (m < M) {
                const float   sc_m  = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
                const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
                const float   c_sub = centre_adj * (float) sa_m;
                const float   sc_u  = sc_m * unit * inv_sqrt_128;

                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                const int r0 = lane * 4;
                #pragma unroll
                for (int i = 0; i < K_WARPS; ++i) {
                    s0 += red[warp_id][r0 + 0][i];
                    s1 += red[warp_id][r0 + 1][i];
                    s2 += red[warp_id][r0 + 2][i];
                    s3 += red[warp_id][r0 + 3][i];
                }
                const int64_t g0 = ot0 * 16;
                const float4 sr4 = ((const float4 *)(s_row + g0))[lane];
                float4 v = make_float4(
                    ((float) s0 - c_sub) * sc_u * sr4.x,
                    ((float) s1 - c_sub) * sc_u * sr4.y,
                    ((float) s2 - c_sub) * sc_u * sr4.z,
                    ((float) s3 - c_sub) * sc_u * sr4.w);
                v = fitq_hadamard_128_warp(v, lane, 1.0f);
                const uint32_t sb4 = (out_signs[(g0 >> 5) + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
                if (sb4 & 1u) v.x = -v.x;
                if (sb4 & 2u) v.y = -v.y;
                if (sb4 & 4u) v.z = -v.z;
                if (sb4 & 8u) v.w = -v.w;
                ((float4 *)(dst + m * N + g0))[lane] = v;
            }
        }
    } else {
        constexpr int TOTAL_OUT = BM * OT_PER_BLOCK * 16;
        constexpr int ROWS_PER_BLK = OT_PER_BLOCK * 16;
        for (int idx = threadIdx.x; idx < TOTAL_OUT; idx += blockDim.x) {
            const int b = idx / ROWS_PER_BLK;
            const int r = idx % ROWS_PER_BLK;
            const int64_t m = m0 + b;
            if (m < M) {
                const float   sc_m  = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
                const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
                const float   c_sub = centre_adj * (float) sa_m;
                const float   sc_u  = sc_m * unit;
                int32_t sum = 0;
                #pragma unroll
                for (int i = 0; i < K_WARPS; ++i) {
                    sum += red[b][r][i];
                }
                const int64_t out_row = ot0 * 16 + r;
                dst[m * N + out_row] = ((float) sum - c_sub) * sc_u * s_row[out_row];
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
    const int rsh0     = 64 - L_BITS - (start_bit0 & 31);

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int rsh1       = 64 - L_BITS - (start_bit1 & 31);

    auto decode_to_smem = [&](int t, int row, int wi, int wi_next, int rsh) {
        const uint32_t hi32 = w_s[warp_id][wi];
        const uint32_t lo32 = w_s[warp_id][wi_next];
        const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
        uint32_t st = (uint32_t)(pair >> rsh);
        if constexpr (L_BITS < 32) {
            st &= (1u << L_BITS) - 1u;
        }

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

        decode_to_smem(t0, row0,     wi0, wi0_next, rsh0);
        decode_to_smem(t1, row0 + 8, wi1, wi1_next, rsh1);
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
        const int8_t  * __restrict__ a8,
        const float   * __restrict__ scale_x,
        const int32_t * __restrict__ sum_a,
        float         * __restrict__ dst,
        int64_t         N,
        int64_t         K,
        int64_t         a_stride,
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
        const float   sc_m = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
        const int32_t sa_m = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
        const float c_sub = centre_adj * (float) sa_m;
        const float sc_u  = sc_m * unit;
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
        const int8_t   * __restrict__ a8,
        const float    * __restrict__ scale_x,
        const int32_t  * __restrict__ sum_a,
        const uint32_t * __restrict__ out_signs,
        float          * __restrict__ dst,
        int64_t          N,
        int64_t          K,
        int64_t          a_stride,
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
        const float   sc_m = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
        const int32_t sa_m = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
        const float c_sub = centre_adj * (float) sa_m;
        const float sc_u  = sc_m * unit * inv_sqrt_128;
        float v = ((float) acc_i32[m * cur_N + local_col] - c_sub) * sc_u * sr;

        for (int len = 1; len < 32; len <<= 1) {
            const float other = ggml_cuda_shfl_xor(v, len, 32);
            v = (tid & len) ? (other - v) : (v + other);
        }
        smem[tid] = v;
        __syncthreads();

        const int lane = tid & 31;
        const int w4   = tid >> 5;
        const float x0 = smem[lane +  0];
        const float x1 = smem[lane + 32];
        const float x2 = smem[lane + 64];
        const float x3 = smem[lane + 96];
        const float a0 = x0 + x1;
        const float a1 = x0 - x1;
        const float b0 = x2 + x3;
        const float b1 = x2 - x3;
        float out;
        if      (w4 == 0) out = a0 + b0;
        else if (w4 == 1) out = a1 + b1;
        else if (w4 == 2) out = a0 - b0;
        else              out = a1 - b1;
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
static __global__ void __launch_bounds__(32 * NWARPS, (BM == 16) ? 4 : 2) fitq_mul_mat_v4_mma_kernel(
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
        int64_t          a_stride,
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
    constexpr int WN_COUNT  = (BM == 16) ? 8 : 4;
    constexpr int WM_COUNT  = NWARPS / WN_COUNT;       // 1 for BM=16, 2 for BM=64, 4 for BM=128
    constexpr int NA_TILES  = 128 / (WN_COUNT * 16);   // 1 for BM=16, 2 for BM=64/128
    constexpr int WARP_M    = BM / WM_COUNT;           // 16 for BM=16, 32 for BM=64/128
    constexpr int NB_TILES  = WARP_M / tile_C::J;      // 1/2 AMD, 2/4 NVIDIA
    constexpr int WS_STRIDE = 8;                       // BK=32 -> 8 ints (swizzled, 16 KB double-buffered)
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
        float epi[16][132]; // 16-byte aligned rows for float4 warp epilogue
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
    const int rsh0     = 64 - L_BITS - (start_bit0 & 31);

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int rsh1       = 64 - L_BITS - (start_bit1 & 31);

    auto decode_step = [&](auto is_t1_tag, uint32_t w_lo, uint32_t w_hi, int t, int wi, int wi_next, int rsh) -> int {
        constexpr bool IS_T1 = decltype(is_t1_tag)::value;
        const uint32_t hi32 = ggml_cuda_shfl(w_lo, wi, 32);
        const uint32_t lo32 = ggml_cuda_shfl(w_lo, wi_next, 32);
#if defined(GGML_USE_HIP)
        uint32_t st;
        if constexpr (L_BITS == 32) {
            st = (rsh == 32) ? hi32 : __builtin_amdgcn_alignbit(hi32, lo32, rsh);
        } else if constexpr (L_BITS == 24) {
            st = ((rsh >= 32) ? (hi32 >> (rsh - 32)) : __builtin_amdgcn_alignbit(hi32, lo32, rsh)) & 0xFFFFFFu;
        } else {
            const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
            st = (uint32_t)(pair >> rsh) & ((1u << L_BITS) - 1u);
        }
#else
        const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
        uint32_t st = (uint32_t)(pair >> rsh);
        if constexpr (L_BITS < 32) {
            st &= (1u << L_BITS) - 1u;
        }
#endif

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

    tile_C C[NA_TILES][NB_TILES];

    constexpr int W_ITERS = 16 / NWARPS; // 1 for 16 warps, 2 for 8 warps
    constexpr bool CHECK_N = (BM == 16);
    const int w_ot     = (NWARPS == 16) ? (warp_id >> 1) : warp_id;
    const int w_it0    = (NWARPS == 16) ? (warp_id & 1)  : 0;
    const bool w_valid = !CHECK_N || (ot0 + w_ot < ntN);
    const int w_r0     = w_ot * 16 + row0;
    const int w_r1     = w_r0 + 8;
    const int w_swz0   = ((w_r0 >> 2) & 1) << 2;
    const int w_swz1   = ((w_r1 >> 2) & 1) << 2;

    const int a_ar     = tid_flat >> 2;
    const int a_col    = tid_flat & 3;
    const int a_col_s  = a_col ^ (((a_ar >> 2) & 1) << 1);
    const int64_t a_row = m0 + a_ar;
    const bool a_in_tile = (a_ar < BM);
    const bool a_valid   = a_in_tile && (a_row < M);

    const uint32_t * tile_w = streams + (w_it0 * ntN + ot0 + w_ot) * W_WORDS;
    const int64_t tile_it_stride = ntN * W_WORDS;

    // Prologue: load and decode first K-tile (it0 = 0) into smem buffer 0
    #pragma unroll
    for (int it_l = 0; it_l < W_ITERS; ++it_l) {
        uint32_t w_lo = 0u;
        uint32_t w_hi = 0u;
        if constexpr (CHECK_N) {
            if (w_valid) {
                const uint32_t * tw = tile_w + it_l * tile_it_stride;
                w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
                w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
            }
        } else {
            const uint32_t * tw = tile_w + it_l * tile_it_stride;
            w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
            w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
        }
        const int c_col = (w_it0 + it_l) * 4 + ph;
        smem.mm.ws[0][w_r0][c_col ^ w_swz0] = decode_step(std::false_type{}, w_lo, w_hi, t0, wi0, wi0_next, rsh0);
        smem.mm.ws[0][w_r1][c_col ^ w_swz1] = decode_step(std::true_type{},  w_lo, w_hi, t1, wi1, wi1_next, rsh1);
    }
    if (a_in_tile) {
        uint2 v2 = make_uint2(0u, 0u);
        if (a_valid) {
            v2 = ((const uint2 *)(a8 + a_row * a_stride))[a_col];
        }
        ((uint2 *)(&smem.mm.as[0][a_ar][0]))[a_col_s] = v2;
    }
    __syncthreads();

    auto step_mma = [&](auto buf_tag, auto load_next_tag, int64_t it_nxt) {
        constexpr int BUF = decltype(buf_tag)::value;
        constexpr int NXT = BUF ^ 1;
        constexpr bool DO_NEXT = decltype(load_next_tag)::value;
        constexpr int NB_FIRST = (NB_TILES > 1) ? (NB_TILES / 2) : 1;

        uint32_t w_lo_nxt[W_ITERS];
        uint32_t w_hi_nxt[W_ITERS];
        uint2 a_nxt2 = make_uint2(0u, 0u);
        if constexpr (DO_NEXT) {
            #pragma unroll
            for (int it_l = 0; it_l < W_ITERS; ++it_l) {
                if constexpr (CHECK_N) {
                    if (w_valid) {
                        const uint32_t * tw = tile_w + (it_nxt + it_l) * tile_it_stride;
                        w_lo_nxt[it_l] = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
                        w_hi_nxt[it_l] = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
                    } else {
                        w_lo_nxt[it_l] = 0u;
                        w_hi_nxt[it_l] = 0u;
                    }
                } else {
                    const uint32_t * tw = tile_w + (it_nxt + it_l) * tile_it_stride;
                    w_lo_nxt[it_l] = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
                    w_hi_nxt[it_l] = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
                }
            }
            if (a_valid) {
                a_nxt2 = ((const uint2 *)(a8 + a_row * a_stride + it_nxt * 16))[a_col];
            }
        }
        (void) 0; // separate if constexpr from #pragma unroll (nvcc <= 12.6)

        tile_A A[NA_TILES];
        #pragma unroll
        for (int i = 0; i < NA_TILES; ++i) {
            load_ldmatrix_swizzled<WS_STRIDE>(A[i], &smem.mm.ws[BUF][0][0], (wn * (NA_TILES * 16) + i * 16) * WS_STRIDE);
        }
        #pragma unroll
        for (int j = 0; j < NB_FIRST; ++j) {
            tile_B Bt;
            load_ldmatrix_swizzled<AS_STRIDE>(Bt, &smem.mm.as[BUF][0][0], (wm * WARP_M + j * tile_C::J) * AS_STRIDE);
            #pragma unroll
            for (int i = 0; i < NA_TILES; ++i) {
                mma(C[i][j], A[i], Bt);
            }
        }
        if constexpr (DO_NEXT) {
            #pragma unroll
            for (int it_l = 0; it_l < W_ITERS; ++it_l) {
                const int c_col = (w_it0 + it_l) * 4 + ph;
                smem.mm.ws[NXT][w_r0][c_col ^ w_swz0] = decode_step(std::false_type{}, w_lo_nxt[it_l], w_hi_nxt[it_l], t0, wi0, wi0_next, rsh0);
                smem.mm.ws[NXT][w_r1][c_col ^ w_swz1] = decode_step(std::true_type{},  w_lo_nxt[it_l], w_hi_nxt[it_l], t1, wi1, wi1_next, rsh1);
            }
            if (a_in_tile) {
                ((uint2 *)(&smem.mm.as[NXT][a_ar][0]))[a_col_s] = a_nxt2;
            }
        }
        (void) 0; // separate if constexpr from #pragma unroll (nvcc <= 12.6)
        if constexpr (NB_FIRST < NB_TILES) {
            #pragma unroll
            for (int j = NB_FIRST; j < NB_TILES; ++j) {
                tile_B Bt;
                load_ldmatrix_swizzled<AS_STRIDE>(Bt, &smem.mm.as[BUF][0][0], (wm * WARP_M + j * tile_C::J) * AS_STRIDE);
                #pragma unroll
                for (int i = 0; i < NA_TILES; ++i) {
                    mma(C[i][j], A[i], Bt);
                }
            }
        }
        __syncthreads();
    };

    // ntK is always a multiple of 8 (K % 128 == 0), so ping-pong by 4 tiles is exact
    for (int64_t it0 = 0; it0 < ntK - 4; it0 += 4) {
        step_mma(std::integral_constant<int, 0>{}, std::true_type{}, it0 + 2);
        step_mma(std::integral_constant<int, 1>{}, std::true_type{}, it0 + 4);
    }
    step_mma(std::integral_constant<int, 0>{}, std::true_type{},  ntK - 2);
    step_mma(std::integral_constant<int, 1>{}, std::false_type{}, 0);

    const float u_scale = FUSE_HAD128 ? (unit * inv_sqrt_128) : unit;
    const bool col_valid = !CHECK_N || (n0 + lane * 4 < N);
    const float4 sr4 = col_valid ? ((const float4 *)(s_row + n0))[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 sr4_s = make_float4(sr4.x * u_scale, sr4.y * u_scale, sr4.z * u_scale, sr4.w * u_scale);
    const uint32_t sb4 = (FUSE_HAD128 && col_valid) ? ((out_signs[(n0 >> 5) + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu) : 0u;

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
                for (int i = 0; i < NA_TILES; ++i) {
                    #pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const int dm_w = j_base + tile_C::get_j(l);
                        if (dm_w >= mc_local && dm_w < mc_local + 16) {
                            const int dr = dm_w - mc_local;
                            if (m0 + mc + dr < M) {
                                const int r = wn * (NA_TILES * 16) + i * 16 + tile_C::get_i(l);
                                smem.epi[dr][r] = (float) C[i][j].x[l];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Each warp processes one entire 128-element row with zero barriers and 128-bit float4 stores
        for (int dr = warp_id; dr < 16; dr += NWARPS) {
            const int64_t m = m0 + mc + dr;
            if (m < M && col_valid) {
                const float   sc_m  = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
                const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
                const float   c_sub = centre_adj * (float) sa_m;
                float4 v = ((const float4 *)&smem.epi[dr][0])[lane];
                v.x = (v.x - c_sub) * sc_m * sr4_s.x;
                v.y = (v.y - c_sub) * sc_m * sr4_s.y;
                v.z = (v.z - c_sub) * sc_m * sr4_s.z;
                v.w = (v.w - c_sub) * sc_m * sr4_s.w;
                if constexpr (FUSE_HAD128) {
                    v = fitq_hadamard_128_warp(v, lane, 1.0f);
                    if (sb4 & 1u) v.x = -v.x;
                    if (sb4 & 2u) v.y = -v.y;
                    if (sb4 & 4u) v.z = -v.z;
                    if (sb4 & 8u) v.w = -v.w;
                }
                ((float4 *)(dst + m * N + n0))[lane] = v;
            }
        }
        if (mc + 16 < BM && m0 + mc + 16 < M) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(streams, s_row, a8, scale_x, sum_a, out_signs, dst, ntN, ntK, N, K, a_stride, M, centre, unit, inv_sqrt_128);
    NO_DEVICE_CODE;
#endif
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int N_GRPS, int K_WARPS, int OT_PER_WARP, bool FUSE_HAD128>
static __global__ void __launch_bounds__(N_GRPS * K_WARPS * 32, (N_GRPS * K_WARPS <= 16) ? 2 : 1) fitq_mul_mat_v4_m1_kernel(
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
    constexpr int OT_PER_BLOCK = N_GRPS * OT_PER_WARP;

    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    const int64_t ot0 = (int64_t) blockIdx.x * OT_PER_BLOCK;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = (N_GRPS > 1) ? (warp_id / K_WARPS) : 0;
    const int kw      = (N_GRPS > 1) ? (warp_id % K_WARPS) : warp_id;

    const int t0   = lane;
    const int t1   = lane + 32;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int col  = (lane & 3) * 4;

    int start_bit0 = (t0 + 1) * KS_C - L_BITS;
    if (start_bit0 < 0) start_bit0 += B;
    const int wi0      = start_bit0 >> 5;
    const int wi0_next = (wi0 + 1 < WC) ? (wi0 + 1) : 0;
    const int rsh0     = 64 - L_BITS - (start_bit0 & 31);

    const int start_bit1 = (t1 + 1) * KS_C - L_BITS;
    const int wi1        = start_bit1 >> 5;
    const int wi1_next   = (wi1 + 1 < WC) ? (wi1 + 1) : 0;
    const int rsh1       = 64 - L_BITS - (start_bit1 & 31);

    const int ph = lane & 3;
    const uint32_t k0 = K0[ph];
    const uint32_t k1 = K1[ph];

    auto decode_step = [&](auto is_t1_tag, uint32_t w_lo, uint32_t w_hi, int t, int wi, int wi_next, int rsh) -> uint32_t {
        constexpr bool IS_T1 = decltype(is_t1_tag)::value;
        const uint32_t hi32 = ggml_cuda_shfl(w_lo, wi, 32);
        const uint32_t lo32 = ggml_cuda_shfl(w_lo, wi_next, 32);
#if defined(GGML_USE_HIP)
        uint32_t st;
        if constexpr (L_BITS == 32) {
            st = (rsh == 32) ? hi32 : __builtin_amdgcn_alignbit(hi32, lo32, rsh);
        } else if constexpr (L_BITS == 24) {
            st = ((rsh >= 32) ? (hi32 >> (rsh - 32)) : __builtin_amdgcn_alignbit(hi32, lo32, rsh)) & 0xFFFFFFu;
        } else {
            const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
            st = (uint32_t)(pair >> rsh) & ((1u << L_BITS) - 1u);
        }
#else
        const uint64_t pair = ((uint64_t) hi32 << 32) | (uint64_t) lo32;
        uint32_t st = (uint32_t)(pair >> rsh);
        if constexpr (L_BITS < 32) {
            st &= (1u << L_BITS) - 1u;
        }
#endif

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

    int32_t acc0[OT_PER_WARP];
    int32_t acc1[OT_PER_WARP];
    #pragma unroll
    for (int oi = 0; oi < OT_PER_WARP; ++oi) {
        acc0[oi] = 0;
        acc1[oi] = 0;
    }

    const int64_t ot_grp = ot0 + grp * OT_PER_WARP;
    const uint32_t * tile_w = streams + ((int64_t) kw * ntN + ot_grp) * W_WORDS;
    const int64_t tile_stride = (int64_t) K_WARPS * ntN * W_WORDS;
    const int8_t * a8_p = a8 + (int64_t) kw * 16 + col;

    auto load_tiles = [&](const uint32_t * tw_base, uint32_t (&wl)[OT_PER_WARP], uint32_t (&wh)[OT_PER_WARP]) {
        if constexpr (OT_PER_WARP == 2 && W_WORDS == 16) {
            const uint32_t wb = tw_base[lane];
            wl[0] = wb;
            wl[1] = ggml_cuda_shfl_xor(wb, 16, 32);
            wh[0] = 0u;
            wh[1] = 0u;
        } else if constexpr (OT_PER_WARP == 2 && W_WORDS < 16) {
            const uint32_t wb = (lane < 2 * W_WORDS) ? tw_base[lane] : 0u;
            wl[0] = wb;
            wl[1] = ggml_cuda_shfl(wb, (lane + W_WORDS) & 31, 32);
            wh[0] = 0u;
            wh[1] = 0u;
        } else {
            #pragma unroll
            for (int oi = 0; oi < OT_PER_WARP; ++oi) {
                const uint32_t * tw = tw_base + oi * W_WORDS;
                wl[oi] = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
                wh[oi] = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
            }
        }
    };

    int32_t a_packed = 0;
    uint32_t w_lo[OT_PER_WARP];
    uint32_t w_hi[OT_PER_WARP];
    if (kw < ntK) {
        a_packed = *(const int32_t *) a8_p;
        load_tiles(tile_w, w_lo, w_hi);
    }

    for (int64_t it = kw; it < ntK; it += K_WARPS, tile_w += tile_stride, a8_p += K_WARPS * 16) {
        const bool has_nxt = (it + K_WARPS < ntK);
        int32_t a_packed_nxt = 0;
        uint32_t w_lo_nxt[OT_PER_WARP];
        uint32_t w_hi_nxt[OT_PER_WARP];
        if (has_nxt) {
            a_packed_nxt = *(const int32_t *)(a8_p + K_WARPS * 16);
            load_tiles(tile_w + tile_stride, w_lo_nxt, w_hi_nxt);
        }
        #pragma unroll
        for (int oi = 0; oi < OT_PER_WARP; ++oi) {
            const uint32_t q0 = decode_step(std::false_type{}, w_lo[oi], w_hi[oi], t0, wi0, wi0_next, rsh0);
            const uint32_t q1 = decode_step(std::true_type{},  w_lo[oi], w_hi[oi], t1, wi1, wi1_next, rsh1);
            acc0[oi] = ggml_cuda_dp4a((int32_t) q0, a_packed, acc0[oi]);
            acc1[oi] = ggml_cuda_dp4a((int32_t) q1, a_packed, acc1[oi]);
        }
        if (has_nxt) {
            a_packed = a_packed_nxt;
            #pragma unroll
            for (int oi = 0; oi < OT_PER_WARP; ++oi) {
                w_lo[oi] = w_lo_nxt[oi];
                w_hi[oi] = w_hi_nxt[oi];
            }
        }
    }

    __shared__ int32_t red[OT_PER_BLOCK * 16][K_WARPS + 1];

    #pragma unroll
    for (int oi = 0; oi < OT_PER_WARP; ++oi) {
        int32_t v0 = acc0[oi];
        int32_t v1 = acc1[oi];
        v0 += ggml_cuda_shfl_xor(v0, 1);
        v0 += ggml_cuda_shfl_xor(v0, 2);
        v1 += ggml_cuda_shfl_xor(v1, 1);
        v1 += ggml_cuda_shfl_xor(v1, 2);
        if ((lane & 3) == 0) {
            const int base_r = (grp * OT_PER_WARP + oi) * 16;
            red[base_r + row0][kw] = v0;
            red[base_r + row1][kw] = v1;
        }
    }
    __syncthreads();

    const int tid = threadIdx.x;
    const float c_sub = centre_adj * (float) sum_a[0];
    const float sc_u  = scale_x[0] * (FUSE_HAD128 ? (unit * inv_sqrt_128) : unit);

    if constexpr (FUSE_HAD128) {
        // Single warp reduces 128 elements (4 per lane) and runs H_128 in registers with zero extra barriers
        if (warp_id == 0) {
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            const int r0 = lane * 4;
            #pragma unroll
            for (int i = 0; i < K_WARPS; ++i) {
                s0 += red[r0 + 0][i];
                s1 += red[r0 + 1][i];
                s2 += red[r0 + 2][i];
                s3 += red[r0 + 3][i];
            }
            const int64_t g0 = ot0 * 16;
            const float4 sr4 = ((const float4 *)(s_row + g0))[lane];
            float4 v = make_float4(
                ((float) s0 - c_sub) * sc_u * sr4.x,
                ((float) s1 - c_sub) * sc_u * sr4.y,
                ((float) s2 - c_sub) * sc_u * sr4.z,
                ((float) s3 - c_sub) * sc_u * sr4.w);
            v = fitq_hadamard_128_warp(v, lane, 1.0f);
            const uint32_t sb4 = (out_signs[(g0 >> 5) + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
            if (sb4 & 1u) v.x = -v.x;
            if (sb4 & 2u) v.y = -v.y;
            if (sb4 & 4u) v.z = -v.z;
            if (sb4 & 8u) v.w = -v.w;
            ((float4 *)(dst + g0))[lane] = v;
        }
    } else {
        if (tid < OT_PER_BLOCK * 16) {
            int32_t sum = 0;
            #pragma unroll
            for (int i = 0; i < K_WARPS; ++i) {
                sum += red[tid][i];
            }
            const int64_t out_row = ot0 * 16 + tid;
            dst[out_row] = ((float) sum - c_sub) * sc_u * s_row[out_row];
        }
    }
}

#if defined(GGML_USE_HIP)
using fitq_i32x2_t = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using fitq_i32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS>
static __device__ __forceinline__ fitq_i32x2_t fitq_decode_pair_gfx12(int lane, uint32_t w_lo, uint32_t w_hi) {
    constexpr int B  = 64 * KS_C;
    constexpr int WC = B / 32;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);

    const int r      = lane & 15;
    const int c_half = lane >> 4;
    const int t_a    = r * 4 + c_half * 2;

    const uint32_t k0_a = c_half ? 0x67BC822Du : 0xA4B0A0D3u;
    const uint32_t k0_b = c_half ? 0xED744423u : 0x56A38BFBu;
    const uint32_t k1_a = c_half ? 0x30541CA5u : 0xCA260199u;
    const uint32_t k1_b = c_half ? 0x6764AA37u : 0xE0A3BAE7u;

    uint32_t st_a, st_b;
    if constexpr (KS_C == 8 && L_BITS == 32) {
        int sb_a = (t_a + 1) * 8 - 32;
        if (sb_a < 0) sb_a += 512;
        const int wi   = sb_a >> 5;
        const int wi_n = (wi + 1 < 16) ? (wi + 1) : 0;
        const int rsh  = 32 - (sb_a & 31); // strictly 24 or 8
        const uint32_t hi32 = ggml_cuda_shfl(w_lo, wi, 32);
        const uint32_t lo32 = ggml_cuda_shfl(w_lo, wi_n, 32);
        st_a = __builtin_amdgcn_alignbit(hi32, lo32, rsh);
        st_b = (rsh == 24) ? __builtin_amdgcn_alignbit(hi32, lo32, 16) : lo32;
    } else {
        auto extract_l = [](uint32_t hi, uint32_t lo, int bit) -> uint32_t {
            if constexpr (L_BITS == 32) {
                return (bit == 0) ? hi : __builtin_amdgcn_alignbit(hi, lo, 32 - bit);
            } else if constexpr (L_BITS == 24) {
                return ((bit <= 8) ? (hi >> (8 - bit)) : __builtin_amdgcn_alignbit(hi, lo, 40 - bit)) & 0xFFFFFFu;
            } else {
                const int rsh = 64 - L_BITS - bit;
                return (uint32_t)((((uint64_t) hi << 32) | (uint64_t) lo) >> rsh) & ((1u << L_BITS) - 1u);
            }
        };

        int sb_a = (t_a + 1) * KS_C - L_BITS;
        if (sb_a < 0) sb_a += B;
        const int wi_a    = sb_a >> 5;
        const int bit_a   = sb_a & 31;
        const int wi_a_n  = (wi_a + 1 < WC) ? (wi_a + 1) : 0;
        const int wi_a_nn = (wi_a_n + 1 < WC) ? (wi_a_n + 1) : 0;

        // 3-shuffle word sharing: t_b = t_a + 1 advances by KS_C (< 32) bits
        const uint32_t hi_a = ggml_cuda_shfl(w_lo, wi_a, 32);
        const uint32_t lo_a = ggml_cuda_shfl(w_lo, wi_a_n, 32);
        const uint32_t lo2  = ggml_cuda_shfl(w_lo, wi_a_nn, 32);

        const bool cross    = (bit_a + KS_C >= 32);
        const uint32_t hi_b = cross ? lo_a : hi_a;
        const uint32_t lo_b = cross ? lo2  : lo_a;
        const int bit_b     = cross ? (bit_a + KS_C - 32) : (bit_a + KS_C);

        st_a = extract_l(hi_a, lo_a, bit_a);
        st_b = extract_l(hi_b, lo_b, bit_b);
    }

    const uint32_t Aa = st_a * k0_a;
    const uint32_t Ab = st_b * k0_b;
    uint32_t cw_a = (Aa & 0x0F0F0F0Fu) + ((Aa >> 4) & 0x0F0F0F0Fu);
    uint32_t cw_b = (Ab & 0x0F0F0F0Fu) + ((Ab >> 4) & 0x0F0F0F0Fu);
    if constexpr (MODE_ID == 2) {
        cw_a += (st_a * k1_a) & 0x0F0F0F0Fu;
        cw_b += (st_b * k1_b) & 0x0F0F0F0Fu;
    } else if constexpr (MODE_ID == 3) {
        const uint32_t Ba = st_a * k1_a;
        const uint32_t Bb = st_b * k1_b;
        cw_a += (Ba & 0x0F0F0F0Fu) + ((Ba >> 4) & 0x0F0F0F0Fu);
        cw_b += (Bb & 0x0F0F0F0Fu) + ((Bb >> 4) & 0x0F0F0F0Fu);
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

    uint32_t fw_a = 0u;
    uint32_t fw_b = 0u;
    if constexpr (F_BITS == 1) {
        const uint32_t u = shfl_w(WC + (t_a >> 3));
        const int s = t_a & 7;
        fw_a = (u >> s) & 0x01010101u;
        fw_b = (u >> (s + 1)) & 0x01010101u;
    } else if constexpr (F_BITS == 2) {
        const uint32_t u = shfl_w(WC + (t_a >> 2));
        const int sh = 2 * (t_a & 3);
        fw_a = (u >> sh) & 0x03030303u;
        fw_b = (u >> (sh + 2)) & 0x03030303u;
    } else if constexpr (F_BITS == 3) {
        const int g = t_a >> 3;
        const int s = t_a & 7; // always 0, 2, 4, or 6
        const uint32_t u0 = shfl_w(WC + 3 * g + 0);
        const uint32_t u1 = shfl_w(WC + 3 * g + 1);
        const uint32_t u2 = shfl_w(WC + 3 * g + 2);
        if (s == 0) {
            fw_a = u0 & 0x07070707u;
            fw_b = (u0 >> 3) & 0x07070707u;
        } else if (s == 2) {
            fw_a = u1 & 0x07070707u;
            fw_b = (u1 >> 3) & 0x07070707u;
        } else if (s == 4) {
            fw_a = u2 & 0x07070707u;
            fw_b = (u2 >> 3) & 0x07070707u;
        } else {
            fw_a = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fw_b = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    } else if constexpr (F_BITS == 4) {
        const uint32_t u = shfl_w(WC + (t_a >> 1));
        fw_a = u & 0x0F0F0F0Fu;
        fw_b = (u >> 4) & 0x0F0F0F0Fu;
    }

    uint32_t q_a = (uint32_t) SC * cw_a + (uint32_t) DELTA * fw_a;
    uint32_t q_b = (uint32_t) SC * cw_b + (uint32_t) DELTA * fw_b;
    if constexpr (SIGNED_SHIFT) {
        q_a ^= 0x80808080u;
        q_b ^= 0x80808080u;
    }
    return fitq_i32x2_t{ (int) q_a, (int) q_b };
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int N_GRPS, int K_WARPS, int OT_PER_WARP, int BM, bool FUSE_HAD128>
static __global__ void __launch_bounds__(N_GRPS * K_WARPS * 32, (N_GRPS * K_WARPS <= 16) ? 2 : 1) fitq_mul_mat_v4_gfx12_small_m_wmma_kernel(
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
        int64_t          a_stride,
        int64_t          M,
        float            centre,
        float            unit,
        float            inv_sqrt_128) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    constexpr int OT_PER_BLOCK = N_GRPS * OT_PER_WARP;
    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    const int64_t ot0 = (int64_t) blockIdx.x * OT_PER_BLOCK;
    const int64_t m0  = (int64_t) blockIdx.y * BM;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int grp     = (N_GRPS > 1) ? (warp_id / K_WARPS) : 0;
    const int kw      = (N_GRPS > 1) ? (warp_id % K_WARPS) : warp_id;
    const int lane_m  = lane & 15;
    const int c_half  = lane >> 4;

    fitq_i32x8_t acc[OT_PER_WARP];
    #pragma unroll
    for (int oi = 0; oi < OT_PER_WARP; ++oi) {
        acc[oi] = fitq_i32x8_t{ 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int64_t ot_grp = ot0 + grp * OT_PER_WARP;
    const uint32_t * tile_w = streams + ((int64_t) kw * ntN + ot_grp) * W_WORDS;
    const int64_t tile_stride = (int64_t) K_WARPS * ntN * W_WORDS;
    const bool m_valid = (m0 + lane_m < M);
    const int64_t m_clamped = m_valid ? (m0 + lane_m) : (M - 1);
    const int8_t * a8_p = a8 + m_clamped * a_stride + (int64_t) kw * 16 + c_half * 8;

    auto load_tiles = [&](const uint32_t * tw_base, uint32_t (&wl)[OT_PER_WARP], uint32_t (&wh)[OT_PER_WARP]) {
        if constexpr (OT_PER_WARP == 2 && W_WORDS == 16) {
            const uint32_t wb = tw_base[lane];
            wl[0] = wb;
            wl[1] = ggml_cuda_shfl_xor(wb, 16, 32);
            wh[0] = 0u;
            wh[1] = 0u;
        } else if constexpr (OT_PER_WARP == 2 && W_WORDS < 16) {
            const uint32_t wb = (lane < 2 * W_WORDS) ? tw_base[lane] : 0u;
            wl[0] = wb;
            wl[1] = ggml_cuda_shfl(wb, (lane + W_WORDS) & 31, 32);
            wh[0] = 0u;
            wh[1] = 0u;
        } else {
            #pragma unroll
            for (int oi = 0; oi < OT_PER_WARP; ++oi) {
                const uint32_t * tw = tw_base + oi * W_WORDS;
                wl[oi] = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
                wh[oi] = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
            }
        }
    };

    uint2 b2 = make_uint2(0u, 0u);
    uint32_t w_lo[OT_PER_WARP];
    uint32_t w_hi[OT_PER_WARP];
    if (kw < ntK) {
        b2 = m_valid ? *(const uint2 *) a8_p : make_uint2(0u, 0u);
        load_tiles(tile_w, w_lo, w_hi);
    }

    for (int64_t it = kw; it < ntK; it += K_WARPS, tile_w += tile_stride, a8_p += K_WARPS * 16) {
        const bool has_nxt = (it + K_WARPS < ntK);
        uint2 b2_nxt = make_uint2(0u, 0u);
        uint32_t w_lo_nxt[OT_PER_WARP];
        uint32_t w_hi_nxt[OT_PER_WARP];
        if (has_nxt) {
            b2_nxt = m_valid ? *(const uint2 *)(a8_p + K_WARPS * 16) : make_uint2(0u, 0u);
            load_tiles(tile_w + tile_stride, w_lo_nxt, w_hi_nxt);
        }

        const fitq_i32x2_t b_vec = { (int) b2.x, (int) b2.y };
        #pragma unroll
        for (int oi = 0; oi < OT_PER_WARP; ++oi) {
            const fitq_i32x2_t a_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w_lo[oi], w_hi[oi]);
            acc[oi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_vec, true, b_vec, acc[oi], false);
        }

        if (has_nxt) {
            b2 = b2_nxt;
            #pragma unroll
            for (int oi = 0; oi < OT_PER_WARP; ++oi) {
                w_lo[oi] = w_lo_nxt[oi];
                w_hi[oi] = w_hi_nxt[oi];
            }
        }
    }

    constexpr int RED_BM = (BM >= 8) ? 4 : BM;
    __shared__ int32_t red[RED_BM][OT_PER_BLOCK * 16][K_WARPS + 1];

    for (int m_off = 0; m_off < BM; m_off += RED_BM) {
        if (m0 + m_off >= M) {
            break;
        }
        if (lane_m >= m_off && lane_m < m_off + RED_BM) {
            const int rm = lane_m - m_off;
            #pragma unroll
            for (int oi = 0; oi < OT_PER_WARP; ++oi) {
                const int base_r = (grp * OT_PER_WARP + oi) * 16 + c_half * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    red[rm][base_r + l][kw] = acc[oi][l];
                }
            }
        }
        __syncthreads();

        if constexpr (FUSE_HAD128) {
            if (warp_id < RED_BM) {
                const int64_t m = m0 + m_off + warp_id;
                if (m < M) {
                    const float   sc_m  = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
                    const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
                    const float   c_sub = centre_adj * (float) sa_m;
                    const float   sc_u  = sc_m * unit * inv_sqrt_128;

                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    const int r0 = lane * 4;
                    #pragma unroll
                    for (int i = 0; i < K_WARPS; ++i) {
                        s0 += red[warp_id][r0 + 0][i];
                        s1 += red[warp_id][r0 + 1][i];
                        s2 += red[warp_id][r0 + 2][i];
                        s3 += red[warp_id][r0 + 3][i];
                    }
                    const int64_t g0 = ot0 * 16;
                    const float4 sr4 = ((const float4 *)(s_row + g0))[lane];
                    float4 v = make_float4(
                        ((float) s0 - c_sub) * sc_u * sr4.x,
                        ((float) s1 - c_sub) * sc_u * sr4.y,
                        ((float) s2 - c_sub) * sc_u * sr4.z,
                        ((float) s3 - c_sub) * sc_u * sr4.w);
                    v = fitq_hadamard_128_warp(v, lane, 1.0f);
                    const uint32_t sb4 = (out_signs[(g0 >> 5) + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
                    if (sb4 & 1u) v.x = -v.x;
                    if (sb4 & 2u) v.y = -v.y;
                    if (sb4 & 4u) v.z = -v.z;
                    if (sb4 & 8u) v.w = -v.w;
                    ((float4 *)(dst + m * N + g0))[lane] = v;
                }
            }
        } else {
            constexpr int TOTAL_OUT = RED_BM * OT_PER_BLOCK * 16;
            constexpr int ROWS_PER_BLK = OT_PER_BLOCK * 16;
            for (int idx = threadIdx.x; idx < TOTAL_OUT; idx += blockDim.x) {
                const int b = idx / ROWS_PER_BLK;
                const int r = idx % ROWS_PER_BLK;
                const int64_t m = m0 + m_off + b;
                if (m < M) {
                    const float   sc_m  = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
                    const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
                    const float   c_sub = centre_adj * (float) sa_m;
                    const float   sc_u  = sc_m * unit;
                    int32_t sum = 0;
                    #pragma unroll
                    for (int i = 0; i < K_WARPS; ++i) {
                        sum += red[b][r][i];
                    }
                    const int64_t out_row = ot0 * 16 + r;
                    dst[m * N + out_row] = ((float) sum - c_sub) * sc_u * s_row[out_row];
                }
            }
        }

        if (m_off + RED_BM < BM && m0 + m_off + RED_BM < M) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(streams, s_row, a8, scale_x, sum_a, out_signs, dst, ntN, ntK, N, K, a_stride, M, centre, unit, inv_sqrt_128);
    NO_DEVICE_CODE;
#endif
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS, int BM, bool FUSE_HAD128>
static __global__ void __launch_bounds__(256, (BM == 64) ? 4 : 2) fitq_mul_mat_v4_gfx12_prefill_wmma_kernel(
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
        int64_t          a_stride,
        int64_t          M,
        float            centre,
        float            unit,
        float            inv_sqrt_128) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    constexpr int NWARPS   = 8;
    constexpr int NB_TILES = BM / 16;
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    // zero weight LDS: double-buffered bank-conflict-free BK=32 activations (4 KB for BM=64, 8 KB for BM=128)
    __shared__ union {
        uint2 as[2][2][BM][2];
        float epi[16][132];
    } smem;

    const int lane     = threadIdx.x; // 0..31
    const int warp_id  = threadIdx.y; // 0..7 (1 ot tile per warp = 128 rows total)
    const int tid_flat = warp_id * 32 + lane;
    const int lane_m   = lane & 15;
    const int c_half   = lane >> 4;
    const int a_col_r  = c_half ^ ((lane_m >> 3) & 1);

    // 2D CTA swizzling for Infinity Cache weight reuse across M-tiles
    const int grid_n = (int) gridDim.x;
    const int grid_m = (int) gridDim.y;
    const int linear_id = (int) blockIdx.y * grid_n + (int) blockIdx.x;
    constexpr int SWIZZLE_N = 8;
    const int group_size = SWIZZLE_N * grid_m;
    const int group_id   = linear_id / group_size;
    const int in_group   = linear_id - group_id * group_size;
    const int group_n_start = group_id * SWIZZLE_N;
    const int blk_n = group_n_start + (in_group / grid_m);
    const int blk_m = in_group % grid_m;

    const int64_t ot0 = (int64_t) blk_n * 8;
    const int64_t n0  = ot0 * 16;
    const int64_t m0  = (int64_t) blk_m * BM;

    fitq_i32x8_t C[NB_TILES];
    #pragma unroll
    for (int j = 0; j < NB_TILES; ++j) {
        C[j] = fitq_i32x8_t{ 0, 0, 0, 0, 0, 0, 0, 0 };
    }

    const int64_t tile_it_stride = ntN * W_WORDS;
    const uint32_t * tile_w = streams + (ot0 + warp_id) * W_WORDS;

    const int a_row_l = tid_flat >> 1; // 0..127
    const int a_col_l = tid_flat & 1;  // 0..1 (selects k_sub = 0 or 1, 16 bytes each)
    const int a_sw    = (a_row_l >> 3) & 1;
    const int64_t a_gm_raw = m0 + a_row_l;
    const int64_t a_gm     = (a_gm_raw < M) ? a_gm_raw : (M - 1);
    const bool a_in        = (a_row_l < BM);

    auto load_w = [&](const uint32_t * p, uint32_t & lo, uint32_t & hi) {
        if constexpr (W_WORDS == 16) {
            lo = p[lane & 15];
            hi = 0u;
        } else if constexpr (W_WORDS == 32) {
            lo = p[lane];
            hi = 0u;
        } else if constexpr (W_WORDS < 32) {
            lo = p[(lane < W_WORDS) ? lane : 0];
            hi = 0u;
        } else {
            lo = p[lane];
            hi = p[(lane + 32 < W_WORDS) ? (lane + 32) : 0];
        }
    };

    auto store_a4 = [&](int buf, uint4 v4) {
        if constexpr (BM == 128) {
            smem.as[buf][a_col_l][a_row_l][0 ^ a_sw] = make_uint2(v4.x, v4.y);
            smem.as[buf][a_col_l][a_row_l][1 ^ a_sw] = make_uint2(v4.z, v4.w);
        } else if (a_in) {
            smem.as[buf][a_col_l][a_row_l][0 ^ a_sw] = make_uint2(v4.x, v4.y);
            smem.as[buf][a_col_l][a_row_l][1 ^ a_sw] = make_uint2(v4.z, v4.w);
        }
    };

    const uint32_t * tw_p = tile_w;
    const int8_t * a8_row = a8 + a_gm * a_stride;
    uint32_t w_lo, w_hi;
    load_w(tw_p, w_lo, w_hi);
    const uint4 a_init = ((const uint4 *) a8_row)[a_col_l];
    store_a4(0, a_init);
    __syncthreads();

    for (int64_t it = 0; it < ntK - 2; it += 2) {
        const int cur = (int)((it >> 1) & 1);
        const int nxt = cur ^ 1;

        tw_p += tile_it_stride;
        a8_row += 32;
        const uint4 a_nxt = ((const uint4 *) a8_row)[a_col_l];
        uint32_t w1_lo, w1_hi;
        load_w(tw_p, w1_lo, w1_hi);

        uint2 b_tiles[NB_TILES];
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            b_tiles[j] = smem.as[cur][0][j * 16 + lane_m][a_col_r];
        }
        const fitq_i32x2_t a0_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w_lo, w_hi);
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            const fitq_i32x2_t b_vec = { (int) b_tiles[j].x, (int) b_tiles[j].y };
            C[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_vec, true, b_vec, C[j], false);
        }

        tw_p += tile_it_stride;
        load_w(tw_p, w_lo, w_hi);

        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            b_tiles[j] = smem.as[cur][1][j * 16 + lane_m][a_col_r];
        }
        const fitq_i32x2_t a1_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w1_lo, w1_hi);
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            const fitq_i32x2_t b_vec = { (int) b_tiles[j].x, (int) b_tiles[j].y };
            C[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_vec, true, b_vec, C[j], false);
        }

        store_a4(nxt, a_nxt);
        __syncthreads();
    }

    {
        const int cur = (int)(((ntK - 2) >> 1) & 1);
        tw_p += tile_it_stride;
        uint32_t w1_lo, w1_hi;
        load_w(tw_p, w1_lo, w1_hi);

        uint2 b_tiles[NB_TILES];
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            b_tiles[j] = smem.as[cur][0][j * 16 + lane_m][a_col_r];
        }
        const fitq_i32x2_t a0_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w_lo, w_hi);
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            const fitq_i32x2_t b_vec = { (int) b_tiles[j].x, (int) b_tiles[j].y };
            C[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_vec, true, b_vec, C[j], false);
        }

        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            b_tiles[j] = smem.as[cur][1][j * 16 + lane_m][a_col_r];
        }
        const fitq_i32x2_t a1_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w1_lo, w1_hi);
        #pragma unroll
        for (int j = 0; j < NB_TILES; ++j) {
            const fitq_i32x2_t b_vec = { (int) b_tiles[j].x, (int) b_tiles[j].y };
            C[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_vec, true, b_vec, C[j], false);
        }
        __syncthreads();
    }

    const float u_scale = FUSE_HAD128 ? (unit * inv_sqrt_128) : unit;

    for (int j = 0; j < NB_TILES; ++j) {
        const int mc = j * 16;
        if (m0 + mc >= M) {
            break;
        }
        if (m0 + mc + lane_m < M) {
            const int r_base = warp_id * 16 + c_half * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                smem.epi[lane_m][r_base + l] = (float) C[j][l];
            }
        }
        __syncthreads();

        for (int dr = warp_id; dr < 16; dr += NWARPS) {
            const int64_t m = m0 + mc + dr;
            if (m < M) {
                const float   sc_m  = (scale_x != nullptr) ? scale_x[m] : *(const float   *)(a8 + m * a_stride + K);
                const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[m]   : *(const int32_t *)(a8 + m * a_stride + K + 4);
                const float   c_sub = centre_adj * (float) sa_m;
                const float4 sr4 = ((const float4 *)(s_row + n0))[lane];
                float4 v = ((const float4 *)&smem.epi[dr][0])[lane];
                v.x = (v.x - c_sub) * sc_m * (sr4.x * u_scale);
                v.y = (v.y - c_sub) * sc_m * (sr4.y * u_scale);
                v.z = (v.z - c_sub) * sc_m * (sr4.z * u_scale);
                v.w = (v.w - c_sub) * sc_m * (sr4.w * u_scale);
                if constexpr (FUSE_HAD128) {
                    const uint32_t sb4 = (out_signs[(n0 >> 5) + (lane >> 3)] >> ((lane & 7) * 4)) & 0xFu;
                    v = fitq_hadamard_128_warp(v, lane, 1.0f);
                    if (sb4 & 1u) v.x = -v.x;
                    if (sb4 & 2u) v.y = -v.y;
                    if (sb4 & 4u) v.z = -v.z;
                    if (sb4 & 8u) v.w = -v.w;
                }
                ((float4 *)(dst + m * N + n0))[lane] = v;
            }
        }
        if (j + 1 < NB_TILES && m0 + mc + 16 < M) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(streams, s_row, a8, scale_x, sum_a, out_signs, dst, ntN, ntK, N, K, a_stride, M, centre, unit, inv_sqrt_128);
    NO_DEVICE_CODE;
#endif
}
#endif // defined(GGML_USE_HIP)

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
    const bool       x_is_i8 = (x->type == GGML_TYPE_I8);
    const float    * x_ptr  = x_is_i8 ? nullptr : (const float *) x->data;
    const int8_t   * x_i8   = x_is_i8 ? (const int8_t *) x->data : nullptr;
    const int64_t    a_stride = x_is_i8 ? (K + 16) : K;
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
#if defined(GGML_USE_HIP)
    // Native gfx1200 (RDNA4) zero-LDS register-direct WMMA paths
    if (ci.V == 4 && M >= 2 && (K % 128 == 0) && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc))) {
        const bool can_gfx12_prefill = (M >= 17 && (ntN % 8 == 0));
        const bool can_gfx12_small_m = (M <= 16 && ((ntN % 4 == 0) || ntN < 64));
        if (can_gfx12_prefill || can_gfx12_small_m) {
            ggml_cuda_pool_alloc<int8_t>  a8_alloc(ctx.pool());
            ggml_cuda_pool_alloc<float>   sc_alloc(ctx.pool());
            ggml_cuda_pool_alloc<int32_t> sa_alloc(ctx.pool());
            const int8_t  * a8_ptr = x_i8;
            const float   * sc_ptr = nullptr;
            const int32_t * sa_ptr = nullptr;

            if (!x_is_i8) {
                a8_alloc.alloc((size_t)(K * M));
                sc_alloc.alloc((size_t) M);
                sa_alloc.alloc((size_t) M);
                fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
                    x_ptr, a8_alloc.get(), sc_alloc.get(), sa_alloc.get(), K);
                a8_ptr = a8_alloc.get();
                sc_ptr = sc_alloc.get();
                sa_ptr = sa_alloc.get();
            }

            const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
            const bool fuse_had128 = (os_ptr != nullptr && rot_out == 128 && ntN >= 64 && (ntN % 8 == 0));

            auto launch_gfx12_prefill = [&](auto tag, auto bm_tag, auto had_tag) {
                constexpr int  CID = decltype(tag)::value;
                constexpr int  BM  = decltype(bm_tag)::value;
                constexpr bool HAD = decltype(had_tag)::value;
                dim3 grid((uint32_t)(ntN / 8), (uint32_t)((M + BM - 1) / BM), 1);
                dim3 block(32, 8, 1);
                if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<1, 32,  7, 0, 1, 0, 14, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<2, 32,  8, 0, 1, 0, 16, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<2, 32, 10, 0, 1, 0, 20, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<1, 32,  8, 1, 1, 8, 24, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<1, 24,  6, 2, 1, 4, 28, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<2, 32,  8, 2, 1, 4, 32, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<2, 32, 10, 2, 1, 4, 36, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<2, 32,  8, 3, 4, 7, 40, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<2, 24,  6, 4, 3, 4, 44, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_gfx12_prefill_wmma_kernel<3, 32,  8, 4, 3, 4, 48, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (!HAD) {
                    apply_out_hadamard();
                }
            };

            auto launch_gfx12_small = [&](auto tag, auto ng_tag, auto kw_tag, auto otp_tag, auto bm_tag, auto had_tag) {
                constexpr int  CID = decltype(tag)::value;
                constexpr int  NG  = decltype(ng_tag)::value;
                constexpr int  KW  = decltype(kw_tag)::value;
                constexpr int  OTP = decltype(otp_tag)::value;
                constexpr int  BM  = decltype(bm_tag)::value;
                constexpr bool HAD = decltype(had_tag)::value;
                dim3 grid((uint32_t)(ntN / (NG * OTP)), (uint32_t)((M + BM - 1) / BM), 1);
                dim3 block((uint32_t)(NG * KW * 32), 1, 1);
                if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<1, 32,  7, 0, 1, 0, 14, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<2, 32,  8, 0, 1, 0, 16, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<2, 32, 10, 0, 1, 0, 20, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<1, 32,  8, 1, 1, 8, 24, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<1, 24,  6, 2, 1, 4, 28, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<2, 32,  8, 2, 1, 4, 32, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<2, 32, 10, 2, 1, 4, 36, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<2, 32,  8, 3, 4, 7, 40, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<2, 24,  6, 4, 3, 4, 44, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_gfx12_small_m_wmma_kernel<3, 32,  8, 4, 3, 4, 48, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
                if constexpr (!HAD) {
                    apply_out_hadamard();
                }
            };

            auto launch_gfx12 = [&](auto tag) {
                if (can_gfx12_prefill) {
                    if (M >= 96) {
                        if (fuse_had128) launch_gfx12_prefill(tag, std::integral_constant<int, 128>{}, std::true_type{});
                        else             launch_gfx12_prefill(tag, std::integral_constant<int, 128>{}, std::false_type{});
                    } else {
                        if (fuse_had128) launch_gfx12_prefill(tag, std::integral_constant<int,  64>{}, std::true_type{});
                        else             launch_gfx12_prefill(tag, std::integral_constant<int,  64>{}, std::false_type{});
                    }
                } else {
                    if (M <= 8) {
                        if (fuse_had128) {
                            if (ntN <= 256) launch_gfx12_small(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::true_type{});
                            else            launch_gfx12_small(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::true_type{});
                        } else if (ntN >= 64 && ntN <= 512 && (ntN % 2 == 0)) {
                            launch_gfx12_small(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::false_type{});
                        } else if (ntN > 512 && (ntN % 4 == 0)) {
                            launch_gfx12_small(tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::false_type{});
                        } else {
                            launch_gfx12_small(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, std::false_type{});
                        }
                    } else {
                        if (fuse_had128) {
                            launch_gfx12_small(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 16>{}, std::true_type{});
                        } else if (ntN >= 64 && (ntN % 4 == 0)) {
                            launch_gfx12_small(tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 16>{}, std::false_type{});
                        } else {
                            launch_gfx12_small(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{}, std::false_type{});
                        }
                    }
                }
            };

            switch (code_id) {
                case GGML_FITQ_CODE_FQ1P75: launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ1P75>{}); return;
                case GGML_FITQ_CODE_FQ2:    launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ2>{});    return;
                case GGML_FITQ_CODE_FQ2P5:  launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ2P5>{});  return;
                case GGML_FITQ_CODE_FQ3:    launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ3>{});    return;
                case GGML_FITQ_CODE_FQ3P5:  launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ3P5>{});  return;
                case GGML_FITQ_CODE_FQ4:    launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ4>{});    return;
                case GGML_FITQ_CODE_FQ4P5:  launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ4P5>{});  return;
                case GGML_FITQ_CODE_FQ5:    launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ5>{});    return;
                case GGML_FITQ_CODE_FQ5P5:  launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ5P5>{});  return;
                case GGML_FITQ_CODE_FQ6:    launch_gfx12(std::integral_constant<int, GGML_FITQ_CODE_FQ6>{});    return;
                default: break;
            }
        }
    }
#endif // defined(GGML_USE_HIP)
    if (ci.V == 4 && M >= 9 && (ntN % 8 == 0 || M <= 16) && (K % 128 == 0) && (turing_mma_available(cc) || amd_wmma_available(cc))) {
        ggml_cuda_pool_alloc<int8_t>  a8_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float>   sc_alloc(ctx.pool());
        ggml_cuda_pool_alloc<int32_t> sa_alloc(ctx.pool());
        const int8_t  * a8_ptr = x_i8;
        const float   * sc_ptr = nullptr;
        const int32_t * sa_ptr = nullptr;

        if (!x_is_i8) {
            a8_alloc.alloc((size_t)(K * M));
            sc_alloc.alloc((size_t) M);
            sa_alloc.alloc((size_t) M);
            fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
                x_ptr, a8_alloc.get(), sc_alloc.get(), sa_alloc.get(), K);
            a8_ptr = a8_alloc.get();
            sc_ptr = sc_alloc.get();
            sa_ptr = sa_alloc.get();
        }

        const bool fuse_had128 = (os_ptr != nullptr && rot_out == 128 && (ntN % 8 == 0));
        const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);

        auto launch_mma_cfg = [&](auto tag, auto bm_tag, auto nw_tag, auto had_tag) {
            constexpr int  CID = decltype(tag)::value;
            constexpr int  BM  = decltype(bm_tag)::value;
            constexpr int  NW  = decltype(nw_tag)::value;
            constexpr bool HAD = decltype(had_tag)::value;
            dim3 grid((uint32_t)((ntN + 7) / 8), (uint32_t)((M + BM - 1) / BM), 1);
            dim3 block(32, NW, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_mma_kernel<1, 32,  7, 0, 1, 0, 14, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_mma_kernel<2, 32,  8, 0, 1, 0, 16, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_mma_kernel<2, 32, 10, 0, 1, 0, 20, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_mma_kernel<1, 32,  8, 1, 1, 8, 24, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_mma_kernel<1, 24,  6, 2, 1, 4, 28, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_mma_kernel<2, 32,  8, 2, 1, 4, 32, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_mma_kernel<2, 32, 10, 2, 1, 4, 36, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_mma_kernel<2, 32,  8, 3, 4, 7, 40, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_mma_kernel<2, 24,  6, 4, 3, 4, 44, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_mma_kernel<3, 32,  8, 4, 3, 4, 48, BM, NW, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (!HAD) {
                apply_out_hadamard();
            }
        };

        auto launch_mma = [&](auto tag) {
            if (M >= 96) {
                if (fuse_had128) launch_mma_cfg(tag, std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{}, std::true_type{});
                else             launch_mma_cfg(tag, std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{}, std::false_type{});
            } else if (M >= 17) {
                if (fuse_had128) launch_mma_cfg(tag, std::integral_constant<int,  64>{}, std::integral_constant<int,  8>{}, std::true_type{});
                else             launch_mma_cfg(tag, std::integral_constant<int,  64>{}, std::integral_constant<int,  8>{}, std::false_type{});
            } else {
                if (fuse_had128) launch_mma_cfg(tag, std::integral_constant<int,  16>{}, std::integral_constant<int,  8>{}, std::true_type{});
                else             launch_mma_cfg(tag, std::integral_constant<int,  16>{}, std::integral_constant<int,  8>{}, std::false_type{});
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
        ggml_cuda_pool_alloc<int8_t>  a8_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float>   sc_alloc(ctx.pool());
        ggml_cuda_pool_alloc<int32_t> sa_alloc(ctx.pool());
        const int8_t  * a8_ptr = x_i8;
        const float   * sc_ptr = nullptr;
        const int32_t * sa_ptr = nullptr;

        if (!x_is_i8) {
            a8_alloc.alloc((size_t)(K * M));
            sc_alloc.alloc((size_t) M);
            sa_alloc.alloc((size_t) M);
            fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
                x_ptr, a8_alloc.get(), sc_alloc.get(), sa_alloc.get(), K);
            a8_ptr = a8_alloc.get();
            sc_ptr = sc_alloc.get();
            sa_ptr = sa_alloc.get();
        }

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
                              a8_ptr,        CUDA_R_8I,  (int) a_stride,
                    &beta_i,  acc_i32.get(), CUDA_R_32I, (int) cur_N,
                    CUBLAS_COMPUTE_32I,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                if (fuse_had128 && (cur_N % 128 == 0)) {
                    dim3 e_grid((uint32_t)(cur_N / 128), (uint32_t)((M + 3) / 4), 1);
                    fitq_i32_epilogue_had128_kernel<<<e_grid, 128, 0, ctx.stream()>>>(
                        acc_i32.get(), s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, N, K, a_stride, M, ot_start, cur_N, centre_adj, unit, inv_sqrt_128);
                } else {
                    dim3 e_grid((uint32_t)((cur_N / 4 + 255) / 256), (uint32_t)((M + 3) / 4), 1);
                    fitq_i32_epilogue_kernel<<<e_grid, 256, 0, ctx.stream()>>>(
                        acc_i32.get(), s_ptr, a8_ptr, sc_ptr, sa_ptr, d_ptr, N, K, a_stride, M, ot_start, cur_N, centre_adj, unit);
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
        ggml_cuda_pool_alloc<int8_t>  a8_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float>   sc_alloc(ctx.pool());
        ggml_cuda_pool_alloc<int32_t> sa_alloc(ctx.pool());
        const int8_t  * a8_ptr = x_i8;
        const float   * sc_ptr = x_is_i8 ? (const float   *)(x_i8 + K)     : nullptr;
        const int32_t * sa_ptr = x_is_i8 ? (const int32_t *)(x_i8 + K + 4) : nullptr;

        if (!x_is_i8) {
            a8_alloc.alloc((size_t) K);
            sc_alloc.alloc(1);
            sa_alloc.alloc(1);
            fitq_quantize_a8_token_kernel<1024><<<1, 1024, 0, ctx.stream()>>>(
                x_ptr, a8_alloc.get(), sc_alloc.get(), sa_alloc.get(), K);
            a8_ptr = a8_alloc.get();
            sc_ptr = sc_alloc.get();
            sa_ptr = sa_alloc.get();
        }

        const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
        const bool can_fuse_had128 = (os_ptr != nullptr && rot_out == 128 && ntN >= 64 && (ntN % 8 == 0));
        auto launch_m1_cfg = [&](auto tag, auto ng_tag, auto kw_tag, auto otp_tag, auto had_tag) {
            constexpr int  CID = decltype(tag)::value;
            constexpr int  NG  = decltype(ng_tag)::value;
            constexpr int  KW  = decltype(kw_tag)::value;
            constexpr int  OTP = decltype(otp_tag)::value;
            constexpr bool HAD = decltype(had_tag)::value;
            dim3 grid((uint32_t)(ntN / (NG * OTP)), 1, 1);
            dim3 block((uint32_t)(NG * KW * 32), 1, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_m1_kernel<1, 32,  7, 0, 1, 0, 14, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_m1_kernel<2, 32,  8, 0, 1, 0, 16, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_m1_kernel<2, 32, 10, 0, 1, 0, 20, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_m1_kernel<1, 32,  8, 1, 1, 8, 24, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_m1_kernel<1, 24,  6, 2, 1, 4, 28, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_m1_kernel<2, 32,  8, 2, 1, 4, 32, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_m1_kernel<2, 32, 10, 2, 1, 4, 36, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_m1_kernel<2, 32,  8, 3, 4, 7, 40, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_m1_kernel<2, 24,  6, 4, 3, 4, 44, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_m1_kernel<3, 32,  8, 4, 3, 4, 48, NG, KW, OTP, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, ci.centre, unit, inv_sqrt_128);
            if constexpr (!HAD) {
                apply_out_hadamard();
            }
        };

        auto launch_m1 = [&](auto tag) {
            if (can_fuse_had128) {
                if (ntN <= 256) {
                    launch_m1_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{});
                } else {
                    launch_m1_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{});
                }
            } else if (ntN >= 1024 && (ntN % 8 == 0)) {
                launch_m1_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
            } else if (ntN >= 64 && (ntN % 2 == 0)) {
                launch_m1_cfg(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{}, std::false_type{});
            } else {
                launch_m1_cfg(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, std::false_type{});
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
        ggml_cuda_pool_alloc<int8_t>  a8_alloc(ctx.pool());
        ggml_cuda_pool_alloc<float>   sc_alloc(ctx.pool());
        ggml_cuda_pool_alloc<int32_t> sa_alloc(ctx.pool());
        const int8_t  * a8_ptr = x_i8;
        const float   * sc_ptr = nullptr;
        const int32_t * sa_ptr = nullptr;

        if (!x_is_i8) {
            a8_alloc.alloc((size_t)(K * M));
            sc_alloc.alloc((size_t) M);
            sa_alloc.alloc((size_t) M);
            fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
                x_ptr, a8_alloc.get(), sc_alloc.get(), sa_alloc.get(), K);
            a8_ptr = a8_alloc.get();
            sc_ptr = sc_alloc.get();
            sa_ptr = sa_alloc.get();
        }

        const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
        const bool can_fuse_had128 = (os_ptr != nullptr && rot_out == 128 && ntN >= 64 && (ntN % 8 == 0));

        auto launch_cfg = [&](auto tag, auto ng_tag, auto kw_tag, auto otp_tag, auto bm_tag, auto had_tag) {
            constexpr int  CID = decltype(tag)::value;
            constexpr int  NG  = decltype(ng_tag)::value;
            constexpr int  KW  = decltype(kw_tag)::value;
            constexpr int  OTP = decltype(otp_tag)::value;
            constexpr int  BM  = decltype(bm_tag)::value;
            constexpr bool HAD = decltype(had_tag)::value;
            dim3 grid((uint32_t)(ntN / (NG * OTP)), (uint32_t)((M + BM - 1) / BM), 1);
            dim3 block((uint32_t)(NG * KW * 32), 1, 1);
            if constexpr (CID == GGML_FITQ_CODE_FQ1P75) fitq_mul_mat_v4_small_m_kernel<1, 32,  7, 0, 1, 0, 14, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2)    fitq_mul_mat_v4_small_m_kernel<2, 32,  8, 0, 1, 0, 16, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ2P5)  fitq_mul_mat_v4_small_m_kernel<2, 32, 10, 0, 1, 0, 20, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3)    fitq_mul_mat_v4_small_m_kernel<1, 32,  8, 1, 1, 8, 24, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ3P5)  fitq_mul_mat_v4_small_m_kernel<1, 24,  6, 2, 1, 4, 28, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4)    fitq_mul_mat_v4_small_m_kernel<2, 32,  8, 2, 1, 4, 32, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ4P5)  fitq_mul_mat_v4_small_m_kernel<2, 32, 10, 2, 1, 4, 36, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5)    fitq_mul_mat_v4_small_m_kernel<2, 32,  8, 3, 4, 7, 40, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ5P5)  fitq_mul_mat_v4_small_m_kernel<2, 24,  6, 4, 3, 4, 44, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (CID == GGML_FITQ_CODE_FQ6)    fitq_mul_mat_v4_small_m_kernel<3, 32,  8, 4, 3, 4, 48, NG, KW, OTP, BM, HAD><<<grid, block, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, os_ptr, d_ptr, ntN, ntK, N, K, a_stride, M, ci.centre, unit, inv_sqrt_128);
            if constexpr (!HAD) {
                apply_out_hadamard();
            }
        };

        auto launch = [&](auto tag) {
            if (M <= 4) {
                if (can_fuse_had128) {
                    if (ntN <= 256) {
                        launch_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::true_type{});
                    } else {
                        launch_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::true_type{});
                    }
                } else if (ntN >= 64 && (ntN % 4 == 0)) {
                    launch_cfg(tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::false_type{});
                } else {
                    launch_cfg(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, std::false_type{});
                }
            } else {
                if (can_fuse_had128) {
                    if (ntN <= 256) {
                        launch_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::true_type{});
                    } else {
                        launch_cfg(tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::true_type{});
                    }
                } else if (ntN >= 64 && (ntN % 4 == 0)) {
                    launch_cfg(tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, std::false_type{});
                } else {
                    launch_cfg(tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, std::false_type{});
                }
            }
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

static __global__ void fitq_get_rows_streams_kernel(
        const uint32_t * streams,
        const float    * s_row,
        const int32_t  * ids,
        float          * dst,
        int64_t          ntN,
        int64_t          ntK,
        int64_t          K,
        struct ggml_fitq_code_info c,
        float            unit) {
    (void) ntK;
    const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

    __shared__ uint32_t w_s[48];
    __shared__ uint8_t  tile_q[256];

    const int64_t tok     = (int64_t) blockIdx.x;
    const int64_t it      = (int64_t) blockIdx.y;
    const int     t       = threadIdx.x; // 0..63
    const int64_t r       = (int64_t) ids[tok];
    const int64_t ot      = r >> 4;
    const int64_t r_local = r & 15;

    const int n_steps = 256 / c.V;
    const int wc      = (n_steps * c.kS_c + 31) / 32;
    const int B       = n_steps * c.kS_c;
    const int nq      = c.V / 4;
    const uint64_t st_mask = (1ull << c.L) - 1ull;

    const uint32_t * tile_w = streams + (it * ntN + ot) * c.W;
    if (t < c.W) {
        w_s[t] = tile_w[t];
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
        const float sc = unit * s_row[r];
        dst[tok * K + it * 16 + t] = ((float) tile_q[r_local * 16 + t] - c.centre) * sc;
    }
}

#if defined(GGML_USE_HIP)
template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS>
static __global__ void __launch_bounds__(32) fitq_get_rows_streams_v4_gfx12_kernel(
        const uint32_t * __restrict__ streams,
        const float    * __restrict__ s_row,
        const int32_t  * __restrict__ ids,
        float          * __restrict__ dst,
        int64_t          ntN,
        int64_t          K,
        float            centre,
        float            unit) {
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;
    const int64_t tok     = (int64_t) blockIdx.x;
    const int64_t it      = (int64_t) blockIdx.y;
    const int     lane    = threadIdx.x; // 0..31
    const int64_t r       = (int64_t) ids[tok];
    const int64_t ot      = r >> 4;
    const int     r_local = (int)(r & 15);

    const uint32_t * tw = streams + (it * ntN + ot) * W_WORDS;
    const uint32_t w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
    const uint32_t w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;
    const fitq_i32x2_t q_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w_lo, w_hi);

    if ((lane & 15) == r_local) {
        const int c_half = lane >> 4;
        const float sc = unit * s_row[r];
        const uint32_t qa = (uint32_t) q_vec[0];
        const uint32_t qb = (uint32_t) q_vec[1];
        auto to_f = [&](uint32_t w, int sh) -> float {
            const float qv = SIGNED_SHIFT ? (float)(int8_t)((w >> sh) & 0xFFu) : (float)(uint8_t)((w >> sh) & 0xFFu);
            return (qv - centre_adj) * sc;
        };
        float4 * d4 = (float4 *)(dst + tok * K + it * 16 + c_half * 8);
        d4[0] = make_float4(to_f(qa, 0), to_f(qa, 8), to_f(qa, 16), to_f(qa, 24));
        d4[1] = make_float4(to_f(qb, 0), to_f(qb, 8), to_f(qb, 16), to_f(qb, 24));
    }
}
#endif // defined(GGML_USE_HIP)

void ggml_cuda_op_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q      = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * ids    = dst->src[2];

    if (q->type == GGML_TYPE_I32) {
        const int32_t code_id   = ggml_get_op_params_i32(dst, 0);
        const int32_t unit_bits = ggml_get_op_params_i32(dst, 1);
        float unit = 0.0f;
        memcpy(&unit, &unit_bits, sizeof(unit));

        const struct ggml_fitq_code_info ci = ggml_fitq_get_code_info(code_id);
        const int64_t ntN      = q->ne[1];
        const int64_t ntK      = q->ne[2];
        const int64_t K        = ntK * 16;
        const int64_t n_tokens = ids->ne[0];

        dim3 grid((uint32_t) n_tokens, (uint32_t) ntK, 1);

#if defined(GGML_USE_HIP)
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (ci.V == 4 && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc))) {
            const uint32_t * w_ptr = (const uint32_t *) q->data;
            const float    * s_ptr = (const float *) scales->data;
            const int32_t  * i_ptr = (const int32_t *) ids->data;
            float          * d_ptr = (float *) dst->data;
            switch (code_id) {
                case GGML_FITQ_CODE_FQ1P75: fitq_get_rows_streams_v4_gfx12_kernel<1, 32,  7, 0, 1, 0, 14><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ2:    fitq_get_rows_streams_v4_gfx12_kernel<2, 32,  8, 0, 1, 0, 16><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ2P5:  fitq_get_rows_streams_v4_gfx12_kernel<2, 32, 10, 0, 1, 0, 20><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ3:    fitq_get_rows_streams_v4_gfx12_kernel<1, 32,  8, 1, 1, 8, 24><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ3P5:  fitq_get_rows_streams_v4_gfx12_kernel<1, 24,  6, 2, 1, 4, 28><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ4:    fitq_get_rows_streams_v4_gfx12_kernel<2, 32,  8, 2, 1, 4, 32><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ4P5:  fitq_get_rows_streams_v4_gfx12_kernel<2, 32, 10, 2, 1, 4, 36><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ5:    fitq_get_rows_streams_v4_gfx12_kernel<2, 32,  8, 3, 4, 7, 40><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ5P5:  fitq_get_rows_streams_v4_gfx12_kernel<2, 24,  6, 4, 3, 4, 44><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                case GGML_FITQ_CODE_FQ6:    fitq_get_rows_streams_v4_gfx12_kernel<3, 32,  8, 4, 3, 4, 48><<<grid, 32, 0, ctx.stream()>>>(w_ptr, s_ptr, i_ptr, d_ptr, ntN, K, ci.centre, unit); return;
                default: break;
            }
        }
#endif

        dim3 block(64, 1, 1);

        fitq_get_rows_streams_kernel<<<grid, block, 0, ctx.stream()>>>(
            (const uint32_t *) q->data,
            (const float *) scales->data,
            (const int32_t *) ids->data,
            (float *) dst->data,
            ntN, ntK, K, ci, unit);
        return;
    }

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

// ============================================================================
// 1-bit block-screened FITQ draft lm_head + exact top-k rescore (gfx12 wave32)
// ============================================================================

#if defined(GGML_USE_HIP)

static constexpr int FITQ_LMQ_BLK_ROWS    = 64;   // 4 tiles of 16 rows
static constexpr int FITQ_LMQ_MAX_RES_BLK = 1024; // cap on deduplicated rescored blocks
static constexpr int FITQ_LMQ_TOP_B       = 32;   // screened blocks per token (32 * 64 = 2048 rows)

struct fitq_lmq1_entry {
    int          device = -1;
    const void * key    = nullptr;
    int64_t      N      = 0;
    int64_t      K      = 0;
    uint32_t   * d_sign = nullptr; // [K/64, ntN, 32] in gfx12 wave32 WMMA A-fragment order
    float      * d_scl  = nullptr; // [N] mean(|w|) * unit * s_row / 100
};

static std::mutex g_fitq_lmq1_mutex;
static std::vector<fitq_lmq1_entry> g_fitq_lmq1_cache;

static __device__ __forceinline__ uint32_t fitq_lmq_unpack4_1b(uint32_t b4) {
    const uint32_t r0 = (b4 & 1u) ? 0x00000064u : 0x0000009Cu;
    const uint32_t r1 = (b4 & 2u) ? 0x00006400u : 0x00009C00u;
    const uint32_t r2 = (b4 & 4u) ? 0x00640000u : 0x009C0000u;
    const uint32_t r3 = (b4 & 8u) ? 0x64000000u : 0x9C000000u;
    return r0 | r1 | r2 | r3;
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS>
static __global__ void __launch_bounds__(32) fitq_lmq1_build_kernel(
        const uint32_t * __restrict__ streams,
        float          * __restrict__ row_abs,
        uint32_t       * __restrict__ d_sign,
        int64_t          ntN,
        int64_t          ntK,
        float            centre) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    GGML_UNUSED(ntK);
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    const int64_t ot  = blockIdx.x;
    const int64_t kp4 = blockIdx.y;
    const int lane    = threadIdx.x;
    const int lane_m  = lane & 15;

    uint32_t packed = 0u;
    float abs_sum   = 0.0f;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int64_t it = kp4 * 4 + t;
        const uint32_t * tw = streams + (it * ntN + ot) * W_WORDS;
        const uint32_t w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw[lane] : 0u) : tw[lane];
        const uint32_t w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw[lane + 32] : 0u;

        const fitq_i32x2_t a_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w_lo, w_hi);
        const uint32_t qa = (uint32_t) a_vec[0];
        const uint32_t qb = (uint32_t) a_vec[1];

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float va = (SIGNED_SHIFT ? (float)(int8_t)((qa >> (8 * b)) & 0xFFu) : (float)((qa >> (8 * b)) & 0xFFu)) - centre_adj;
            const float vb = (SIGNED_SHIFT ? (float)(int8_t)((qb >> (8 * b)) & 0xFFu) : (float)((qb >> (8 * b)) & 0xFFu)) - centre_adj;
            abs_sum += fabsf(va) + fabsf(vb);
            if (va >= 0.0f) packed |= (1u << (t * 8 + b));
            if (vb >= 0.0f) packed |= (1u << (t * 8 + 4 + b));
        }
    }

    d_sign[((size_t) kp4 * ntN + ot) * 32 + lane] = packed;
    // c_half=0 and c_half=1 share the same output row lane_m
    atomicAdd(row_abs + ot * 16 + lane_m, abs_sum);
#else
    GGML_UNUSED_VARS(streams, row_abs, d_sign, ntN, ntK, centre);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) fitq_lmq1_finalize_scl_kernel(
        const float * __restrict__ row_abs,
        const float * __restrict__ s_row,
        float       * __restrict__ d_scl,
        int64_t       N,
        int64_t       K,
        float         unit) {
    const int64_t n = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    d_scl[n] = (row_abs[n] * (1.0f / (float) K)) * unit * s_row[n] * 0.01f;
}

static __global__ void __launch_bounds__(128) fitq_lmq1_screen_gfx12_kernel(
        const uint32_t * __restrict__ d_sign,
        const float    * __restrict__ d_scl,
        const int8_t   * __restrict__ a8,
        const float    * __restrict__ scale_x,
        float          * __restrict__ blk_max,
        int64_t          ntN,
        int64_t          ntK,
        int64_t          K,
        int64_t          a_stride,
        int64_t          M,
        int64_t          n_vocab,
        int64_t          n_blks) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    const int64_t blk = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int lane_m  = lane & 15;
    const int c_half  = lane >> 4;
    const int64_t ot  = blk * 4 + warp_id;

    fitq_i32x8_t acc = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int64_t n_kp4 = ntK >> 2;
    const bool m_valid = (lane_m < M);
    const int64_t m_clamped = m_valid ? lane_m : (M - 1);
    const int8_t * a8_p = a8 + m_clamped * a_stride + c_half * 8;
    const uint32_t * sp = d_sign + (size_t) ot * 32 + lane;
    const size_t s_stride = (size_t) ntN * 32;

    #pragma unroll 1
    for (int64_t kp4 = 0; kp4 < n_kp4; ++kp4, sp += s_stride, a8_p += 64) {
        const uint32_t bits = *sp;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint2 b2 = m_valid ? *(const uint2 *)(a8_p + t * 16) : make_uint2(0u, 0u);
            const fitq_i32x2_t a_vec = {
                (int) fitq_lmq_unpack4_1b(bits >> (t * 8)),
                (int) fitq_lmq_unpack4_1b(bits >> (t * 8 + 4))
            };
            const fitq_i32x2_t b_vec = { (int) b2.x, (int) b2.y };
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_vec, true, b_vec, acc, false);
        }
    }

    __shared__ float s_max[4][16];
    float local_max = -1e30f;
    if (m_valid) {
        const float sc_m = (scale_x != nullptr) ? scale_x[lane_m] : *(const float *)(a8 + lane_m * a_stride + K);
        const int64_t row_base = ot * 16 + c_half * 8;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int64_t n = row_base + l;
            if (n < n_vocab) {
                const float v = (float) acc[l] * d_scl[n] * sc_m;
                local_max = fmaxf(local_max, v);
            }
        }
    }
    const float other_half = __shfl_xor(local_max, 16, 32);
    local_max = fmaxf(local_max, other_half);
    if (c_half == 0) {
        s_max[warp_id][lane_m] = local_max;
    }
    __syncthreads();

    if (warp_id == 0 && lane_m < M && c_half == 0) {
        float bm = fmaxf(fmaxf(s_max[0][lane_m], s_max[1][lane_m]), fmaxf(s_max[2][lane_m], s_max[3][lane_m]));
        blk_max[(size_t) lane_m * n_blks + blk] = bm;
    }
#else
    GGML_UNUSED_VARS(d_sign, d_scl, a8, scale_x, blk_max, ntN, ntK, K, a_stride, M, n_vocab, n_blks);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(512) fitq_lmq_pick_blks_kernel(
        const float * __restrict__ blk_max,
        int64_t       n_blks,
        int           M,
        int           top_b,
        uint16_t    * __restrict__ blk_list,
        int         * __restrict__ blk_cnt) {
    // 128 * 32 = 4096 blocks covered (Muse Glimmer has 3157 blocks)
    __shared__ uint32_t s_flag[128];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) s_flag[tid] = 0u;
    __syncthreads();

    if (warp < M) {
        const float * row = blk_max + (size_t) warp * n_blks;
        const int max_j = (int)((n_blks + 31) >> 5);
        uint32_t used[4] = { 0u, 0u, 0u, 0u };
        const int lim = top_b < (int) n_blks ? top_b : (int) n_blks;
        for (int k = 0; k < lim; ++k) {
            float bv = -1e30f;
            int bi = -1, bj = -1;
            for (int j = 0; j < max_j && j < 128; ++j) {
                const int blk = j * 32 + lane;
                if (blk >= n_blks) break;
                if (!((used[j >> 5] >> (j & 31)) & 1u)) {
                    const float v = row[blk];
                    if (v > bv) {
                        bv = v;
                        bi = blk;
                        bj = j;
                    }
                }
            }
            float wv = bv;
            int   wi = bi;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor(wv, o, 32);
                const int   pi = __shfl_xor(wi, o, 32);
                if (pv > wv || (pv == wv && pi < wi)) {
                    wv = pv;
                    wi = pi;
                }
            }
            if (wi >= 0 && bi == wi) {
                used[bj >> 5] |= (1u << (bj & 31));
                atomicOr(&s_flag[wi >> 5], 1u << (wi & 31));
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        const int nw = (int)((n_blks + 31) >> 5);
        for (int w = 0; w < nw && w < 128 && cnt < FITQ_LMQ_MAX_RES_BLK; ++w) {
            uint32_t m = s_flag[w];
            while (m && cnt < FITQ_LMQ_MAX_RES_BLK) {
                const int b = __ffs((int) m) - 1;
                blk_list[cnt++] = (uint16_t)(w * 32 + b);
                m &= (m - 1u);
            }
        }
        *blk_cnt = cnt;
    }
}

template <int MODE_ID, int L_BITS, int KS_C, int F_BITS, int SC, int DELTA, int W_WORDS>
static __global__ void __launch_bounds__(128) fitq_lmq_rescore_gfx12_kernel(
        const uint32_t * __restrict__ streams,
        const float    * __restrict__ s_row,
        const int8_t   * __restrict__ a8,
        const float    * __restrict__ scale_x,
        const int32_t  * __restrict__ sum_a,
        const uint16_t * __restrict__ blk_list,
        const int      * __restrict__ blk_cnt,
        float          * __restrict__ res_vals,
        int64_t          ntN,
        int64_t          ntK,
        int64_t          K,
        int64_t          a_stride,
        int64_t          M,
        int64_t          n_vocab,
        float            centre,
        float            unit,
        float            logit_scale,
        float            softcap) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    constexpr bool SIGNED_SHIFT = (MODE_ID == 3) || (F_BITS >= 3);
    const float centre_adj = SIGNED_SHIFT ? (centre - 128.0f) : centre;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int lane_m  = lane & 15;
    const int c_half  = lane >> 4;
    const int cnt     = *blk_cnt;
    const int64_t out_stride = (int64_t) FITQ_LMQ_MAX_RES_BLK * FITQ_LMQ_BLK_ROWS;
    const bool m_valid = (lane_m < M);
    const int64_t m_clamped = m_valid ? lane_m : (M - 1);
    const int64_t tile_stride = (int64_t) ntN * W_WORDS;

    for (int idx = blockIdx.x; idx < cnt; idx += gridDim.x) {
        const int64_t blk = blk_list[idx];
        const int64_t ot  = blk * 4 + warp_id;

        fitq_i32x8_t acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const uint32_t * tw_p = streams + ot * W_WORDS;
        const int8_t * a8_p = a8 + m_clamped * a_stride + c_half * 8;

        uint2 b2 = m_valid ? *(const uint2 *) a8_p : make_uint2(0u, 0u);
        uint32_t w_lo = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tw_p[lane] : 0u) : tw_p[lane];
        uint32_t w_hi = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tw_p[lane + 32] : 0u;

        for (int64_t it = 0; it < ntK; ++it, tw_p += tile_stride, a8_p += 16) {
            const bool has_nxt = (it + 1 < ntK);
            uint2 b2_nxt = make_uint2(0u, 0u);
            uint32_t w_lo_nxt = 0u, w_hi_nxt = 0u;
            if (has_nxt) {
                b2_nxt = m_valid ? *(const uint2 *)(a8_p + 16) : make_uint2(0u, 0u);
                const uint32_t * tn = tw_p + tile_stride;
                w_lo_nxt = (W_WORDS <= 32) ? ((lane < W_WORDS) ? tn[lane] : 0u) : tn[lane];
                w_hi_nxt = (W_WORDS > 32 && lane + 32 < W_WORDS) ? tn[lane + 32] : 0u;
            }
            const fitq_i32x2_t a_vec = fitq_decode_pair_gfx12<MODE_ID, L_BITS, KS_C, F_BITS, SC, DELTA, W_WORDS>(lane, w_lo, w_hi);
            const fitq_i32x2_t b_vec = { (int) b2.x, (int) b2.y };
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_vec, true, b_vec, acc, false);
            if (has_nxt) {
                b2 = b2_nxt;
                w_lo = w_lo_nxt;
                w_hi = w_hi_nxt;
            }
        }

        if (m_valid) {
            const float   sc_m  = (scale_x != nullptr) ? scale_x[lane_m] : *(const float   *)(a8 + lane_m * a_stride + K);
            const int32_t sa_m  = (sum_a   != nullptr) ? sum_a[lane_m]   : *(const int32_t *)(a8 + lane_m * a_stride + K + 4);
            const float   c_sub = centre_adj * (float) sa_m;
            const float   sc_u  = sc_m * unit * logit_scale;
            const int64_t row_base = ot * 16 + c_half * 8;
            float * out_p = res_vals + (size_t) lane_m * out_stride + (size_t) idx * FITQ_LMQ_BLK_ROWS + warp_id * 16 + c_half * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int64_t n = row_base + l;
                if (n < n_vocab) {
                    float v = ((float) acc[l] - c_sub) * sc_u * s_row[n];
                    if (softcap > 0.0f) {
                        v = softcap * tanhf(v / softcap);
                    }
                    out_p[l] = v;
                } else {
                    out_p[l] = -1e30f;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(streams, s_row, a8, scale_x, sum_a, blk_list, blk_cnt, res_vals, ntN, ntK, K, a_stride, M, n_vocab, centre, unit, logit_scale, softcap);
    NO_DEVICE_CODE;
#endif
}

static __global__ void __launch_bounds__(256) fitq_lmq_exact_topk_kernel(
        float          * __restrict__ res_vals,
        const uint16_t * __restrict__ blk_list,
        const int      * __restrict__ blk_cnt,
        float          * __restrict__ dst,
        int64_t          n_vocab,
        int              top_k) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const int cnt = *blk_cnt;
    const int n_vals = cnt * FITQ_LMQ_BLK_ROWS;
    float * row = res_vals + (size_t) m * ((size_t) FITQ_LMQ_MAX_RES_BLK * FITQ_LMQ_BLK_ROWS);
    float * out_v = dst + (size_t) m * 2 * top_k;
    float * out_i = out_v + top_k;

    __shared__ float wv[8];
    __shared__ int   wi[8];

    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int   bl = 0;
        for (int i = tid; i < n_vals; i += 256) {
            const int tok = (int) blk_list[i >> 6] * FITQ_LMQ_BLK_ROWS + (i & 63);
            if (tok >= n_vocab) continue;
            const float v = row[i];
            if (v > bv) {
                bv = v;
                bl = i;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor(bv, o, 32);
            const int   pl = __shfl_xor(bl, o, 32);
            if (pv > bv || (pv == bv && pl < bl)) {
                bv = pv;
                bl = pl;
            }
        }
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bl;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = wv[0];
            int   ml = wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < ml)) {
                    mv = wv[w];
                    ml = wi[w];
                }
            }
            if (n_vals > 0) {
                row[ml] = -1e30f;
                out_v[k] = mv;
                out_i[k] = (float)((int) blk_list[ml >> 6] * FITQ_LMQ_BLK_ROWS + (ml & 63));
            } else {
                out_v[k] = -1e30f;
                out_i[k] = 0.0f;
            }
        }
        __syncthreads();
    }
}

static bool fitq_lmq1_get_or_build(
        ggml_backend_cuda_context & ctx,
        const uint32_t * w_ptr,
        const float    * s_ptr,
        int64_t N, int64_t K, int32_t code_id, float unit,
        fitq_lmq1_entry & out) {
    const int64_t ntN = N / 16;
    const int64_t ntK = K / 16;
    if ((ntK & 3) != 0 || (ntN & 3) != 0) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_fitq_lmq1_mutex);
    for (const auto & e : g_fitq_lmq1_cache) {
        if (e.device == ctx.device && e.key == w_ptr && e.N == N && e.K == K) {
            out = e;
            return true;
        }
    }

    const size_t sign_bytes = (size_t)(ntK / 4) * (size_t) ntN * 32 * sizeof(uint32_t);
    const size_t scl_bytes  = (size_t) N * sizeof(float);
    const size_t guard_bytes = sign_bytes + scl_bytes + (size_t) 512 * 1024 * 1024;
    if (!ggml_cuda_has_free_vram(ctx.device, guard_bytes)) {
        GGML_LOG_WARN("%s: skipping 1-bit draft lm_head cache (insufficient free VRAM for %.1f MiB + 512 MiB headroom)\n",
            __func__, (double)(sign_bytes + scl_bytes) / 1048576.0);
        return false;
    }
    uint32_t * d_sign = nullptr;
    float    * d_scl  = nullptr;
    float    * d_abs  = nullptr;

    if (cudaMalloc(&d_sign, sign_bytes) != cudaSuccess ||
        cudaMalloc(&d_scl,  scl_bytes)  != cudaSuccess ||
        cudaMalloc(&d_abs,  scl_bytes)  != cudaSuccess) {
        if (d_sign) cudaFree(d_sign);
        if (d_scl)  cudaFree(d_scl);
        if (d_abs)  cudaFree(d_abs);
        (void) cudaGetLastError();
        return false;
    }

    const struct ggml_fitq_code_info ci = ggml_fitq_get_code_info(code_id);
    CUDA_CHECK(cudaMemsetAsync(d_abs, 0, scl_bytes, ctx.stream()));
    dim3 bgrid((uint32_t) ntN, (uint32_t)(ntK / 4), 1);
    bool ok = true;
    switch (code_id) {
        case GGML_FITQ_CODE_FQ4:   fitq_lmq1_build_kernel<2, 32,  8, 2, 1, 4, 32><<<bgrid, 32, 0, ctx.stream()>>>(w_ptr, d_abs, d_sign, ntN, ntK, ci.centre); break;
        case GGML_FITQ_CODE_FQ4P5: fitq_lmq1_build_kernel<2, 32, 10, 2, 1, 4, 36><<<bgrid, 32, 0, ctx.stream()>>>(w_ptr, d_abs, d_sign, ntN, ntK, ci.centre); break;
        case GGML_FITQ_CODE_FQ5:   fitq_lmq1_build_kernel<2, 32,  8, 3, 4, 7, 40><<<bgrid, 32, 0, ctx.stream()>>>(w_ptr, d_abs, d_sign, ntN, ntK, ci.centre); break;
        case GGML_FITQ_CODE_FQ5P5: fitq_lmq1_build_kernel<2, 24,  6, 4, 3, 4, 44><<<bgrid, 32, 0, ctx.stream()>>>(w_ptr, d_abs, d_sign, ntN, ntK, ci.centre); break;
        case GGML_FITQ_CODE_FQ6:   fitq_lmq1_build_kernel<3, 32,  8, 4, 3, 4, 48><<<bgrid, 32, 0, ctx.stream()>>>(w_ptr, d_abs, d_sign, ntN, ntK, ci.centre); break;
        default: ok = false; break;
    }
    if (!ok) {
        cudaFree(d_sign);
        cudaFree(d_scl);
        cudaFree(d_abs);
        return false;
    }
    fitq_lmq1_finalize_scl_kernel<<<(uint32_t)((N + 255) / 256), 256, 0, ctx.stream()>>>(d_abs, s_ptr, d_scl, N, K, unit);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    cudaFree(d_abs);

    fitq_lmq1_entry entry{ ctx.device, w_ptr, N, K, d_sign, d_scl };
    g_fitq_lmq1_cache.push_back(entry);
    GGML_LOG_INFO("%s: built 1-bit draft lm_head screen cache for [%lld, %lld] (%.1f MiB VRAM)\n",
        __func__, (long long) N, (long long) K, (double)(sign_bytes + scl_bytes) / 1048576.0);
    out = entry;
    return true;
}

#endif // defined(GGML_USE_HIP)

static __global__ void __launch_bounds__(256) fitq_full_logits_topk_kernel(
        const float * __restrict__ logits,
        float       * __restrict__ dst,
        int64_t       N,
        int64_t       n_vocab,
        int           top_k,
        float         logit_scale,
        float         softcap) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const float * src = logits + (size_t) m * N;
    float * out_v = dst + (size_t) m * 2 * top_k;
    float * out_i = out_v + top_k;

    __shared__ float wv[8];
    __shared__ int   wi[8];
    __shared__ int   picked[32];

    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int   bl = 0;
        for (int i = tid; i < (int) n_vocab; i += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (picked[p] == i) { skip = true; break; }
            }
            if (skip) continue;
            const float v = src[i];
            if (v > bv) {
                bv = v;
                bl = i;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = ggml_cuda_shfl_xor(bv, o, 32);
            const int   pl = ggml_cuda_shfl_xor(bl, o, 32);
            if (pv > bv || (pv == bv && pl < bl)) {
                bv = pv;
                bl = pl;
            }
        }
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bl;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = wv[0];
            int   ml = wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < ml)) {
                    mv = wv[w];
                    ml = wi[w];
                }
            }
            float val = mv * logit_scale;
            if (softcap > 0.0f) {
                val = softcap * tanhf(val / softcap);
            }
            out_v[k] = val;
            out_i[k] = (float) ml;
            picked[k] = ml;
        }
        __syncthreads();
    }
}

void ggml_cuda_op_fitq_mul_mat_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * streams = dst->src[0];
    const ggml_tensor * s_row   = dst->src[1];
    const ggml_tensor * x       = dst->src[2];

    const int32_t code_id    = ggml_get_op_params_i32(dst, 0);
    const int32_t unit_bits  = ggml_get_op_params_i32(dst, 1);
    const int32_t top_k      = ggml_get_op_params_i32(dst, 2);
    const int32_t n_vocab    = ggml_get_op_params_i32(dst, 3);
    const int32_t scale_bits = ggml_get_op_params_i32(dst, 4);
    const int32_t cap_bits   = ggml_get_op_params_i32(dst, 5);
    float unit = 0.0f, logit_scale = 1.0f, softcap = 0.0f;
    memcpy(&unit,        &unit_bits,  sizeof(unit));
    memcpy(&logit_scale, &scale_bits, sizeof(logit_scale));
    memcpy(&softcap,     &cap_bits,   sizeof(softcap));

    const int64_t ntN = streams->ne[1];
    const int64_t ntK = streams->ne[2];
    const int64_t N   = ntN * 16;
    const int64_t K   = ntK * 16;
    const int64_t M   = ggml_nrows(x);
    const bool x_is_i8 = (x->type == GGML_TYPE_I8);
    const int64_t a_stride = x_is_i8 ? (K + 16) : K;

    const char * env_lmq = getenv("GGML_FITQ_DRAFT_LMQ");
    const bool use_lmq = (env_lmq == nullptr || atoi(env_lmq) != 0);

#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const struct ggml_fitq_code_info ci = ggml_fitq_get_code_info(code_id);
    if (use_lmq && ci.V == 4 && M >= 1 && M <= 16 && (K % 128 == 0) &&
        (N % FITQ_LMQ_BLK_ROWS == 0) && (GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc))) {
        fitq_lmq1_entry lmq;
        if (fitq_lmq1_get_or_build(ctx, (const uint32_t *) streams->data, (const float *) s_row->data, N, K, code_id, unit, lmq)) {
            ggml_cuda_pool_alloc<int8_t>   a8_alloc(ctx.pool());
            ggml_cuda_pool_alloc<float>    sc_alloc(ctx.pool());
            ggml_cuda_pool_alloc<int32_t>  sa_alloc(ctx.pool());
            const int8_t  * a8_ptr = x_is_i8 ? (const int8_t *) x->data : nullptr;
            const float   * sc_ptr = nullptr;
            const int32_t * sa_ptr = nullptr;
            if (!x_is_i8) {
                a8_alloc.alloc((size_t)(K * M));
                sc_alloc.alloc((size_t) M);
                sa_alloc.alloc((size_t) M);
                fitq_quantize_a8_token_kernel<256><<<(uint32_t) M, 256, 0, ctx.stream()>>>(
                    (const float *) x->data, a8_alloc.get(), sc_alloc.get(), sa_alloc.get(), K);
                a8_ptr = a8_alloc.get();
                sc_ptr = sc_alloc.get();
                sa_ptr = sa_alloc.get();
            }

            const int64_t n_blks = N / FITQ_LMQ_BLK_ROWS;
            const size_t res_elems = (size_t) M * (size_t) FITQ_LMQ_MAX_RES_BLK * FITQ_LMQ_BLK_ROWS;
            ggml_cuda_pool_alloc<float>    blk_max_alloc(ctx.pool(), (size_t) M * n_blks);
            ggml_cuda_pool_alloc<uint16_t> blk_list_alloc(ctx.pool(), (size_t) FITQ_LMQ_MAX_RES_BLK);
            ggml_cuda_pool_alloc<int>      blk_cnt_alloc(ctx.pool(), 1);
            ggml_cuda_pool_alloc<float>    res_vals_alloc(ctx.pool(), res_elems);

            fitq_lmq1_screen_gfx12_kernel<<<(uint32_t) n_blks, 128, 0, ctx.stream()>>>(
                lmq.d_sign, lmq.d_scl, a8_ptr, sc_ptr, blk_max_alloc.get(),
                ntN, ntK, K, a_stride, M, n_vocab, n_blks);

            fitq_lmq_pick_blks_kernel<<<1, 512, 0, ctx.stream()>>>(
                blk_max_alloc.get(), n_blks, (int) M, FITQ_LMQ_TOP_B,
                blk_list_alloc.get(), blk_cnt_alloc.get());

            const uint32_t * w_ptr = (const uint32_t *) streams->data;
            const float    * s_ptr = (const float *) s_row->data;
            const uint32_t rgrid = 256;
            switch (code_id) {
                case GGML_FITQ_CODE_FQ4:   fitq_lmq_rescore_gfx12_kernel<2, 32,  8, 2, 1, 4, 32><<<rgrid, 128, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, blk_list_alloc.get(), blk_cnt_alloc.get(), res_vals_alloc.get(), ntN, ntK, K, a_stride, M, n_vocab, ci.centre, unit, logit_scale, softcap); break;
                case GGML_FITQ_CODE_FQ4P5: fitq_lmq_rescore_gfx12_kernel<2, 32, 10, 2, 1, 4, 36><<<rgrid, 128, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, blk_list_alloc.get(), blk_cnt_alloc.get(), res_vals_alloc.get(), ntN, ntK, K, a_stride, M, n_vocab, ci.centre, unit, logit_scale, softcap); break;
                case GGML_FITQ_CODE_FQ5:   fitq_lmq_rescore_gfx12_kernel<2, 32,  8, 3, 4, 7, 40><<<rgrid, 128, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, blk_list_alloc.get(), blk_cnt_alloc.get(), res_vals_alloc.get(), ntN, ntK, K, a_stride, M, n_vocab, ci.centre, unit, logit_scale, softcap); break;
                case GGML_FITQ_CODE_FQ5P5: fitq_lmq_rescore_gfx12_kernel<2, 24,  6, 4, 3, 4, 44><<<rgrid, 128, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, blk_list_alloc.get(), blk_cnt_alloc.get(), res_vals_alloc.get(), ntN, ntK, K, a_stride, M, n_vocab, ci.centre, unit, logit_scale, softcap); break;
                case GGML_FITQ_CODE_FQ6:   fitq_lmq_rescore_gfx12_kernel<3, 32,  8, 4, 3, 4, 48><<<rgrid, 128, 0, ctx.stream()>>>(w_ptr, s_ptr, a8_ptr, sc_ptr, sa_ptr, blk_list_alloc.get(), blk_cnt_alloc.get(), res_vals_alloc.get(), ntN, ntK, K, a_stride, M, n_vocab, ci.centre, unit, logit_scale, softcap); break;
                default: break;
            }

            fitq_lmq_exact_topk_kernel<<<(uint32_t) M, 256, 0, ctx.stream()>>>(
                res_vals_alloc.get(), blk_list_alloc.get(), blk_cnt_alloc.get(),
                (float *) dst->data, n_vocab, top_k);
            return;
        }
    }
#endif

    // fallback: full FITQ matmul into scratch + exact top-k
    ggml_cuda_pool_alloc<float> logits_alloc(ctx.pool(), (size_t) N * M);
    ggml_tensor tmp = *dst;
    tmp.op   = GGML_OP_FITQ_MUL_MAT;
    tmp.data = logits_alloc.get();
    tmp.ne[0] = N;
    tmp.ne[1] = M;
    tmp.ne[2] = 1;
    tmp.ne[3] = 1;
    tmp.src[3] = nullptr;
    ggml_set_op_params_i32(&tmp, 0, code_id);
    ggml_set_op_params_i32(&tmp, 1, unit_bits);
    ggml_set_op_params_i32(&tmp, 2, 1);
    ggml_cuda_op_fitq_mul_mat(ctx, &tmp);

    fitq_full_logits_topk_kernel<<<(uint32_t) M, 256, 0, ctx.stream()>>>(
        logits_alloc.get(), (float *) dst->data, N, n_vocab, top_k, logit_scale, softcap);
}
