#include "common-context.cuh"
#include "argsort.cuh"

#ifdef GGML_USE_HIP
#    include <rocprim/device/device_radix_sort.hpp>
#    include <rocprim/device/device_segmented_radix_sort.hpp>
#endif

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
    // strided_iterator was added in CCCL 3.1
#    if (CCCL_MAJOR_VERSION > 3 || (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION >= 1))
#        define STRIDED_ITERATOR_AVAILABLE
#        include <cuda/iterator>
#    endif
using namespace cub;
#endif  // GGML_CUDA_USE_CUB

static __global__ void init_indices(int * indices, const int ncols, const int nrows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;

    if (col < ncols && row < nrows) {
        indices[row * ncols + col] = col;
    }
}

#ifndef STRIDED_ITERATOR_AVAILABLE
static __global__ void init_offsets(int * offsets, const int ncols, const int nrows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nrows) {
        offsets[idx] = idx * ncols;
    }
}
#endif  // STRIDED_ITERATOR_AVAILABLE

// returns the suggested maximum number of rows to process at once, given the temporary buffer bytes per row
int ggml_cuda_chunk_nrows(const size_t row_bytes, const int64_t nrows) {
    // process rows in chunks up to approximately this size (currently 64MB)
    // to avoid excessive temporary buffers memory usage
    const int chunk_bytes = 1 << 26;

    // calculate how many rows will fit in one chunk (must be at least one)
    const int chunk_nrows = std::max((int) (chunk_bytes / row_bytes), 1);

    // limit the resulting amount to total nrows
    return std::min((int64_t) chunk_nrows, nrows);
}

#ifdef GGML_CUDA_USE_CUB

void argsort_f32_i32_cuda_cub(ggml_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              ggml_sort_order  order,
                              cudaStream_t     stream) {
    ggml_cuda_pool_alloc<int>   temp_indices_alloc(pool, ncols * nrows);
    ggml_cuda_pool_alloc<float> temp_keys_alloc(pool, ncols * nrows);
    // Device*Sort algorithms currently do not allow for in-place sorting/aliasing of input/outputs
    ggml_cuda_pool_alloc<float> temp_keys_out_alloc(pool, ncols * nrows);

    int *   temp_indices = temp_indices_alloc.get();
    float * temp_keys    = temp_keys_alloc.get();
    float * temp_keys_out = temp_keys_out_alloc.get();

    static const int block_size = 256;
    const dim3 grid_size((ncols + block_size - 1) / block_size, nrows);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);

#ifdef STRIDED_ITERATOR_AVAILABLE
    auto offset_iterator = cuda::make_strided_iterator(cuda::make_counting_iterator(0), ncols);
#else
    // offset_iterator needs to populate nrows + 1 elements, so we also have to ceildiv nrows + 1 by block_size
    const int                 nrows_offset = nrows + 1;
    ggml_cuda_pool_alloc<int> offsets_alloc(pool, nrows_offset);
    int *                     offset_iterator = offsets_alloc.get();
    const dim3                offset_grid((nrows_offset + block_size - 1) / block_size);
    init_offsets<<<offset_grid, block_size, 0, stream>>>(offset_iterator, ncols, nrows);
#endif
    CUDA_CHECK(cudaMemcpyAsync(temp_keys, x, ncols * nrows * sizeof(float), cudaMemcpyDeviceToDevice, stream));

    size_t temp_storage_bytes = 0;

    bool is_capturing = false;
#ifdef USE_CUDA_GRAPH
    // Currently (confirmed for CCCL <= 3.2) DeviceSegmentedSort does not support stream capture, while DeviceSegmentedRadixSort does.
    // See https://github.com/NVIDIA/cccl/issues/5661#issuecomment-3229037149
    // TODO: constrain this to the CCCL versions that have this issue once it's resolved in a future CCCL release.
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    is_capturing = (capture_status != cudaStreamCaptureStatusNone);
#endif  // USE_CUDA_GRAPH

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,  // keys in, keys out
                                                  temp_indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(
                nullptr, temp_storage_bytes, temp_keys, temp_keys_out,  // keys in, keys out
                temp_indices, dst,                                  // values (indices)
                ncols * nrows, nrows,                               // num items, num segments
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(nullptr, temp_storage_bytes, temp_keys,
                                                      temp_keys_out, // keys out
                                                      temp_indices, dst,     // values (indices)
                                                      ncols * nrows, nrows,  // num items, num segments
                                                      offset_iterator, offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, // keys out
                                                            temp_indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
                nullptr, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(nullptr, temp_storage_bytes, temp_keys, temp_keys_out,
                                                                temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    if (order == GGML_SORT_ORDER_ASC) {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys,
                                                  temp_keys_out, // keys out
                                                  temp_indices, dst,  // values (indices)
                                                  ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                           temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                           offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                      temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                      offset_iterator + 1, stream));
        }
    } else {
        if (nrows == 1) {
            CUDA_CHECK(DeviceRadixSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, // keys out
                                                            temp_indices, dst,  // values (indices)
                                                            ncols, 0, sizeof(float) * 8, stream));
        } else if (is_capturing) {
            CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
                d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
        } else {
            CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                                temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                                offset_iterator, offset_iterator + 1, stream));
        }
    }
}
#endif  // GGML_CUDA_USE_CUB

// Bitonic sort implementation
template<typename T>
static inline __device__ void ggml_cuda_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

// One compare-exchange of the bitonic network at (k, j) for column col.
template<ggml_sort_order order>
static inline __device__ void bitonic_step(const float * x_row, int * dst_row, const int ncols, const int col, const int k, const int j) {
    const int ixj = col ^ j;
    if (ixj <= col) {
        return;
    }
    if ((col & k) == 0) {
        if (dst_row[col] >= ncols ||
            (dst_row[ixj] < ncols && (order == GGML_SORT_ORDER_ASC ?
                x_row[dst_row[col]] > x_row[dst_row[ixj]] :
                x_row[dst_row[col]] < x_row[dst_row[ixj]]))
        ) {
            ggml_cuda_swap(dst_row[col], dst_row[ixj]);
        }
    } else {
        if (dst_row[ixj] >= ncols ||
            (dst_row[col] < ncols && (order == GGML_SORT_ORDER_ASC ?
                x_row[dst_row[col]] < x_row[dst_row[ixj]] :
                x_row[dst_row[col]] > x_row[dst_row[ixj]]))
        ) {
            ggml_cuda_swap(dst_row[col], dst_row[ixj]);
        }
    }
}

// Bitonic sort of one row per block. Each thread owns the columns
// threadIdx.x + i * blockDim.x, so rows wider than the block (up to the
// shared memory limit) sort with several columns per thread. Every
// (k, j) stage runs all owned columns before the barrier; a pair
// (col, col ^ j) is exchanged by the owner of its lower index only.
template<ggml_sort_order order>
static __global__ void k_argsort_f32_i32(const float * x, int * dst, const int ncols, int ncols_pad) {
    const int row = blockIdx.x;

    const float * x_row = x + row * ncols;
    extern __shared__ int dst_row[];

    // initialize indices
    for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
        dst_row[col] = col;
    }

    __syncthreads();

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
                bitonic_step<order>(x_row, dst_row, ncols, col, k, j);
            }
            __syncthreads();
        }
    }

    // copy the result to dst without the padding
    for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
        dst[row * ncols + col] = dst_row[col];
    }
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  ggml_sort_order order,
                                  cudaStream_t    stream) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);

    // one thread per column up to the block limit, several columns per
    // thread beyond it; shared memory is the remaining bound
    const dim3 block_dims(ncols_pad < CUDA_ARGSORT_BLOCK_SIZE ? ncols_pad : CUDA_ARGSORT_BLOCK_SIZE, 1, 1);
    const dim3 block_nums(nrows, 1, 1);
    const size_t shared_mem = ncols_pad * sizeof(int);

    // FIXME: this limit could be raised by ~2-4x on Ampere or newer
    GGML_ASSERT(shared_mem <= ggml_cuda_info().devices[ggml_cuda_get_device()].smpb);

    if (order == GGML_SORT_ORDER_ASC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_ASC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else if (order == GGML_SORT_ORDER_DESC) {
        k_argsort_f32_i32<GGML_SORT_ORDER_DESC>
            <<<block_nums, block_dims, shared_mem, stream>>>(x, dst, ncols, ncols_pad);
    } else {
        GGML_ABORT("fatal error");
    }
}

#ifdef GGML_USE_HIP
// Fast path for post-top-k rows: when <= 1024 entries per row are finite,
// compact finite indices, bitonic-sort them in shared memory, and fill the tail.
static constexpr int SPARSE_SORT_MAX = 1024;

static __global__ void k_count_finite_rows(const float * __restrict__ x, int * __restrict__ counts, const int ncols, const int nrows) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const float * xr = x + (int64_t) row * ncols;
    int c = 0;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
        if (isfinite(xr[i])) c++;
    }
    __shared__ int sm[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) c += __shfl_down(c, off, 32);
    if (lane == 0) sm[wid] = c;
    __syncthreads();
    if (wid == 0) {
        int tot = (lane < (blockDim.x >> 5)) ? sm[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down(tot, off, 32);
        if (lane == 0) counts[row] = tot;
    }
}

template <ggml_sort_order order>
static __global__ void k_argsort_sparse_f32_i32(const float * __restrict__ x, int * __restrict__ dst, const int ncols, const int nrows) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const float * xr = x + (int64_t) row * ncols;
    int * dr = dst + (int64_t) row * ncols;

    __shared__ int s_idx[SPARSE_SORT_MAX];
    __shared__ float s_val[SPARSE_SORT_MAX];
    __shared__ int s_cnt;
    __shared__ int s_tail;

    if (threadIdx.x == 0) {
        s_cnt = 0;
        s_tail = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
        const float v = xr[i];
        if (isfinite(v)) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < SPARSE_SORT_MAX) {
                s_idx[pos] = i;
                s_val[pos] = v;
            }
        }
    }
    __syncthreads();

    const int n_fin = min(s_cnt, SPARSE_SORT_MAX);
    int n_pad = 1;
    while (n_pad < n_fin) n_pad <<= 1;
    for (int i = n_fin + threadIdx.x; i < n_pad; i += blockDim.x) {
        s_idx[i] = ncols;
        s_val[i] = (order == GGML_SORT_ORDER_ASC) ? INFINITY : -INFINITY;
    }
    __syncthreads();

    for (int k = 2; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int col = threadIdx.x; col < n_pad; col += blockDim.x) {
                const int ixj = col ^ j;
                if (ixj > col) {
                    const bool asc = ((col & k) == 0);
                    const float a = s_val[col], b = s_val[ixj];
                    const int ia = s_idx[col], ib = s_idx[ixj];
                    bool swap_cond;
                    if (order == GGML_SORT_ORDER_ASC) {
                        swap_cond = asc ? (ia >= ncols || (ib < ncols && (a > b || (a == b && ia > ib))))
                                        : (ib >= ncols || (ia < ncols && (a < b || (a == b && ia < ib))));
                    } else {
                        swap_cond = asc ? (ia >= ncols || (ib < ncols && (a < b || (a == b && ia > ib))))
                                        : (ib >= ncols || (ia < ncols && (a > b || (a == b && ia < ib))));
                    }
                    if (swap_cond) {
                        s_val[col] = b; s_val[ixj] = a;
                        s_idx[col] = ib; s_idx[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (order == GGML_SORT_ORDER_DESC) {
        for (int i = threadIdx.x; i < n_fin; i += blockDim.x) {
            dr[i] = s_idx[i];
        }
        if (threadIdx.x == 0) s_tail = n_fin;
        __syncthreads();
        for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
            if (!isfinite(xr[i])) {
                const int pos = atomicAdd(&s_tail, 1);
                if (pos < ncols) dr[pos] = i;
            }
        }
    } else {
        for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
            if (!isfinite(xr[i])) {
                const int pos = atomicAdd(&s_tail, 1);
                if (pos < ncols) dr[pos] = i;
            }
        }
        __syncthreads();
        const int base = s_tail;
        for (int i = threadIdx.x; i < n_fin; i += blockDim.x) {
            if (base + i < ncols) dr[base + i] = s_idx[i];
        }
    }
}

static void argsort_f32_i32_hip_rocprim(ggml_cuda_pool & pool,
                                        const float *    x,
                                        int *            dst,
                                        const int        ncols,
                                        const int        nrows,
                                        ggml_sort_order  order,
                                        cudaStream_t     stream) {
    ggml_cuda_pool_alloc<int>   temp_indices_alloc(pool, (size_t) ncols * nrows);
    ggml_cuda_pool_alloc<float> temp_keys_out_alloc(pool, (size_t) ncols * nrows);
    int *   temp_indices  = temp_indices_alloc.get();
    float * temp_keys_out = temp_keys_out_alloc.get();

    const int block_size = 256;
    const dim3 grid_size((ncols + block_size - 1) / block_size, nrows);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);

    size_t temp_storage_bytes = 0;
    if (nrows == 1) {
        if (order == GGML_SORT_ORDER_ASC) {
            CUDA_CHECK(rocprim::radix_sort_pairs(nullptr, temp_storage_bytes, x, temp_keys_out, temp_indices, dst, ncols, 0, 32, stream));
            ggml_cuda_pool_alloc<uint8_t> tmp(pool, temp_storage_bytes);
            CUDA_CHECK(rocprim::radix_sort_pairs(tmp.get(), temp_storage_bytes, x, temp_keys_out, temp_indices, dst, ncols, 0, 32, stream));
        } else {
            CUDA_CHECK(rocprim::radix_sort_pairs_desc(nullptr, temp_storage_bytes, x, temp_keys_out, temp_indices, dst, ncols, 0, 32, stream));
            ggml_cuda_pool_alloc<uint8_t> tmp(pool, temp_storage_bytes);
            CUDA_CHECK(rocprim::radix_sort_pairs_desc(tmp.get(), temp_storage_bytes, x, temp_keys_out, temp_indices, dst, ncols, 0, 32, stream));
        }
    } else {
        ggml_cuda_pool_alloc<int> offsets_alloc(pool, nrows + 1);
        int * offsets = offsets_alloc.get();
        const dim3 off_grid((nrows + 1 + block_size - 1) / block_size);
        init_offsets<<<off_grid, block_size, 0, stream>>>(offsets, ncols, nrows);

        if (order == GGML_SORT_ORDER_ASC) {
            CUDA_CHECK(rocprim::segmented_radix_sort_pairs(nullptr, temp_storage_bytes, x, temp_keys_out, temp_indices, dst, (unsigned int) (ncols * nrows), (unsigned int) nrows, offsets, offsets + 1, 0, 32, stream));
            ggml_cuda_pool_alloc<uint8_t> tmp(pool, temp_storage_bytes);
            CUDA_CHECK(rocprim::segmented_radix_sort_pairs(tmp.get(), temp_storage_bytes, x, temp_keys_out, temp_indices, dst, (unsigned int) (ncols * nrows), (unsigned int) nrows, offsets, offsets + 1, 0, 32, stream));
        } else {
            CUDA_CHECK(rocprim::segmented_radix_sort_pairs_desc(nullptr, temp_storage_bytes, x, temp_keys_out, temp_indices, dst, (unsigned int) (ncols * nrows), (unsigned int) nrows, offsets, offsets + 1, 0, 32, stream));
            ggml_cuda_pool_alloc<uint8_t> tmp(pool, temp_storage_bytes);
            CUDA_CHECK(rocprim::segmented_radix_sort_pairs_desc(tmp.get(), temp_storage_bytes, x, temp_keys_out, temp_indices, dst, (unsigned int) (ncols * nrows), (unsigned int) nrows, offsets, offsets + 1, 0, 32, stream));
        }
    }
}
#endif

void ggml_cuda_op_argsort(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

#ifdef GGML_CUDA_USE_CUB
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;

    // early return if we can use bitonic argsort
    if (shared_mem <= max_shared_mem && ncols <= 1024) {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
        return;
    }

    const int chunk_nrows = ggml_cuda_chunk_nrows(src0->nb[1], nrows);

    ggml_cuda_pool & pool = ctx.pool();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);

        argsort_f32_i32_cuda_cub(pool, src0_d, (int *) dst_d, ncols, iter_nrows, order, stream);

        src0_d += ncols * iter_nrows;
        dst_d  += ncols * iter_nrows;
    }
#elif defined(GGML_USE_HIP)
    const int    ncols_pad      = next_power_of_2(ncols);
    const size_t shared_mem     = ncols_pad * sizeof(int);
    const size_t max_shared_mem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
    if (shared_mem <= max_shared_mem && ncols <= 1024) {
        argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
        return;
    }
    // Use sparse finite-element path when not capturing; during capture reuse the last decision to avoid D2H sync.
    static thread_local bool last_was_sparse = false;
    bool is_capturing = false;
#ifdef USE_CUDA_GRAPH
    hipStreamCaptureStatus cap_st;
    CUDA_CHECK(hipStreamIsCapturing(stream, &cap_st));
    is_capturing = (cap_st != hipStreamCaptureStatusNone);
#endif
    bool use_sparse = false;
    if (ncols >= 8192 && nrows <= 64) {
        if (!is_capturing) {
            ggml_cuda_pool_alloc<int> cnt_alloc(ctx.pool(), nrows);
            k_count_finite_rows<<<nrows, 256, 0, stream>>>(src0_d, cnt_alloc.get(), ncols, nrows);
            std::vector<int> h_cnt(nrows);
            CUDA_CHECK(cudaMemcpyAsync(h_cnt.data(), cnt_alloc.get(), nrows * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            use_sparse = true;
            for (int c : h_cnt) {
                if (c > SPARSE_SORT_MAX) { use_sparse = false; break; }
            }
            last_was_sparse = use_sparse;
        } else {
            use_sparse = last_was_sparse;
        }
    }
    if (use_sparse) {
        if (order == GGML_SORT_ORDER_DESC) {
            k_argsort_sparse_f32_i32<GGML_SORT_ORDER_DESC><<<nrows, 256, 0, stream>>>(src0_d, (int *) dst_d, ncols, nrows);
        } else {
            k_argsort_sparse_f32_i32<GGML_SORT_ORDER_ASC><<<nrows, 256, 0, stream>>>(src0_d, (int *) dst_d, ncols, nrows);
        }
        return;
    }
    const int chunk_nrows = ggml_cuda_chunk_nrows(src0->nb[1], nrows);
    ggml_cuda_pool & pool = ctx.pool();
    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        int iter_nrows = std::min((int64_t) chunk_nrows, nrows - i);
        argsort_f32_i32_hip_rocprim(pool, src0_d, (int *) dst_d, ncols, iter_nrows, order, stream);
        src0_d += ncols * iter_nrows;
        dst_d  += ncols * iter_nrows;
    }
#else
    argsort_f32_i32_cuda_bitonic(src0_d, (int *) dst_d, ncols, nrows, order, stream);
#endif
}
