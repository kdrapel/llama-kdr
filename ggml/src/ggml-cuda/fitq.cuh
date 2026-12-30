#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_op_fitq_hadamard(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_fitq_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_fitq_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
