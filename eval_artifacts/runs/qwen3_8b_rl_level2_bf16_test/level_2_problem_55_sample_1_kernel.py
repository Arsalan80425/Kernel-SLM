import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, max_pool1d, sum, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_max_pool_sum_kernel(const float* input, float* output, int N, int C, int L, float scale_factor) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    const float* input_tile = input + batch_idx * C * L;
    float* output_tile = output + batch_idx * C;

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float max_val = -INFINITY;
        for (int l = threadIdx.y; l < L; l += blockDim.y) {
            int idx = c * L + l;
            if (idx < L) max_val = fmaxf(max_val, input_tile[idx]);
        }
        max_val = block_reduce_sum(max_val);
        output_tile[c] = max_val * scale_factor;
    }
}

torch::Tensor fused_max_pool_sum_cuda(torch::Tensor input, int kernel_size, float scale_factor) {
    int N = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    torch::Tensor output = torch::empty({N, C}, input.options());

    const dim3 block(32, 16);
    const dim3 grid(N);
    fused_max_pool_sum_kernel<<<grid, block>>>(input.const_data_ptr<float>(), output.mutable_data_ptr<float>(), N, C, L, scale_factor);
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.const_data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.const_data_ptr<float>(), A_desc,
                   x.const_data_ptr<float>(), B_desc, &beta, output.mutable_data_ptr<float>(), C_desc,
                   output.mutable_data_ptr<float>(), C_desc, nullptr, workspace.get(),
                   workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_max_pool_sum_cuda(torch::Tensor input, int kernel_size, float scale_factor);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_max_pool_sum_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.matmul.weight, self.matmul.bias)
        x = fused_ops.fused_max_pool_sum_cuda(x, self.max_pool.kernel_size[0], self.scale_factor)
        return x