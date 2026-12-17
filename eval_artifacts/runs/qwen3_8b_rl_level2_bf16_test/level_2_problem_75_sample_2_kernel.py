import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernels for GEMM, GroupNorm, Min, and BiasAdd
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_min(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_min(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
    v = warp_reduce_min(v);
    return v;
}

__global__ void group_min_kernel(const float* input, float* output, int N, int C, int S, int group_size) {
    const int group_idx = blockIdx.x;
    const int c = group_idx / group_size;
    const int group_offset = group_idx % group_size;

    float min_val = INFINITY;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        const int idx = n * C * S + c * group_size + group_offset;
        min_val = fminf(min_val, input[idx]);
    }
    min_val = block_reduce_min(min_val);

    if (threadIdx.x == 0) {
        const int output_idx = c * S + group_offset;
        output[output_idx] = min_val;
    }
}

torch::Tensor group_min_cuda(torch::Tensor input, int num_groups) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int S = input.size(2);
    const int group_size = C / num_groups;

    auto output = torch::empty({num_groups, S}, input.options());
    const int block_size = 256;
    const int grid_size = num_groups;

    group_min_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, S, group_size
    );

    return output;
}

torch::Tensor min_cuda(torch::Tensor input, int dim, bool keepdim) {
    const int64_t size = input.numel();
    const int64_t grid_size = size / 1024 + 1;
    const int64_t block_size = 1024;

    torch::Tensor output = torch::empty({1}, input.options());
    min_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        dim
    );

    if (!keepdim) {
        output = output.squeeze(dim);
    }
    return output;
}

torch::Tensor bias_add_cuda(torch::Tensor x, torch::Tensor bias) {
    auto output = torch::empty_like(x);
    const int64_t size = x.numel();
    const int64_t grid_size = (size + 1023) / 1024;
    const int64_t block_size = 1024;

    bias_add_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc, nullptr, workspace.get(),
                   workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor group_min_cuda(torch::Tensor input, int num_groups);
torch::Tensor min_cuda(torch::Tensor input, int dim, bool keepdim);
torch::Tensor bias_add_cuda(torch::Tensor x, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'linear_cuda',
        'group_min_cuda',
        'min_cuda',
        'bias_add_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = custom_ops.linear_cuda(x, self.gemm.weight, self.gemm.bias)
        x = custom_ops.group_min_cuda(x, self.group_norm.num_groups)
        x = custom_ops.min_cuda(x, 1, True)
        x = custom_ops.bias_add_cuda(x, self.bias)
        return x