import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for linear, max pooling, sum, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void sum_scale_kernel(const float* input, float* output, int M, float scale, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            sum += input[idx * K + i];
        }
        output[idx] = sum * scale;
    }
}

torch::Tensor sum_scale_cuda(torch::Tensor input, float scale) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty({M}, input.options());
    int block_size = 256;
    int num_blocks = (M + block_size - 1) / block_size;
    sum_scale_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), M, scale, K);
    return output;
}

__global__ void max_pool_kernel(const float* input, float* output, int N, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * L) {
        int n = idx / L;
        int l = idx % L;
        output[idx] = fmaxf(input[l * N], input[(l + 1) * N]);
    }
}

torch::Tensor max_pool_cuda(torch::Tensor input, int L) {
    int N = input.size(0);
    auto output = torch::empty({N, L / 2}, input.options());
    int block_size = 256;
    int num_blocks = (N * L + block_size - 1) / block_size;
    max_pool_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, L);
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);
    auto output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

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
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor max_pool_cuda(torch::Tensor input, int L);
torch::Tensor sum_scale_cuda(torch::Tensor input, float scale);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'max_pool_cuda', 'sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = custom_ops.linear_cuda(x, self.matmul.weight, self.matmul.bias)
        x = custom_ops.max_pool_cuda(x, self.max_pool.kernel_size[0])
        x = custom_ops.sum_scale_cuda(x, self.scale_factor)
        return x