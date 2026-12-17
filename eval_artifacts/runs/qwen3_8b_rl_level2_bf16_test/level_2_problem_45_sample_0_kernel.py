import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused linear + sigmoid + linear + logsumexp
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_sigmoid_gemm_logsumexp_kernel(
    const float* weight1, const float* bias1, const float* weight2, const float* bias2,
    float* output, int M, int K, int N) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    // First GEMM: linear1
    float* x = output + idx * N;
    float alpha = 1.f, beta = 0.f;
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias1, sizeof(bias1));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const float *A = weight1;
    const float *B = bias1;
    float *C = x;
    cublasLtMatmul(matmul_desc, handle, alpha, A, A_desc, B, B_desc, beta, C, C_desc, C, C_desc, 
                   nullptr, nullptr, at::cuda::getCurrentCUDAStream());

    // Apply sigmoid
    for (int i = 0; i < N; ++i) x[i] = 1.0f / (1.0f + expf(-x[i]));

    // Second GEMM: linear2
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias2, sizeof(bias2));
    A = weight2;
    B = bias2;
    cublasLtMatmul(matmul_desc, handle, alpha, A, A_desc, B, B_desc, beta, C, C_desc, C, C_desc, 
                   nullptr, nullptr, at::cuda::getCurrentCUDAStream());

    // Compute logsumexp
    float max_val = -INFINITY;
    for (int i = 0; i < N; ++i) max_val = fmaxf(max_val, C[i]);
    float sum_exp = 0.0f;
    for (int i = 0; i < N; ++i) sum_exp += expf(C[i] - max_val);
    C[0] = logf(sum_exp) + max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight1, torch::Tensor bias1, 
                             torch::Tensor weight2, torch::Tensor bias2) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight2.size(0);
    auto output = torch::empty({M, N}, x.options());

    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_sigmoid_gemm_logsumexp_kernel<<<grid_size, block_size>>>(
        weight1.data_ptr<float>(), bias1.data_ptr<float>(),
        weight2.data_ptr<float>(), bias2.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor weight1, torch::Tensor bias1, 
                             torch::Tensor weight2, torch::Tensor bias2);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.linear1.weight, self.linear1.bias, 
            self.linear2.weight, self.linear2.bias
        )