import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for optimized matmul
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    auto output = torch::empty({A.size(0), B.size(1)}, A.options());

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = (A.dim() == 2 && A.stride(0) == 1) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = (B.dim() == 2 && B.stride(0) == 1) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    auto bias_ptr = c10::cuda::CUDACachingAllocator::get()->allocate(sizeof(float));
    *reinterpret_cast<float*>(bias_ptr.get()) = 0.f;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, M, A.stride(0));
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, N, B.stride(0));
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, M, N, output.stride(0));

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, 
                   A.data_ptr<float>(), A_desc, 
                   B.data_ptr<float>(), B_desc, &beta, 
                   output.data_ptr<float>(), C_desc, 
                   output.data_ptr<float>(), C_desc, 
                   nullptr, workspace.get(), workspace_size, 
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
matmul_cuda = load_inline(
    name='matmul_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return matmul_cuda.matmul_cuda(A, B)