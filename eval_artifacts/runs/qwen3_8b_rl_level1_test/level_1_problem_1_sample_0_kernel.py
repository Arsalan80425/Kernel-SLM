import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for optimized matrix multiplication using cuBLAS
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor cublas_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto output = torch::empty_like(A);
    
    cublasLtHandle_t handle;
    cublasLtCreate(&handle);
    
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    auto bias = torch::zeros({N}, A.options());
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr(), sizeof(torch::Tensor));
    
    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, N, N, N);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, N, N, N);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, N, N);
    
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);
    
    const float alpha = 1.f, beta = 0.f;
    cublasLtMatmul(handle, matmul_desc, &alpha, 
                   A.data_ptr<float>(), A_desc,
                   B.data_ptr<float>(), B_desc,
                   &beta,
                   output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());
    
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtDestroy(handle);
    
    return output;
}
"""

cpp_src = """
torch::Tensor cublas_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
cublas_matmul = load_inline(
    name='cublas_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cublas_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return cublas_matmul.cublas_matmul_cuda(A, B)