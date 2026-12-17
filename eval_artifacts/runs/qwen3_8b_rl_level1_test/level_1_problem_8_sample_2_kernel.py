import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2, "A must be 2D");
    TORCH_CHECK(B.dim() == 2, "B must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "Incompatible matrix dimensions");

    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    const float* bias_ptr = nullptr;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, M, N, M);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   A.data_ptr<float>(), A_desc,
                   B.data_ptr<float>(), B_desc,
                   &beta,
                   output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc,
                   nullptr,
                   workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Compile and load the CUDA extension
custom_matmul = load_inline(
    name='custom_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return custom_matmul.matmul_cuda(A, B)