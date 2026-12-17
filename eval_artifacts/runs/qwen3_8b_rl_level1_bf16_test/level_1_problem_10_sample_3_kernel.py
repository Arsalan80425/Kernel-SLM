import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused batched GEMM
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int64_t N = A.size(0);
    int64_t M = A.size(1);
    int64_t K = A.size(2);
    int64_t L = B.size(1);
    auto output = torch::empty({N, M, L}, A.options());

    const float alpha = 1.f, beta = 0.f;
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    const float* Adptr = A.data_ptr<float>();
    const float* Bdptr = B.data_ptr<float>();
    float* Cdp = output.data_ptr<float>();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = nullptr;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, L, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, M, L, M);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulBatched(handle, matmul_desc, &alpha, Adptr, A_desc, Bdptr, B_desc,
                          &beta, Cdp, C_desc, Cdp, C_desc, nullptr,
                          workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream(),
                          N);

    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the CUDA extension
fused_matmul = load_inline(
    name='fused_matmul',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return fused_matmul.fused_matmul_cuda(A, B)