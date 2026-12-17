import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM using cuBLASLt
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

torch::Tensor cublas_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const float alpha = 1.0f, beta = 0.0f;

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUDNN_BIAS_SLOPE, CUDNN_DATA_FLOAT, CUDNN_OPERATION_GEMM_DEFAULT);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    const float *bias_ptr = nullptr;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    const float *epilogue_args[] = {&alpha, &beta};
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE_ARGS, epilogue_args, 2 * sizeof(float));

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha,
                   A.data_ptr<float>(), A.stride(0), A.stride(1),
                   B.data_ptr<float>(), B.stride(0), B.stride(1),
                   &beta,
                   C.data_ptr<float>(), C.stride(0), C.stride(1),
                   C.data_ptr<float>(), C.stride(0), C.stride(1),
                   0, nullptr, 0, nullptr, at::cuda::getCurrentCUDAStream(),
                   workspace.get(), workspace_size);

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtDestroy(handle);

    return C;
}
"""

cpp_src = """
torch::Tensor cublas_gemm_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the custom CUDA extension
cublas_extension = load_inline(
    name='cublas_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cublas_gemm_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return cublas_extension.cublas_gemm_cuda(A, B)