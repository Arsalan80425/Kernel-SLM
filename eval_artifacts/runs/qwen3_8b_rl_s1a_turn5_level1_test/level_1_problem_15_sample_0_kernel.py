import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA code using cuBLASLt for GEMM and custom kernel for tril
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void tril_kernel(const float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;
    int i = idx / N;
    int j = idx % N;
    output[idx] = (j <= i) ? input[idx] : 0.0f;
}

torch::Tensor tril_cuda(torch::Tensor input, int N) {
    auto output = torch::empty_like(input);
    int total_elements = N * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    tril_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N);
    return output;
}

torch::Tensor tril_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    auto C = torch::empty_like(A);
    
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = nullptr;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
    
    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, N, N, N);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, N, N, N);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, N, N);
    
    const float alpha = 1.0f, beta = 0.0f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);
    
    cublasLtMatmul(handle, matmul_desc, &alpha, 
                   B.data_ptr<float>(), B_desc,
                   A.data_ptr<float>(), A_desc,
                   &beta,
                   C.data_ptr<float>(), C_desc,
                   C.data_ptr<float>(), C_desc,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());
    
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
    
    return tril_cuda(C, N);
}
"""

cpp_src = """
torch::Tensor tril_matmul_cuda(torch::Tensor A, torch::Tensor B);
"""

# Load the optimized CUDA extension
tril_matmul_extension = load_inline(
    name='tril_matmul_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['tril_matmul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, A, B):
        return tril_matmul_extension.tril_matmul_cuda(A, B)