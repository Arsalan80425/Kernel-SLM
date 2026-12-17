import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused GEMM + element-wise operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_activations_kernel(
    const float* __restrict__ A, const float* __restrict__ B_T, float* __restrict__ C,
    int M, int K, int N) {
    
    extern __shared__ float sdata[];
    
    int row = blockIdx.x;
    if (row >= M) return;

    // Load A rows into shared memory
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sdata[k] = A[row * K + k];
    }
    __syncthreads();

    // Warp reduction sum
    float sum = sdata[threadIdx.x];
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, s);
    }
    if (threadIdx.x == 0) {
        sdata[K] = sum;
    }
    __syncthreads();

    // Compute C and apply activation
    float sum_total = sdata[K];
    float inv_K = 1.0f / K;

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float val = sdata[k] * inv_K;
        val = val * (1.0f / (1.0f + expf(-val)));  // Swish
        val /= 2.0f;
        val = fminf(fmaxf(val, -1.0f), 1.0f);
        val = tanhf(val);
        val = fminf(fmaxf(val, -1.0f), 1.0f);
        C[row * N + k] = val;
    }
}

torch::Tensor fused_gemm_activations_cuda(
    torch::Tensor A, torch::Tensor B_T, torch::Tensor C) {
    
    int M = A.size(0);
    int K = A.size(1);
    int N = B_T.size(0);
    
    dim3 grid(M);
    dim3 block(256);
    size_t shmem = (K + 1) * sizeof(float);
    
    fused_gemm_activations_kernel<<<grid, block, shmem>>>(
        A.const_data_ptr<float>(),
        B_T.const_data_ptr<float>(),
        C.mutable_data_ptr<float>(),
        M, K, N
    );
    
    return C;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, x.options());
    
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    
    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr<float>(), sizeof(float*));
    
    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);
    
    const float alpha = 1.0f, beta = 0.0f;
    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);
    
    cublasLtMatmul(handle, matmul_desc, &alpha,
                   weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc,
                   &beta,
                   output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc,
                   nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());
    
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_activations_cuda(torch::Tensor A, torch::Tensor B_T, torch::Tensor C);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_activations_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        weight = self.gemm.weight
        bias = self.gemm.bias
        x = fused_ops.linear_cuda(x, weight, bias)
        return fused_ops.fused_gemm_activations_cuda(x, self.gemm.weight.t(), x)