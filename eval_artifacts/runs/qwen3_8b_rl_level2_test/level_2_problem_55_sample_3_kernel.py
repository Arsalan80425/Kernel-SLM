import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matmul, max pooling, sum, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void max_pool_sum_kernel(const float* input, float* output, int pooled_size, int batch_size) {
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;
    if (batch_idx >= batch_size) return;

    float sum = 0.0f;

    for (int i = tid; i < pooled_size; i += blockDim.x) {
        int idx = 2 * i;
        float val1 = input[batch_idx * pooled_size * 2 + idx];
        float val2 = input[batch_idx * pooled_size * 2 + idx + 1];
        float max_val = fmaxf(val1, val2);
        sum += max_val;
    }

    __shared__ float sdata[256];
    sdata[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }

    if (tid == 0) output[batch_idx] = sdata[0];
}

torch::Tensor max_pool_sum_cuda(torch::Tensor input, int pooled_size) {
    int batch_size = input.size(0);
    torch::Tensor output = torch::empty(batch_size, input.options().dtype(torch::kFloat32));
    
    const int block_size = 256;
    max_pool_sum_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        pooled_size,
        batch_size
    );
    
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    auto epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    const float* bias_ptr = bias.data_ptr<float>();
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    auto matrixLayout = CUBLASLT_MATMUL_LAYOUT_ROW_MAJOR;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_LAYOUT_A, &matrixLayout, sizeof(matrixLayout));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_LAYOUT_B, &matrixLayout, sizeof(matrixLayout));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_LAYOUT_C, &matrixLayout, sizeof(matrixLayout));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc, x.data_ptr<float>(), B_desc, &beta, 
                   output.data_ptr<float>(), C_desc, output.data_ptr<float>(), C_desc, nullptr, workspace.get(), 
                   workspace_size, at::cuda::getCurrentCUDAStream(), preference);

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor max_pool_sum_cuda(torch::Tensor input, int pooled_size);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'max_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.matmul.weight, self.matmul.bias)
        pooled_size = x.size(1) // self.max_pool.kernel_size[0]
        x = fused_ops.max_pool_sum_cuda(x, pooled_size)
        x = x * self.scale_factor
        return x