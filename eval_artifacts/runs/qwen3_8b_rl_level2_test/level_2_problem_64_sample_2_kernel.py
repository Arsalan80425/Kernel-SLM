import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LSE, LeakyReLU, and GELU operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void lse_leaky_gelu_kernel(const float* input, float* output, int row_size, float negative_slope, int num_rows) {
    int row = blockIdx.x;
    if (row >= num_rows) return;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        float val = input[row * row_size + i];
        max_val = fmaxf(max_val, val);
    }
    __shared__ float shared_max;
    if (threadIdx.x == 0) {
        shared_max = max_val;
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        sum_exp += expf(input[row * row_size + i] - shared_max);
    }
    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = sum_exp;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[row] = logf(shared_sum) + shared_max;
    }

    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        float x = input[row * row_size + i];
        x = (x > 0) ? x : x * negative_slope;
        x = (x > 0) ? x : x * negative_slope;
        x = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        x = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[row * row_size + i] = x;
    }
}

torch::Tensor lse_leaky_gelu_cuda(torch::Tensor input, float negative_slope) {
    int row_size = input.size(1);
    int num_rows = input.size(0);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = num_rows;
    lse_leaky_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), row_size, negative_slope, num_rows);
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
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias.data_ptr(), sizeof(bias.data_ptr()));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_STRIDE, &bias.stride(0), sizeof(bias.stride(0)));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
                                        sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, weight.data_ptr<float>(), A_desc,
                   x.data_ptr<float>(), B_desc, &beta, output.data_ptr<float>(), C_desc,
                   output.data_ptr<float>(), C_desc, nullptr, workspace.get(), workspace_size,
                   at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor lse_leaky_gelu_cuda(torch::Tensor input, float negative_slope);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['lse_leaky_gelu_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = custom_ops.linear_cuda(x, self.linear.weight, self.linear.bias)
        x = custom_ops.lse_leaky_gelu_cuda(x, 0.01)
        return x