import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear (GEMM) and logsumexp
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void logsumexp_kernel(const float* input, float* output, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float max_val = -INFINITY;
    for (int j = idx; j < D; j += gridDim.x) {
        max_val = fmaxf(max_val, input[idx * D + j]);
    }
    __shared__ float s_max_val[1024];
    s_max_val[threadIdx.x] = max_val;
    __syncthreads();

    float sum = 0.0f;
    for (int j = idx; j < D; j += gridDim.x) {
        sum += expf(input[idx * D + j] - s_max_val[threadIdx.x]);
    }
    __shared__ float s_sum[1024];
    s_sum[threadIdx.x] = sum;
    __syncthreads();

    sum = (threadIdx.x == 0) ? s_sum[0] : 0.0f;
    __syncthreads();

    if (threadIdx.x == 0) {
        s_max_val[0] = s_max_val[0] + logf(sum);
    }
    __syncthreads();

    output[idx] = s_max_val[0];
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty(N, input.options());
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    logsumexp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);
    return output;
}

// Fused LeakyReLU + GELU kernel
__global__ void leaky_relu_gelu_kernel(const float* input, float* output, int num_elements, float negative_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float x = input[idx];
    x = fmaxf(x, 0.0f * negative_slope);
    x = fmaxf(x, x * negative_slope);
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[idx] = gelu;
}

torch::Tensor leaky_relu_gelu_cuda(torch::Tensor input, float negative_slope) {
    int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    leaky_relu_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements, negative_slope);
    return output;
}

// Custom CUDA extension for fused operations
torch::Tensor fused_linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    torch::Tensor output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    const float alpha = 1.f;
    const float beta = 0.f;

    auto handle = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t matmul_desc;
    cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);

    cublasOperation_t trans_A = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_A, sizeof(trans_A));
    cublasOperation_t trans_B = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_B, sizeof(trans_B));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor logsumexp_cuda(torch::Tensor input);
torch::Tensor leaky_relu_gelu_cuda(torch::Tensor input, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_cuda', 'logsumexp_cuda', 'leaky_relu_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        # Fused linear + logsumexp
        x = fused_ops.fused_linear_cuda(x, self.linear.weight, self.linear.bias)
        x = fused_ops.logsumexp_cuda(x)
        # Fused LeakyReLU + GELU
        x = fused_ops.leaky_relu_gelu_cuda(x, 0.01)
        return x