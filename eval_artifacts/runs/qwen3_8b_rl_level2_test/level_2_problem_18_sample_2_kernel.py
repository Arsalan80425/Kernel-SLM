import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernels for linear and subsequent operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(const float* input, float* output, int batch_size, int out_features) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_ptr = input + row * out_features;
    float sum_val = 0.0f;
    float max_val = -INFINITY;
    float sum_logsumexp = 0.0f;
    float sum_logsumexp2 = 0.0f;

    // Compute sum and max
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        float val = row_ptr[i];
        sum_val += val;
        max_val = fmaxf(max_val, val);
    }
    __syncthreads();

    // Compute mean
    const float mean_val = sum_val / out_features;

    // Compute first logsumexp
    float log_sum = -INFINITY;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        log_sum = fmaxf(log_sum, row_ptr[i]);
    }
    __syncthreads();
    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        sum_exp += expf(row_ptr[i] - log_sum);
    }
    __syncthreads();
    float log_sum1 = log_sum + logf(sum_exp / out_features);

    // Compute second logsumexp
    float log_sum2 = -INFINITY;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        log_sum2 = fmaxf(log_sum2, row_ptr[i] - log_sum1);
    }
    __syncthreads();
    float sum_exp2 = 0.0f;
    for (int i = threadIdx.x; i < out_features; i += blockDim.x) {
        sum_exp2 += expf(row_ptr[i] - log_sum1 - log_sum2);
    }
    __syncthreads();
    float log_sum2_final = log_sum2 + logf(sum_exp2 / out_features) + log_sum1;

    output[row] = log_sum2_final;
}

torch::Tensor fused_ops_cuda(torch::Tensor input) {
    auto output = torch::empty({input.size(0), 1}, input.options());
    const int batch_size = input.size(0);
    const int out_features = input.size(1);
    const int block_size = 256;
    fused_ops_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );
    return output;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

    const float alpha = 1.f;
    const float beta = 0.f;

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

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

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulPreferenceCreate(&preference);
    cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc, nullptr,
                   workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);
    cublasLtMatmulDescDestroy(matmul_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.linear.weight, self.linear.bias)
        x = fused_ops.fused_ops_cuda(x)
        return x