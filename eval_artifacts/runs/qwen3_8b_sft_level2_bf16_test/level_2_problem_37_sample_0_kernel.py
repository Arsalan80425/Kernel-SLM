import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, bias, and swish
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void swish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        output[idx] = x * (1.0f / (1.0f + expf(-x)));
    }
}

torch::Tensor swish_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    swish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor matmul_bias_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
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

    cublasOperation_t transA = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasOperation_t transB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));

    cublasLtMatrixLayout_t A_desc, B_desc, C_desc;
    cublasLtMatrixLayoutCreate(&A_desc, CUDA_R_32F, K, N, K);
    cublasLtMatrixLayoutCreate(&B_desc, CUDA_R_32F, K, M, K);
    cublasLtMatrixLayoutCreate(&C_desc, CUDA_R_32F, N, M, N);

    const size_t workspace_size = 1024 * 1024;
    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);

    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc,
                   nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, torch::Tensor gamma, torch::Tensor beta) {
    int M = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto output = torch::empty_like(x);

    const float eps = 1e-5f;

    const int block_size = 256;
    const int num_blocks = M * num_groups;

    const float *gamma_ptr = gamma.data_ptr<float>();
    const float *beta_ptr = beta.data_ptr<float>();

    __global__ void group_norm_kernel(const float* x, const float* gamma, const float* beta, float* output, int M, int C, int H, int W, int num_groups, float eps) {
        int group_idx = blockIdx.x / num_groups;
        int channel_idx = blockIdx.x % num_groups;

        int c_start = channel_idx * C / num_groups;
        int c_end = (channel_idx + 1) * C / num_groups;

        int total_elements = (c_end - c_start) * H * W;
        int tid = threadIdx.x;

        extern __shared__ float shm[];
        float* sum = shm;
        float* sum_sq = shm + blockDim.x;

        for (int i = tid; i < total_elements; i += blockDim.x) {
            int c = c_start + (i / (H * W));
            int hw = i % (H * W);
            int h = hw / W;
            int w = hw % W;

            int idx = group_idx * C * H * W + c * H * W + h * W + w;
            float val = x[idx];
            sum[i] = val;
            sum_sq[i] = val * val;
        }

        __syncthreads();

        float s = 0.f;
        float s2 = 0.f;

        for (int i = tid; i < total_elements; i += blockDim.x) {
            s += sum[i];
            s2 += sum_sq[i];
        }

        __syncthreads();

        atomicAdd(sum, s);
        atomicAdd(sum_sq, s2);

        __syncthreads();

        if (tid == 0) {
            float mean = s / total_elements;
            float var = (s2 / total_elements) - (mean * mean);
            float inv_std = rsqrtf(var + eps);
            gamma_val = gamma[c_start + (tid % (c_end - c_start))];
            beta_val = beta[c_start + (tid % (c_end - c_start))];
        }

        __syncthreads();

        for (int i = tid; i < total_elements; i += blockDim.x) {
            int c = c_start + (i / (H * W));
            int hw = i % (H * W);
            int h = hw / W;
            int w = hw % W;

            int idx = group_idx * C * H * W + c * H * W + h * W + w;
            float val = (sum[i] - mean) * inv_std * gamma_val + beta_val;
            output[idx] = val;
        }
    }

    group_norm_kernel<<<num_blocks, block_size, 2 * block_size * sizeof(float)>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        output.data_ptr<float>(), M, C, H, W, num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor matmul_bias_swish_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, torch::Tensor gamma, torch::Tensor beta);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['matmul_bias_swish_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = fused_ops.matmul_bias_swish_cuda(x, self.matmul.weight, self.matmul.bias)
        x = fused_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.weight, self.group_norm.bias)
        return x