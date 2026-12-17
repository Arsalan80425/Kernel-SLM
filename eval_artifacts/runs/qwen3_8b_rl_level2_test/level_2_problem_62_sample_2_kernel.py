import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cublasLt_ext.h>

#define WARP_SIZE 32

// LeakyReLU + Sum kernel
__global__ void leaky_relu_sum_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        output[idx] = val + fmaxf(val * negative_slope, 0.0f);
    }
}

torch::Tensor leaky_relu_sum_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    leaky_relu_sum_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}

// GroupNorm kernel
__global__ void group_norm_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                 int N, int C, int H, int W, int G, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    int g = c / G;
    int c_in_group = c % G;
    int channels_in_group = C / G;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < channels_in_group; ++i) {
        int c_idx = g * G + c_in_group + i;
        int hw_idx = h * W + w;
        int input_idx = n * C * H * W + c_idx * H * W + hw_idx;
        float val = input[input_idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / channels_in_group;
    float var = sum_sq / channels_in_group - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int i = 0; i < channels_in_group; ++i) {
        int c_idx = g * G + c_in_group + i;
        int hw_idx = h * W + w;
        int input_idx = n * C * H * W + c_idx * H * W + hw_idx;
        float val = (input[input_idx] - mean) * inv_std;
        val = val * weight[c_idx] + bias[c_idx];
        output[input_idx] = val;
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = N * C * H * W;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C, H, W, num_groups, eps
    );

    return output;
}

// Linear layer using cublasLt
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const float *A = weight.data_ptr<float>();
    const float *B = x.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *C = output.data_ptr<float>();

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

    const float alpha = 1.f, beta = 0.f;
    cublasLtMatmul(handle, matmul_desc, &alpha, A, A_desc, B, B_desc, &beta, C, C_desc, C, C_desc,
                   nullptr, workspace.get(), workspace_size, at::cuda::getCurrentCUDAStream());

    cublasLtMatmulDescDestroy(matmul_desc);
    cublasLtMatrixLayoutDestroy(A_desc);
    cublasLtMatrixLayoutDestroy(B_desc);
    cublasLtMatrixLayoutDestroy(C_desc);

    return output;
}
"""

cpp_src = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps);
torch::Tensor leaky_relu_sum_cuda(torch::Tensor input, float negative_slope);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_cuda', 'group_norm_cuda', 'leaky_relu_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        x = custom_ops.linear_cuda(x, self.fc.weight, self.fc.bias)
        x = custom_ops.group_norm_cuda(x, self.gn.weight, self.gn.bias, self.gn.num_groups, self.gn.eps)
        x = custom_ops.leaky_relu_sum_cuda(x, self.leaky_relu.negative_slope)
        return x