import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, ReLU, and division
source = """
#include <torch/extension.h>

__global__ void linear_relu_div_kernel(
    const float* weight, const float* bias,
    float* output, float divisor,
    int M, int K, int N
) {
    extern __shared__ float smem[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;

    // Load weight and bias
    if (tid < K) {
        smem[tid] = weight[tid * N + row];
    } else {
        smem[tid] = 0.0f;
    }
    if (tid == K) {
        smem[K] = bias[row];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += smem[i];
    }
    __syncthreads();

    // Apply softmax
    float max_val = -INFINITY;
    for (int i = tid; i < K; i += blockDim.x) {
        max_val = fmaxf(max_val, smem[i]);
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum_exp += expf(smem[i] - max_val);
    }
    __syncthreads();

    float inv_sum = 1.0f / sum_exp;
    float softmax_val = expf(smem[tid] - max_val) * inv_sum;

    // Apply ReLU and division
    output[row * N + tid] = fmaxf(softmax_val, 0.0f) / divisor;
}

torch::Tensor linear_relu_div_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    int block_size = 256;
    int grid_size = (M * N + block_size - 1) / block_size;

    linear_relu_div_kernel<<<grid_size, block_size, (K+1)*sizeof(float)>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        divisor,
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor linear_relu_div_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
);
"""

# Load the CUDA extension
linear_relu_div = load_inline(
    name='linear_relu_div',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_relu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        return linear_relu_div.linear_relu_div_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.divisor
        )