import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, subtract, multiply, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    int M, int K, int N,
    float subtract_value, float multiply_value
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load weight and bias
    float* weight_ptr = weight + row * K;
    float* bias_ptr = bias + row;
    float* output_ptr = output + row * N;

    // Load weight into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = weight_ptr[i];
    }
    __syncthreads();

    // Compute sum of weights
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += sdata[i];
    }
    __syncthreads();

    // Compute mean and variance
    float mean = sum / K;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum_sq += (sdata[i] - mean) * (sdata[i] - mean);
    }
    sum_sq /= K;
    float inv_std = rsqrtf(sum_sq + 1e-8);

    // Compute output
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float val = 0.0f;
        for (int i = 0; i < K; i++) {
            val += sdata[i] * input[i * N + j];
        }
        val += bias_ptr[j];
        val -= subtract_value;
        val *= multiply_value;
        val = fmaxf(val, 0.0f);
        output_ptr[j] = val * inv_std;
    }
}

torch::Tensor fused_linear_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float subtract_value, float multiply_value
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = K * sizeof(float);

    fused_linear_relu_kernel<<<grid_size, block_size, shared_mem_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N,
        subtract_value, multiply_value
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, float multiply_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_relu_cuda(
            x, self.linear.weight, self.linear.bias,
            self.subtract_value, self.multiply_value
        )