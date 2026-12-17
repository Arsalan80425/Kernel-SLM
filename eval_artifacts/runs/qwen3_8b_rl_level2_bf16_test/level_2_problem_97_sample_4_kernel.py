import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + batchnorm + bias + divide + Swish
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, const float* gamma, const float* beta, float eps, float divide_value, float* output, int M, int K, int N) {
    extern __shared__ float sdata[];
    int tile_idx = blockIdx.x;
    int row = tile_idx / N;
    int col = tile_idx % N;

    // Compute GEMM (C = A * B^T)
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = row * K + k;
        int weight_idx = k * N + col;
        sum += input[input_idx] * weight[weight_idx];
    }
    sdata[col] = sum;
    __syncthreads();

    // Compute mean and variance for this feature
    float mean = sdata[col] / M;
    float variance = 0.0f;
    for (int m = 0; m < M; ++m) {
        int input_idx = m * K + k;
        int weight_idx = k * N + col;
        float val = input[input_idx] * weight[weight_idx];
        variance += (val - mean) * (val - mean);
    }
    variance /= M;
    sdata[col] = mean;
    sdata[col + N] = variance;
    __syncthreads();

    // Apply batchnorm and subsequent operations
    float norm_val = (sdata[col + N] - sdata[col]) / sqrtf(variance + eps);
    float x = (norm_val + sdata[col]) * gamma[col] + beta[col];
    x += bias[0];
    x /= divide_value;
    output[col] = x * tanhf(x);
}

torch::Tensor fused_op(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta, float eps, float divide_value) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty_like(input);
    int num_tiles = N * M;
    dim3 grid(num_tiles);
    dim3 block(1);
    size_t shared_mem = (2 * N + K) * sizeof(float);

    fused_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        divide_value,
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta, float eps, float divide_value);
"""

# Load the CUDA extension
fused_extension = load_inline(
    name='fused_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value

    def forward(self, x):
        return fused_extension.fused_op(
            x,
            self.matmul.weight,
            self.bias,
            self.bn.weight,
            self.bn.bias,
            self.bn.eps,
            self.divide_value
        )