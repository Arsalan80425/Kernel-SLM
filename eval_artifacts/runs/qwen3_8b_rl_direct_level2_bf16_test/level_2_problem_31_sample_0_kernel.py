import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + min + add + mul
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_add_mul_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int num_elements, float constant_value, float scaling_factor,
    int M, int K, int L, int N, int S, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (K * L * N);
    int remainder = idx % (K * L * N);
    int k = remainder / (L * N);
    remainder %= (L * N);
    int l = remainder / N;
    int n_idx = remainder % N;

    float val = 0.0f;
    for (int i = 0; i < K; ++i) {
        int input_idx = n * K * L * N + k * K * L * N + i * L * N + l * N + n_idx;
        val += input[input_idx];
    }
    val /= K;

    val = fminf(val, constant_value);
    val += bias[n_idx];
    val *= scaling_factor;

    output[idx] = val;
}

torch::Tensor fused_conv_min_add_mul_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float constant_value, float scaling_factor
) {
    int M = input.size(0);
    int K = input.size(1);
    int L = input.size(2);
    int N = input.size(3);

    int num_elements = M * K * L * N;
    auto output = torch::empty({M, K, L, N}, input.options());

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_min_add_mul_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        constant_value,
        scaling_factor,
        M, K, L, N, S, T
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_add_mul_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float constant_value, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_add_mul_cuda(
            x, self.conv.weight, self.bias, self.constant_value, self.scaling_factor
        )