import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for LayerNorm
source = """
#include <torch/extension.h>

__global__ void layer_norm_kernel(const float* input, float* output, const float* weight, const float* bias,
                                  int N, int C, int H, int W, float eps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    const int n = idx / (C * H * W);
    const int remainder = idx % (C * H * W);
    const int c = remainder / (H * W);
    const int hw = remainder % (H * W);
    const int h = hw / W;
    const int w = hw % W;

    const int input_idx = n * C * H * W + c * H * W + h * W + w;
    const float x = input[input_idx];

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute sum and sum_sq for the current (n, c, h, w)
    for (int i = 0; i < W; ++i) {
        const int hw_i = h * W + i;
        const int input_i = n * C * H * W + c * H * W + hw_i;
        sum += input[input_i];
        sum_sq += input[input_i] * input[input_i];
    }

    const float mean = sum / W;
    const float var = sum_sq / W - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    const float normalized = (x - mean) * inv_std;
    const float weighted = normalized * weight[c] + bias[c];

    output[input_idx] = weighted;
}

torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    auto output = torch::empty_like(input);
    const int num_elements = N * C * H * W;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    layer_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        N, C, H, W, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Compile and load the CUDA extension
layer_norm_ext = load_inline(
    name='layer_norm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, x):
        return layer_norm_ext.layer_norm_cuda(
            x,
            self.ln.weight,
            self.ln.bias,
            self.ln.eps
        )