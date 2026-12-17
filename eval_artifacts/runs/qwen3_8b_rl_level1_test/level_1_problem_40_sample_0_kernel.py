import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Layer Normalization
source = """
#include <torch/extension.h>

__global__ void layer_norm_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                  int B, int C, int H, int W, int S, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H * W) return;

    // Calculate 4D indices
    int b = idx / S;
    int remainder = idx % S;
    int c = remainder / (H * W);
    remainder %= H * W;
    int h = remainder / W;
    int w = remainder % W;

    int c_hw = c * H * W;
    int spatial_idx = h * W + w;
    int feature_idx = b * C * H * W + c * H * W + spatial_idx;
    float val = input[feature_idx];

    // Sum reduction for mean
    float sum = val;
    for (int i = 1; i < blockDim.x; i *= 2) {
        sum += __shfl_down_sync(0xffffffff, val, i);
    }

    // Sum of squares reduction for variance
    float sum_sq = val * val;
    for (int i = 1; i < blockDim.x; i *= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, val * val, i);
    }

    // Calculate mean and variance
    float mean = sum / blockDim.x;
    float var = (sum_sq / blockDim.x) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    // Normalize and apply affine transformation
    float normalized = (val - mean) * inv_std;
    output[feature_idx] = normalized * weight[c] + bias[c];
}

torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int S = H * W;

    auto output = torch::empty_like(input);
    int num_elements = B * C * H * W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    layer_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        B, C, H, W, S, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Compile and load the CUDA extension
layer_norm_extension = load_inline(
    name='layer_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return layer_norm_extension.layer_norm_cuda(
            x,
            self.ln.weight,
            self.ln.bias,
            self.ln.eps
        )