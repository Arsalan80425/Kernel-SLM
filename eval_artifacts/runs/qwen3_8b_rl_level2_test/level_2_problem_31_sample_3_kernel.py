import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused conv + min + add + mul
source = """
#include <torch/extension.h>

__global__ void conv_min_add_mul_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, float min_val, float scale,
    int H, int W, int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = H * W;
    if (idx >= total_elements) return;

    int h = idx / W;
    int w = idx % W;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int nh = h + i;
        if (nh < 0 || nh >= H) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int nw = w + j;
            if (nw < 0 || nw >= W) continue;
            sum += input[nh * W + nw];
        }
    }

    float avg = sum / (kernel_size * kernel_size);
    float val = fminf(avg, min_val);
    val += bias[h * W];
    val *= scale;

    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             float min_val, float scale, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, H, W)");
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int total_elements = H * W;

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_min_add_mul_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        min_val,
        scale,
        H,
        W,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             float min_val, float scale, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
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
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.constant_value,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )