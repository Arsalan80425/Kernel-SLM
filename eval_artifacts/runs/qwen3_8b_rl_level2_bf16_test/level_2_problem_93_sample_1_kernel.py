import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* conv_output,
    float add_value,
    float multiply_value,
    float* output,
    int N,
    int C,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Compute output indices
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Compute input indices for conv_transpose
    int input_n = n;
    int input_c = c;
    int input_h = h * stride - kernel_size / 2;
    int input_w = w * stride - kernel_size / 2;

    // Clamp input_h and input_w to valid range
    input_h = fmaxf(0, fminf(input_h, H - 1));
    input_w = fmaxf(0, fminf(input_w, W - 1));

    // Get input value
    float val = (input_h * W + input_w) * input_c + input_n * C * H * W;
    val = input[val];

    // Perform fused operations
    val += add_value;
    val = fminf(val, 0.0f);
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    val = gelu * multiply_value;

    // Write to output
    int output_idx = n * C * H * W + c * H * W + h * W + w;
    output[output_idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_output, float add_value, float multiply_value, int stride) {
    auto output = torch::empty_like(conv_output);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_elements = N * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        conv_output.const_data_ptr<float>(),
        add_value,
        multiply_value,
        output.mutable_data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_output, float add_value, float multiply_value, int stride);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv_transpose(x), self.add_value, self.multiply_value, self.conv_transpose.stride[0])