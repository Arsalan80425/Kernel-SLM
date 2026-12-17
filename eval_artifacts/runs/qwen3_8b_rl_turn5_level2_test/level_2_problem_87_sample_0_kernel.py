import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, subtraction, and Mish activation
source = """
#include <torch/extension.h>

__global__ void conv_sub_mish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    float subtract1,
    float subtract2,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size,
    int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int b = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int i = rem / W_out;
    int j = rem % W_out;

    // Calculate input window start positions
    int i_start = i * stride - padding;
    int j_start = j * stride - padding;

    float sum = 0.0f;

    // Perform convolution with kernel
    for (int di = 0; di < kernel_size; ++di) {
        for (int dj = 0; dj < kernel_size; ++dj) {
            int ni = i_start + di;
            int nj = j_start + dj;

            if (ni >= 0 && ni < H_in && nj >= 0 && nj < W_in) {
                int input_idx = b * C_in * H_in * W_in +
                                c_out * H_in * W_in +
                                ni * W_in +
                                nj;
                sum += input[input_idx] * weight[di * kernel_size + dj];
            }
        }
    }

    // Apply bias and subtract operations
    float val = sum + bias[c_out] - subtract1 - subtract2;

    // Compute Mish activation
    float softplus = log1pf(expf(val));
    output[idx] = val * tanhf(softplus);
}

torch::Tensor conv_sub_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract1,
    float subtract2,
    int kernel_size,
    int stride,
    int padding
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        subtract1,
        subtract2,
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size,
        stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract1, float subtract2, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
conv_sub_mish = load_inline(
    name='conv_sub_mish',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        return conv_sub_mish.conv_sub_mish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract_value_1,
            self.subtract_value_2,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )