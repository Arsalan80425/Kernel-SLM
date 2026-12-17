import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weights,
    float* output,
    int input_channels,
    int input_width,
    int input_height,
    int input_depth,
    int output_channels,
    int kernel_width,
    int kernel_height,
    int kernel_depth,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    const float* bias,
    int N,
    int C_out,
    int W_out,
    int H_out,
    int D_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * W_out * H_out * D_out) return;

    // Calculate output indices
    int n = idx / (C_out * W_out * H_out * D_out);
    int remaining = idx % (C_out * W_out * H_out * D_out);
    int c_out = remaining / (W_out * H_out * D_out);
    remaining %= (W_out * H_out * D_out);
    int w_out = remaining / (H_out * D_out);
    remaining %= (H_out * D_out);
    int h_out = remaining / D_out;
    int d_out = remaining % D_out;

    // Calculate input window starting positions
    int w_start = w_out * stride - padding;
    int h_start = h_out * stride - padding;
    int d_start = d_out * stride - padding;

    // Clamp window to input boundaries
    w_start = max(w_start, 0);
    w_start = min(w_start, input_width - kernel_width);
    h_start = max(h_start, 0);
    h_start = min(h_start, input_height - kernel_height);
    d_start = max(d_start, 0);
    d_start = min(d_start, input_depth - kernel_depth);

    // Apply kernel
    float sum = 0.0f;
    for (int kw = 0; kw < kernel_width; ++kw) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kd = 0; kd < kernel_depth; ++kd) {
                int w_in = w_start + kw * dilation;
                int h_in = h_start + kh * dilation;
                int d_in = d_start + kd * dilation;

                // Check if input indices are valid
                if (w_in < 0 || w_in >= input_width || h_in < 0 || h_in >= input_height || d_in < 0 || d_in >= input_depth) {
                    continue;
                }

                int input_idx = n * input_channels * input_width * input_height * input_depth +
                               c_out * input_width * input_height * input_depth +
                               w_in * input_height * input_depth +
                               h_in * input_depth +
                               d_in;
                sum += input[input_idx] * weights[kw * kernel_height * kernel_depth + kh * kernel_depth + kd];
            }
        }
    }

    if (has_bias) {
        sum += bias[c_out];
    }

    int output_idx = n * C_out * W_out * H_out * D_out +
                   c_out * W_out * H_out * D_out +
                   w_out * H_out * D_out +
                   h_out * D_out +
                   d_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weights,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation,
    int kernel_width,
    int kernel_height,
    int kernel_depth
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weights.dim() == 5, "Weights must be 5D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C_in = input.size(1);
    int W_in = input.size(2);
    int H_in = input.size(3);
    int D_in = input.size(4);

    int C_out = weights.size(0);
    int kernel_size = weights.size(1) * weights.size(2) * weights.size(3);

    // Calculate output dimensions
    int W_out = (W_in + 2 * padding - dilation * (kernel_width - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_height - 1) - 1) / stride + 1;
    int D_out = (D_in + 2 * padding - dilation * (kernel_depth - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out, W_out, H_out, D_out}, input.options());

    int total_elements = N * C_out * W_out * H_out * D_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weights.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C_in,
        W_in,
        H_in,
        D_in,
        C_out,
        kernel_width,
        kernel_height,
        kernel_depth,
        stride,
        padding,
        dilation,
        bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        N,
        C_out,
        W_out,
        H_out,
        D_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias, int stride, int padding, int dilation, int kernel_width, int kernel_height, int kernel_depth);
"""

# Load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_width, kernel_height, kernel_depth = self.conv3d.kernel_size
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([]),
            self.conv3d.stride[1],
            self.conv3d.padding[1],
            self.conv3d.dilation[1],
            kernel_width,
            kernel_height,
            kernel_depth
        )