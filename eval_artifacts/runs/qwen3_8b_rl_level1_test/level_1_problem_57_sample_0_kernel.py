import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int kernel_size, int stride, int padding, int output_padding,
    int groups, int kernel_size_sq, int stride_sq,
    bool bias_present, const float* bias,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input channel and kernel indices
    int c_in = c_out * C_in / C_out;
    int kernel_idx = (c_out % C_out) * C_in / C_out * kernel_size_sq;

    float sum = 0.0f;

    // Calculate input window start positions
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Iterate over kernel elements
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;

            // Check if input window is valid
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                // Calculate input channel index within group
                int c_in_group = c_in % (C_in / groups);
                int input_idx = n * C_in * H_in * W_in + 
                               c_in_group * H_in * W_in + 
                               h_in * W_in + 
                               w_in;
                float input_val = input[input_idx];

                // Calculate weight index
                int weight_idx = kernel_idx + kh * kernel_size + kw;
                float weight_val = weight[weight_idx];

                sum += input_val * weight_val;
            }
        }
    }

    // Add bias if present
    if (bias_present) {
        sum += bias[c_out];
    }

    // Write output
    int output_idx = n * C_out * H_out * W_out + 
                    c_out * H_out * W_out + 
                    h_out * W_out + 
                    w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool bias_present,
    torch::Tensor bias
) {
    // Calculate output dimensions
    int H_out = (input.size(2) - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (input.size(3) - 1) * stride + kernel_size - 2 * padding + output_padding;
    
    auto output = torch::empty({input.size(0), weight.size(0), H_out, W_out}, input.options());

    // Determine grid and block dimensions
    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    // Launch kernel
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        weight.size(0),
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        kernel_size * kernel_size,
        stride * stride,
        bias_present,
        bias.data_ptr<float>(),
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int output_padding, int groups, bool bias_present, torch::Tensor bias);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups,
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )