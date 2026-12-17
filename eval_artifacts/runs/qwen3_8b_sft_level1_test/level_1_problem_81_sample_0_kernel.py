import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    // Calculate output indices
    int batch = idx / (out_channels * H_out * W_out);
    int remainder = idx % (out_channels * H_out * W_out);
    int channel = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride - dilation * (kernel_size - 1) - padding;
    int w_start = w_out * stride - dilation * (kernel_size - 1) - padding;

    float sum = 0.0f;

    // Iterate over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh * dilation;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw * dilation;
            if (w_in < 0 || w_in >= W_in) continue;

            // Calculate input channel index
            int in_c = channel % in_channels;
            int weight_idx = (in_c * out_channels + channel / in_channels) * kernel_size * kernel_size;
            float weight_val = weight[weight_idx + kh * kernel_size + kw];

            // Calculate input element
            int input_idx = batch * in_channels * H_in * W_in +
                            in_c * H_in * W_in +
                            h_in * W_in +
                            w_in;
            float input_val = input[input_idx];

            sum += input_val * weight_val;
        }
    }

    // Apply bias if present
    if (has_bias) {
        sum += bias[channel / in_channels];
    }

    // Calculate output element index
    int output_idx = batch * out_channels * H_out * W_out +
                     channel * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    torch::Tensor bias
) {
    // Calculate output dimensions
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in - 1) * stride + dilation * (weight.size(2) - 1) + 1;
    int W_out = (W_in - 1) * stride + dilation * (weight.size(2) - 1) + 1;

    // Allocate output tensor
    torch::Tensor output = torch::empty({input.size(0), weight.size(0), H_out, W_out}, input.options());

    // Determine grid and block dimensions
    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    // Launch kernel
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        weight.size(0),
        weight.size(2),
        stride,
        padding,
        dilation,
        H_in,
        W_in,
        H_out,
        W_out,
        has_bias,
        has_bias ? bias.data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation, bool has_bias, torch::Tensor bias);
"""

# Load CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )