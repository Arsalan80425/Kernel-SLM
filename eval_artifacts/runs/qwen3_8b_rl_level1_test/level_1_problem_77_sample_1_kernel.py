import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start positions
    int d_in_start = d_out * stride - dilation * (kernel_size - 1) - padding;
    int h_in_start = h_out * stride - dilation * (kernel_size - 1) - padding;
    int w_in_start = w_out * stride - dilation * (kernel_size - 1) - padding;

    // Ensure window is within bounds
    if (d_in_start < 0 || d_in_start >= D_in || 
        h_in_start < 0 || h_in_start >= H_in || 
        w_in_start < 0 || w_in_start >= W_in) {
        return;
    }

    // Sum over input kernel positions
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd * dilation;
        if (d_in < 0 || d_in >= D_in) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh * dilation;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw * dilation;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate input index
                int input_idx = n * C_in * D_in * H_in * W_in + 
                               c_out * D_in * H_in * W_in + 
                               d_in * H_in * W_in + 
                               h_in * W_in + 
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c_out];
    }

    // Write output
    int output_idx = n * C_out * D_out * H_out * W_out + 
                    c_out * D_out * H_out * W_out + 
                    d_out * H_out * W_out + 
                    h_out * W_out + 
                    w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation) {

    // Calculate output dimensions
    int D_out = (input.size(2) - 1) * stride + kernel_size - 2 * padding;
    int H_out = (input.size(3) - 1) * stride + kernel_size - 2 * padding;
    int W_out = (input.size(4) - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({input.size(0), weight.size(0), D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>() if bias.defined() else nullptr,
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        input.size(4),
        weight.size(0),
        D_out,
        H_out,
        W_out,
        weight.size(1),
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.dilation[0]
        )