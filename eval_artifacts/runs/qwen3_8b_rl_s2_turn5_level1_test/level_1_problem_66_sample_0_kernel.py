```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int groups,
    bool bias,
    const float* bias_ptr
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (output_idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose output index
    int n = output_idx / (C_out * D_out * H_out * W_out);
    int remainder = output_idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Calculate effective window dimensions
    int d_end = d_start + kernel_d * dilation_d;
    int h_end = h_start + kernel_h * dilation_h;
    int w_end = w_start + kernel_w * dilation_w;

    // Calculate input window bounds
    int d_min = max(d_start, 0);
    int d_max = min(d_end, D_in);
    int h_min = max(h_start, 0);
    int h_max = min(h_end, H_in);
    int w_min = max(w_start, 0);
    int w_max = min(w_end, W_in);

    // Calculate sum of valid input elements
    float sum = 0.0f;
    for (int d = d_min; d < d_max; ++d) {
        for (int h = h_min; h < h_max; ++h) {
            for (int w = w_min; w < w_max; ++w) {
                int input_d = d - d_start;
                int input_h = h - h_start;
                int input_w = w - w_start;
                
                // Check if within kernel bounds
                if (input_d >= kernel_d || input_d < 0 ||
                    input_h >= kernel_h || input_h < 0 ||
                    input_w >= kernel_w || input_w < 0) continue;
                
                // Calculate input channel
                int c_in = (c_out * C_in) / C_out + input_d * dilation_d / kernel_d;
                
                // Get input element
                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_in * D_in * H_in * W_in +
                               d * H_in * W_in +
                               h * W_in +
                               w;
                
                sum += input[input_idx];
            }
        }
    }

    // Apply bias if needed
    float val = sum;
    if (bias) val += bias_ptr[c_out];

    // Write output
    int output_idx_final = n * C_out * D_out * H_out * W_out +
                          c_out * D_out * H_out * W_out +
                          d_out * H_out * W_out +
                          h_out * W_out +
                          w_out;
    output[output_idx_final] = val;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int groups
) {
    // Ensure input is contiguous
    input = input.contiguous();

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);
    int C_out = weight.size(0) / groups;
    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    // Create output tensor
    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Get parameters
    bool has_bias = bias.defined();
    int num_blocks = N * C_out * D_out * H_out * W_out;
    int block_size = 256;

    // Launch kernel
    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        dilation_d,
        dilation_h,
        dilation_w,
        groups,
        has_bias,
        bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.empty(0),
            self.conv3d.stride[0],
            self.conv3d.stride[1