import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input, float* output,
    int N, int C_in, int C_out,
    int H_in, int W_in, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Compute 4D indices
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input channel and group
    int c_in = c_out * C_in / C_out;
    int group = c_out % groups;

    // Compute input window start positions
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float sum = 0.0f;

    // Iterate over kernel positions
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_start + kh * dilation_h;
            int w_in = w_start + kw * dilation_w;

            // Check if input position is valid
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in +
                                c_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    // Calculate output position
    int output_idx = n * C_out * H_out * W_out +
                     c_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int groups
) {
    // Get output dimensions
    int C_in = input.size(1);
    int C_out = groups * kernel_h * kernel_w;
    int H_out = (input.size(2) + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (input.size(3) + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({input.size(0), C_out, H_out, W_out}, input.options());
    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        C_in,
        C_out,
        input.size(2),
        input.size(3),
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_h, int kernel_w,
                                    int stride_h, int stride_w,
                                    int pad_h, int pad_w,
                                    int dilation_h, int dilation_w,
                                    int groups);
"""

# Compile and load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.groups = groups
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding
        dilation_h, dilation_w = self.dilation
        groups = self.groups
        return conv_transpose2d.conv_transpose2d_cuda(x, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups)