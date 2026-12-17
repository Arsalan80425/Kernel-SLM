import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d
source = """
#include <torch/extension.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input and weight indices
    int c_in = c_out * C_in / C_out;
    int weight_offset = c_out * C_in * kernel_d * kernel_h * kernel_w / groups;
    float sum = 0.0f;

    // Iterate over all input channels and kernel positions
    for (int c = 0; c < C_in / groups; c++) {
        for (int kd = 0; kd < kernel_d; kd++) {
            int d_in = d_out * stride_d - padding_d + kd * dilation_d;
            if (d_in < 0 || d_in >= D_in) continue;

            for (int kh = 0; kh < kernel_h; kh++) {
                int h_in = h_out * stride_h - padding_h + kh * dilation_h;
                if (h_in < 0 || h_in >= H_in) continue;

                for (int kw = 0; kw < kernel_w; kw++) {
                    int w_in = w_out * stride_w - padding_w + kw * dilation_w;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    int weight_idx = weight_offset + c * kernel_d * kernel_h * kernel_w +
                                     kd * kernel_h * kernel_w +
                                     kh * kernel_w +
                                     kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Get weight dimensions
    int C_out = weight.size(0);
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];

    // Calculate output dimensions
    int D_out = (D_in + 2 * padding[0] - dilation[0] * (kernel_d - 1) - 1) / stride[0] + 1;
    int H_out = (H_in + 2 * padding[1] - dilation[1] * (kernel_h - 1) - 1) / stride[1] + 1;
    int W_out = (W_in + 2 * padding[2] - dilation[2] * (kernel_w - 1) - 1) / stride[2] + 1;

    // Create output tensor
    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        dilation[0], dilation[1], dilation[2],
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = list(self.conv3d.kernel_size)
        stride = list(self.conv3d.stride)
        padding = list(self.conv3d.padding)
        dilation = list(self.conv3d.dilation)
        groups = self.conv3d.groups
        return conv3d_cuda.conv3d_cuda(x, self.conv3d.weight, kernel_size, stride, padding, dilation, groups)