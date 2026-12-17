import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d
source = """
#include <torch/extension.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int D, int H, int W,
    int out_C, int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W,
    int dilation_D, int dilation_H, int dilation_W,
    int groups,
    int output_D, int output_H, int output_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_C * output_D * output_H * output_W) return;

    // Calculate output indices
    int n = idx / (out_C * output_D * output_H * output_W);
    int remainder = idx % (out_C * output_D * output_H * output_W);
    int c = remainder / (output_D * output_H * output_W);
    remainder %= (output_D * output_H * output_W);
    int d_out = remainder / (output_H * output_W);
    remainder %= (output_H * output_W);
    int h_out = remainder / output_W;
    int w_out = remainder % output_W;

    // Calculate input indices
    int c_in = c * kernel_D * kernel_H * kernel_W / out_C;
    int kernel_idx = (c % out_C) * kernel_D * kernel_H * kernel_W + 
                     (d_out * stride_D - pad_D) * kernel_H * kernel_W +
                     (h_out * stride_H - pad_H) * kernel_W +
                     (w_out * stride_W - pad_W);

    // Apply dilation and calculate input indices
    int d_in = (d_out * stride_D - pad_D) / dilation_D;
    int h_in = (h_out * stride_H - pad_H) / dilation_H;
    int w_in = (w_out * stride_W - pad_W) / dilation_W;

    // Check if input indices are valid
    if (d_in < 0 || d_in >= D || h_in < 0 || h_in >= H || w_in < 0 || w_in >= W) {
        output[idx] = 0.0f;
        return;
    }

    // Calculate weight indices
    int weight_idx = c_in * kernel_D * kernel_H * kernel_W * groups + 
                     (d_in * kernel_H * kernel_W + h_in * kernel_W + w_in);

    // Perform element-wise multiplication and sum
    output[idx] = input[n * C * D * H * W + c_in * D * H * W + d_in * H * W + h_in * W + w_in] *
                  weight[weight_idx];
}

torch::Tensor fused_conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Get output dimensions
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);
    int out_C = weight.size(0) / groups;

    // Calculate output dimensions
    int output_D = (D + 2 * padding[0] - dilation[0] * (kernel_D - 1) - 1) / stride[0] + 1;
    int output_H = (H + 2 * padding[1] - dilation[1] * (kernel_H - 1) - 1) / stride[1] + 1;
    int output_W = (W + 2 * padding[2] - dilation[2] * (kernel_W - 1) - 1) / stride[2] + 1;

    // Create output tensor
    auto output = torch::empty({N, out_C, output_D, output_H, output_W}, input.options());

    // Launch kernel
    int total_elements = N * out_C * output_D * output_H * output_W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        out_C, kernel_D, kernel_H, kernel_W,
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        dilation[0], dilation[1], dilation[2],
        groups,
        output_D, output_H, output_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
fused_conv3d = load_inline(
    name='fused_conv3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv3d.fused_conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias,
            self.conv3d.stride,
            self.conv3d.padding,
            self.conv3d.dilation,
            self.conv3d.groups
        )