import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 2D convolution
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int M, int C, int H, int W,
    int K_H, int K_W, int S_H, int S_W, int P_H, int P_W,
    int C_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * H_out * W_out) return;

    int m = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in = c_out * groups + threadIdx.z;
    int weight_idx = c_out * C * K_H * K_W + c_in * K_H * K_W;

    float sum = 0.0f;

    for (int h_in = h_out * S_H - P_H; h_in < h_out * S_H - P_H + K_H; ++h_in) {
        if (h_in < 0 || h_in >= H) continue;

        for (int w_in = w_out * S_W - P_W; w_in < w_out * S_W - P_W + K_W; ++w_in) {
            if (w_in < 0 || w_in >= W) continue;

            int input_idx = m * C * H * W + c_in * H * W + h_in * W + w_in;
            sum += input[input_idx] * weight[weight_idx];
            weight_idx += C * K_H * K_W;
        }
    }

    sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size_h, int kernel_size_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int groups
) {
    int M = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int C_out = weight.size(0) / groups;
    int K_H = kernel_size_h;
    int K_W = kernel_size_w;
    int S_H = stride_h;
    int S_W = stride_w;
    int P_H = padding_h;
    int P_W = padding_w;

    int H_out = (H + 2 * P_H - K_H) / S_H + 1;
    int W_out = (W + 2 * P_W - K_W) / S_W + 1;

    auto output = torch::empty({M, C_out, H_out, W_out}, input.options());

    int total_elements = M * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, C, H, W,
        K_H, K_W, S_H, S_W, P_H, P_W,
        C_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_size_h, int kernel_size_w,
                          int stride_h, int stride_w,
                          int padding_h, int padding_w,
                          int groups);
"""

# Load the CUDA extension
conv2d_cuda = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_cuda.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.groups
        )