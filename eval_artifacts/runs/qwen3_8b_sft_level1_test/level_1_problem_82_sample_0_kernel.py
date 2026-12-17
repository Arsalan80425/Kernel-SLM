import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_conv_kernel(
    const float* input,
    float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int H_out_total, int W_out_total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out_total * W_out_total) return;

    // Decompose index into N, C, h_out, w_out
    int n = idx / (C * H_out_total * W_out_total);
    int c = (idx / (H_out_total * W_out_total)) % C;
    int h_out = (idx / W_out_total) % H_out_total;
    int w_out = idx % W_out_total;

    // Calculate input window indices
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Check if window is within bounds
    bool valid = true;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h = h_in_start + i;
            int w = w_in_start + j;
            if (h < 0 || h >= H_in || w < 0 || w >= W_in) {
                valid = false;
                break;
            }
        }
        if (!valid) break;
    }

    // Compute sum of valid window elements
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h = h_in_start + i;
            int w = w_in_start + j;
            if (h >= 0 && h < H_in && w >= 0 && w < W_in) {
                int input_idx = n * C * H_in * W_in + c * H_in * W_in + h * W_in + w;
                sum += input[input_idx];
            }
        }
    }

    // Write result if valid
    if (valid) {
        int output_idx = n * C * H_out_total * W_out_total + c * H_out_total * W_out_total + h_out * W_out_total + w_out;
        output[output_idx] = sum / (kernel_size * kernel_size);
    }
}

torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    int H_out_total = H_out;
    int W_out_total = W_out;

    torch::Tensor output = torch::empty({N, C, H_out_total, W_out_total}, input.options());

    int num_elements = N * C * H_out_total * W_out_total;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out_total, W_out_total,
        kernel_size, stride, padding,
        H_out_total, W_out_total
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_conv_cuda(
            x, self.kernel_size, self.stride, self.padding
        )