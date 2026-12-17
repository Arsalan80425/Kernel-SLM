import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose + Pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int N, int C, int H_in, int W_in,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_h, int output_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_elements = N * C * output_h * output_w;
    if (idx >= num_elements) return;

    // Calculate output indices
    int n = idx / (C * output_h * output_w);
    int c_out = (idx / (output_h * output_w)) % C;
    int y = (idx / output_w) % output_h;
    int x = idx % output_w;

    // Calculate input indices with padding
    int h_start = y * stride_h - padding_h;
    int w_start = x * stride_w - padding_w;

    float sum = 0.0f;
    int c_in = c_out * groups;
    int input_offset = n * C * H_in * W_in + c_in * H_in * W_in;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            
            sum += input[input_offset + h_in * W_in + w_in];
        }
    }

    output[idx] = sum / (kernel_h * kernel_w);
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int output_h = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w,
        1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_transpose_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv_transpose_pool_cuda(
            x,
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1]
        )