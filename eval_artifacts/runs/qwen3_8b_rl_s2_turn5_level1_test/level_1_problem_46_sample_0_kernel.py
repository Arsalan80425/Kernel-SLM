import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 3D average pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remaining = idx % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window start indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Calculate sum of window elements
    float sum = 0.0f;
    for (int dd = 0; dd < kernel_d; ++dd) {
        for (int dh = 0; dh < kernel_h; ++dh) {
            for (int dw = 0; dw < kernel_w; ++dw) {
                int d = d_start + dd;
                int h = h_start + dh;
                int w = w_start + dw;
                if (d >= 0 && d < D_in && h >= 0 && h < H_in && w >= 0 && w < W_in) {
                    sum += input[n * C * D_in * H_in * W_in +
                                 c * D_in * H_in * W_in +
                                 d * H_in * W_in +
                                 h * W_in +
                                 w];
                }
            }
        }
    }

    // Write average to output
    output[idx] = sum / (kernel_d * kernel_h * kernel_w);
}

torch::Tensor avg_pool3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool3d = load_inline(
    name='avg_pool3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size
        stride = self.avg_pool.stride
        padding = self.avg_pool.padding
        return avg_pool3d.avg_pool3d_cuda(x, kernel_size, stride, padding)