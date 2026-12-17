import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, int N, int C, int D, int H, int W, 
                                  int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w,
                                  int padding_d, int padding_h, int padding_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_elements = N * C * output_d * output_h * output_w;
    if (idx >= num_elements) return;

    // Calculate output indices
    int n = idx / (C * output_d * output_h * output_w);
    int remainder = idx % (C * output_d * output_h * output_w);
    int c = remainder / (output_d * output_h * output_w);
    remainder = remainder % (output_d * output_h * output_w);
    int dw = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int dh = remainder / output_w;
    int hw = remainder % output_w;
    int h = dh;
    int w = hw;

    // Calculate window start in input
    int d_start = dw * stride_d - padding_d;
    int h_start = dh * stride_h - padding_h;
    int w_start = hw * stride_w - padding_w;

    // Compute sum of window elements
    float sum = 0.0f;
    for (int dd = d_start; dd < d_start + kernel_d; ++dd) {
        for (int dh = h_start; dh < h_start + kernel_h; ++dh) {
            for (int dw = w_start; dw < w_start + kernel_w; ++dw) {
                int input_d = dd;
                int input_h = dh;
                int input_w = dw;
                if (input_d < 0 || input_d >= D || input_h < 0 || input_h >= H || input_w < 0 || input_w >= W) {
                    continue;
                }
                int input_idx = n * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w;
                sum += input[input_idx];
            }
        }
    }

    // Calculate and write output
    float avg = sum / (kernel_d * kernel_h * kernel_w);
    int output_idx = n * C * output_d * output_h * output_w + c * output_d * output_h * output_w + dw * output_h * output_w + dh * output_w + hw;
    output[output_idx] = avg;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    // Calculate output dimensions
    int output_d = (D + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C, output_d, output_h, output_w}, input.options());

    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool3d_ext = load_inline(
    name='avg_pool3d_ext',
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
        kernel_size = self.avg_pool.kernel_size[0]
        stride = self.avg_pool.stride[0] if self.avg_pool.stride[0] != 1 else kernel_size
        padding = self.avg_pool.padding[0]
        return avg_pool3d_ext.avg_pool3d_cuda(x, kernel_size, stride, padding)