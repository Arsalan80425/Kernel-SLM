import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                  int batch_size, int channels, 
                                  int input_depth, int input_height, int input_width,
                                  int output_depth, int output_height, int output_width,
                                  int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_depth * output_height * output_width) return;

    int n = idx / (channels * output_depth * output_height * output_width);
    int remainder = idx % (channels * output_depth * output_height * output_width);
    int c = remainder / (output_depth * output_height * output_width);
    remainder %= (output_depth * output_height * output_width);
    int d_out = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    int start_d = d_out * stride - padding;
    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = start_d + kd;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = start_h + kh;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = start_w + kw;
                if (w_in < 0 || w_in >= input_width) continue;
                sum += input[((n * channels + c) * input_depth + d_in) * input_height * input_width + 
                             h_in * input_width + w_in];
            }
        }
    }
    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * channels * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_size, stride, padding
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
        stride = self.avg_pool.stride if self.avg_pool.stride is not None else kernel_size
        padding = self.avg_pool.padding
        return avg_pool3d.avg_pool3d_cuda(x, kernel_size, stride, padding)