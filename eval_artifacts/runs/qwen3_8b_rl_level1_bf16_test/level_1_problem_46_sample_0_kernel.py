import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                 int kernel_size, int stride, int padding, 
                                 int input_depth, int input_height, int input_width,
                                 int output_depth, int output_height, int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_depth * output_height * output_width) return;

    int d_out = idx / (output_height * output_width);
    int remainder = idx % (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    int total_input_elements = input_depth * input_height * input_width;
    int total_output_elements = output_depth * output_height * output_width;

    int input_idx = (d_out * stride - padding) * total_input_elements + 
                    (h_out * stride - padding) * input_width + 
                    (w_out * stride - padding);

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            for (int k = 0; k < kernel_size; ++k) {
                int input_d = d_out * stride - padding + i;
                int input_h = h_out * stride - padding + j;
                int input_w = w_out * stride - padding + k;

                if (input_d >= 0 && input_d < input_depth && 
                    input_h >= 0 && input_h < input_height && 
                    input_w >= 0 && input_w < input_width) {
                    input_idx += (input_d * input_height * input_width + 
                                 input_h * input_width + input_w);
                }
            }
        }
    }

    int input_idx_flat = input_idx / (input_depth * input_height * input_width);
    int c = input_idx_flat % input_depth;
    int n = input_idx_flat / input_depth;

    output[idx] = input[n * input_depth * input_height * input_width * input_width + 
                       c * input_height * input_width + 
                       input_h * input_width + input_w] / kernel_size;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, input.options());

    int num_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size, stride, padding,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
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