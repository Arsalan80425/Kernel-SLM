import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D Max Pooling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void maxpool3d_kernel(const float* input, float* output, 
                                int input_depth, int input_height, int input_width,
                                int kernel_size, int stride, int padding, int dilation,
                                int output_depth, int output_height, int output_width,
                                bool ceil_mode) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_depth * output_height * output_width) return;

    int d = idx / (output_height * output_width);
    int remainder = idx % (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    int start_d = d * stride;
    int start_h = h * stride;
    int start_w = w * stride;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_d = start_d + kd * dilation;
        if (ceil_mode && input_d >= input_depth) break;
        if (input_d < 0) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = start_h + kh * dilation;
            if (ceil_mode && input_h >= input_height) break;
            if (input_h < 0) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = start_w + kw * dilation;
                if (ceil_mode && input_w >= input_width) break;
                if (input_w < 0) continue;

                int input_idx = input_d * (input_height * input_width) + 
                               input_h * input_width + input_w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + padding - dilation * (kernel_size - 1) - (ceil_mode ? 1 : 0)) / stride + 1;
    int output_height = (input_height + padding - dilation * (kernel_size - 1) - (ceil_mode ? 1 : 0)) / stride + 1;
    int output_width = (input_width + padding - dilation * (kernel_size - 1) - (ceil_mode ? 1 : 0)) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_depth, input_height, input_width,
        kernel_size, stride, padding, dilation,
        output_depth, output_height, output_width,
        ceil_mode
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode);
"""

# Load the CUDA extension
maxpool3d_cuda = load_inline(
    name='maxpool3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.ceil_mode = ceil_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool3d_cuda.maxpool3d_cuda(
            x, self.kernel_size, self.stride, self.padding, self.dilation, self.ceil_mode
        )