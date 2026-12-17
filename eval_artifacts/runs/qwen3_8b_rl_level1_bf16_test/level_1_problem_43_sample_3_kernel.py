import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D max pooling
source = """
#include <torch/extension.h>

__global__ void max_pool3d_kernel(const float* input, float* output, int batch_size, int channels, int input_depth, int input_height, int input_width,
                                  int kernel_depth, int kernel_height, int kernel_width,
                                  int stride_depth, int stride_height, int stride_width,
                                  int padding_depth, int padding_height, int padding_width,
                                  int dilation_depth, int dilation_height, int dilation_width,
                                  int output_depth, int output_height, int output_width) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_depth * output_height * output_width) {
        return;
    }

    // Decompose idx into output dimensions
    int n = idx / (channels * output_depth * output_height * output_width);
    int remaining = idx % (channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate window start indices
    int d_start = d * stride_depth - padding_depth;
    int h_start = h * stride_height - padding_height;
    int w_start = w * stride_width - padding_width;

    float max_val = -INFINITY;

    for (int i = 0; i < kernel_depth; ++i) {
        for (int j = 0; j < kernel_height; ++j) {
            for (int k = 0; k < kernel_width; ++k) {
                int input_d = d_start + i * dilation_depth;
                int input_h = h_start + j * dilation_height;
                int input_w = w_start + k * dilation_width;

                if (input_d >= 0 && input_d < input_depth &&
                    input_h >= 0 && input_h < input_height &&
                    input_w >= 0 && input_w < input_width) {

                    int input_idx = n * channels * input_depth * input_height * input_width +
                                    c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");

    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    // Calculate output dimensions
    int output_depth = ceil_mode ? (input_depth + padding - dilation * (kernel_size - 1) - 1) / stride + 1 :
                        (input_depth + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int output_height = ceil_mode ? (input_height + padding - dilation * (kernel_size - 1) - 1) / stride + 1 :
                        (input_height + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int output_width = ceil_mode ? (input_width + padding - dilation * (kernel_size - 1) - 1) / stride + 1 :
                        (input_width + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int kernel_depth = kernel_size;
    int kernel_height = kernel_size;
    int kernel_width = kernel_size;

    int stride_depth = stride;
    int stride_height = stride;
    int stride_width = stride;

    int padding_depth = padding;
    int padding_height = padding;
    int padding_width = padding;

    int dilation_depth = dilation;
    int dilation_height = dilation;
    int dilation_width = dilation;

    int num_elements = batch_size * channels * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, channels, input_depth, input_height, input_width,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        dilation_depth, dilation_height, dilation_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, bool ceil_mode);
"""

# Compile and load the CUDA extension
max_pool3d_ext = load_inline(
    name='max_pool3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool3d_cuda'],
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
        return max_pool3d_ext.max_pool3d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode
        )