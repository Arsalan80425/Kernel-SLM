import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernels for each operation
source = """
#include <torch/extension.h>

__global__ void leaky_relu_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        output[idx] = (val > 0) ? val : val * negative_slope;
    }
}

__global__ void multiply_kernel(const float* input, const float* multiplier, float* output, int multiplier_size, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * multiplier[idx % multiplier_size];
    }
}

__global__ void max_pool3d_kernel(const float* input, float* output, int input_depth, int input_height, int input_width,
                                 int output_depth, int output_height, int output_width,
                                 int kernel_size, int stride, int padding, int multiplier_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_depth * output_height * output_width) return;

    // Compute output indices
    int d = idx / (output_height * output_width);
    int rem = idx % (output_height * output_width);
    int h = rem / output_width;
    int w = rem % output_width;

    // Compute input window start positions
    int input_d_start = d * stride - padding;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    // Find maximum in window
    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= input_depth) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;
                int input_idx = ((input_d) * input_height + input_h) * input_width + input_w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor leaky_relu_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    leaky_relu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}

torch::Tensor multiply_cuda(torch::Tensor input, torch::Tensor multiplier) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int multiplier_size = multiplier.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    multiply_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), multiplier.data_ptr<float>(), output.data_ptr<float>(), multiplier_size, num_elements);
    return output;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    
    int output_depth = (input_depth + 2 * padding - stride) / stride + 1;
    int output_height = (input_height + 2 * padding - stride) / stride + 1;
    int output_width = (input_width + 2 * padding - stride) / stride + 1;
    
    auto output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, input.options());
    int total_elements = output.numel();
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        multiplier_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_cuda(torch::Tensor input, float negative_slope);
torch::Tensor multiply_cuda(torch::Tensor input, torch::Tensor multiplier);
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['leaky_relu_cuda', 'multiply_cuda', 'max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.max_pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        x = custom_ops.max_pool3d_cuda(x, 2, 2, 0)  # kernel_size=2, stride=2, padding=0
        return x