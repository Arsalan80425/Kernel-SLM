import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void leaky_relu_kernel(const float* input, float* output, float negative_slope, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] > 0 ? input[idx] : input[idx] * negative_slope;
    }
}

torch::Tensor leaky_relu_cuda(torch::Tensor input, float negative_slope) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    leaky_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), negative_slope, num_elements);
    return output;
}

__global__ void multiply_kernel(const float* input, const float* multiplier, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * multiplier[idx % multiplier->numel()];
    }
}

torch::Tensor multiply_cuda(torch::Tensor input, torch::Tensor multiplier) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    multiply_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), multiplier.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void max_pool3d_kernel(const float* input, float* output, int input_depth, int input_height, int input_width,
                                 int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w,
                                 int output_depth, int output_height, int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = output_depth * output_height * output_width;
    if (idx >= total_output_elements) return;

    int d_out = idx / (output_height * output_width);
    int remainder = idx % (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    int d_start = d_out * stride_d;
    int h_start = h_out * stride_h;
    int w_start = w_out * stride_w;

    float max_val = -INFINITY;
    for (int d = d_start; d < d_start + kernel_d; ++d) {
        if (d >= input_depth) break;
        for (int h = h_start; h < h_start + kernel_h; ++h) {
            if (h >= input_height) break;
            for (int w = w_start; w < w_start + kernel_w; ++w) {
                if (w >= input_width) break;
                int input_idx = (d * input_height + h) * input_width + w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    int output_depth = (input_depth - kernel_d) / stride_d + 1;
    int output_height = (input_height - kernel_h) / stride_h + 1;
    int output_width = (input_width - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int total_output_elements = output.numel();
    const int block_size = 256;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_depth, input_height, input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_cuda(torch::Tensor input, float negative_slope);
torch::Tensor multiply_cuda(torch::Tensor input, torch::Tensor multiplier);
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        x = fused_ops.leaky_relu_cuda(x, 0.2)
        x = fused_ops.multiply_cuda(x, self.multiplier)
        x = fused_ops.leaky_relu_cuda(x, 0.2)
        x = fused_ops.max_pool3d_cuda(x, 2, 2)
        return x