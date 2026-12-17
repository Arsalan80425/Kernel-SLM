import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D convolution, leaky ReLU, sum, clamp, and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>
#include <cublasLt_ext.h>

__global__ void fused_activation_kernel(
    const float* input,
    const float* sum_tensor,
    float* output,
    int num_elements,
    int kernel_size,
    int stride,
    int padding,
    float negative_slope,
    float clamp_min,
    float clamp_max,
    int num_output_channels,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int channel = idx / (output_depth * output_height * output_width);
    int remainder = idx % (output_depth * output_height * output_width);
    int depth = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int height = remainder / output_width;
    int width = remainder % output_width;

    float sum = sum_tensor[channel];

    for (int d = -padding; d <= kernel_size - padding - 1; ++d) {
        for (int h = -padding; h <= kernel_size - padding - 1; ++h) {
            for (int w = -padding; w <= kernel_size - padding - 1; ++w) {
                int input_d = depth + d;
                int input_h = height + h;
                int input_w = width + w;
                if (input_d >= 0 && input_d < input_depth && input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                    int input_idx = input_d * input_height * input_width * input_channels +
                                    input_h * input_width * input_channels +
                                    input_w * input_channels +
                                    channel;
                    sum += input[input_idx];
                }
            }
        }
    }

    float leaky_relu = sum * (sum >= 0 ? 1.0f : negative_slope);
    leaky_relu = fmaxf(clamp_min, fminf(leaky_relu, clamp_max));
    float gelu = 0.5f * leaky_relu * (1.0f + tanhf(0.7978845608f * (leaky_relu + 0.044715f * leaky_relu * leaky_relu * leaky_relu)));

    output[idx] = gelu;
}

torch::Tensor fused_activation_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    float negative_slope,
    float clamp_min,
    float clamp_max
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(sum_tensor.dim() == 4, "sum_tensor must be 4D");
    TORCH_CHECK(sum_tensor.size(1) == 1, "sum_tensor must have size 1 in channel dimension");
    TORCH_CHECK(sum_tensor.size(2) == 1, "sum_tensor must have size 1 in height dimension");
    TORCH_CHECK(sum_tensor.size(3) == 1, "sum_tensor must have size 1 in width dimension");

    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = input_depth;
    int output_height = input_height;
    int output_width = input_width;

    int num_output_channels = sum_tensor.size(0);
    int num_elements = batch_size * num_output_channels * output_depth * output_height * output_width;

    auto output = torch::empty({batch_size, num_output_channels, output_depth, output_height, output_width}, input.options());

    int kernel_size = 3;
    int stride = kernel_size;
    int padding = 1;

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_activation_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        sum_tensor.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_elements,
        kernel_size,
        stride,
        padding,
        negative_slope,
        clamp_min,
        clamp_max,
        num_output_channels,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor sum_tensor, float negative_slope, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_activation = load_inline(
    name='fused_activation',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        return fused_activation.fused_activation_cuda(
            x,
            self.sum_tensor,
            0.2,
            -1.0,
            1.0
        )