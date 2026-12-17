import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for ConvTranspose3d + clamp + divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_clamp_divide_kernel(
    const float* input,
    float* output,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) {
        return;
    }

    // Compute output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input window positions
    int id_start = d * stride - padding;
    int ih_start = h * stride - padding;
    int iw_start = w * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int id = id_start + kd;
        if (id < 0 || id >= input_depth) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int ih = ih_start + kh;
            if (ih < 0 || ih >= input_height) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int iw = iw_start + kw;
                if (iw < 0 || iw >= input_width) continue;

                int input_idx = n * input_channels * input_depth * input_height * input_width +
                               c * input_depth * input_height * input_width +
                               id * input_height * input_width +
                               ih * input_width +
                               iw;
                
                sum += input[input_idx];
            }
        }
    }

    float val = sum / (kernel_size * kernel_size * kernel_size);
    val = fmaxf(val, min_value);
    val /= divisor;
    output[idx] = val;
}

torch::Tensor fused_conv_transpose_clamp_divide_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, input_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_clamp_divide_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        min_value,
        divisor,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_clamp_divide_cuda(torch::Tensor input, int kernel_size, int stride, int padding, float min_value, float divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_clamp_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_transpose_clamp_divide_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.min_value,
            self.divisor
        )