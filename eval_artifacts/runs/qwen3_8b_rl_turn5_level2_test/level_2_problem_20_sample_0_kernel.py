import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + element-wise operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_add_mul_kernel(
    const float* input,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int in_depth,
    int in_height,
    int in_width,
    int out_channels,
    int out_depth,
    int out_height,
    int out_width,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int stride_depth,
    int stride_height,
    int stride_width,
    int padding_depth,
    int padding_height,
    int padding_width,
    int output_padding_depth,
    int output_padding_height,
    int output_padding_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * out_depth * out_height * out_width) return;

    // Calculate output indices
    int n = idx / (out_channels * out_depth * out_height * out_width);
    int remaining = idx % (out_channels * out_depth * out_height * out_width);
    int c = remaining / (out_depth * out_height * out_width);
    remaining %= (out_depth * out_height * out_width);
    int od = remaining / (out_height * out_width);
    remaining %= (out_height * out_width);
    int oh = remaining / out_width;
    int ow = remaining % out_width;

    // Calculate input indices using ConvTranspose3d formula
    int id = (od - output_padding_depth) * stride_depth - padding_depth;
    int ih = (oh - output_padding_height) * stride_height - padding_height;
    int iw = (ow - output_padding_width) * stride_width - padding_width;

    // Apply kernel size and stride
    id = id / stride_depth * kernel_depth;
    ih = ih / stride_height * kernel_height;
    iw = iw / stride_width * kernel_width;

    // Clamp to valid input indices
    id = max(0, min(id, in_depth - 1));
    ih = max(0, min(ih, in_height - 1));
    iw = max(0, min(iw, in_width - 1));

    // Calculate input channel index
    int input_idx = n * in_channels * in_depth * in_height * in_width +
                   c * in_depth * in_height * in_width +
                   id * in_height * in_width +
                   ih * in_width +
                   iw;

    // Perform fused operations
    float val = input[input_idx];
    float b = bias[c];
    val = val + b;
    val = val + val;  // x + original_x
    val = val * val;   // x * original_x
    val = val + val;   // x + original_x
    output[idx] = val;
}

torch::Tensor conv_transpose_add_mul_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(bias.dim() == 4, "Bias must be 4D");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_depth = input.size(2);
    int in_height = input.size(3);
    int in_width = input.size(4);
    
    int out_channels = bias.size(0);
    int out_depth = input.size(2) * stride - 2 * padding + output_padding;
    int out_height = input.size(3) * stride - 2 * padding + output_padding;
    int out_width = input.size(4) * stride - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, out_depth, out_height, out_width}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_add_mul_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_depth,
        in_height,
        in_width,
        out_channels,
        out_depth,
        out_height,
        out_width,
        kernel_size,
        kernel_size,
        kernel_size,
        stride,
        stride,
        stride,
        padding,
        padding,
        padding,
        output_padding,
        output_padding,
        output_padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_mul_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_mul_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_ext.conv_transpose_add_mul_cuda(
            x,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )