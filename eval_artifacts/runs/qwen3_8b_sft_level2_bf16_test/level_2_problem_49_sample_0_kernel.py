import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Softmax + Sigmoid
source = """
#include <torch/extension.h>

__global__ void conv_transpose_softmax_sigmoid_kernel(
    const float* input,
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
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int kernel_volume,
    bool has_bias
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = batch_size * out_channels * out_depth * out_height * out_width;
    if (idx >= total_elements) return;

    // Decompose index into 5D output coordinates
    int n = idx / (out_channels * out_depth * out_height * out_width);
    int c = (idx / (out_depth * out_height * out_width)) % out_channels;
    int d = (idx / (out_height * out_width)) % out_depth;
    int h = (idx / out_width) % out_height;
    int w = idx % out_width;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    // Compute input window indices
    int input_d_start = d * stride - padding - output_padding;
    int input_h_start = h * stride - padding - output_padding;
    int input_w_start = w * stride - padding - output_padding;

    // Apply softmax and sigmoid in fused manner
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_d = input_d_start + kd;
                int input_h = input_h_start + kh;
                int input_w = input_w_start + kw;

                if (input_d >= 0 && input_d < in_depth && 
                    input_h >= 0 && input_h < in_height && 
                    input_w >= 0 && input_w < in_width) {
                    
                    int input_idx = n * in_channels * in_depth * in_height * in_width +
                                    c * in_depth * in_height * in_width +
                                    input_d * in_height * in_width +
                                    input_h * in_width +
                                    input_w;
                    
                    float val = input[input_idx];
                    max_val = fmaxf(max_val, val);
                    sum_val += val;
                }
            }
        }
    }

    float softmax = (sum_val > 0.0f) ? expf(sum_val - max_val) : 0.0f;
    float sigmoid = 1.0f / (1.0f + expf(-softmax));
    output[idx] = sigmoid;
}

torch::Tensor conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    bool has_bias
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch_size, in_channels, D, H, W)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_depth = input.size(2);
    int in_height = input.size(3);
    int in_width = input.size(4);
    
    // Calculate output dimensions
    int out_depth = (in_depth + 2 * padding - output_padding) / stride + 1;
    int out_height = (in_height + 2 * padding - output_padding) / stride + 1;
    int out_width = (in_width + 2 * padding - output_padding) / stride + 1;
    
    auto output = torch::empty({batch_size, out_channels, out_depth, out_height, out_width}, input.options());
    int total_elements = output.numel();
    
    int kernel_size_vol = kernel_size * kernel_size * kernel_size;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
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
        stride,
        padding,
        output_padding,
        kernel_size_vol,
        has_bias
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_sigmoid_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding, int output_padding, bool has_bias);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return conv_ext.conv_transpose_softmax_sigmoid_cuda(
            x,
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.bias is not None
        )