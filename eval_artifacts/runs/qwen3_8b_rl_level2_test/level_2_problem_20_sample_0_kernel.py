import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused 3D transpose conv + operations
source = """
#include <torch/extension.h>

__global__ void fused_transpose_conv_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (out_channels * output_depth * output_height * output_width);
    int remainder = idx % (out_channels * output_depth * output_height * output_width);
    int c = remainder / (output_depth * output_height * output_width);
    remainder %= (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    // Calculate input indices
    int input_d_start = d * stride_d - padding_d - output_padding_d;
    int input_h_start = h * stride_h - padding_h - output_padding_h;
    int input_w_start = w * stride_w - padding_w - output_padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_d = input_d_start + kd;
                int input_h = input_h_start + kh;
                int input_w = input_w_start + kw;

                if (input_d >= 0 && input_d < input_depth && input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                    int input_idx = n * in_channels * input_depth * input_height * input_width +
                                    c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    sum += input[input_idx] * weight[kd * kernel_h * kernel_w + kh * kernel_w + kw];
                }
            }
        }
    }

    // Apply bias and operations
    float temp = sum + bias[c];
    temp = temp + sum;
    temp = temp * sum;
    temp = temp + sum;

    int output_idx = n * out_channels * output_depth * output_height * output_width +
                    c * output_depth * output_height * output_width +
                    d * output_height * output_width +
                    h * output_width +
                    w;
    output[output_idx] = temp;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int batch_size = input.size(0);

    auto output = torch::empty({batch_size, out_channels, input_depth * stride_d, input_height * stride_h, input_width * stride_w}, input.options());

    int total_elements = batch_size * out_channels * output.size(2) * output.size(3) * output.size(4);
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_transpose_conv_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels, out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        input_depth, input_height, input_width,
        output.size(2), output.size(3), output.size(4),
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Extract parameters for the kernel
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        padding_d, padding_h, padding_w = self.conv_transpose.padding
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose.output_padding
        
        # Get input tensor and parameters
        input_tensor = x
        weight_tensor = self.conv_transpose.weight
        bias_tensor = self.bias

        # Call the fused CUDA kernel
        return fused_ops.fused_ops_cuda(
            input_tensor,
            weight_tensor,
            bias_tensor,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            output_padding_d, output_padding_h, output_padding_w
        )