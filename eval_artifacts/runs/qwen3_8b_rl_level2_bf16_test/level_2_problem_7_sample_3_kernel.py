import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D convolution + activations + bias
source = """
#include <torch/extension.h>

__global__ void fused_conv_activations_bias_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int input_stride_0, int input_stride_1, int input_stride_2, int input_stride_3,
    int weight_stride_0, int weight_stride_1, int weight_stride_2, int weight_stride_3,
    int bias_stride_0, int bias_stride_1, int bias_stride_2, int bias_stride_3,
    int output_stride_0, int output_stride_1, int output_stride_2, int output_stride_3,
    int batch_size, int in_channels, int out_channels, int kernel_d, int kernel_h, int kernel_w,
    int input_d, int input_h, int input_w, int stride_d, int stride_h, int stride_w,
    int output_d, int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_d * output_h * output_w) return;

    // Calculate output indices
    int b = idx / (out_channels * output_d * output_h * output_w);
    int remaining = idx % (out_channels * output_d * output_h * output_w);
    int c_out = remaining / (output_d * output_h * output_w);
    remaining %= (output_d * output_h * output_w);
    int d_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    // Calculate input window coordinates
    int d_in_start = d_out * stride_d;
    int h_in_start = h_out * stride_h;
    int w_in_start = w_out * stride_w;

    // Compute sum over input window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_out_start + kw;

                // Check if input window is within bounds
                if (d_in >= input_d || h_in >= input_h || w_in >= input_w) continue;

                // Calculate input indices
                int input_idx = b * input_stride_0 + 
                               c_in * input_stride_1 + 
                               d_in * input_stride_2 + 
                               h_in * input_stride_3 + 
                               w_in;

                sum += input[input_idx] * weight[c_in * weight_stride_0 + kd * weight_stride_1 + kh * weight_stride_2 + kw];
            }
        }
    }

    // Apply all activation functions
    float x = sum;
    x = fmaxf(x, 0.0f);  // ReLU
    x = fmaxf(x * 0.01f, x);  // LeakyReLU
    x = 0.5f * (x + tanhf(x * 0.7978845608f));  // GELU
    x = 1.0f / (1.0f + expf(-x));  // Sigmoid

    // Add bias
    int bias_idx = c_out * bias_stride_0 + d_out * bias_stride_1 + h_out * bias_stride_2 + w_out;
    output[idx] = x + bias[bias_idx];
}

torch::Tensor fused_conv_activations_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    std::vector<int64_t> kernel_size, std::vector<int64_t> stride
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    // Get kernel dimensions
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];

    // Calculate output dimensions
    int output_d = (input_d - kernel_d) / stride[0] + 1;
    int output_h = (input_h - kernel_h) / stride[1] + 1;
    int output_w = (input_w - kernel_w) / stride[2] + 1;

    // Create output tensor
    auto output = torch::empty({batch_size, weight.size(0), output_d, output_h, output_w}, input.options());

    // Get strides
    int input_stride_0 = input.stride(0);
    int input_stride_1 = input.stride(1);
    int input_stride_2 = input.stride(2);
    int input_stride_3 = input.stride(3);
    int input_stride_4 = input.stride(4);

    int weight_stride_0 = weight.stride(0);
    int weight_stride_1 = weight.stride(1);
    int weight_stride_2 = weight.stride(2);
    int weight_stride_3 = weight.stride(3);

    int bias_stride_0 = bias.stride(0);
    int bias_stride_1 = bias.stride(1);
    int bias_stride_2 = bias.stride(2);
    int bias_stride_3 = bias.stride(3);

    int output_stride_0 = output.stride(0);
    int output_stride_1 = output.stride(1);
    int output_stride_2 = output.stride(2);
    int output_stride_3 = output.stride(3);

    // Calculate total number of elements
    int num_elements = batch_size * weight.size(0) * output_d * output_h * output_w;

    // Launch kernel
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_conv_activations_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_stride_0, input_stride_1, input_stride_2, input_stride_3,
        weight_stride_0, weight_stride_1, weight_stride_2, weight_stride_3,
        bias_stride_0, bias_stride_1, bias_stride_2, bias_stride_3,
        output_stride_0, output_stride_1, output_stride_2, output_stride_3,
        batch_size, in_channels, weight.size(0), kernel_d, kernel_h, kernel_w,
        input_d, input_h, input_w, stride[0], stride[1], stride[2],
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_activations_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    std::vector<int64_t> kernel_size, std::vector<int64_t> stride
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_activations_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = list(self.conv.kernel_size)
        stride = list(self.conv.stride)
        return fused_ops.fused_conv_activations_bias_cuda(
            x, self.conv.weight, self.bias, kernel_size, stride
        )