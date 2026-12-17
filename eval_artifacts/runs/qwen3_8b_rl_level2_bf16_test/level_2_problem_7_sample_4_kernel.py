import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D convolution + activation + bias
source = """
#include <torch/extension.h>

__global__ void conv_act_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int output_batch,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_batch * output_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int b = index / (output_channels * output_depth * output_height * output_width);
    int remaining = index % (output_channels * output_depth * output_height * output_width);
    int c_out = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate input window start indices
    int d_start = d * stride;
    int h_start = h * stride;
    int w_start = w * stride;

    float sum = 0.0f;

    // Convolution window
    for (int kd = 0; kd < kernel_size; ++kd) {
        int id = d_start + kd;
        if (id < 0 || id >= input_depth) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int ih = h_start + kh;
            if (ih < 0 || ih >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int iw = w_start + kw;
                if (iw < 0 || iw >= input_width) continue;

                // Calculate input channel offset
                int c_in = c_out; // 1x1x1 kernel for this example
                if (c_in < 0 || c_in >= input_channels) continue;

                sum += input[b * input_channels * input_depth * input_height * input_width + 
                            c_in * input_depth * input_height * input_width + 
                            id * input_height * input_width + 
                            ih * input_width + 
                            iw];
            }
        }
    }

    // Apply activations and bias
    float x = sum * weight[c_out] + bias[c_out];
    x = fmaxf(0.0f, x); // ReLU
    x = x > 0 ? x : 0.01f * x; // LeakyReLU
    x = 0.5f * (1.0f + tanhf(x)); // GELU
    x = 1.0f / (1.0f + expf(-x)); // Sigmoid
    x += bias[c_out]; // Final bias addition

    output[index] = x;
}

torch::Tensor conv_act_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - kernel_size) / stride + 1;
    int output_height = (input_height - kernel_size) / stride + 1;
    int output_width = (input_width - kernel_size) / stride + 1;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;

    conv_act_bias_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        kernel_size,
        stride,
        input_batch,
        input_channels,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_act_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride);
"""

# Load the CUDA extension
conv_act_bias = load_inline(
    name='conv_act_bias',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_act_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_act_bias.conv_act_bias_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0]
        )