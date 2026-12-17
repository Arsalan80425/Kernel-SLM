import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d, subtraction, and Mish
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void conv_sub_mish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int kernel_h, int kernel_w,
    int input_h, int input_w, int output_h, int output_w,
    int batch_size, int in_channels, int out_channels,
    float subtract1, float subtract2) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Decompose index into 4D coordinates
    int n = idx / (out_channels * output_h * output_w);
    int c_out = (idx / (output_h * output_w)) % out_channels;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    // Calculate input window coordinates
    int h_in_start = h_out * kernel_h;
    int w_in_start = w_out * kernel_w;

    // Apply convolution
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in < input_h && w_in < input_w) {
                int input_idx = n * in_channels * input_h * input_w +
                               c_out * input_h * input_w +
                               h_in * input_w +
                               w_in;
                sum += input[input_idx] * weight[c_out * in_channels * kernel_h * kernel_w +
                                                 kh * kernel_w + kw];
            }
        }
    }
    sum += bias[c_out];

    // Apply subtractions
    sum -= subtract1;
    sum -= subtract2;

    // Apply Mish activation
    float softplus = logf(1.0f + expf(sum));
    float mish = sum * tanhf(softplus);

    output[idx] = mish;
}

torch::Tensor conv_sub_mish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w,
    float subtract1, float subtract2) {

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int out_channels = weight.size(0);
    int output_h = input_h / kernel_h;
    int output_w = input_w / kernel_w;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h, kernel_w,
        input_h, input_w, output_h, output_w,
        batch_size, in_channels, out_channels,
        subtract1, subtract2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_sub_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                 int kernel_h, int kernel_w, float subtract1, float subtract2);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        return conv_ext.conv_sub_mish_cuda(
            x, self.conv.weight, self.conv.bias,
            self.conv.kernel_size[0], self.conv.kernel_size[1],
            self.subtract_value_1, self.subtract_value_2
        )