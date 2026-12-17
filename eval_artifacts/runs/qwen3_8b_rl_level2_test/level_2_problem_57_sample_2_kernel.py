import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for Conv2d + ReLU + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_hardswish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int H_out, int W_out, int kernel_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_out * W_out) return;

    int h = idx / W_out;
    int w = idx % W_out;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = h + kh;
            int input_w = w + kw;

            if (input_h >= 0 && input_h < H_out && input_w >= 0 && input_w < W_out) {
                for (int c = 0; c < in_channels; ++c) {
                    int input_idx = input_h * W_out * in_channels + input_w * in_channels + c;
                    int weight_idx = (c * kernel_size * kernel_size + kh * kernel_size + kw);
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    sum += bias[0];  // Assuming bias is a single-element tensor
    float relu = max(0.0f, sum);
    float hardswish = relu * clamp((relu + 3.0f) / 6.0f, 0.0f, 1.0f);
    output[idx] = hardswish;
}

torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size) {

    int H_out = input.size(2) - kernel_size + 1;
    int W_out = input.size(3) - kernel_size + 1;

    torch::Tensor output = torch::empty({input.size(0), weight.size(0), H_out, W_out}, input.options());

    int total_elements = H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), H_out, W_out, kernel_size);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_relu_hardswish_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])