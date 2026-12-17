import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + InstanceNorm + Divide
source = """
#include <torch/extension.h>

__global__ void conv_instnorm_div_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, float eps, float divide_by,
    int in_channels, int out_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_height, int output_width,
    int batch_size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_height * output_width) return;

    // Decompose index
    int n = idx / (out_channels * output_height * output_width);
    int remainder = idx % (out_channels * output_height * output_width);
    int c = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    // Compute input window start positions
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Convolution sum
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            
            int input_idx = n * in_channels * input_height * input_width +
                           c * input_height * input_width +
                           h_in * input_width + w_in;
            sum += input[input_idx] * weight[kh * kernel_size + kw];
        }
    }

    // InstanceNorm
    float mean = sum / (kernel_size * kernel_size);
    float variance = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            
            int input_idx = n * in_channels * input_height * input_width +
                           c * input_height * input_width +
                           h_in * input_width + w_in;
            float val = (input[input_idx] - mean) / sqrtf(variance + eps);
            variance += val * val;
        }
    }
    variance /= (kernel_size * kernel_size);
    float norm_val = (sum - mean) / sqrtf(variance + eps);

    // Final computation
    int output_idx = n * out_channels * output_height * output_width +
                     c * output_height * output_width +
                     h_out * output_width + w_out;
    output[output_idx] = norm_val / divide_by;
}

torch::Tensor conv_instnorm_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float eps, float divide_by,
    int kernel_size, int stride, int padding) {
    
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");
    TORCH_CHECK(input.size(1) == weight.size(1), "Input channels must match weight input channels");
    TORCH_CHECK(bias.size(0) == weight.size(0), "Bias channels must match weight output channels");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int out_channels = weight.size(0);
    int kernel_size_sq = kernel_size * kernel_size;

    // Calculate output dimensions
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_instnorm_div_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        eps,
        divide_by,
        in_channels,
        out_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_height,
        output_width,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_instnorm_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float eps, float divide_by,
    int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_instnorm_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.conv_instnorm_div_cuda(
            x,
            self.conv.weight,
            self.instance_norm.weight,
            self.instance_norm.eps,
            self.divide_by,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )