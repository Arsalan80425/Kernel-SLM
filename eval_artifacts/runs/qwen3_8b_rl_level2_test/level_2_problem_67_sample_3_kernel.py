import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused Conv + GELU + AdaptiveAvgPool
source = """
#include <torch/extension.h>

__global__ void fused_conv_gelu_avg_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int in_channels,
    int out_channels,
    int batch_size,
    int output_h,
    int output_w,
    int input_h,
    int input_w,
    int weight_h,
    int weight_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    int n = idx / (out_channels * output_h * output_w);
    int remainder = idx % (out_channels * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int i = remainder / output_w;
    int j = remainder % output_w;

    int start_h = i * stride_h;
    int start_w = j * stride_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = start_h + kh;
            int w_in = start_w + kw;

            if (h_in >= input_h || w_in >= input_w) continue;

            int input_idx = n * in_channels * input_h * input_w +
                            c * input_h * input_w +
                            h_in * input_w +
                            w_in;

            float val = input[input_idx];

            // Convolution
            val = val * weight[kh * kernel_w + kw] + bias[c];

            // GELU approximation
            float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

            sum += gelu;
        }
    }

    output[idx] = sum / (kernel_h * kernel_w);
}

torch::Tensor fused_conv_gelu_avg_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int batch_size = input.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_gelu_avg_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        in_channels,
        out_channels,
        batch_size,
        output_h,
        output_w,
        input_h,
        input_w,
        kernel_h,
        kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_gelu_avg_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_gelu_avg_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return fused_ops.fused_conv_gelu_avg_pool_cuda(
            x, self.conv.weight, self.conv.bias, kernel_h, kernel_w, stride_h, stride_w
        )