import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + activation + bias + scaling
source = """
#include <torch/extension.h>

__global__ void fused_convtranspose_softmax_add_scale_sigmoid_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int batch_size,
    int in_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int output_h,
    int output_w,
    int out_channels
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_h * output_w) return;

    int n = index / (out_channels * output_h * output_w);
    int remaining = index % (out_channels * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    // Compute input spatial positions
    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    // Compute max and sum for softmax
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int ih = start_h + kh;
            int iw = start_w + kw;
            if (ih >= 0 && ih < input_h && iw >= 0 && iw < input_w) {
                int input_idx = n * in_channels * input_h * input_w + c_out * input_h * input_w + ih * input_w + iw;
                float val = input[input_idx] * weight[kh * kernel_w + kw];
                max_val = fmaxf(max_val, val);
                sum_val += expf(val - max_val);
            }
        }
    }

    // Compute softmax and apply operations
    float inv_sum = 1.0f / sum_val;
    float val = (expf(max_val) * inv_sum) * scaling_factor + bias[c_out];
    output[index] = val > 0 ? 1.0f : 0.0f;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int stride_h = input.stride(2);
    int stride_w = input.stride(3);
    int padding_h = weight.size(1) / 2;
    int padding_w = weight.size(1) % 2;
    int output_h = (input_h - 1) * stride_h + kernel_h - 2 * padding_h + 1;
    int output_w = (input_w - 1) * stride_w + kernel_w - 2 * padding_w + 1;

    auto output = torch::empty({batch_size, weight.size(0), output_h, output_w}, input.options());
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_convtranspose_softmax_add_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w,
        weight.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding
        )
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        weight = self.conv_transpose.weight
        return fused_ops.fused_ops_cuda(x, weight, self.bias, self.scaling_factor)