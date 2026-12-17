import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + bias + scale + sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_bias_scale_sigmoid_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* scale,
    float* output,
    int B,
    int C_in,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w,
    int C_out,
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * output_h * output_w) return;

    int b = idx / (C_out * output_h * output_w);
    int rem = idx % (C_out * output_h * output_w);
    int c_out = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int h_out = rem / output_w;
    int w_out = rem % output_w;

    // Calculate input window for convolution
    int h_start = h_out * stride_h - kernel_h / 2;
    int w_start = w_out * stride_w - kernel_w / 2;

    float sum = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        int h_in = h_start + i;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int j = 0; j < kernel_w; ++j) {
            int w_in = w_start + j;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = ((b * C_in + c_in) * H_in + h_in) * W_in + w_in;
            sum += input[input_idx] * weight[(c_in * kernel_h + i) * kernel_w + j];
        }
    }

    // Apply bias, scale, sigmoid
    float val = (sum + bias[c_out]) * scale[c_out];
    output[idx] = 1.0f / (1.0f + expf(-val));
}

torch::Tensor conv_bias_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 3, "Bias must be 3D");
    TORCH_CHECK(scale.dim() == 3, "Scale must be 3D");
    TORCH_CHECK(weight.size(0) == bias.size(0), "Weight channels must match bias channels");
    TORCH_CHECK(weight.size(0) == scale.size(0), "Weight channels must match scale channels");
    TORCH_CHECK(weight.size(2) == kernel_h, "Kernel height mismatch");
    TORCH_CHECK(weight.size(3) == kernel_w, "Kernel width mismatch");

    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int output_h = (H_in - kernel_h) / stride_h + 1;
    int output_w = (W_in - kernel_w) / stride_w + 1;

    auto output = torch::empty({B, C_out, output_h, output_w}, input.options());

    int total_elements = B * C_out * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_bias_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B,
        C_in,
        H_in,
        W_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w,
        C_out,
        kernel_h * kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_bias_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor scale,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_bias_scale_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return conv_ext.conv_bias_scale_sigmoid_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scale,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w
        )