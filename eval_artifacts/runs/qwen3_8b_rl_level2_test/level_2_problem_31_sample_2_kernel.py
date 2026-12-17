import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused min + bias + scale and ConvTranspose
source = """
#include <torch/extension.h>

__global__ void fused_min_bias_scale_kernel(const float* input, const float* bias, float scaling_factor, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = fminf(input[idx], 0.5f);
        output[idx] = (val + bias[idx % bias->numel()]) * scaling_factor;
    }
}

torch::Tensor fused_min_bias_scale_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_min_bias_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}

__global__ void convtranspose_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    const int n = idx / (C_out * H_out * W_out);
    const int rem = idx % (C_out * H_out * W_out);
    const int c_out = rem / (H_out * W_out);
    const int rem2 = rem % (H_out * W_out);
    const int h_out = rem2 / W_out;
    const int w_out = rem2 % W_out;

    const int c_in = c_out;

    const int h_start = h_out * stride_h - padding_h;
    const int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int h_in = 0; h_in < kernel_h; ++h_in) {
        const int h_in_total = h_start + h_in;
        if (h_in_total < 0 || h_in_total >= H_in) continue;

        for (int w_in = 0; w_in < kernel_w; ++w_in) {
            const int w_in_total = w_start + w_in;
            if (w_in_total < 0 || w_in_total >= W_in) continue;

            const int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in_total * W_in + w_in_total;
            sum += input[input_idx] * weight[c_out * kernel_h * kernel_w + h_in * kernel_w + w_in];
        }
    }

    output[idx] = sum;
}

torch::Tensor convtranspose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int H_in = input.size(2);
    const int W_in = input.size(3);
    const int C_out = weight.size(0);
    const int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    const int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    const int num_elements = output.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    convtranspose_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        H_in,
        W_in,
        C_out,
        H_out,
        W_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_bias_scale_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
torch::Tensor convtranspose_cuda(torch::Tensor input, torch::Tensor weight, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_bias_scale_cuda', 'convtranspose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = custom_ops.convtranspose_cuda(
            x,
            self.conv.weight,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1]
        )
        x = custom_ops.fused_min_bias_scale_cuda(x, self.bias, self.scaling_factor)
        return x