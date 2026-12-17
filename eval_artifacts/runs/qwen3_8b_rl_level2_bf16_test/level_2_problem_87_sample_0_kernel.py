import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + subtraction + Mish
source = """
#include <torch/extension.h>

__global__ void fused_conv_sub_mish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int kernel_size,
    float subtract1,
    float subtract2,
    int H_out,
    int W_out,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int D,
    int S,
    int pad,
    int stride,
    int kernel_h,
    int kernel_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int H_out_total = H_out * W_out;
    int N_total = N * H_out_total;
    int C_out_total = C_out * H_out_total;

    int n = idx / (C_out_total);
    int c_out = (idx / H_out_total) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;
    for (int i = -pad; i <= kernel_h + pad; ++i) {
        for (int j = -pad; j <= kernel_w + pad; ++j) {
            int h_in = h_out * S + i;
            int w_in = w_out * S + j;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx];
            }
        }
    }
    sum = sum * D;

    float x = (sum - subtract1 - subtract2) * weight[c_out * C_in] + bias[c_out];
    float tanh_x = tanhf(x);
    float mish = x * tanh_x * (1.0f + tanh_x * tanh_x * 0.044715f);
    output[idx] = mish;
}

torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float subtract1,
    float subtract2
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);

    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int D = 1;
    int S = 2;
    int pad = 1;

    int H_out = (H_in + 2 * pad - kernel_h) / S + 1;
    int W_out = (W_in + 2 * pad - kernel_w) / S + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        kernel_size,
        subtract1,
        subtract2,
        H_out,
        W_out,
        N,
        C_in,
        H_in,
        W_in,
        D,
        S,
        pad,
        stride,
        kernel_h,
        kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float subtract1,
    float subtract2
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        return fused_ops.fused_conv_sub_mish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.subtract_value_1,
            self.subtract_value_2
        )