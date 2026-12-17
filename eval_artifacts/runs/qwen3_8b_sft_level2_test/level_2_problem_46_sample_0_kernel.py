import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, tanh, and subtraction
source = """
#include <torch/extension.h>

__global__ void conv_sub_tanh_sub_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int H_in, int W_in, int N, int C_in, int K, int S, int P,
    int C_out, int H_out, int W_out,
    float subtract1, float subtract2
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * H_out * W_out) return;

    int n = index / (C_out * H_out * W_out);
    int c_out = (index / (H_out * W_out)) % C_out;
    int h_out = (index / W_out) % H_out;
    int w_out = index % W_out;

    int h_in_start = h_out * S - P;
    int w_in_start = w_out * S - P;

    float sum = 0.0f;
    for (int kh = 0; kh < K; ++kh) {
        for (int kw = 0; kw < K; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[kh * K + kw];
            }
        }
    }

    sum += bias[c_out];
    sum -= subtract1;
    float tanh_val = tanhf(sum);
    tanh_val -= subtract2;
    output[index] = tanh_val;
}

torch::Tensor conv_sub_tanh_sub_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    float subtract1,
    float subtract2
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = kernel_size;
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_sub_tanh_sub_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        H_in, W_in, N, C_in, K, stride, padding,
        C_out, H_out, W_out,
        subtract1, subtract2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_sub_tanh_sub_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    float subtract1,
    float subtract2
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_sub_tanh_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        return conv_ext.conv_sub_tanh_sub_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.subtract1_value,
            self.subtract2_value
        )