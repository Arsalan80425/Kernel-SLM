import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused convolution + Mish + Mish CUDA kernel
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAMathCompat.h>

__global__ void fused_conv_mish_mish_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    int H_out,
    int W_out,
    int M_out,
    int N_out,
    int S_in,
    int K,
    int kernel_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H_out * W_out * M_out * N_out) return;

    int n = idx / (H_out * W_out * N_out);
    int remainder = idx % (H_out * W_out * N_out);
    int h_out = remainder / (W_out * N_out);
    remainder %= (W_out * N_out);
    int w_out = remainder / N_out;
    int n_out = remainder % N_out;

    int h_in = h_out * K + K / 2;
    int w_in = w_out * K + K / 2;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in_ = h_in + kh;
            int w_in_ = w_in + kw;
            if (h_in_ >= 0 && h_in_ < S_in && w_in_ >= 0 && w_in_ < S_in) {
                int input_idx = n * S_in * S_in * M_out + h_in_ * S_in * M_out + w_in_ * M_out + m_out;
                sum += input[input_idx] * weights[kh * kernel_size + kw];
            }
        }
    }

    sum += bias[m_out];
    float y = sum * tanhf(c10::cuda::compat::log1pf(expf(sum)));
    float z = y * tanhf(c10::cuda::compat::log1pf(expf(y)));
    output[idx] = z;
}

torch::Tensor fused_conv_mish_mish_cuda(
    torch::Tensor input,
    torch::Tensor weights,
    torch::Tensor bias,
    int kernel_size
) {
    int S_in = input.size(2);
    int M_out = input.size(1);
    int N_out = weights.size(0);
    int H_out = (input.size(2) - kernel_size + 1) / 2;
    int W_out = (input.size(3) - kernel_size + 1) / 2;

    auto output = torch::empty({input.size(0), N_out, H_out, W_out}, input.options());

    int num_elements = H_out * W_out * M_out * N_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_mish_mish_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weights.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        H_out,
        W_out,
        M_out,
        N_out,
        S_in,
        kernel_size,
        kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_mish_mish_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_mish_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_mish_mish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0]
        )