import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv + InstanceNorm + Divide
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_instnorm_div_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int H, int W,
    int kernel_size,
    float eps,
    float divide_by,
    int M, int K, int OH, int OW
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * OH * OW) return;

    int n = idx / (out_channels * OH * OW);
    int c_out = (idx / (OH * OW)) % out_channels;
    int h_out = (idx / OW) % OH;
    int w_out = idx % OW;

    int h_start = h_out * kernel_size;
    int w_start = w_out * kernel_size;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= H || w_in >= W) continue;

            int input_idx = n * in_channels * H * W + 
                           c_out * H * W + 
                           h_in * W + 
                           w_in;
            sum += input[input_idx];
        }
    }

    float mean = sum / (kernel_size * kernel_size);
    float var = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= H || w_in >= W) continue;

            int input_idx = n * in_channels * H * W + 
                           c_out * H * W + 
                           h_in * W + 
                           w_in;
            var += (input[input_idx] - mean) * (input[input_idx] - mean);
        }
    }
    var /= (kernel_size * kernel_size);
    var += eps;

    float inv_std = rsqrtf(var);
    float val = (mean + gamma[c_out] * inv_std * (input[idx] - mean)) * beta[c_out] + bias[c_out];
    output[idx] = val / divide_by;
}

torch::Tensor fused_conv_instnorm_div_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float divide_by
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_size = weight.size(2);
    int M = kernel_size * kernel_size;
    int K = in_channels;
    int OH = H / kernel_size;
    int OW = W / kernel_size;

    auto output = torch::empty({batch_size, out_channels, OH, OW}, input.options());

    int total_elements = batch_size * out_channels * OH * OW;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_instnorm_div_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H, W,
        kernel_size,
        eps,
        divide_by,
        M, K, OH, OW
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_instnorm_div_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float divide_by
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_instnorm_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.fused_conv_instnorm_div_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.instance_norm.weight,
            self.instance_norm.bias,
            self.instance_norm.eps,
            self.divide_by
        )