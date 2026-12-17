import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + BatchNorm3d + MeanSubtraction
source = """
#include <torch/extension.h>

__global__ void fused_bn_mean_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                    const float* running_mean, const float* running_var, float eps, 
                                    int N, int C, int D, int H, int W, int S) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * S) return;

    int n = idx / (C * S);
    int c = (idx / S) % C;
    int s = idx % S;

    int input_offset = n * C * D * H * W + c * D * H * W;
    int output_offset = n * C * S * W * W + c * S * W * W + s * W * W;

    float sum = 0.0f;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
            int pos = input_offset + i * W * W + j * W + s;
            sum += input[pos];
        }
    }

    float mean = sum / W / W;

    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
            int pos = input_offset + i * W * W + j * W + s;
            float val = input[pos];
            val = (val - mean) / sqrtf(running_var[c] + eps);
            val = val * gamma[c] + beta[c];
            output[output_offset + i * W * W + j * W] = val;
        }
    }
}

torch::Tensor fused_bn_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                                torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int S = input.size(5);

    auto output = torch::empty({N, C, S, W, W}, input.options());

    int total_elements = N * C * S;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_bn_mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        N, C, D, H, W, S
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                                torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        return fused_ops.fused_bn_mean_cuda(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )