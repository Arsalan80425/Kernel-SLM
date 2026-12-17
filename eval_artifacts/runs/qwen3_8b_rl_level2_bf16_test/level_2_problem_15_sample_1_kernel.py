import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d, BatchNorm3d, and mean subtraction
source = """
#include <torch/extension.h>

__global__ void fused_bn_mean_sub_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    int N,
    int C,
    int D,
    int H,
    int W,
    int input_stride_n,
    int input_stride_c,
    int input_stride_d,
    int input_stride_h,
    int input_stride_w,
    int output_stride_n,
    int output_stride_c,
    int output_stride_d,
    int output_stride_h,
    int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int rem1 = idx % (C * D * H * W);
    int c = rem1 / (D * H * W);
    rem1 %= (D * H * W);
    int d = rem1 / (H * W);
    rem1 %= (H * W);
    int h = rem1 / W;
    int w = rem1 % W;

    float mean = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int n2 = n;
                int c2 = c;
                int d2 = d + k;
                int h2 = h + j;
                int w2 = w + i;
                if (d2 >= 0 && d2 < D && h2 >= 0 && h2 < H && w2 >= 0 && w2 < W) {
                    int input_idx = n2 * input_stride_n + c2 * input_stride_c + d2 * input_stride_d + h2 * input_stride_h + w2 * input_stride_w;
                    mean += input[input_idx];
                }
            }
        }
    }
    mean /= 27.0f;

    int output_idx = n * output_stride_n + c * output_stride_c + d * output_stride_d + h * output_stride_h + w * output_stride_w;
    float val = input[output_idx] - mean;

    float inv_std = rsqrtf(running_var[c] + eps);
    float bn_val = val * inv_std * gamma[c] + beta[c];
    output[output_idx] = bn_val;
}

torch::Tensor fused_bn_mean_sub_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int total_elements = N * C * D * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_bn_mean_sub_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        N, C, D, H, W,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3), input.stride(4),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3), output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_mean_sub_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_mean_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        return fused_ops.fused_bn_mean_sub_cuda(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )