import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose3d and fused BatchNorm + Mean subtraction
source = """
#include <torch/extension.h>

__global__ void fused_batchnorm_mean_subtraction_kernel(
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
    int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    float sum = 0.0f;

    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                sum += input[input_idx];
            }
        }
    }

    float mean = sum / spatial_size;
    float inv_std = rsqrtf(sum / spatial_size + eps);

    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                float normalized = (input[input_idx] - mean) * inv_std;
                float bn_val = normalized * gamma[c] + beta[c];
                output[input_idx] = bn_val - mean;
            }
        }
    }
}

torch::Tensor fused_batchnorm_mean_cuda(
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
    int spatial_size = D * H * W;

    const int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;

    fused_batchnorm_mean_subtraction_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        N,
        C,
        D,
        H,
        W,
        spatial_size
    );

    return output;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding[0] - kernel_size[0]) / stride[0] + 1;
    int H_out = (H_in + 2 * padding[1] - kernel_size[1]) / stride[1] + 1;
    int W_out = (W_in + 2 * padding[2] - kernel_size[2]) / stride[2] + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int num_blocks = (N * C) * (D_out * H_out * W_out) / 256;
    int block_size = 256;

    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size[0], kernel_size[1], kernel_size[2],
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding);
torch::Tensor fused_batchnorm_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'fused_batchnorm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(
            x,
            self.conv_transpose.kernel_size,
            self.conv_transpose.stride,
            self.conv_transpose.padding
        )
        x = custom_ops.fused_batchnorm_mean_cuda(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )
        return x