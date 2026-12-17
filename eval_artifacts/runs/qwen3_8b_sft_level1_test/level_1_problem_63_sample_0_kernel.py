import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose2d + Pooling
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void fused_conv_transpose_pool_kernel(
    const float* input, const float* weight, const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int groups, int channels_per_group,
    float pool_kernel_size, float pool_stride, float pool_padding,
    bool pool_div_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in = c_out * channels_per_group;
    int input_h_start = h_out * stride - padding;
    int input_w_start = w_out * stride - padding;
    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        for (int c = 0; c < channels_per_group; ++c) {
            int input_c = c_in + g * channels_per_group + c;
            int weight_c = c_out * channels_per_group + c;
            int input_h_end = input_h_start + kernel_size;
            int input_w_end = input_w_start + kernel_size;

            for (int h = input_h_start; h < input_h_end; ++h) {
                for (int w = input_w_start; w < input_w_end; ++w) {
                    if (h >= 0 && h < H_in && w >= 0 && w < W_in) {
                        float input_val = input[n * C_in * H_in * W_in + input_c * H_in * W_in + h * W_in + w];
                        float weight_val = weight[g * C_in * C_out * kernel_size * kernel_size + weight_c * kernel_size * kernel_size + (h - input_h_start) * kernel_size + (w - input_w_start)];
                        sum += input_val * weight_val;
                    }
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    float pool_h_start = h_out * pool_stride - pool_padding;
    float pool_w_start = w_out * pool_stride - pool_padding;
    int pool_h_end = pool_h_start + pool_kernel_size;
    int pool_w_end = pool_w_start + pool_kernel_size;

    float pool_sum = 0.0f;
    for (int h = pool_h_start; h < pool_h_end; ++h) {
        for (int w = pool_w_start; w < pool_w_end; ++w) {
            if (h >= 0 && h < H_out && w >= 0 && w < W_out) {
                int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h * W_out + w;
                float val = output[output_idx];
                pool_sum += val;
            }
        }
    }

    if (pool_div_factor) {
        pool_sum /= pool_kernel_size * pool_kernel_size;
    }

    output[idx] = pool_sum;
}

torch::Tensor fused_conv_transpose_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding,
    int groups, float pool_kernel_size, float pool_stride, float pool_padding,
    bool pool_div_factor
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (groups, C_in_per_group, C_out_per_group, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(2);
    int kernel_size_w = weight.size(3);
    int kernel_size_h = kernel_size_w;
    int groups_val = groups;
    int channels_per_group = C_in / groups_val;

    int H_out = (H_in + 2 * padding - kernel_size_h) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size_w) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_blocks = (N * C_out * H_out * W_out + 255) / 256;
    fused_conv_transpose_pool_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding,
        groups_val, channels_per_group,
        pool_kernel_size, pool_stride, pool_padding,
        pool_div_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding,
    int groups, float pool_kernel_size, float pool_stride, float pool_padding,
    bool pool_div_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.pool_kernel_size = 1
        self.pool_stride = 1
        self.pool_padding = 0
        self.pool_div_factor = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_conv_transpose_pool_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0],
            self.conv_transpose.groups, self.pool_kernel_size, self.pool_stride, self.pool_padding, self.pool_div_factor
        )