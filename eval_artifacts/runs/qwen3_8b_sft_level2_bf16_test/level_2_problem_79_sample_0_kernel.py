import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D conv, multiply, instance norm, clamp, multiply, and max reduction
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* multiplier,
    const float* gamma,
    const float* beta,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int input_stride_d,
    float clamp_min,
    float clamp_max,
    float* output,
    int num_windows,
    int window_size
) {
    int window_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (window_idx >= num_windows) return;

    int c = window_idx / (window_size * window_size);
    int hw = window_idx % (window_size * window_size);
    int h = hw / window_size;
    int w = hw % window_size;

    float max_val = -INFINITY;
    for (int dc = -1; dc <= 1; ++dc) {
        for (int dh = -1; dh <= 1; ++dh) {
            for (int dw = -1; dw <= 1; ++dw) {
                int input_c = c;
                int input_h = h + dh;
                int input_w = w + dw;
                int input_d = dc + 1;

                // Check if within bounds
                if (input_c < 0 || input_c >= window_size || input_h < 0 || input_h >= window_size || input_w < 0 || input_w >= window_size) {
                    continue;
                }

                // Calculate input pointer
                const float* input_ptr = input + input_d * input_stride_d + input_c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
                float val = *input_ptr;

                // Apply multiplier and clamp
                val = val * multiplier[input_c];
                val = fmaxf(fminf(val, clamp_max), clamp_min);

                // Update max_val
                max_val = fmaxf(max_val, val);
            }
        }
    }

    // Apply instance norm
    float mean = 0.0f;
    float var = 0.0f;
    for (int dc = -1; dc <= 1; ++dc) {
        for (int dh = -1; dh <= 1; ++dh) {
            for (int dw = -1; dw <= 1; ++dw) {
                int input_c = c;
                int input_h = h + dh;
                int input_w = w + dw;
                int input_d = dc + 1;

                if (input_c < 0 || input_c >= window_size || input_h < 0 || input_h >= window_size || input_w < 0 || input_w >= window_size) {
                    continue;
                }

                const float* input_ptr = input + input_d * input_stride_d + input_c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
                float val = *input_ptr;

                val = val * multiplier[input_c];
                val = fmaxf(fminf(val, clamp_max), clamp_min);

                mean += val;
                var += val * val;
            }
        }
    }

    mean /= window_size;
    var = (var / window_size) - (mean * mean);
    float inv_std = rsqrtf(var + 1e-5f);

    float normalized = (max_val - mean) * inv_std;
    normalized = normalized * gamma[c] + beta[c];

    output[window_idx] = normalized;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor multiplier,
    torch::Tensor gamma,
    torch::Tensor beta,
    int window_size,
    float clamp_min,
    float clamp_max
) {
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);
    int input_stride_d = input.stride(0);

    int num_windows = input.size(0) * input.size(2) * input.size(3);

    auto output = torch::empty({num_windows}, input.options());

    int block_size = 256;
    int grid_size = (num_windows + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        multiplier.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        input_stride_c,
        input_stride_h,
        input_stride_w,
        input_stride_d,
        clamp_min,
        clamp_max,
        output.mutable_data_ptr<float>(),
        num_windows,
        window_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor multiplier,
    torch::Tensor gamma,
    torch::Tensor beta,
    int window_size,
    float clamp_min,
    float clamp_max
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        window_size = 1
        for k in kernel_size:
            window_size *= k
        return fused_ops.fused_ops_cuda(
            x,
            self.multiplier,
            self.instance_norm.weight,
            self.instance_norm.bias,
            window_size,
            self.clamp_min,
            self.clamp_max
        )