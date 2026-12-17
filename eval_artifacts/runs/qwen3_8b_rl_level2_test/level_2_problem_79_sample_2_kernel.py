import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_mul_instnorm_clamp_mul_max_kernel(
    const float* input, int N, int C, int D, int H, int W,
    const float* weight, const float* bias,
    const float* multiplier, float clamp_min, float clamp_max,
    float* output, int C_out, int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem = rem % (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int input_d = d_out * 2 + 1;
    int input_h = h_out * 2 + 1;
    int input_w = w_out * 2 + 1;

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                int input_c = c_out;
                int input_n = n;
                int input_d_in = d_out * 2 + i;
                int input_h_in = h_out * 2 + j;
                int input_w_in = w_out * 2 + k;

                if (input_d_in >= 0 && input_d_in < D && input_h_in >= 0 && input_h_in < H && input_w_in >= 0 && input_w_in < W) {
                    int input_idx = input_n * C * D * H * W + input_c * D * H * W + input_d_in * H * W + input_h_in * W + input_w_in;
                    float val = input[input_idx];
                    val *= weight[c_out * 3 + i * 3 + j * 3 + k];
                    val += bias[c_out];
                    val *= multiplier[c_out];
                    val = fmaxf(fminf(val, clamp_max), clamp_min);
                    sum += val;
                }
            }
        }
    }

    output[idx] = sum / 9.0f;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor multiplier,
    float clamp_min,
    float clamp_max
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int C_out = weight.size(0);
    int D_out = D / 2;
    int H_out = H / 2;
    int W_out = W / 2;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_mul_instnorm_clamp_mul_max_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        N, C, D, H, W,
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        multiplier.const_data_ptr<float>(),
        clamp_min, clamp_max,
        output.data_ptr<float>(),
        C_out, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor multiplier, float clamp_min, float clamp_max);
"""

# Compile and load CUDA extension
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
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.multiplier,
            self.clamp_min,
            self.clamp_max
        )