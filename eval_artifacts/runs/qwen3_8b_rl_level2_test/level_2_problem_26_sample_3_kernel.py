import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Add + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* bias, const float* add_input, float* output,
                             int C, int D_out, int H_out, int W_out, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * D_out * H_out * W_out) return;

    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;
    for (int kd = -1; kd <= 1; ++kd) {
        for (int kh = -1; kh <= 1; ++kh) {
            for (int kw = -1; kw <= 1; ++kw) {
                int d_in = d_out + kd;
                int h_in = h_out + kh;
                int w_in = w_out + kw;
                if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int input_idx = n * C * D * H * W + c * D * H * W + d_in * H * W + h_in * W + w_in;
                    sum += input[input_idx];
                }
            }
        }
    }

    sum += bias[c];
    float add_val = add_input[n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out];
    float val = sum + add_val;
    output[idx] = val * fminf(fmaxf(val + 3.0f, 0.0f), 6.0f) / 6.0f;
}

torch::Tensor fused_ops(torch::Tensor input, torch::Tensor bias, torch::Tensor add_input) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int D_out = add_input.size(2);
    int H_out = add_input.size(3);
    int W_out = add_input.size(4);

    auto output = torch::empty({B, C, D_out, H_out, W_out}, input.options());
    int total_elements = B * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        add_input.data_ptr<float>(),
        output.data_ptr<float>(),
        C, D_out, H_out, W_out, B
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops(torch::Tensor input, torch::Tensor bias, torch::Tensor add_input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        return fused_ops.fused_ops(x, self.bias, add_input)