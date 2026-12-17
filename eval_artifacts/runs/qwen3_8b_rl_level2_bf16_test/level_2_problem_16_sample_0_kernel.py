import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose + Mish + Add + Hardtanh + Scale
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, float* output,
                             int num_elements, int C_out, int H_out, int W_out, int stride_n,
                             int stride_c, int stride_h, int stride_w, float add_value, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        for (int kw = 0; kw < 3; ++kw) {
            int h_in = h_out * 2 - kh + 1;
            int w_in = w_out * 2 - kw + 1;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = (c_out * 2 + kh * 2 + kw) % in_channels;
                sum += input[((n * stride_n) + (c_in * stride_c) + (h_in * stride_h) + w_in * stride_w)];
            }
        }
    }

    sum = sum * weight[c_out * in_channels] + bias[c_out];
    float softplus = log1pf(expf(sum));
    float mish = sum * tanhf(softplus);
    mish += add_value;
    mish = fminf(fmaxf(mish, -1.0f), 1.0f);
    output[idx] = mish * scale;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             int in_channels, int out_channels, int H_in, int W_in,
                             int H_out, int W_out, float add_value, float scale) {
    auto input_contig = input.contiguous();
    auto output = torch::empty({input_contig.size(0), out_channels, H_out, W_out}, input_contig.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        out_channels,
        H_out,
        W_out,
        input_contig.stride(0),
        input_contig.stride(1),
        input_contig.stride(2),
        input_contig.stride(3),
        add_value,
        scale
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             int in_channels, int out_channels, int H_in, int W_in,
                             int H_out, int W_out, float add_value, float scale);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            x.size(2),
            x.size(3),
            self.conv_transpose.output_size[0],
            self.conv_transpose.output_size[1],
            self.add_value,
            self.scale
        )