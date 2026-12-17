import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax, add bias, scale, and sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_softmax_add_scale_sigmoid_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float* output,
    int N,
    int C,
    int H_out,
    int W_out,
    int stride_n,
    int stride_c,
    int stride_h,
    int stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H_out * W_out) return;

    int n = idx / (H_out * W_out);
    int remainder = idx % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * stride_n + c * stride_c + h_out * stride_h + w_out * stride_w;
        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
    }

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * stride_n + c * stride_c + h_out * stride_h + w_out * stride_w;
        sum += expf(input[input_idx] - max_val);
    }
    float inv_sum = 1.0f / sum;

    for (int c = 0; c < C; ++c) {
        int input_idx = n * stride_n + c * stride_c + h_out * stride_h + w_out * stride_w;
        float val = expf(input[input_idx] - max_val) * inv_sum;
        val += bias[c];
        val *= scaling_factor;
        val = 1.0f / (1.0f + expf(-val));
        int output_idx = n * stride_n + c * stride_c + h_out * stride_h + w_out * stride_w;
        output[output_idx] = val;
    }
}

torch::Tensor fused_softmax_add_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_out = input.size(2);
    int W_out = input.size(3);

    auto output = torch::empty_like(input);
    int total_blocks = N * H_out * W_out;
    int threads_per_block = 256;
    dim3 grid(total_blocks);
    dim3 block(threads_per_block);

    fused_softmax_add_scale_sigmoid_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N,
        C,
        H_out,
        W_out,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_add_scale_sigmoid_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_add_scale_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_softmax_add_scale_sigmoid_cuda(x, self.bias, self.scaling_factor)
        return x