import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int B,
    int C_in,
    int C_out,
    float add_value,
    float multiply_value,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices
    int h_start = h_out * stride_h - (kernel_h / 2);
    int w_start = w_out * stride_w - (kernel_w / 2);

    float min_val = INFINITY;
    for (int h = 0; h < kernel_h; ++h) {
        int h_in = h_start + h;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int w = 0; w < kernel_w; ++w) {
            int w_in = w_start + w;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
            float val = input[input_idx];
            min_val = fminf(min_val, val);
        }
    }

    float gelu = 0.5f * min_val * (1.0f + tanhf(0.7978845608f * (min_val + 0.044715f * min_val * min_val * min_val)));
    output[idx] = gelu * multiply_value;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    float add_value,
    float multiply_value
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = input.size(2) * stride_h;
    int W_out = input.size(3) * stride_w;
    auto output = torch::empty({B, out_channels, H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        H_in,
        W_in,
        H_out,
        W_out,
        B,
        C_in,
        out_channels,
        add_value,
        multiply_value,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    float add_value,
    float multiply_value
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.add_value,
            self.multiply_value
        )