import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, leaky_relu, add, clamp, and gelu
source = """
#include <torch/extension.h>

__global__ void fused_conv_leaky_relu_add_clamp_gelu_kernel(
    const float* input,
    const float* sum_tensor,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int input_d_stride, int input_h_stride, int input_w_stride,
    int output_d_stride, int output_h_stride, int output_w_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int remainder = idx % (C * D * H * W);
    int c = remainder / (D * H * W);
    remainder %= (D * H * W);
    int d = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int start_d = d - pad_d;
    int start_h = h - pad_h;
    int start_w = w - pad_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        int input_d_idx = start_d + kd;
        if (input_d_idx < 0 || input_d_idx >= D) continue;

        for (int kh = 0; kh < kernel_size_h; ++kh) {
            int input_h_idx = start_h + kh;
            if (input_h_idx < 0 || input_h_idx >= H) continue;

            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int input_w_idx = start_w + kw;
                if (input_w_idx < 0 || input_w_idx >= W) continue;

                int input_n_idx = n;
                int input_c_idx = c;
                int input_d_idx_final = input_d_idx;
                int input_h_idx_final = input_h_idx;
                int input_w_idx_final = input_w_idx;

                int input_offset = input_n_idx * input_d_stride * input_h_stride * input_w_stride +
                                   input_c_idx * input_h_stride * input_w_stride +
                                   input_d_idx_final * input_h_stride * input_w_stride +
                                   input_h_idx_final * input_w_stride +
                                   input_w_idx_final;

                sum += input[input_offset];
            }
        }
    }

    sum += sum_tensor[c];
    sum = fmaxf(-1.0f, fminf(sum, 1.0f));
    float gelu = 0.5f * sum * (1.0f + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));
    output[idx] = gelu;
}

torch::Tensor fused_conv_leaky_relu_add_clamp_gelu_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w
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

    fused_conv_leaky_relu_add_clamp_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        sum_tensor.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        input.stride(2), input.stride(3), input.stride(4),
        output.stride(2), output.stride(3), output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_leaky_relu_add_clamp_gelu_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_leaky_relu_add_clamp_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        return fused_ops.fused_conv_leaky_relu_add_clamp_gelu_cuda(
            x,
            self.sum_tensor,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.kernel_size[2],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.stride[2],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.padding[2]
        )