import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d and GELU
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_gelu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H_in, int W_in,
    int H_out, int W_out, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * groups * H_out * W_out) return;

    int n = idx / (groups * H_out * W_out);
    int c = (idx / (H_out * W_out)) % groups;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx];
        }
    }

    if (bias) sum += bias[c];

    float weight_val = weight[c * kernel_h * kernel_w + (kh * kernel_w + kw)];
    float gelu = sum * weight_val * 0.5f * (1.0f + tanhf(0.7978845608f * (sum * weight_val + 0.044715f * (sum * weight_val) * (sum * weight_val) * (sum * weight_val))));
    output[idx] = gelu;
}

torch::Tensor fused_conv_transpose_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int dilation_h, int dilation_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_transpose_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>() if bias.defined() else nullptr,
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w, dilation_h, dilation_w,
        C
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int dilation_h, int dilation_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, (kernel_size_h, kernel_size_w),
            stride=(stride_h, stride_w), padding=(padding_h, padding_w),
            dilation=(dilation_h, dilation_w), groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        dilation_h = self.conv_transpose.dilation[0]
        dilation_w = self.conv_transpose.dilation[1]
        
        return fused_ops.fused_conv_transpose_gelu_cuda(
            x, weight, bias, kernel_h, kernel_w,
            stride_h, stride_w, padding_h, padding_w,
            dilation_h, dilation_w
        )