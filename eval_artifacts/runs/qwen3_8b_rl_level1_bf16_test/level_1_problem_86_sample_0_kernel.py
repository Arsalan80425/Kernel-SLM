import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused depthwise + pointwise CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weight,
    const float* pointwise_weight,
    float* output,
    int N,
    int C_in,
    int H_out,
    int W_out,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int C_out,
    bool use_bias,
    float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in = c_out / groups;
    int c_out_idx = c_out % groups;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * depthwise_weight[kh * kernel_size + kw];
        }
    }

    int output_idx = n * C_out * H_out * W_out + c_out_idx * H_out * W_out + h_out * W_out + w_out;
    float val = sum * pointwise_weight[c_out_idx * C_out + c_out_idx];
    if (use_bias) val += bias[c_out_idx];
    output[output_idx] = val;
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weight,
    torch::Tensor pointwise_weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int groups = C_in;
    int C_out = pointwise_weight.size(0);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        depthwise_weight.const_data_ptr<float>(),
        pointwise_weight.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_out, W_out, H_in, W_in,
        kernel_size, stride, padding,
        groups, C_out,
        (bias.defined() && bias.numel() > 0),
        bias.const_data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weight,
    torch::Tensor pointwise_weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_depthwise_pointwise_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.pointwise.bias if self.pointwise.bias is not None else torch.empty(0),
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0]
        )