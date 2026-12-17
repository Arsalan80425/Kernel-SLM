import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Scale + Min
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    float scale_factor,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H * W) return;

    int b = idx / (out_channels * H * W);
    int c_out = (idx / (H * W)) % out_channels;
    int h_out = (idx / W) % H;
    int w_out = idx % W;

    float min_val = INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in = h_out * stride - padding + i * dilation;
        if (h_in >= 0 && h_in < H) {
            for (int j = 0; j < kernel_size; ++j) {
                int w_in = w_out * stride - padding + j * dilation;
                if (w_in >= 0 && w_in < W) {
                    float val = input[b * in_channels * H * W + 
                                    h_in * W + w_in];
                    val = val * weight[i * kernel_size + j] + bias[i * kernel_size + j];
                    val *= scale_factor;
                    min_val = fminf(min_val, val);
                }
            }
        }
    }
    output[idx] = min_val;
}

torch::Tensor fused_conv_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int out_channels = weight.size(0);
    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int num_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_min_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        scale_factor,
        H,
        W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    float scale_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0],
            self.scale_factor
        )