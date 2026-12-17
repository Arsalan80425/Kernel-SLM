import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_leaky_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float divisor,
    float negative_slope,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Calculate input and output indices
    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    // Calculate output channel index
    int oc = c / groups;
    int ic = c % groups;

    // Calculate input window coordinates
    int start_h = h * stride - padding;
    int start_w = w * stride - padding;
    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int ih = start_h + kh * dilation;
            int iw = start_w + kw * dilation;
            
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                int input_idx = n * C * H * W + ic * H * W + ih * W + iw;
                sum += input[input_idx];
            }
        }
    }

    float val = (sum + bias[oc]) / divisor;
    output[idx] = val > 0 ? val : val * negative_slope;
}

torch::Tensor fused_conv_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor,
    float negative_slope,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Calculate output dimensions
    int output_size = N * C * ((H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) * 
                      ((W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1);
    
    auto output = torch::empty({N, C, output_size / N}, input.options());
    
    int block_size = 256;
    int grid_size = (output.numel() + block_size - 1) / block_size;
    
    fused_conv_leaky_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        negative_slope,
        output.data_ptr<float>(),
        N,
        C,
        H,
        W,
        kernel_size,
        stride,
        padding,
        dilation,
        groups
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor,
    float negative_slope,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_leaky_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_leaky_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.divisor,
            0.01,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0],
            self.conv.groups
        )