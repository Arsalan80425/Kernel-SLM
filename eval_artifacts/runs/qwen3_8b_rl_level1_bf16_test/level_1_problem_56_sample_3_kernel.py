import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Conv2d with input and kernel sizes (h, w)
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int batch_size,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int H,
    int W
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * out_h * out_w) return;

    // Compute output indices
    int batch = index / (out_channels * out_h * out_w);
    int remainder = index % (out_channels * out_h * out_w);
    int channel_out = remainder / (out_h * out_w);
    remainder %= (out_h * out_w);
    int h_out = remainder / out_w;
    int w_out = remainder % out_w;

    // Compute input window start indices
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int ch_out = 0; ch_out < out_channels; ++ch_out) {
        int in_ch = ch_out * in_channels / out_channels;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh * dilation_h;
            if (h_in < 0 || h_in >= in_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw * dilation_w;
                if (w_in < 0 || w_in >= in_w) continue;
                int input_idx = batch * in_channels * in_h * in_w +
                                in_ch * in_h * in_w +
                                h_in * in_w +
                                w_in;
                int weight_idx = ch_out * in_channels * kernel_h * kernel_w +
                                 in_ch * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[index] = sum;
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (NCHW)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (OICD)");
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_h = input.size(2);
    int in_w = input.size(3);
    
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    
    int out_h = (in_h + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int out_w = (in_w + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, out_h, out_w}, input.options());
    
    int total_elements = batch_size * out_channels * out_h * out_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        batch_size,
        in_h,
        in_w,
        out_h,
        out_w,
        kernel_h,
        kernel_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv2d_cuda = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_cuda.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )