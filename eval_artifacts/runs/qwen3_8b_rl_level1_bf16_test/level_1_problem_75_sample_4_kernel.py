import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups,
    int H_in, int W_in,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int i = (idx / W_out) % H_out;
    int j = idx % W_out;

    // Calculate input indices
    int c_in = c_out % in_channels;
    int g = c_out / in_channels;
    int kernel_start_h = i * stride_h - padding_h;
    int kernel_start_w = j * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = kernel_start_h + kh * dilation_h;
        if (input_h < 0 || input_h >= H_in) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = kernel_start_w + kw * dilation_w;
            if (input_w < 0 || input_w >= W_in) continue;
            
            int input_idx = n * in_channels * H_in * W_in + 
                            c_in * H_in * W_in + 
                            input_h * W_in + 
                            input_w;
            sum += input[input_idx] * weight[g * in_channels * kernel_h * kernel_w + 
                                            c_in * kernel_h * kernel_w + 
                                            kh * kernel_w + 
                                            kw];
        }
    }

    output[idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int out_channels = weight.size(0);
    int C_out_per_group = out_channels / groups;

    int H_out = ((H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h) + 1;
    int W_out = ((W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w) + 1;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        H_in, W_in,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose2d_ext = load_inline(
    name='conv_transpose2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_ext.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.kernel_size[1],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.dilation[1],
            self.conv_transpose2d.groups
        )