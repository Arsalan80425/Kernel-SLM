import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    bool bias_enabled,
    const float* bias
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * out_height * out_width) return;

    // Calculate output indices
    int batch = index / (out_channels * out_height * out_width);
    int remaining = index % (out_channels * out_height * out_width);
    int channel = remaining / (out_height * out_width);
    remaining %= (out_height * out_width);
    int out_h = remaining / out_width;
    int out_w = remaining % out_width;

    // Calculate input start positions
    int input_h_start = out_h * stride_h - padding_h;
    int input_w_start = out_w * stride_w - padding_w;

    // Apply output padding
    input_h_start += output_padding_h;
    input_w_start += output_padding_w;

    // Compute sum for each input channel
    float sum = 0.0f;
    for (int ih = input_h_start; ih < input_h_start + kernel_h; ++ih) {
        for (int iw = input_w_start; iw < input_w_start + kernel_w; ++iw) {
            if (ih >= 0 && ih < in_height && iw >= 0 && iw < in_width) {
                int input_index = batch * in_channels * in_height * in_width +
                                  channel * in_height * in_width +
                                  ih * in_width +
                                  iw;
                int weight_index = channel * kernel_h * kernel_w + 
                                   (ih - input_h_start) * kernel_w +
                                   (iw - input_w_start);
                sum += input[input_index] * weight[weight_index];
            }
        }
    }

    // Apply bias if enabled
    if (bias_enabled) sum += bias[channel];

    int output_index = batch * out_channels * out_height * out_width +
                       channel * out_height * out_width +
                       out_h * out_width +
                       out_w;
    output[output_index] = sum;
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
    int output_padding_h,
    int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    
    int out_channels = weight.size(0);
    int kernel_h_ = weight.size(2);
    int kernel_w_ = weight.size(3);
    
    int out_height = (in_height + 2 * padding_h - kernel_h_ + output_padding_h) / stride_h + 1;
    int out_width = (in_width + 2 * padding_w - kernel_w_ + output_padding_w) / stride_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());
    int total_elements = output.numel();
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        out_height,
        out_width,
        kernel_h_,
        kernel_w_,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        bias.defined(),
        bias.defined() ? bias.data_ptr<float>() : nullptr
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
    int output_padding_h,
    int output_padding_w
);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.output_padding[0],
            self.conv2d.output_padding[1]
        )