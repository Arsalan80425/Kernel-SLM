import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_batch,
    int input_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    int output_channels,
    int output_h,
    int output_w,
    int output_batch
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_batch * output_channels * output_h * output_w) return;

    int n = idx / (output_channels * output_h * output_w);
    int remainder = idx % (output_channels * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int h_out = remainder / output_w;
    int w_out = remainder % output_w;

    int input_c = c * input_channels / output_channels;
    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h_idx = input_h_start + kh * dilation_h;
        if (input_h_idx < 0 || input_h_idx >= input_h) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w_idx = input_w_start + kw * dilation_w;
            if (input_w_idx < 0 || input_w_idx >= input_w) continue;
            
            int input_offset = n * input_channels * input_h * input_w +
                               input_c * input_h * input_w +
                               input_h_idx * input_w +
                               input_w_idx;
            int weight_offset = (c * input_channels / groups) * kernel_h * kernel_w +
                               kh * kernel_w +
                               kw;
            
            sum += input[input_offset] * weight[weight_offset];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int output_channels = weight.size(1);
    
    int stride_h = stride.size() > 0 ? stride[0] : 1;
    int stride_w = stride.size() > 0 ? stride[1] : 1;
    
    int padding_h = padding.size() > 0 ? padding[0] : 0;
    int padding_w = padding.size() > 0 ? padding[1] : 0;
    
    int dilation_h = dilation.size() > 0 ? dilation[0] : 1;
    int dilation_w = dilation.size() > 0 ? dilation[1] : 1;
    
    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    auto output = torch::empty({batch_size, output_channels, output_h, output_w}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        input_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        groups,
        output_channels,
        output_h,
        output_w,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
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
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride,
            self.conv_transpose2d.padding,
            self.conv_transpose2d.dilation,
            self.conv_transpose2d.groups
        )