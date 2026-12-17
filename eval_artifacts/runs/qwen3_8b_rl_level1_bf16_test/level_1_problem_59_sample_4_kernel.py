import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + Pooling (max pooling in spatial dimensions)
source = """
#include <torch/extension.h>

__global__ void conv3d_pool_kernel(
    const float* input, float* output,
    int batch_size, int in_channels, int h_in, int w_in, int d_in,
    int out_channels, int h_out, int w_out, int d_out,
    int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * h_out * w_out * d_out) return;

    // Calculate output indices
    int b = index / (out_channels * h_out * w_out * d_out);
    int rem = index % (out_channels * h_out * w_out * d_out);
    int c = rem / (h_out * w_out * d_out);
    rem %= h_out * w_out * d_out;
    int d_out_idx = rem / (h_out * w_out);
    int h_out_idx = (rem % (h_out * w_out)) / w_out;
    int w_out_idx = rem % w_out;

    // Calculate input window start indices
    int h_start = h_out_idx * stride_h - padding_h;
    int w_start = w_out_idx * stride_w - padding_w;
    int d_start = d_out_idx * stride_h - padding_h;

    // Apply dilation
    h_start += (d_out_idx % dilation_h) * dilation_h;
    w_start += (w_out_idx % dilation_w) * dilation_w;

    // Compute max over kernel window
    float max_val = -INFINITY;
    for (int dh = 0; dh < kernel_h; dh++) {
        int h_in_idx = h_start + dh * dilation_h;
        if (h_in_idx < 0 || h_in_idx >= h_in) continue;
        
        for (int dw = 0; dw < kernel_w; dw++) {
            int w_in_idx = w_start + dw * dilation_w;
            if (w_in_idx < 0 || w_in_idx >= w_in) continue;
            
            int input_idx = b * in_channels * h_in * w_in * d_in +
                          c * h_in * w_in * d_in +
                          h_in_idx * w_in * d_in +
                          w_in_idx * d_in +
                          d_start;
            
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    output[index] = max_val;
}

torch::Tensor conv3d_pool_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int h_in = input.size(2);
    int w_in = input.size(3);
    int d_in = input.size(4);

    int out_channels = in_channels / groups;
    int h_out = (h_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int w_out = (w_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;
    int d_out = d_in;

    auto output = torch::empty({batch_size, out_channels, h_out, w_out, d_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, h_in, w_in, d_in,
        out_channels, h_out, w_out, d_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_pool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
conv3d_pool = load_inline(
    name='conv3d_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_pool.conv3d_pool_cuda(
            x,
            self.conv3d.kernel_size[0],
            self.conv3d.kernel_size[1],
            self.conv3d.stride[0],
            self.conv3d.stride[1],
            self.conv3d.padding[0],
            self.conv3d.padding[1],
            self.conv3d.dilation[0],
            self.conv3d.dilation[1],
            self.conv3d.groups
        )