import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Conv3d
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation,
    int groups, int channels_per_group, int kernel_volume,
    float* bias) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * groups * C_out) return;

    int n = idx / (groups * C_out);
    int remainder = idx % (groups * C_out);
    int g = remainder / C_out;
    int c_out = remainder % C_out;

    int d_out = (n * D_out + g * C_out * D_out + c_out * D_out) % D_out;
    int h_out = (n * H_out + g * C_out * H_out + c_out * H_out) % H_out;
    int w_out = (n * W_out + g * C_out * W_out + c_out * W_out) % W_out;

    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d = d_start + kd * dilation;
        if (d < 0 || d >= D_in) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h = h_start + kh * dilation;
            if (h < 0 || h >= H_in) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w = w_start + kw * dilation;
                if (w < 0 || w >= W_in) continue;

                int c_in = g * channels_per_group + c_out;
                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_in * D_in * H_in * W_in +
                               d * H_in * W_in +
                               h * W_in +
                               w;
                sum += input[input_idx];
            }
        }
    }

    if (bias) sum += bias[c_out];
    output[idx] = sum / kernel_volume;
}

torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int groups, bool bias, torch::Tensor bias_opt) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = C_in / groups;
    int D_out = (D_in - kernel_size) / stride + 1;
    int H_out = (H_in - kernel_size) / stride + 1;
    int W_out = (W_in - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());
    int total_elements = N * groups * C_out;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, dilation,
        groups, C_out, kernel_size * kernel_size * kernel_size,
        bias_opt.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int groups, bool bias, torch::Tensor bias_opt);
"""

# Load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv3d.kernel_size[0]
        stride = self.conv3d.stride[0]
        padding = self.conv3d.padding[0]
        dilation = self.conv3d.dilation[0]
        groups = self.conv3d.groups
        bias = self.conv3d.bias if self.conv3d.bias is not None else None
        
        return conv3d_extension.conv3d_cuda(
            x,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias is not None,
            bias if bias is not None else torch.empty(0)
        )