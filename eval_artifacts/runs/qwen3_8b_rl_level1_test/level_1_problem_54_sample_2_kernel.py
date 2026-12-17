```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool bias,
    const float* bias_ptr
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = index / (C_out * D_out * H_out * W_out);
    int remainder = index % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute input window start indices
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kd = 0; kd < kernel_size; ++kd) {
            int d_in = d_in_start + kd * dilation;
            if (d_in < 0 || d_in >= D_in) continue;
            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_in = h_in_start + kh * dilation;
                if (h_in < 0 || h_in >= H_in) continue;
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int w_in = w_in_start + kw * dilation;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in + c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                    int weight_idx = c_out * C_in * kernel_size * kernel_size * kernel_size + c_in * kernel_size * kernel_size * kernel_size + kd * kernel_size * kernel_size + kh * kernel_size + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }
    output[index] = sum + (bias ? bias_ptr[c_out] : 0.0f);
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C_in, D, H, W)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (C_out, C_in, kernel_size, kernel_size, kernel_size)");
    TORCH_CHECK(input.size(1) == weight.size(1), "Input channels mismatch");
    TORCH_CHECK(bias.defined() || !weight.sizes()[0], "Bias must be provided when using nontrivial output channels");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);

    int D_out = (D_in - kernel_size + 2 * padding) / stride + 1;
    int H_out = (H_in - kernel_size + 2 * padding) / stride + 1;
    int W_out = (W_in - kernel_size + 2 * padding) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, dilation,
        bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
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
        return conv3d_cuda.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([], device=x.device),
            self