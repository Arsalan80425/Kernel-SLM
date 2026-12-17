import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int B, int C, int H, int W, int D,
    int out_C, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w,
    int kernel_d, int stride_d, int padding_d,
    int H_out, int W_out, int D_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * out_C * H_out * W_out * D_out) return;

    int b = idx / (out_C * H_out * W_out * D_out);
    int remainder = idx % (out_C * H_out * W_out * D_out);
    int oc = remainder / (H_out * W_out * D_out);
    remainder %= (H_out * W_out * D_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int kernel_start_h = h_out * stride_h - padding_h;
    int kernel_end_h = kernel_start_h + kernel_h;
    int kernel_start_w = w_out * stride_w - padding_w;
    int kernel_end_w = kernel_start_w + kernel_w;

    float sum = 0.0f;

    for (int d_in = kernel_start_h; d_in < kernel_end_h; ++d_in) {
        if (d_in < 0 || d_in >= D) continue;
        for (int c = 0; c < C; ++c) {
            int input_idx = b * C * H * W * D +
                            c * H * W * D +
                            d_in * W * D +
                            kernel_start_w * D +
                            kernel_start_h;
            sum += input[input_idx] * weight[oc * C * kernel_h * kernel_w + c * kernel_h * kernel_w + d_in * kernel_w + kernel_start_w];
        }
    }

    sum += bias[oc];
    output[idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride_h, int stride_w, int kernel_h, int kernel_w, int padding_h, int padding_w) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int D = input.size(4);

    int out_C = weight.size(0);
    int kernel_d = 1; // 3D kernel is (kernel_h, kernel_w, 1)
    int stride_d = 1;
    int padding_d = 0;

    int H_out = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W + 2 * padding_w - kernel_w) / stride_w + 1;
    int D_out = D; // Depth remains the same

    auto output = torch::empty({B, out_C, H_out, W_out, D_out}, input.options());

    int total_elements = B * out_C * H_out * W_out * D_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        B, C, H, W, D,
        out_C, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
        kernel_d, stride_d, padding_d,
        H_out, W_out, D_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride_h, int stride_w, int kernel_h, int kernel_w, int padding_h, int padding_w);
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
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias,
            self.conv3d.stride[1],
            self.conv3d.stride[2],
            self.conv3d.kernel_size[0],
            self.conv3d.kernel_size[1],
            self.conv3d.padding[0],
            self.conv3d.padding[1]
        )