import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_kernel, int H_kernel, int W_kernel,
    int D_out, int H_out, int W_out,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int Dilation_d, int Dilation_h, int Dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose linear index into 5D output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int oc = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start indices
    int d_start = d_out * S_d - P_d;
    int h_start = h_out * S_h - P_h;
    int w_start = w_out * S_w - P_w;

    // Apply dilation
    d_start += (d_out * S_d - P_d) * Dilation_d;
    h_start += (h_out * S_h - P_h) * Dilation_h;
    w_start += (w_out * S_w - P_w) * Dilation_w;

    // Check window boundaries
    if (d_start < 0 || d_start >= D_in || 
        h_start < 0 || h_start >= H_in || 
        w_start < 0 || w_start >= W_in) return;

    float sum = 0.0f;
    int c = oc * groups;
    int weight_offset = (c / groups) * (D_kernel * H_kernel * W_kernel);

    for (int kd = 0; kd < D_kernel; ++kd) {
        int d_in = d_start + kd * Dilation_d;
        if (d_in < 0 || d_in >= D_in) break;

        for (int kh = 0; kh < H_kernel; ++kh) {
            int h_in = h_start + kh * Dilation_h;
            if (h_in < 0 || h_in >= H_in) break;

            for (int kw = 0; kw < W_kernel; ++kw) {
                int w_in = w_start + kw * Dilation_w;
                if (w_in < 0 || w_in >= W_in) break;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * weight[weight_offset];
                weight_offset++;
            }
        }
    }

    int output_idx = n * C_out * D_out * H_out * W_out +
                     oc * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_kernel = weight.size(2);
    int H_kernel = weight.size(3);
    int W_kernel = weight.size(4);

    int D_out = (D_in + 2 * padding[0] - dilation[0] * (D_kernel - 1) - 1) / stride[0] + 1;
    int H_out = (H_in + 2 * padding[1] - dilation[1] * (H_kernel - 1) - 1) / stride[1] + 1;
    int W_out = (W_in + 2 * padding[2] - dilation[2] * (W_kernel - 1) - 1) / stride[2] + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_threads = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_kernel, H_kernel, W_kernel,
        D_out, H_out, W_out,
        stride[0], stride[1], stride[2],
        padding[0], padding[1], padding[2],
        dilation[0], dilation[1], dilation[2],
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.stride,
            self.conv3d.padding,
            self.conv3d.dilation,
            self.conv3d.groups
        )