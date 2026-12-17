import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, MaxPool3d, and Sum operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in = c_out / kernel_size;
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int d = d_start; d < d_start + kernel_size && d < D_in; ++d) {
        for (int h = h_start; h < h_start + kernel_size && h < H_in; ++h) {
            for (int w = w_start; w < w_start + kernel_size && w < W_in; ++w) {
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                sum += input[input_idx];
            }
        }
    }

    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum / (kernel_size * kernel_size * kernel_size);
}

__global__ void max_pool3d_kernel(
    const float* input, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (C * D_out * H_out * W_out);
    int remaining = idx % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int d_start = d_out * 2;
    int h_start = h_out * 2;
    int w_start = w_out * 2;

    float max_val = -INFINITY;
    for (int d = d_start; d < d_start + 2 && d < D_in; ++d) {
        for (int h = h_start; h < h_start + 2 && h < H_in; ++h) {
            for (int w = w_start; w < w_start + 2 && w < W_in; ++w) {
                int input_idx = n * C * D_in * H_in * W_in +
                                c * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    int output_idx = n * C * D_out * H_out * W_out +
                     c * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = max_val;
}

__global__ void sum_channel_kernel(
    const float* input, float* output,
    int N, int C, int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (D_out * H_out * W_out);
    int remaining = idx % (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * D_out * H_out * W_out +
                        c * D_out * H_out * W_out +
                        d_out * H_out * W_out +
                        h_out * W_out +
                        w_out;
        sum += input[input_idx];
    }

    int output_idx = n * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, int out_channels, int kernel_size, int stride, int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding;

    torch::Tensor output = torch::empty({N, out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = N * out_channels * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        out_channels, D_out, H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}

torch::Tensor max_pool3d_cuda(
    torch::Tensor input, int kernel_size
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = D_in / kernel_size;
    int H_out = H_in / kernel_size;
    int W_out = W_in / kernel_size;

    torch::Tensor output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out
    );

    return output;
}

torch::Tensor sum_channel_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D_out = input.size(2);
    int H_out = input.size(3);
    int W_out = input.size(4);

    torch::Tensor output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());

    int total_elements = N * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    sum_channel_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding);
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size);
torch::Tensor sum_channel_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'max_pool3d_cuda', 'sum_channel_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.out_channels, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0])
        x = custom_ops.max_pool3d_cuda(x, self.max_pool1.kernel_size)
        x = custom_ops.max_pool3d_cuda(x, self.max_pool2.kernel_size)
        x = custom_ops.sum_channel_cuda(x)
        return x