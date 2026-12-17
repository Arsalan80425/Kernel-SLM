```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for fused Conv3d + Mish + Tanh
source = """
#include <torch/extension.h>

__global__ void conv3d_mish_tanh_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int pad_D,
    int pad_H,
    int pad_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * D_out * H_out * W_out) return;

    // Decompose index
    int n = idx / (out_channels * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % out_channels;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window start positions
    int d_start = d_out * stride_D - pad_D;
    int h_start = h_out * stride_H - pad_H;
    int w_start = w_out * stride_W - pad_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Corrected input index calculation
                    int input_idx = n * in_channels * D_in * H_in * W_in +
                                    c_out * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    sum += input[input_idx] * weight[kd * kernel_H * kernel_W + kh * kernel_W + kw];
                }
            }
        }
    }

    // Apply Mish and Tanh
    float x = sum;
    float softplus = logf(1.0f + expf(x));
    float mish = x * tanhf(softplus);
    output[idx] = tanhf(mish);
}

torch::Tensor conv3d_mish_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_D,
    int stride_H,
    int stride_W,
    int pad_D,
    int pad_H,
    int pad_W
) {
    // Ensure contiguous memory layout to avoid pointer issues
    input = input.contiguous();
    weight = weight.contiguous();

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);
    int out_channels = weight.size(0);

    int D_out = (D_in + 2 * pad_D - kernel_D) / stride_D + 1;
    int H_out = (H_in + 2 * pad_H - kernel_H) / stride_H + 1;
    int W_out = (W_in + 2 * pad_W - kernel_W) / stride_W + 1;

    auto output = torch::empty({batch_size, out_channels, D_out, H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_mish_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        pad_D,
        pad_H,
        pad_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_mish_tanh_cuda(torch::Tensor input, torch::Tensor weight, int stride_D, int stride_H, int stride_W, int pad_D, int pad_H, int pad_W);
"""

# Load the corrected CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_mish_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding