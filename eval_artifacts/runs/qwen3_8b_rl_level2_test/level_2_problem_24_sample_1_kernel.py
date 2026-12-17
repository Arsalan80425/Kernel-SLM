import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + Min + Softmax
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_softmax_kernel(
    const float* input,
    float* output,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w,
    int channels,
    int batch_size,
    int out_channels,
    int kernel_size,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_h * output_w) return;

    int batch = idx / (output_h * output_w);
    int hw = idx % (output_h * output_w);
    int h = hw / output_w;
    int w = hw % output_w;

    float min_val = INFINITY;
    for (int c = 0; c < channels; ++c) {
        int input_d_start = (batch * input_d + h * stride_h + pad_h) - kernel_d / 2;
        int input_d_end = input_d_start + kernel_d;

        for (int kd = 0; kd < kernel_d; ++kd) {
            for (int kh = 0; kh < kernel_h; ++kh) {
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int input_d_idx = input_d_start + kd;
                    int input_h_idx = h * stride_h + kh;
                    int input_w_idx = w * stride_w + kw;

                    if (input_d_idx >= 0 && input_d_idx < input_d &&
                        input_h_idx >= 0 && input_h_idx < input_h &&
                        input_w_idx >= 0 && input_w_idx < input_w) {
                        
                        int input_offset = batch * channels * input_d * input_h * input_w +
                                           c * input_d * input_h * input_w +
                                           input_d_idx * input_h * input_w +
                                           input_h_idx * input_w +
                                           input_w_idx;
                        float val = input[input_offset];
                        
                        if (dim == 2) {
                            min_val = fminf(min_val, val);
                        } else {
                            min_val = fminf(min_val, val);
                        }
                    }
                }
            }
        }
    }

    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
        float val = min_val;
        sum += expf(val);
    }

    for (int c = 0; c < channels; ++c) {
        int output_offset = batch * out_channels * output_h * output_w +
                            c * output_h * output_w +
                            h * output_w +
                            w;
        output[output_offset] = (expf(min_val) / sum);
    }
}

torch::Tensor fused_conv_min_softmax_cuda(
    torch::Tensor input,
    int kernel_size,
    int dim
) {
    auto input_sizes = input.sizes();
    int batch_size = input_sizes[0];
    int channels = input_sizes[1];
    int input_d = input_sizes[2];
    int input_h = input_sizes[3];
    int input_w = input_sizes[4];

    int output_d = 1;
    int output_h = input_h / kernel_size;
    int output_w = input_w / kernel_size;

    auto output = torch::empty({batch_size, channels, output_h, output_w}, input.options());

    int total_elements = batch_size * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_softmax_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        kernel_size, kernel_size, kernel_size,
        kernel_size, kernel_size, kernel_size,
        0, 0, 0,
        input_d, input_h, input_w,
        output_d, output_h, output_w,
        channels,
        batch_size,
        channels,
        kernel_size,
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_softmax_cuda(torch::Tensor input, int kernel_size, int dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        return fused_ops.fused_conv_min_softmax_cuda(x, self.conv.kernel_size[0], self.dim)