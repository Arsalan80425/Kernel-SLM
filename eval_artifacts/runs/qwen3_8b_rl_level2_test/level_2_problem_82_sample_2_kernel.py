import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_tanh_scale_bias_maxpool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int input_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int output_channels,
    int output_height,
    int output_width,
    int pool_kernel_size
) {
    int batch_idx = blockIdx.z;
    int out_c = blockIdx.y;
    int out_h = blockIdx.x * blockDim.x + threadIdx.x;
    int out_w = blockIdx.y * blockDim.y + threadIdx.y;

    if (batch_idx >= output.size(0) || out_c >= output.size(1) || out_h >= output.size(2) || out_w >= output.size(3)) {
        return;
    }

    int pool_start_h = out_h * pool_kernel_size;
    int pool_end_h = pool_start_h + pool_kernel_size;
    int pool_start_w = out_w * pool_kernel_size;
    int pool_end_w = pool_start_w + pool_kernel_size;

    float max_val = -INFINITY;

    for (int ic = 0; ic < input_channels; ++ic) {
        for (int kh = pool_start_h; kh < pool_end_h; ++kh) {
            for (int kw = pool_start_w; kw < pool_end_w; ++kw) {
                int ih = kh + kernel_size / 2;
                int iw = kw + kernel_size / 2;
                if (ih < input_height && iw < input_width) {
                    int input_idx = batch_idx * input_channels * input_height * input_width +
                                    ic * input_height * input_width +
                                    ih * input_width +
                                    iw;
                    float val = input[input_idx];
                    val = tanhf(val);
                    val *= scaling_factor;
                    val += bias[ic];
                    max_val = fmaxf(max_val, val);
                }
            }
        }
    }

    int idx = batch_idx * output_channels * output_height * output_width +
              out_c * output_height * output_width +
              out_h * output_width +
              out_w;
    output[idx] = max_val;
}

torch::Tensor fused_conv_tanh_scale_bias_maxpool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int pool_kernel_size
) {
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = weight.size(0);
    int output_height = (input_height - kernel_size) / stride + 1;
    int output_width = (input_width - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), output_channels, output_height, output_width}, input.options());

    int block_x = 16;
    int block_y = 16;
    int grid_x = (output_height + block_x - 1) / block_x;
    int grid_y = (output_width + block_y - 1) / block_y;
    int grid_z = input.size(0);

    fused_conv_tanh_scale_bias_maxpool_kernel<<<
        grid_z,
        block_x * block_y,
        0,
        at::cuda::getCurrentCUDAStream()
    >>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        input_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        output_channels,
        output_height,
        output_width,
        pool_kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_tanh_scale_bias_maxpool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int pool_kernel_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_tanh_scale_bias_maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_tanh_scale_bias_maxpool_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.max_pool.kernel_size[0]
        )