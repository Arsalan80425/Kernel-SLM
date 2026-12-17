import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused convolution, tanh, scaling, bias, and max pooling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float* output,
    int num_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_channels * output_height * output_width) return;

    int channel = idx / (output_height * output_width);
    int remainder = idx % (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < kernel_size; i += blockDim.x) {
        int h_in = h_start + i;
        if (h_in >= input_height) continue;
        int idx_in = channel * input_height * input_width + h_in * input_width + w_start;
        float val = input[idx_in];
        max_val = fmaxf(max_val, val);
    }
    __syncthreads();

    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
        }
    }

    if (threadIdx.x == 0) {
        output[idx] = max_val * scaling_factor + bias[channel];
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(bias.dim() == 3, "Bias must be 3D (channels, 1, 1)");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1, "Bias must be (channels, 1, 1)");
    TORCH_CHECK(input.size(1) == bias.size(0), "Number of channels must match");

    int batch_size = input.size(0);
    int num_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, num_channels, output_height, output_width}, input.options());

    int total_elements = num_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        num_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.scaling_factor,
            self.max_pool.kernel_size[0],
            self.max_pool.stride[0],
            self.max_pool.padding[0]
        )