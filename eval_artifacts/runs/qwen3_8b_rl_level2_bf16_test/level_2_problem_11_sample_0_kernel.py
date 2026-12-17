import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void tanh_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = tanhf(input[idx]);
    }
}

torch::Tensor tanh_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    tanh_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_height = height / kernel_size;
    int out_width = width / kernel_size;
    torch::Tensor output = torch::empty({batch_size, channels, out_height, out_width}, input.options());

    const int block_size = 256;
    int grid_size = batch_size * channels * out_height * out_width;
    max_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(2),
        input.size(3),
        kernel_size
    );

    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int group_size = channels / num_groups;
    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    int grid_size = batch_size * num_groups * height * width;
    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        group_size,
        channels,
        num_groups,
        input.size(2),
        input.size(3)
    );

    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels, kernel_height, kernel_width)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    int out_channels = weight.size(0);
    int out_height = (in_height + 2 * padding - kernel_size) / stride + 1;
    int out_width = (in_width + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    const int block_size = 256;
    int grid_size = batch_size * out_channels * out_height * out_width;
    conv_transpose_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        in_height,
        in_width,
        kernel_size,
        stride,
        padding,
        out_height,
        out_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor tanh_cuda(torch::Tensor input);
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size);
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['tanh_cuda', 'max_pool2d_cuda', 'group_norm_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = fused_ops.conv_transpose_cuda(x, self.conv_transpose.weight, self.conv_transpose.bias, 
                                          self.conv_transpose.kernel_size[0], 
                                          self.conv_transpose.stride[0], 
                                          self.conv_transpose.padding[0])
        x = fused_ops.tanh_cuda(x)
        x = fused_ops.max_pool2d_cuda(x, self.max_pool.kernel_size[0])
        x = fused_ops.group_norm_cuda(x, self.group_norm.num_groups)
        return x