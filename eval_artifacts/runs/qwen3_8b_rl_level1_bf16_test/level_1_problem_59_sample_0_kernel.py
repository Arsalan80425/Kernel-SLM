import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv3d
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, const float* weight, float* output,
                              int input_channels, int output_channels, int kernel_size,
                              int stride, int padding, int input_depth) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= output->numel()) return;

    // Calculate output dimensions
    int batch = output_idx / (output_channels * input_depth * input_depth);
    int remaining = output_idx % (output_channels * input_depth * input_depth);
    int depth = remaining / (output_channels * input_depth);
    remaining %= (output_channels * input_depth);
    int channel_out = remaining / input_depth;
    int depth_out = remaining % input_depth;

    // Calculate input indices
    int start_h = depth_out * stride + padding;
    int end_h = start_h + kernel_size;
    int start_w = depth_out * stride + padding;
    int end_w = start_w + kernel_size;

    float sum = 0.0f;
    for (int d = start_h; d < end_h; ++d) {
        for (int w = start_w; w < end_w; ++w) {
            int input_idx = batch * input_channels * input_depth * input_depth * input_depth +
                            channel_out * input_depth * input_depth * input_depth +
                            d * input_depth * input_depth +
                            w * input_depth;
            int weight_idx = channel_out * input_channels * kernel_size * kernel_size +
                              (d - padding) * kernel_size + (w - padding);
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(4);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width, input_depth},
                               input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        padding,
        input_depth
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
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
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), 
                               stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_cuda.conv3d_cuda(x, self.conv3d.weight, self.conv3d.stride[0], self.conv3d.padding[0])