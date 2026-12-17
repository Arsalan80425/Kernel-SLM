import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D convolution with kernel_size=3 and stride=1
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int kernel_size,
    int stride,
    int padding,
    int input_height,
    int input_width,
    int input_depth,
    int output_height,
    int output_width,
    int output_depth,
    int kernel_elements,
    int output_elements,
    int channels_groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_elements) return;

    int n = idx / (output_width * output_depth * output_height);
    int rem = idx % (output_width * output_depth * output_height);
    int ow = rem / (output_depth * output_height);
    rem %= (output_depth * output_height);
    int od = rem / output_height;
    int oh = rem % output_height;

    int input_start_h = oh * stride - padding;
    int input_end_h = input_start_h + kernel_size;
    int input_start_w = ow * stride - padding;
    int input_end_w = input_start_w + kernel_size;

    float sum = 0.0f;
    for (int kh = input_start_h; kh < input_end_h; ++kh) {
        for (int kw = input_start_w; kw < input_end_w; ++kw) {
            if (kh >= 0 && kh < input_height && kw >= 0 && kw < input_width) {
                int input_idx = n * input_channels * input_height * input_width * input_depth +
                                (kh * input_width + kw) * input_depth +
                                od;
                sum += input[input_idx];
            }
        }
    }
    output[idx] = sum / kernel_elements;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, H, W, D)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int input_depth = input.size(4);

    int out_channels = in_channels / groups;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    int output_depth = input_depth;

    auto output = torch::empty({batch_size, out_channels, output_height, output_width, output_depth}, input.options());

    int kernel_elements = kernel_size * kernel_size;
    int output_elements = output.numel();
    int block_size = 256;
    int grid_size = (output_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        kernel_size,
        stride,
        padding,
        input_height,
        input_width,
        input_depth,
        output_height,
        output_width,
        output_depth,
        kernel_elements,
        output_elements,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int groups);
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
            self.conv3d.kernel_size[0],
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.groups
        )