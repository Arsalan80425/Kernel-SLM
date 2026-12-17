import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int kernel_depth, int kernel_width, int kernel_height,
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height,
    int in_channels, int out_channels,
    int input_depth, int input_width, int input_height,
    int output_depth, int output_width, int output_height,
    int batch_size
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= batch_size * out_channels * output_depth * output_width * output_height) return;

    // Calculate output spatial indices
    int n = output_idx / (out_channels * output_depth * output_width * output_height);
    int c = (output_idx / (output_depth * output_width * output_height)) % out_channels;
    int d = (output_idx / (output_width * output_height)) % output_depth;
    int w = (output_idx / output_height) % output_width;
    int h = output_idx % output_height;

    // Calculate input spatial indices
    int input_d_start = d * stride_depth - padding_depth;
    int input_w_start = w * stride_width - padding_width;
    int input_h_start = h * stride_height - padding_height;

    int input_d_end = input_d_start + kernel_depth;
    int input_w_end = input_w_start + kernel_width;
    int input_h_end = input_h_start + kernel_height;

    // Clamp input indices
    input_d_start = max(input_d_start, 0);
    input_d_end = min(input_d_end, input_depth);
    input_w_start = max(input_w_start, 0);
    input_w_end = min(input_w_end, input_width);
    input_h_start = max(input_h_start, 0);
    input_h_end = min(input_h_end, input_height);

    // Compute valid input elements
    int valid_elements = 0;
    for (int id = input_d_start; id < input_d_end; ++id) {
        for (int iw = input_w_start; iw < input_w_end; ++iw) {
            for (int ih = input_h_start; ih < input_h_end; ++ih) {
                valid_elements++;
            }
        }
    }

    // Compute sum over input elements
    float sum = 0.0f;
    for (int id = input_d_start; id < input_d_end; ++id) {
        for (int iw = input_w_start; iw < input_w_end; ++iw) {
            for (int ih = input_h_start; ih < input_h_end; ++ih) {
                int input_idx = n * in_channels * input_depth * input_width * input_height +
                               c * input_depth * input_width * input_height +
                               id * input_width * input_height +
                               iw * input_height +
                               ih;
                sum += input[input_idx];
            }
        }
    }

    // Compute output value
    output[output_idx] = sum / valid_elements;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_depth, int kernel_width, int kernel_height,
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height
) {
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);

    int output_depth = (input_depth - 1) * stride_depth + kernel_depth - 2 * padding_depth + output_padding_depth;
    int output_width = (input_width - 1) * stride_width + kernel_width - 2 * padding_width + output_padding_width;
    int output_height = (input_height - 1) * stride_height + kernel_height - 2 * padding_height + output_padding_height;

    auto output = torch::empty({input.size(0), in_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_depth, kernel_width, kernel_height,
        stride_depth, stride_width, stride_height,
        padding_depth, padding_width, padding_height,
        output_padding_depth, output_padding_width, output_padding_height,
        in_channels,
        input.size(1),
        input_depth, input_width, input_height,
        output_depth, output_width, output_height,
        input.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_depth, int kernel_width, int kernel_height,
    int stride_depth, int stride_width, int stride_height,
    int padding_depth, int padding_width, int padding_height,
    int output_padding_depth, int output_padding_width, int output_padding_height
);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_depth, kernel_width, kernel_height = self.conv_transpose3d.kernel_size
        stride_depth, stride_width, stride_height = self.conv_transpose3d.stride
        padding_depth, padding_width, padding_height = self.conv_transpose3d.padding
        output_padding_depth, output_padding_width, output_padding_height = self.conv_transpose3d.output_padding

        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            kernel_depth, kernel_width, kernel_height,
            stride_depth, stride_width, stride_height,
            padding_depth, padding_width, padding_height,
            output_padding_depth, output_padding_width, output_padding_height
        )