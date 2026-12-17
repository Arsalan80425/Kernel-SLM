import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int in_channels,
    int out_channels,
    int kernel_depth,
    int kernel_width,
    int kernel_height,
    int stride_depth,
    int stride_width,
    int stride_height,
    int padding_depth,
    int padding_width,
    int padding_height,
    int output_padding_depth,
    int output_padding_width,
    int output_padding_height,
    int batch_size,
    int input_depth,
    int input_width,
    int input_height,
    int output_depth,
    int output_width,
    int output_height
) {
    // Calculate output indices
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_width * output_height) return;

    int n = idx / (out_channels * output_depth * output_width * output_height);
    int c = (idx / (output_depth * output_width * output_height)) % out_channels;
    int d = (idx / (output_width * output_height)) % output_depth;
    int w = (idx / output_height) % output_width;
    int h = idx % output_height;

    // Calculate input window start positions
    int id_start = d * stride_depth - padding_depth;
    int iw_start = w * stride_width - padding_width;
    int ih_start = h * stride_height - padding_height;

    // Apply output padding
    id_start += output_padding_depth;
    iw_start += output_padding_width;
    ih_start += output_padding_height;

    // Clamp input window to valid range
    id_start = max(0, min(id_start, input_depth - kernel_depth));
    iw_start = max(0, min(iw_start, input_width - kernel_width));
    ih_start = max(0, min(ih_start, input_height - kernel_height));

    float sum = 0.0f;

    // Iterate over kernel window
    for (int kd = 0; kd < kernel_depth; ++kd) {
        for (int kw = 0; kw < kernel_width; ++kw) {
            for (int kh = 0; kh < kernel_height; ++kh) {
                int input_d = id_start + kd;
                int input_w = iw_start + kw;
                int input_h = ih_start + kh;

                if (input_d < 0 || input_d >= input_depth || input_w < 0 || input_w >= input_width || input_h < 0 || input_h >= input_height) {
                    continue;
                }

                int input_idx = n * in_channels * input_depth * input_width * input_height +
                               input_d * input_width * input_height +
                               input_w * input_height +
                               input_h;

                for (int ic = 0; ic < in_channels; ++ic) {
                    sum += input[input_idx + ic * input_depth * input_width * input_height] * weight[ic * out_channels * kernel_depth * kernel_width * kernel_height +
                                                                                      c * kernel_depth * kernel_width * kernel_height +
                                                                                      kd * kernel_width * kernel_height +
                                                                                      kw * kernel_height +
                                                                                      kh];
                }
            }
        }
    }

    sum += (bias ? bias[c] : 0.0f);
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_depth = kernel_size[0];
    int kernel_width = kernel_size[1];
    int kernel_height = kernel_size[2];
    int stride_depth = stride[0];
    int stride_width = stride[1];
    int stride_height = stride[2];
    int padding_depth = padding[0];
    int padding_width = padding[1];
    int padding_height = padding[2];
    int output_padding_depth = output_padding[0];
    int output_padding_width = output_padding[1];
    int output_padding_height = output_padding[2];

    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);

    int output_depth = (input_depth + 2 * padding_depth - kernel_depth + output_padding_depth) / stride_depth + 1;
    int output_width = (input_width + 2 * padding_width - kernel_width + output_padding_width) / stride_width + 1;
    int output_height = (input_height + 2 * padding_height - kernel_height + output_padding_height) / stride_height + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_depth,
        kernel_width,
        kernel_height,
        stride_depth,
        stride_width,
        stride_height,
        padding_depth,
        padding_width,
        padding_height,
        output_padding_depth,
        output_padding_width,
        output_padding_height,
        batch_size,
        input_depth,
        input_width,
        input_height,
        output_depth,
        output_width,
        output_height
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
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
        kernel_size = list(self.conv_transpose3d.kernel_size)
        stride = list(self.conv_transpose3d.stride)
        padding = list(self.conv_transpose3d.padding)
        output_padding = list(self.conv_transpose3d.output_padding)
        return conv_transpose3d.conv_transpose3d_cuda(x, self.conv_transpose3d.weight, self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([], device=x.device), kernel_size, stride, padding, output_padding)