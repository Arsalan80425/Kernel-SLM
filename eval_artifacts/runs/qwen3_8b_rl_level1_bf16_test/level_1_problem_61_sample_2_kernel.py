import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    int n = idx / (out_channels * output_depth * output_height * output_width);
    int remainder = idx % (out_channels * output_depth * output_height * output_width);
    int c = remainder / (output_depth * output_height * output_width);
    remainder %= (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    int group = c / groups;
    int c_in = c % groups;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_size; ++kd) {
        int id = d * stride - kd;
        if (id < 0 || id >= input_depth) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int ih = h * stride - kh;
            if (ih < 0 || ih >= input_height) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int iw = w * stride - kw;
                if (iw < 0 || iw >= input_width) continue;

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                               c_in * input_depth * input_height * input_width +
                               id * input_height * input_width +
                               ih * input_width +
                               iw;

                float input_val = input[input_idx];

                int weight_idx = group * in_channels * kernel_size * kernel_size * kernel_size +
                                 c_in * kernel_size * kernel_size * kernel_size +
                                 kd * kernel_size * kernel_size +
                                 kh * kernel_size +
                                 kw;

                float weight_val = weight[weight_idx];

                sum += input_val * weight_val;
            }
        }
    }

    if (bias) {
        sum += bias[c];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (out_channels, in_channels/groups, kernel_size, kernel_size, kernel_size)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) % groups == 0, "Input channels must be divisible by groups");
    TORCH_CHECK(weight.size(1) == input.size(1) / groups, "Weight channels must match input channels / groups");
    TORCH_CHECK(bias.size(0) == weight.size(0), "Bias channels must match weight channels");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - 1) * stride + kernel_size - 2 * padding + output_padding;
    int output_height = (input_height - 1) * stride + kernel_size - 2 * padding + output_padding;
    int output_width = (input_width - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([]),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.groups
        )