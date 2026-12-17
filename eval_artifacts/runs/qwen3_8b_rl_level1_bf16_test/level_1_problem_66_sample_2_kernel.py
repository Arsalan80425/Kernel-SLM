import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int input_channels, int output_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_d, int output_h, int output_w,
    int batch_size, int input_depth, int input_height, int input_width,
    int stride_input_c, int stride_input_d, int stride_input_h, int stride_input_w,
    int stride_weight_c_in, int stride_weight_d, int stride_weight_h, int stride_weight_w,
    int stride_output_c, int stride_output_d, int stride_output_h, int stride_output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_d * output_h * output_w) return;

    int n = idx / (output_channels * output_d * output_h * output_w);
    int remaining = idx % (output_channels * output_d * output_h * output_w);
    int c_out = remaining / (output_d * output_h * output_w);
    remaining %= (output_d * output_h * output_w);
    int d_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    float sum = 0.0f;

    int input_d_start = d_out * stride_d - padding_d;
    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    for (int c_in = 0; c_in < input_channels; ++c_in) {
        int input_idx = n * stride_input_c + c_in * input_channels + 
                        input_d_start * stride_input_d + 
                        input_h_start * stride_input_h + 
                        input_w_start * stride_input_w;
        if (input_idx < input->numel()) {
            int weight_idx = c_out * input_channels * kernel_d * kernel_h * kernel_w +
                             c_in * kernel_d * kernel_h * kernel_w +
                             input_d_start * kernel_h * kernel_w +
                             input_h_start * kernel_w +
                             input_w_start;
            if (weight_idx < weight->numel()) {
                float val = input[input_idx] * weight[weight_idx];
                sum += val;
            }
        }
    }

    int output_idx = n * stride_output_c + c_out * output_d * output_h * output_w + 
                     d_out * output_h * output_w + 
                     h_out * output_w + 
                     w_out;
    output[output_idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_d = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_h = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), output_channels, output_d, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels, output_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_d, output_h, output_w,
        input.size(0), input_depth, input_height, input_width,
        input.stride(1), input.stride(2), input.stride(3), input.stride(4),
        weight.stride(1), weight.stride(2), weight.stride(3), weight.stride(4),
        output.stride(1), output.stride(2), output.stride(3), output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0)):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x, self.conv3d.weight, self.conv3d.bias,
            self.conv3d.kernel_size[0], self.conv3d.kernel_size[1], self.conv3d.kernel_size[2],
            self.conv3d.stride[0], self.conv3d.stride[1], self.conv3d.stride[2],
            self.conv3d.padding[0], self.conv3d.padding[1], self.conv3d.padding[2]
        )