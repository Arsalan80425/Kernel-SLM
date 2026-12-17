```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution with kernel_size (k, k, 1)
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int input_depth_out,
    int kernel_d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = batch_size * out_channels * input_depth_out * input_depth_out * input_depth_out;
    if (idx >= total_output_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * input_depth_out * input_depth_out * input_depth_out);
    int remaining = idx % (out_channels * input_depth_out * input_depth_out * input_depth_out);
    int c_out = remaining / (input_depth_out * input_depth_out * input_depth_out);
    remaining %= (input_depth_out * input_depth_out * input_depth_out);
    int d_out = remaining / (input_depth_out * input_depth_out);
    remaining %= (input_depth_out * input_depth_out);
    int h_out = remaining / input_depth_out;
    int w_out = remaining % input_depth_out;

    // Calculate input indices
    int d_in = d_out;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Convolution sum
    float sum = 0.0f;
    for (int h = 0; h < kernel_h; ++h) {
        for (int w = 0; w < kernel_w; ++w) {
            int h_in = h_start + h;
            int w_in = w_start + w;
            if (h_in >= 0 && h_in < input_depth && w_in >= 0 && w_in < input_depth) {
                int input_idx = n * in_channels * input_depth * input_depth * input_depth +
                                c_in * input_depth * input_depth * input_depth +
                                h_in * input_depth * input_depth +
                                w_in * input_depth +
                                d_in;
                int weight_idx = c_out * in_channels * kernel_h * kernel_w + c_in * kernel_h * kernel_w + h * kernel_w + w;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(3);
    int input_height = input.size(2);
    int input_width = input.size(4);

    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int kernel_d = weight.size(4);

    int input_height_out = (input_height - kernel_h + 2 * padding_h) / stride_h + 1;
    int input_width_out = (input_width - kernel_w + 2 * padding_w) / stride_w + 1;
    int input_depth_out = input_depth;

    auto output = torch::empty({batch_size, out_channels, input_height_out, input_width_out, input_depth_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        input_depth_out,
        kernel_d
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w);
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
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation