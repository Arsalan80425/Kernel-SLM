import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for ConvTranspose3d + clamp + divide
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_clamp_divide_kernel(
    const float* input,
    const float* weight,
    float* output,
    float divisor,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int output_depth,
    int output_height,
    int output_width,
    int num_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    int out_idx = idx;
    int batch = out_idx / (output_depth * output_height * output_width);
    int out_dhw = out_idx % (output_depth * output_height * output_width);
    int out_d = out_dhw / (output_height * output_width);
    int out_hw = out_dhw % (output_height * output_width);
    int out_h = out_hw / output_width;
    int out_w = out_hw % output_width;

    int in_d_start = out_d * stride_d - (kernel_d - 1) * stride_d / 2;
    int in_h_start = out_h * stride_h - (kernel_h - 1) * stride_h / 2;
    int in_w_start = out_w * stride_w - (kernel_w - 1) * stride_w / 2;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int in_d = in_d_start + kd;
        if (in_d < 0 || in_d >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int in_h = in_h_start + kh;
            if (in_h < 0 || in_h >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int in_w = in_w_start + kw;
                if (in_w < 0 || in_w >= input_width) continue;

                int input_idx = batch * input_depth * input_height * input_width + in_d * input_height * input_width + in_h * input_width + in_w;
                int weight_idx = (kd * kernel_h + kh) * kernel_w + kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    float val = sum / divisor;
    output[idx] = fmaxf(val, divisor);
}

torch::Tensor fused_conv_transpose_clamp_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    float divisor,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride
) {
    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + stride[0] - kernel_size[0]) / stride[0];
    int output_height = (input_height + stride[1] - kernel_size[1]) / stride[1];
    int output_width = (input_width + stride[2] - kernel_size[2]) / stride[2];

    auto output = torch::empty({batch_size, weight.size(0), output_depth, output_height, output_width}, input.options());

    int num_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    fused_conv_transpose_clamp_divide_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        divisor,
        input_depth,
        input_height,
        input_width,
        kernel_size[0],
        kernel_size[1],
        kernel_size[2],
        stride[0],
        stride[1],
        stride[2],
        output_depth,
        output_height,
        output_width,
        num_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_clamp_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    float divisor,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_clamp_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_transpose_clamp_divide_cuda(
            x,
            self.conv_transpose.weight,
            self.divisor,
            self.conv_transpose.kernel_size,
            self.conv_transpose.stride
        )