import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose + softmax + bias + scale + sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_kernel(const float* input, const float* bias, float scaling_factor, float* output,
                            int N, int C, int H, int W, int stride_n, int stride_c, int stride_h, int stride_w,
                            int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
                            int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    // Calculate spatial indices
    int n = idx / (H * W);
    int remaining = idx % (H * W);
    int h = remaining / W;
    int w = remaining % W;

    // Calculate input indices
    int input_n = n;
    int input_h = h;
    int input_w = w;
    int input_c = C;

    // Load input values
    float val = __ldg(&input[input_n * input_stride_n + input_c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w]);

    // Compute softmax and accumulate sum
    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int c_idx = input_n * input_stride_n + c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
        sum += expf(__ldg(&input[c_idx]));
    }
    float max_val = logf(sum);

    // Compute softmax and apply operations
    float result = (expf(val - max_val) + __ldg(&bias[c]) * scaling_factor) * scaling_factor;
    result = 1.0f / (1.0f + expf(-result));

    // Write to output
    int output_n = n;
    int output_c = C;
    int output_h = h;
    int output_w = w;

    int output_idx = output_n * output_stride_n + output_c * output_stride_c + output_h * output_stride_h + output_w * output_stride_w;
    output[output_idx] = result;
}

torch::Tensor fused_op(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding, int output_padding) {
    // Calculate output dimensions
    int input_n = input.size(0);
    int input_c = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h + 2 * padding - output_padding) / stride + 1;
    int output_w = (input_w + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({input_n, input_c, output_h, output_w}, input.options());

    int total_elements = input_n * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        input_n, input_c, output_h, output_w,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding, int output_padding);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_op(
            x,
            self.bias,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )