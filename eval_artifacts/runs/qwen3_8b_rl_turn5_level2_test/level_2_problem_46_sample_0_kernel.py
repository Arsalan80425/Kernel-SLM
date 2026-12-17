import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused operations kernel
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    float subtract1,
    float subtract2,
    int kernel_size,
    int kernel_size_pool,
    int H_out,
    int W_out,
    int N,
    int C,
    int H_in,
    int W_in,
    int input_stride_n,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int weight_stride_c,
    int weight_stride_h,
    int weight_stride_w,
    int bias_stride_c,
    int output_stride_n,
    int output_stride_c,
    int output_stride_h,
    int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h = remainder / W_out;
    int w = remainder % W_out;

    // Convolution
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int input_h = h + i;
        int input_w = w + i;
        if (input_h >= H_in || input_w >= W_in) continue;
        int input_idx = n * input_stride_n + c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
        sum += input[input_idx];
    }
    float conv_out = sum / kernel_size;

    // Element-wise operations
    conv_out -= subtract1;
    conv_out = tanhf(conv_out);
    conv_out -= subtract2;

    // Average pooling
    float pool_sum = 0.0f;
    for (int i = 0; i < kernel_size_pool; ++i) {
        int pool_h = h + i;
        int pool_w = w + i;
        if (pool_h >= H_out || pool_w >= W_out) continue;
        int output_idx = n * output_stride_n + c * output_stride_c + pool_h * output_stride_h + pool_w * output_stride_w;
        pool_sum += output[output_idx];
    }
    output[idx] = pool_sum / kernel_size_pool;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract1,
    float subtract2,
    int kernel_size,
    int kernel_size_pool
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in - kernel_size) / kernel_size_pool + 1;
    int W_out = (W_in - kernel_size) / kernel_size_pool + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int weight_stride_c = weight.stride(1);
    int weight_stride_h = weight.stride(2);
    int weight_stride_w = weight.stride(3);

    int bias_stride_c = bias.stride(0);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        subtract1,
        subtract2,
        kernel_size,
        kernel_size_pool,
        H_out,
        W_out,
        N,
        C,
        H_in,
        W_in,
        input_stride_n,
        input_stride_c,
        input_stride_h,
        input_stride_w,
        weight_stride_c,
        weight_stride_h,
        weight_stride_w,
        bias_stride_c,
        output_stride_n,
        output_stride_c,
        output_stride_h,
        output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract1, float subtract2, int kernel_size, int kernel_size_pool);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        x = fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract1_value,
            self.subtract2_value,
            self.conv.kernel_size[0],
            self.avgpool.kernel_size[0]
        )
        return x