import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused conv transpose + add + min + gelu + multiply
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_add_min_gelu_mul_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int output_h, int output_w, int input_c, int output_c,
    float add_val, float min_val, float mul_val,
    int input_n, int input_h, int input_w, int input_c
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_n * output_c * output_h * output_w) return;

    int n = idx / (output_c * output_h * output_w);
    int remainder = idx % (output_c * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int h = remainder / output_w;
    int w = remainder % output_w;

    float sum = 0.0f;
    for (int i = -kernel_h/2; i <= kernel_h/2; ++i) {
        for (int j = -kernel_w/2; j <= kernel_w/2; ++j) {
            int input_h_ = h * stride_h + i;
            int input_w_ = w * stride_w + j;
            if (input_h_ >= 0 && input_h_ < input_h && input_w_ >= 0 && input_w_ < input_w) {
                int input_idx = n * input_stride_n + c * input_stride_c + input_h_ * input_stride_h + input_w_;
                sum += input[input_idx] * weight[(i + kernel_h/2) * kernel_w + (j + kernel_w/2)];
            }
        }
    }
    sum += bias[c];
    sum += add_val;
    sum = fminf(sum, min_val);
    sum = 0.5f * (sum + tanhf(0.7978845608f * (sum + 0.044715f * sum * sum * sum)));
    output[idx] = sum * mul_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, float add_val, float min_val, float mul_val) {
    int input_n = input.size(0);
    int input_c = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_c = weight.size(0);
    int output_h = input_h * stride_h + kernel_h - 1;
    int output_w = input_w * stride_w + kernel_w - 1;

    torch::Tensor output = torch::empty({input_n, output_c, output_h, output_w}, input.options());
    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);
    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_add_min_gelu_mul_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_h, output_stride_w,
        kernel_h, kernel_w, stride_h, stride_w,
        output_h, output_w, input_c, output_c,
        add_val, min_val, mul_val,
        input_n, input_h, input_w, input_c
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, float add_val, float min_val, float mul_val);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_h, stride_w = self.conv_transpose.stride
        return fused_ops.fused_ops_cuda(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias, 
            kernel_h, 
            kernel_w, 
            stride_h, 
            stride_w, 
            self.add_value, 
            0.0, 
            self.multiply_value
        )