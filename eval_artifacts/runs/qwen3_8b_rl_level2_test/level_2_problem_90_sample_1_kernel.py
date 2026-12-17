import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for Conv3d + LeakyReLU + Add + Clamp + GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void fused_conv_leakyrelu_add_clamp_gelu_kernel(
    const float* input,
    const float* sum_tensor,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int input_d,
    int input_h,
    int input_w,
    int output_d,
    int output_h,
    int output_w,
    int batch_size
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    if (index >= total_elements) return;

    // Calculate output indices
    int b = index / (out_channels * output_d * output_h * output_w);
    int rem = index % (out_channels * output_d * output_h * output_w);
    int c = rem / (output_d * output_h * output_w);
    rem = rem % (output_d * output_h * output_w);
    int d = rem / (output_h * output_w);
    rem = rem % (output_h * output_w);
    int h = rem / output_w;
    int w = rem % output_w;

    // Calculate input window
    int input_d_start = d * kernel_d;
    int input_h_start = h * kernel_h;
    int input_w_start = w * kernel_w;

    float sum = sum_tensor[c];

    float max_val = -INFINITY;
    float min_val = INFINITY;

    // Compute max and min of input window
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_idx = ((b * in_channels + c) * input_d + input_d_start + kd) * input_h * input_w + 
                               (input_h_start + kh) * input_w + input_w_start + kw;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
                min_val = fminf(min_val, val);
            }
        }
    }

    // Apply LeakyReLU and sum
    float leaky = max_val * 0.2f;
    float sum_val = leaky + sum;

    // Clamp
    float clamped = fmaxf(-1.0f, fminf(1.0f, sum_val));

    // Compute GELU
    float gelu = clamped * 0.5f * (1.0f + tanhf(0.7978845608f * (clamped + 0.044715f * clamped * clamped * clamped)));

    output[index] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor, int in_channels, int out_channels,
                             int kernel_size, int input_d, int input_h, int input_w, int output_d, int output_h, int output_w) {
    auto sum_tensor_reshaped = sum_tensor.reshape({out_channels});
    auto output = torch::empty({input.size(0), out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_leakyrelu_add_clamp_gelu_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        sum_tensor_reshaped.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        kernel_size,
        kernel_size,
        input_d,
        input_h,
        input_w,
        output_d,
        output_h,
        output_w,
        input.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor, int in_channels, int out_channels,
                             int kernel_size, int input_d, int input_h, int input_w, int output_d, int output_h, int output_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        input_d = x.size(2)
        input_h = x.size(3)
        input_w = x.size(4)
        output_d = self.conv.output_size[0]
        output_h = self.conv.output_size[1]
        output_w = self.conv.output_size[2]
        
        return fused_ops.fused_ops_cuda(
            x,
            self.sum_tensor,
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size,
            input_d,
            input_h,
            input_w,
            output_d,
            output_h,
            output_w
        )