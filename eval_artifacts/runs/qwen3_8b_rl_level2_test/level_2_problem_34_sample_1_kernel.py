import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAMathCompat.h>

__global__ void fused_gelu_scale_kernel(const float* input, float* output, float scaling_factor, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = gelu * scaling_factor;
    }
}

torch::Tensor fused_gelu_scale_cuda(torch::Tensor input, float scaling_factor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_gelu_scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scaling_factor, num_elements);
    return output;
}

torch::Tensor fused_conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding_d - stride_d) / stride_d;
    int output_height = (input_height + 2 * padding_h - stride_h) / stride_h;
    int output_width = (input_width + 2 * padding_w - stride_w) / stride_w;

    auto output = torch::empty({batch_size, weight.size(0), output_depth, output_height, output_width}, input.options());

    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight_ptr,
        bias_ptr,
        output.data_ptr<float>(),
        in_channels,
        output.size(2),
        output.size(3),
        output.size(4),
        weight.size(2),
        weight.size(3),
        weight.size(4),
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_scale_cuda(torch::Tensor input, float scaling_factor);
torch::Tensor fused_conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_scale_cuda', 'fused_conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = fused_ops.fused_conv_transpose3d_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.tensor([], dtype=x.dtype),
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.stride[2],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.padding[2]
        )
        x = fused_ops.fused_gelu_scale_cuda(x, self.scaling_factor)
        return x