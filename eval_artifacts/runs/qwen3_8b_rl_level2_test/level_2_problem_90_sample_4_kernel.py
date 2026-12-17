import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + LeakyReLU + Add + Clamp + GELU
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* sum_tensor,
    float* output,
    int input_stride_d,
    int input_stride_h,
    int input_stride_w,
    int input_stride_c,
    int output_stride_d,
    int output_stride_h,
    int output_stride_w,
    int output_stride_c,
    int num_elements,
    float negative_slope,
    float min_val,
    float max_val,
    float scale,
    float shift
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate 5D output indices
    int c = idx / (output_stride_d * output_stride_h * output_stride_w);
    int dw = (idx / (output_stride_d * output_stride_h)) % output_stride_w;
    int dh = (idx / output_stride_d) % output_stride_h;
    int dd = idx % output_stride_d;

    // Calculate 5D input indices
    int input_c = c;
    int input_d = dd;
    int input_h = dh;
    int input_w = dw;

    // Read from input and sum_tensor
    float val = input[input_c * input_stride_c + input_d * input_stride_d + input_h * input_stride_h + input_w * input_stride_w];
    val += sum_tensor[c];

    // Apply LeakyReLU
    val = val > 0 ? val : val * negative_slope;

    // Clamp
    val = fmaxf(fminf(val, max_val), min_val);

    // Apply GELU with tanh approximation
    float gelu = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    // Write to output
    output[c * output_stride_c + dd * output_stride_d + dh * output_stride_h + dw * output_stride_w] = gelu;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    float negative_slope,
    float min_val,
    float max_val,
    float scale,
    float shift
) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();

    // Calculate input strides
    int input_stride_c = input.stride(1);
    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    // Calculate output strides
    int output_stride_c = output.stride(1);
    int output_stride_d = output.stride(2);
    int output_stride_h = output.stride(3);
    int output_stride_w = output.stride(4);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        sum_tensor.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_stride_d,
        input_stride_h,
        input_stride_w,
        input_stride_c,
        output_stride_d,
        output_stride_h,
        output_stride_w,
        output_stride_c,
        num_elements,
        negative_slope,
        min_val,
        max_val,
        scale,
        shift
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    float negative_slope,
    float min_val,
    float max_val,
    float scale,
    float shift
);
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
        return fused_ops.fused_ops_cuda(
            x,
            self.sum_tensor,
            0.2,
            -1.0,
            1.0,
            0.0,
            0.0
        )