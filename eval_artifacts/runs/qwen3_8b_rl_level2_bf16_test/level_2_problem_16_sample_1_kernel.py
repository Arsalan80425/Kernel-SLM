import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for ConvTranspose + Mish + Add + Hardtanh + Scale
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void conv_mish_add_hardtanh_scale_kernel(
    const float* input,
    const float* conv_output,
    float add_value,
    float scale,
    float* output,
    int input_stride_n,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int conv_output_stride_n,
    int conv_output_stride_c,
    int conv_output_stride_h,
    int conv_output_stride_w,
    int output_stride_n,
    int output_stride_c,
    int output_stride_h,
    int output_stride_w,
    int N,
    int C,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Compute output indices
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Get conv output value
    float val = conv_output[n * conv_output_stride_n + c * conv_output_stride_c + h * conv_output_stride_h + w * conv_output_stride_w];

    // Apply Mish activation
    float softplus = logf(1.0f + expf(val));
    float mish = val * tanhf(softplus);

    // Apply add and scale
    float scaled = (mish + add_value) * scale;

    // Apply Hardtanh
    scaled = fmaxf(-1.0f, fminf(scaled, 1.0f));

    // Write to output
    output[n * output_stride_n + c * output_stride_c + h * output_stride_h + w * output_stride_w] = scaled;
}

torch::Tensor conv_mish_add_hardtanh_scale_cuda(
    torch::Tensor input,
    torch::Tensor conv_output,
    float add_value,
    float scale
) {
    auto output = torch::empty_like(conv_output);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Get strides
    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int conv_output_stride_n = conv_output.stride(0);
    int conv_output_stride_c = conv_output.stride(1);
    int conv_output_stride_h = conv_output.stride(2);
    int conv_output_stride_w = conv_output.stride(3);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    int total_elements = N * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Launch kernel
    conv_mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        conv_output.data_ptr<float>(),
        add_value,
        scale,
        output.data_ptr<float>(),
        input_stride_n, input_stride_c, input_stride_h, input_stride_w,
        conv_output_stride_n, conv_output_stride_c, conv_output_stride_h, conv_output_stride_w,
        output_stride_n, output_stride_c, output_stride_h, output_stride_w,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_mish_add_hardtanh_scale_cuda(
    torch::Tensor input,
    torch::Tensor conv_output,
    float add_value,
    float scale
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_mish_add_hardtanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        # Get parameters from submodules
        in_channels = self.conv_transpose.in_channels
        out_channels = self.conv_transpose.out_channels
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding

        # Compute conv transpose output
        conv_output = self.conv_transpose(x)

        # Run fused operations
        return fused_ops.conv_mish_add_hardtanh_scale_cuda(
            x, conv_output, self.add_value, self.scale
        )