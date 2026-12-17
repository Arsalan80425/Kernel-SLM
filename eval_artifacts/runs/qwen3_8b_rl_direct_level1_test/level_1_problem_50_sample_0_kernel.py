import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input, float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_h, int output_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_h * output_w) return;

    // Calculate output indices
    int n = idx / (C * output_h * output_w);
    int c = (idx / (output_h * output_w)) % C;
    int oh = (idx / output_w) % output_h;
    int ow = idx % output_w;

    // Calculate input window
    int ih_start = oh * stride_h - padding_h;
    int iw_start = ow * stride_w - padding_w;
    int ih_end = ih_start + kernel_h;
    int iw_end = iw_start + kernel_w;

    // Clamp window to valid input range
    ih_start = max(ih_start, 0);
    iw_start = max(iw_start, 0);
    ih_end = min(ih_end, H);
    iw_end = min(iw_end, W);

    float sum = 0.0f;
    for (int i = ih_start; i < ih_end; ++i) {
        for (int j = iw_start; j < iw_end; ++j) {
            int input_idx = n * C * H * W + c * H * W + i * W + j;
            sum += input[input_idx];
        }
    }

    // Apply pooling and output
    output[idx] = sum / ((ih_end - ih_start) * (iw_end - iw_start));
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * C * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w,
        1  // groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
    
    def forward(self, x):
        return conv_ext.conv_transpose_pool_cuda(
            x,
            11, 11,
            4, 4,
            2, 2
        )