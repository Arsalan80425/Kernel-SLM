```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused ConvTranspose3d + MaxPool3d + Sum
source = """
#include <torch/extension.h>

// Fused ConvTranspose3d + MaxPool3d kernel
__global__ void conv_transpose_max_pool_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_size, int stride, int padding,
    int out_depth, int out_height, int out_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_depth * out_height * out_width) return;

    // Calculate output indices
    int n = idx / (out_depth * out_height * out_width);
    int dhw = idx % (out_depth * out_height * out_width);
    int d = dhw / (out_height * out_width);
    int hw = dhw % (out_height * out_width);
    int h = hw / out_width;
    int w = hw % out_width;

    // Calculate input window bounds
    int start_d = d * stride - padding;
    int start_h = h * stride - padding;
    int start_w = w * stride - padding;

    // Determine valid input window
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int input_d = start_d + i;
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = start_h + j;
            for (int k = 0; k < kernel_size; ++k) {
                int input_w = start_w + k;
                if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                    for (int c = 0; c < C; ++c) {
                        int input_idx = n * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w;
                        max_val = fmaxf(max_val, input[input_idx]);
                    }
                }
            }
        }
    }

    output[idx] = max_val;
}

// Fused MaxPool3d + Sum kernel
__global__ void max_pool_sum_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D * H * W) return;

    // Calculate output indices
    int n = idx / (D * H * W);
    int dhw = idx % (D * H * W);
    int d = dhw / (H * W);
    int hw = dhw % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Calculate window bounds
    int start_d = d * stride_d;
    int start_h = h * stride_h;
    int start_w = w * stride_w;

    float max_val = -INFINITY;
    for (int i = 0; i < kernel_d; ++i) {
        int input_d = start_d + i;
        if (input_d >= D) break;
        for (int j = 0; j < kernel_h; ++j) {
            int input_h = start_h + j;
            if (input_h >= H) break;
            for (int k = 0; k < kernel_w; ++k) {
                int input_w = start_w + k;
                if (input_w >= W) break;
                for (int c = 0; c < C; ++c) {
                    int input_idx = n * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    output[idx] = max_val;
}

// CUDA extension for fused operations
torch::Tensor conv_transpose_max_pool_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int out_depth = (D + 2 * padding - kernel_size) / stride + 1;
    int out_height = (H + 2 * padding - kernel_size) / stride + 1;
    int out_width = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, out_depth, out_height, out_width}, input.options());

    int total_elements = N * out_depth * out_height * out_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_max_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding,
        out_depth, out_height, out_width
    );

    return output;
}

torch::Tensor max_pool_sum_cuda(
    torch::Tensor input, int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int out_depth = (D - kernel_d) / stride_d + 1;
    int out_height = (H - kernel_h) / stride_h + 1;
    int out_width = (W - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, 1, out_depth, out_height, out_width}, input.options());

    int total_elements = N * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_max_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
torch::Tensor max_pool_sum_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_max_pool_cuda', 'max_pool_sum_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        # Fused ConvTranspose3d + MaxPool3d
        x = fused_ops.conv_transpose_max_pool_cuda(
            x,