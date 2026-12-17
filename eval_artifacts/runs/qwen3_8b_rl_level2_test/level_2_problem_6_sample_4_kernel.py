import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax and max pooling
source = """
#include <torch/extension.h>

__global__ void fused_softmax_maxpool_kernel(const float* input, float* output, int B, int C, int D, int H, int W, int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * D * H * W;
    if (idx >= total_elements) return;

    // Calculate output indices
    int c = idx % C;
    int spatial_idx = idx / C;
    int b = spatial_idx / (D * H * W);
    int dhw = spatial_idx % (D * H * W);
    int d = dhw / (H * W);
    int hw = dhw % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Apply softmax
    float max_val = -INFINITY;
    for (int i = -padding; i <= kernel_size - 1 - padding; ++i) {
        for (int j = -padding; j <= kernel_size - 1 - padding; ++j) {
            int input_d = d + i;
            int input_h = h + j;
            int input_w = w + j;
            if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                float val = input[b * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w];
                max_val = fmaxf(max_val, val);
            }
        }
    }
    float sum = 0.0f;
    for (int i = -padding; i <= kernel_size - 1 - padding; ++i) {
        for (int j = -padding; j <= kernel_size - 1 - padding; ++j) {
            int input_d = d + i;
            int input_h = h + j;
            int input_w = w + j;
            if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                float val = input[b * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w];
                sum += expf(val - max_val);
            }
        }
    }
    float softmax_val = sum > 0 ? logf(sum) + max_val : 0.0f;

    // Apply max pooling
    float max_pool_val = -INFINITY;
    for (int i = -padding; i <= kernel_size - 1 - padding; ++i) {
        for (int j = -padding; j <= kernel_size - 1 - padding; ++j) {
            int input_d = d + i;
            int input_h = h + j;
            int input_w = w + j;
            if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                float val = input[b * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w];
                max_pool_val = fmaxf(max_pool_val, val);
            }
        }
    }
    output[idx] = max_pool_val;
}

torch::Tensor fused_softmax_maxpool_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    auto sizes = input.sizes();
    int B = sizes[0];
    int C = sizes[1];
    int D = sizes[2];
    int H = sizes[3];
    int W = sizes[4];
    int output_size = B * C * (D + 2*padding - kernel_size)/stride + 1 * (H + 2*padding - kernel_size)/stride + 1 * (W + 2*padding - kernel_size)/stride + 1;
    torch::Tensor output = torch::empty({B, C, output_size}, input.options());

    int total_elements = B * C * output_size;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_softmax_maxpool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, D, H, W,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_maxpool_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        x = fused_ops.fused_softmax_maxpool_cuda(x, 3, 2, 1)
        return x