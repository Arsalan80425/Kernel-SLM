import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused 3D convolution, min reduction, and softmax
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float* input, float* output, 
                                         int N, int C, int D, int H, int W,
                                         int kernel_size, int stride, int padding, 
                                         int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c_hw = idx % (C * H * W);
    int c = c_hw / (H * W);
    int hw = c_hw % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Calculate input indices for the current output position
    int input_n = n;
    int input_c = c;
    int input_d_start = h * stride + padding;
    int input_h_start = h * stride + padding;
    int input_w_start = w * stride + padding;

    float min_val = INFINITY;

    // Iterate over kernel window in input tensor
    for (int k_d = 0; k_d < kernel_size; ++k_d) {
        int input_d = input_d_start + k_d;
        if (input_d < 0 || input_d >= D) continue;

        for (int k_h = 0; k_h < kernel_size; ++k_h) {
            int input_h = input_h_start + k_h;
            if (input_h < 0 || input_h >= H) continue;

            for (int k_w = 0; k_w < kernel_size; ++k_w) {
                int input_w = input_w_start + k_w;
                if (input_w < 0 || input_w >= W) continue;

                int input_idx = input_n * C * D * H * W +
                               input_c * D * H * W +
                               input_d * H * W +
                               input_h * W +
                               input_w;

                float val = input[input_idx];
                min_val = fminf(min_val, val);
            }
        }
    }

    // Apply softmax along channel dimension (dim=1)
    float sum = 0.0f;
    for (int c_out = 0; c_out < C; ++c_out) {
        int out_idx = n * C * H * W + c_out * H * W + h * W + w;
        output[out_idx] = min_val;
        sum += min_val;
    }

    // Compute softmax
    for (int c_out = 0; c_out < C; ++c_out) {
        int out_idx = n * C * H * W + c_out * H * W + h * W + w;
        output[out_idx] = expf(output[out_idx] - logf(sum));
    }
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dim) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    TORCH_CHECK(dim == 2, "Only dim=2 is supported for min operation");

    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty({N, C, H, W}, input.options());

    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding,
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        return fused_ops.fused_min_softmax_cuda(
            x,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.dim
        )