import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for fused min and softmax
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float* input, float* output, 
                                        int N, int C, int D, int H, int W,
                                        int kernel_size, int stride, int padding,
                                        int dilation, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Calculate input indices for the current output element
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Compute the start position in input tensor
    int start_d = h * stride + padding;
    int end_d = start_d + kernel_size * dilation;
    float min_val = INFINITY;

    // Find min along the specified dimension
    for (int d = start_d; d < end_d; d += stride) {
        int input_d = d / stride;
        if (input_d >= D) break;
        int input_idx = n * C * D * H * W + c * D * H * W + input_d * H * W + h * W + w;
        min_val = fminf(min_val, input[input_idx]);
    }

    // Apply softmax along channel dimension (dim=1)
    float sum = 0.0f;
    for (int c2 = 0; c2 < C; ++c2) {
        int input_idx = n * C * D * H * W + c2 * D * H * W + h * W + w;
        sum += expf(input[input_idx] - min_val);
    }

    float inv_sum = 1.0f / sum;
    output[idx] = inv_sum * expf(input[idx] - min_val);
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim, 
                                    int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(dim == 2, "Only dim=2 is supported");
    
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Calculate output dimensions
    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding, dilation, dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim, 
                                    int kernel_size, int stride, int padding, int dilation);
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
            self.dim, 
            self.conv.kernel_size[0], 
            self.conv.stride[0], 
            self.conv.padding[0], 
            self.conv.dilation[0]
        )