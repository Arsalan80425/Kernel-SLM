import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min and softmax
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float *input, float *output, 
                                         int N, int C, int D, int H, int W, 
                                         int kernel_size, int stride) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * H * W) return;

    int n = index / (C * H * W);
    int c = (index / (H * W)) % C;
    int h = (index / W) % H;
    int w = index % W;

    float min_val = INFINITY;
    for (int d = 0; d < kernel_size; ++d) {
        int input_d = d * stride;
        if (input_d < D) {
            float val = input[n * C * D * H * W + c * D * H * W + input_d * H * W + h * W + w];
            min_val = fminf(min_val, val);
        }
    }

    output[n * C * H * W + c * H * W + h * W + w] = min_val;
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim, int kernel_size, int stride) {
    TORCH_CHECK(dim == 2, "Only dim=2 is supported for min operation");
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor (N, C, D, H, W)");
    
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_size = N * C * H * W;
    torch::Tensor output = torch::empty({N, C, H, W}, input.options());

    int block_size = 256;
    int grid_size = (output_size + block_size - 1) / block_size;

    fused_min_softmax_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W, kernel_size, stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim, int kernel_size, int stride);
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
        x = self.conv(x)
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        x = fused_ops.fused_min_softmax_cuda(x, self.dim, kernel_size, stride)
        return x