import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused min and softmax CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float* input, float* output, 
                                        int N, int C, int D, int H, int W, int kernel_size) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int w = blockIdx.z;
    int h = threadIdx.x;

    int input_idx = ((n * C + c) * D + h) * W * kernel_size * kernel_size + w;
    float min_val = FLT_MAX;

    // Apply min reduction
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int d = h + i;
            if (d >= D) break;
            input_idx = ((n * C + c) * D + d) * W * kernel_size * kernel_size + w * kernel_size + j;
            min_val = fminf(min_val, input[input_idx]);
        }
    }

    // Apply softmax
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int d = h + i;
            if (d >= D) break;
            input_idx = ((n * C + c) * D + d) * W * kernel_size * kernel_size + w * kernel_size + j;
            sum += expf(input[input_idx] - min_val);
        }
    }

    float inv_sum = 1.0f / sum;
    output[((n * C + c) * H + h) * W + w] = min_val;
    output[((n * C + c) * H + h) * W + w + C * H * W] = logf(sum) + min_val;
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C, H, W, 2}, input.options());
    int total_blocks = N * C * W;
    dim3 grid(total_blocks, 1, 1);
    dim3 block(H);

    fused_min_softmax_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W, kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size);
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
        return fused_ops.fused_min_softmax_cuda(self.conv(x), self.conv.kernel_size[0])