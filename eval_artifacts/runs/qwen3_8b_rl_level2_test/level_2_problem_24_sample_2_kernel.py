import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused min and softmax
source = """
#include <torch/extension.h>

__global__ void fused_min_softmax_kernel(const float* input, float* output, int C, int H, int W, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * H * W) return;

    int c = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = INFINITY;
    for (int d = 0; d < D; ++d) {
        int input_idx = ((d * H + h) * W + w) * C + c;
        min_val = fminf(min_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        int input_idx = ((d * H + h) * W + w) * C + c;
        sum += expf(input[input_idx] - min_val);
    }

    float inv_sum = 1.0f / sum;
    output[idx] = inv_sum;
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D tensor");
    TORCH_CHECK(dim == 2, "Only dim=2 supported for this example");

    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({C, H, W}, input.options());
    int num_elements = C * H * W;
    int threads_per_block = 256;
    int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

    fused_min_softmax_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C, H, W, D
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim);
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
        return fused_ops.fused_min_softmax_cuda(x, self.dim)