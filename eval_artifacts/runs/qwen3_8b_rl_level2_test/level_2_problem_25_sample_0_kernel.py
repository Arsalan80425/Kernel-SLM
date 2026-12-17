import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused min + tanh operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_min_tanh_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    float min_val = INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = idx + c * H * W * N;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }

    output[idx] = tanhf(tanhf(min_val));
}

torch::Tensor fused_min_tanh_cuda(torch::Tensor input) {
    auto sizes = input.sizes();
    int N = sizes[0];
    int C = sizes[1];
    int H = sizes[2];
    int W = sizes[3];
    torch::Tensor output = torch::empty({N, 1, H, W}, input.options());
    
    int num_elements = N * H * W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_min_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_min_tanh_cuda(x)
        return x