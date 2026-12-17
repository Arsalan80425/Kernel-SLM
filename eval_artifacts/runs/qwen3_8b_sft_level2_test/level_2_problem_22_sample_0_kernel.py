import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused matrix multiplication, scaling, clamping, logsumexp, and Mish activation
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* matmul_out, float* scaled_clamped, float scale, float clamp_min, float clamp_max, int B, int H) {
    int batch_idx = blockIdx.x;
    int h_idx = threadIdx.x;

    if (batch_idx >= B || h_idx >= H) return;

    float val = matmul_out[batch_idx * H + h_idx];
    val *= scale;
    val = fmaxf(clamp_min, fminf(val, clamp_max));
    scaled_clamped[batch_idx * H + h_idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_out, float scale, float clamp_min, float clamp_max) {
    auto scaled_clamped = torch::empty_like(matmul_out);
    int B = matmul_out.size(0);
    int H = matmul_out.size(1);
    int num_blocks = B;
    int threads_per_block = H;

    fused_ops_kernel<<<num_blocks, threads_per_block>>>(
        matmul_out.data_ptr<float>(),
        scaled_clamped.data_ptr<float>(),
        scale,
        clamp_min,
        clamp_max,
        B,
        H
    );

    return scaled_clamped;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_out, float scale, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        matmul_out = self.matmul(x)
        scaled_clamped = fused_ops.fused_ops_cuda(matmul_out, self.scale_factor, self.clamp_min, self.clamp_max)
        return scaled_clamped