import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, avgpool, GELU, scaling, and max
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

__global__ void fused_kernel(const float *input, float *output, int B, int N, int M, int K, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * K) return;

    int b = idx / K;
    int k = idx % K;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        int input_idx = b * K * N + k * N + i;
        sum += input[input_idx];
    }
    float avg = sum / N;

    float gelu = 0.5f * avg * (1.0f + tanhf(0.7978845608f * (avg + 0.044715f * avg * avg * avg)));

    float scaled = gelu * scale;
    float max_val = -INFINITY;
    for (int i = 0; i < M; ++i) {
        int input_idx = b * K * M + k * M + i;
        max_val = fmaxf(max_val, scaled * input[input_idx]);
    }

    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int N, int K, float scale) {
    auto input_contig = input.contiguous();
    auto output = torch::empty({input_contig.size(0), K}, input_contig.options());

    int B = input_contig.size(0);
    int M = input_contig.size(1);

    const int block_size = 256;
    int num_blocks = (B * K + block_size - 1) / block_size;

    fused_kernel<<<num_blocks, block_size>>>(
        input_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        B,
        N,
        M,
        K,
        scale
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int N, int K, float scale);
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
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        N = self.avg_pool.kernel_size[0]
        K = x.size(1)
        return fused_ops.fused_ops_cuda(x, N, K, self.scale_factor)