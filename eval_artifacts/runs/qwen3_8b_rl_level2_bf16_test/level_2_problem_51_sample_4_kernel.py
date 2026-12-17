import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_ops_kernel(const float* gemm_output, const float* subtract, float* output, int B, int D, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * D * N;
    if (idx >= total_elements) return;

    int b = idx / (D * N);
    int remainder = idx % (D * N);
    int d = remainder / N;
    int n = remainder % N;

    float val = gemm_output[b * D * N + d * N + n] - subtract[d];
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += val;
    }
    float mean = sum / N;
    float log_sum_exp = logf(sum);
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    output[b * D * N + d * N + n] = gelu + val;
}

torch::Tensor fused_ops_cuda(torch::Tensor gemm_output, torch::Tensor subtract) {
    auto output = torch::empty_like(gemm_output);
    int B = gemm_output.size(0);
    int D = gemm_output.size(1);
    int N = gemm_output.size(2);

    int total_elements = B * D * N;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        gemm_output.data_ptr<float>(),
        subtract.data_ptr<float>(),
        output.data_ptr<float>(),
        B,
        D,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor gemm_output, torch::Tensor subtract);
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
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(self.gemm(x), self.subtract)