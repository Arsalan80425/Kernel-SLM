import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_ops_kernel(const float* input, const float* gemm_weight, const float* gemm_bias, const float* subtract, int M, int K, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    // Gemm: C = A * B + bias
    float gemm_out = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = idx * K + k;
        float val = input[input_idx];
        gemm_out += val * gemm_weight[k];
    }
    gemm_out += gemm_bias[idx];

    // Subtract
    gemm_out -= subtract[idx];

    // GlobalAvgPool: mean over K (single element)
    float mean_val = gemm_out;

    // LogSumExp: log(sum(exp(mean_val))) but mean_val is same for all K
    float log_sum_exp = logf(expf(mean_val) + 1.0f);

    // GELU
    float gelu = 0.5f * log_sum_exp * (1.0f + tanhf(0.7978845608f * (log_sum_exp + 0.044715f * log_sum_exp * log_sum_exp)));

    // ResidualAdd: gelu + input[idx]
    output[idx] = gelu + input[idx];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor gemm_weight, torch::Tensor gemm_bias, torch::Tensor subtract) {
    int M = input.size(0);
    int K = input.size(1);

    auto output = torch::empty({M, 1, 1}, input.options());
    int total_elements = M;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        gemm_weight.data_ptr<float>(),
        gemm_bias.data_ptr<float>(),
        subtract.data_ptr<float>(),
        M,
        K,
        output.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor gemm_weight, torch::Tensor gemm_bias, torch::Tensor subtract);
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
        return fused_ops.fused_ops_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.subtract
        )