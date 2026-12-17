import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, const float* subtract, float* output, 
                                 int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    // GEMM: C = A^T * B + bias
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = weight[k * M + idx];
        float b = input[k];
        sum += a * b;
    }
    sum += bias[idx];

    // Subtract
    sum -= subtract[idx];

    // GlobalAvgPool: mean across K
    float mean = sum / K;

    // LogSumExp
    float max_val = mean;
    for (int k = 0; k < K; ++k) {
        float val = (weight[k * M + idx] * input[k] + bias[idx] - subtract[idx]) / K;
        max_val = fmaxf(max_val, val);
    }
    float log_sum_exp = max_val + logf(sum_expf(1.0f, max_val, K));

    // GELU
    float gelu = 0.5f * log_sum_exp * (1.0f + tanhf(0.7978845608f * (log_sum_exp + 0.044715f * log_sum_exp * log_sum_exp)));

    // ResidualAdd
    output[idx] = gelu + input[idx];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor subtract) {
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty({M, 1, 1}, input.options());
    
    const int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor subtract);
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
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.gemm.weight, self.gemm.bias, self.subtract)