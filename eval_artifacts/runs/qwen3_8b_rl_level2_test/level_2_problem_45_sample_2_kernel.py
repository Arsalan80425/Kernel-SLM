import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, sigmoid, GEMM, and LogSumExp
source = """
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_gemm_logsumexp_kernel(
    const float* input, const float* weight1, const float* bias1,
    const float* weight2, const float* bias2, float* output,
    int M, int K, int N
) {
    int sample = blockIdx.x;
    if (sample >= M) return;

    int tid = threadIdx.x;
    int stride = blockDim.x;
    for (int i = tid; i < N; i += stride) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int idx_input = sample * K + k;
            float val = input[idx_input] * weight1[k * N + i] + bias1[k];
            val = 1.0f / (1.0f + expf(-val));
            sum += val * weight2[k * N + i] + bias2[k];
        }
        output[sample * N + i] = logf(sum);
    }
}

torch::Tensor fused_gemm_sigmoid_gemm_logsumexp_cuda(
    torch::Tensor input, torch::Tensor weight1, torch::Tensor bias1,
    torch::Tensor weight2, torch::Tensor bias2
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight2.size(0);
    torch::Tensor output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    fused_gemm_sigmoid_gemm_logsumexp_kernel<<<M, block_size>>>(
        input.data_ptr<float>(),
        weight1.data_ptr<float>(),
        bias1.data_ptr<float>(),
        weight2.data_ptr<float>(),
        bias2.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_gemm_logsumexp_cuda(
    torch::Tensor input, torch::Tensor weight1, torch::Tensor bias1,
    torch::Tensor weight2, torch::Tensor bias2
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_gemm_logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return fused_ops.fused_gemm_sigmoid_gemm_logsumexp_cuda(
            x, self.linear1.weight, self.linear1.bias,
            self.linear2.weight, self.linear2.bias
        )