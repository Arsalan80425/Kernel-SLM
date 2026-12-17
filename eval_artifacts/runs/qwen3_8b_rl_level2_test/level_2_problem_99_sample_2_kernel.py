import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU and Softmax
source = """
#include <torch/extension.h>

__global__ void gelu_softmax_kernel(const float* input, float* output, int M, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M) return;

    float* row = output + tid * K;
    const float* input_row = input + tid * K;

    // Compute GELU
    float x = input_row[tid];
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    float gelu = x * cdf;

    // Compute softmax
    float max_val = -INFINITY;
    for (int i = 0; i < K; ++i) {
        float val = input_row[i] * cdf;
        max_val = fmaxf(max_val, val);
    }

    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        float val = input_row[i] * cdf;
        row[i] = expf(val - max_val);
        sum += expf(val - max_val);
    }

    // Normalize
    for (int i = 0; i < K; ++i) {
        row[i] /= sum;
    }
}

torch::Tensor gelu_softmax_cuda(torch::Tensor input) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    int M = input.size(0);
    int K = input.size(1);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    int num_blocks = (M + block_size - 1) / block_size;
    gelu_softmax_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), M, K);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.gelu_softmax_cuda(self.linear(x))