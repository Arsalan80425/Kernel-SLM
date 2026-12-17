import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for LayerNorm
source = """
#include <torch/extension.h>

__global__ void layer_norm_kernel(const float* input, float* output, const float* weight, const float* bias, float eps, int C) {
    int N = blockIdx.x;
    int c = threadIdx.x;
    if (c >= C) return;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute sum and sum of squares
    for (int i = 0; i < N; ++i) {
        float val = input[i * C + c];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / N;
    float var = (sum_sq / N) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    // Apply normalization and affine transformation
    for (int i = 0; i < N; ++i) {
        float val = input[i * C + c];
        float normalized = (val - mean) * inv_std;
        output[i * C + c] = normalized * weight[c] + bias[c];
    }
}

torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps) {
    int N = input.size(0);
    int C = input.size(1);

    auto output = torch::empty_like(input);
    int block_size = C;
    dim3 grid(N);
    dim3 block(block_size);

    layer_norm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        eps,
        C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Load the CUDA extension
layer_norm_extension = load_inline(
    name='layer_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return layer_norm_extension.layer_norm_cuda(
            x,
            self.ln.weight,
            self.ln.bias,
            self.ln.eps
        )