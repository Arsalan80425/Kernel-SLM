import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int B, int H, int S, int D,
    float scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int total_rows = B * H * S;
    if (row >= total_rows) return;

    int b = row / (H * S);
    int remainder = row % (H * S);
    int h = remainder / S;
    int s = remainder % S;

    float max_val = -INFINITY;
    for (int i = 0; i < D; ++i) {
        int idx = (b * H + h) * D * S * S + (s * S + i) * D * S + i * S + s;
        max_val = fmaxf(max_val, atomicMax(&max_val, idx));
    }

    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        int idx = (b * H + h) * D * S * S + (s * S + i) * D * S + i * S + s;
        sum += expf((Q[idx] * K[idx] * scale) - max_val);
    }

    float inv_denominator = 1.0f / sum;
    for (int i = 0; i < D; ++i) {
        int idx = (b * H + h) * D * S * S + (s * S + i) * D * S + i * S + s;
        output[idx] = V[idx] * inv_denominator * expf((Q[idx] * K[idx] * scale) - max_val);
    }
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float scale
) {
    int B = Q.size(0);
    int H = Q.size(1);
    int S = Q.size(2);
    int D = Q.size(3);

    auto output = torch::empty_like(Q);
    int total_rows = B * H * S;
    const int block_size = 256;
    int grid_size = (total_rows + block_size - 1) / block_size;

    scaled_dot_product_attention_kernel<<<grid_size, block_size>>>(
        Q.contiguous().data_ptr<float>(),
        K.contiguous().data_ptr<float>(),
        V.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        B, H, S, D,
        scale
    );

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale);
"""

# Load the CUDA extension
scaled_dot = load_inline(
    name='scaled_dot',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_attention_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot.scaled_dot_product_attention_cuda(Q, K, V, 1.0 / Q.size(-1))