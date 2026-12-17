import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused scaled dot product attention
source = """
#include <torch/extension.h>

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int batch_size, int num_heads, int sequence_length, int embedding_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = batch_size * num_heads * sequence_length * sequence_length;
    if (idx >= total_threads) return;

    int b = idx / (num_heads * sequence_length * sequence_length);
    int remainder = idx % (num_heads * sequence_length * sequence_length);
    int h = remainder / (sequence_length * sequence_length);
    remainder %= (sequence_length * sequence_length);
    int i = remainder / sequence_length;
    int j = remainder % sequence_length;

    // Compute Q*K^T
    float sum_qk = 0.0f;
    for (int k = 0; k < embedding_dim; ++k) {
        sum_qk += Q[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + i * embedding_dim + k] *
                  K[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + j * embedding_dim + k];
    }
    float qk = sum_qk / sqrtf(embedding_dim);

    // Compute max_qk for softmax
    float max_qk = -INFINITY;
    for (int j = 0; j < sequence_length; ++j) {
        float sum = 0.0f;
        for (int k = 0; k < embedding_dim; ++k) {
            sum += Q[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + i * embedding_dim + k] *
                   K[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + j * embedding_dim + k];
        }
        max_qk = fmaxf(max_qk, sum / sqrtf(embedding_dim));
    }

    // Compute softmax denominator
    float sum_exp = 0.0f;
    for (int j = 0; j < sequence_length; ++j) {
        float sum = 0.0f;
        for (int k = 0; k < embedding_dim; ++k) {
            sum += Q[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + i * embedding_dim + k] *
                   K[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + j * embedding_dim + k];
        }
        sum_exp += expf((sum / sqrtf(embedding_dim)) - max_qk);
    }

    // Compute output
    float attn = expf((qk - max_qk) / sum_exp);
    output[idx] = attn * V[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + j * embedding_dim];
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V
) {
    int batch_size = Q.size(0);
    int num_heads = Q.size(1);
    int sequence_length = Q.size(2);
    int embedding_dim = Q.size(3);

    auto output = torch::empty({batch_size, num_heads, sequence_length, embedding_dim}, Q.options());

    int total_threads = batch_size * num_heads * sequence_length * sequence_length;
    const int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    scaled_dot_product_attention_kernel<<<grid_size, block_size>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, num_heads, sequence_length, embedding_dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V);
"""

# Load the CUDA extension
scaled_dot_product_attention = load_inline(
    name='scaled_dot_product_attention',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_attention_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot_product_attention.scaled_dot_product_attention_cuda(Q, K, V)