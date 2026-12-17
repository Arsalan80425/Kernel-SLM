import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused scaled dot product attention
source = """
#include <torch/extension.h>

__global__ void fused_sdp_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int batch_size, int num_heads, int sequence_length, int embedding_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * num_heads * sequence_length;
    if (idx >= total_elements) return;

    int b = idx / (num_heads * sequence_length);
    int rem = idx % (num_heads * sequence_length);
    int h = rem / sequence_length;
    int s = rem % sequence_length;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < embedding_dim; i += blockDim.x) {
        float q = Q[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + s * embedding_dim + i];
        float k = K[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + s * embedding_dim + i];
        max_val = fmaxf(max_val, q * k);
    }
    
    float sum = 0.0f;
    for (int i = threadIdx.x; i < embedding_dim; i += blockDim.x) {
        float q = Q[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + s * embedding_dim + i];
        float k = K[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + s * embedding_dim + i];
        sum += expf(q * k - max_val);
    }
    float inv_denominator = rsqrtf(sum);

    sum = 0.0f;
    for (int i = threadIdx.x; i < embedding_dim; i += blockDim.x) {
        float q = Q[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + s * embedding_dim + i];
        float k = K[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + s * embedding_dim + i];
        sum += expf(q * k - max_val) * V[b * num_heads * sequence_length * embedding_dim + h * sequence_length * embedding_dim + i] * inv_denominator;
    }

    output[idx] = sum;
}

torch::Tensor fused_sdp_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    int batch_size = Q.size(0);
    int num_heads = Q.size(1);
    int sequence_length = Q.size(2);
    int embedding_dim = Q.size(3);

    auto output = torch::empty({batch_size, num_heads, sequence_length, embedding_dim}, Q.options());
    int total_elements = batch_size * num_heads * sequence_length;
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_sdp_kernel<<<grid_size, block_size>>>(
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
torch::Tensor fused_sdp_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V);
"""

# Load the CUDA extension
fused_sdp = load_inline(
    name='fused_sdp',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_sdp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):
        return fused_sdp.fused_sdp_cuda(Q, K, V)