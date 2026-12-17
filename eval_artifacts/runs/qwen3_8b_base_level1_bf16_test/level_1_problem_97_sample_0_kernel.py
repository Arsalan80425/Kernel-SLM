import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for scaled dot product attention
triton_kernel_code = """
import triton
import triton.language as tl

@triton.jit
def scaled_dot_product_attention(Q, K, V, sm_scale, out, stride_q, stride_k, stride_v, stride_out, num_heads, seq_len, head_dim, BLOCK_SIZE: tl.constexpr):
    # Compute the position in the batch
    batch_idx = tl.program_id(0)
    # Compute the position in the head
    head_idx = tl.program_id(1)
    # Compute the position in the sequence
    seq_idx = tl.program_id(2)
    # Compute the position in the block
    block_idx = tl.program_id(3)
    # Compute the offset in the Q tensor
    q_offset = batch_idx * stride_q + head_idx * stride_q + seq_idx * stride_q + block_idx * BLOCK_SIZE
    # Compute the offset in the K tensor
    k_offset = batch_idx * stride_k + head_idx * stride_k + seq_idx * stride_k + block_idx * BLOCK_SIZE
    # Compute the offset in the V tensor
    v_offset = batch_idx * stride_v + head_idx * stride_v + seq_idx * stride_v + block_idx * BLOCK_SIZE
    # Compute the offset in the out tensor
    out_offset = batch_idx * stride_out + head_idx * stride_out + seq_idx * stride_out + block_idx * BLOCK_SIZE

    # Load Q, K, V
    q = tl.load(Q + q_offset, mask=block_idx * BLOCK_SIZE < head_dim, other=0.0)
    k = tl.load(K + k_offset, mask=block_idx * BLOCK_SIZE < head_dim, other=0.0)
    v = tl.load(V + v_offset, mask=block_idx * BLOCK_SIZE < head_dim, other=0.0)

    # Compute Q*K^T
    qk = tl.dot(q, k)
    # Scale
    qk = qk * sm_scale
    # Softmax
    softmax_qk = tl.softmax(qk, axis=-1)
    # Multiply with V
    out = tl.dot(softmax_qk, v)
    # Store result
    tl.store(out + out_offset, out)

# Triton kernel launcher
@triton.jit
def scaled_dot_product_attention_launcher(Q, K, V, sm_scale, out, stride_q, stride_k, stride_v, stride_out, num_heads, seq_len, head_dim, BLOCK_SIZE: tl.constexpr):
    # Compute the grid dimensions
    grid = (num_heads, seq_len, seq_len, seq_len // BLOCK_SIZE + 1)
    scaled_dot_product_attention[grid](Q, K, V, sm_scale, out, stride_q, stride_k, stride_v, stride_out, num_heads, seq_len, head_dim, BLOCK_SIZE)

# CUDA C++ kernel for scaled dot product attention
cpp_kernel_code = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void scaled_dot_product_attention_kernel(
    const half* Q, const half* K, const half* V,
    float sm_scale,
    half* out,
    int64_t stride_q, int64_t stride_k, int64_t stride_v, int64_t stride_out,
    int num_heads, int seq_len, int head_dim)
{
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int seq_idx = blockIdx.x;
    int block_idx = threadIdx.z;

    int q_offset = batch_idx * stride_q + head_idx * stride_q + seq_idx * stride_q + block_idx * 16;
    int k_offset = batch_idx * stride_k + head_idx * stride_k + seq_idx * stride_k + block_idx * 16;
    int v_offset = batch_idx * stride_v + head_idx * stride_v + seq_idx * stride_v + block_idx * 16;
    int out_offset = batch_idx * stride_out + head_idx * stride_out + seq_idx * stride_out + block_idx * 16;

    __shared__ half s_q[16], s_k[16], s_v[16];
    half q[16], k[16], v[16];
    float qk[16], softmax_qk[16], out[16];

    for (int i = 0; i < 16; ++i) {
        q[i] = Q[q_offset + i];
        k[i] = K[k_offset + i];
        v[i] = V[v_offset + i];
    }

    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            qk[i] += q[i] * k[j];
        }
    }

    for (int i = 0; i < 16; ++i) {
        softmax_qk[i] = expf(qk[i] * sm_scale);
    }

    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            out[i] += softmax_qk[i] * v[j];
        }
    }

    for (int i = 0; i < 16; ++i) {
        out[out_offset + i] = out[i];
    }
}
"""

# Load inline CUDA C++ kernel
cpp_extension = load_inline(
    name="scaled_dot_product_attention",
    cpp_sources=[cpp_kernel_code],
    cuda_sources=[],
    functions=["scaled_dot_product_attention_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.BLOCK_SIZE = 16
        self.sm_scale = 1.0 / (self.BLOCK_SIZE ** 0.5)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        batch_size, num_heads, seq_len, head_dim = Q.shape
        out = torch.empty_like(Q)
        # Launch Triton kernel
        grid = (num_heads, seq_len, seq_len, seq_len // self.BLOCK_SIZE + 1)
        scaled_dot_product_attention_launcher[grid](Q, K, V, self.sm_scale, out, Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3), num_heads, seq_len, head_dim, self.BLOCK_SIZE)
        # Launch CUDA C++ kernel
        # cpp_extension.scaled_dot_product_attention_kernel(
        #     Q, K, V, self.sm_scale, out,
        #     Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        #     batch_size, seq_len, head_dim
        # )
        return out