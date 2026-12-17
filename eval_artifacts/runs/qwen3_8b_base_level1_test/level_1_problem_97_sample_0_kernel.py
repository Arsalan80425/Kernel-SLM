import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for scaled dot product attention
@triton.jit
def scaled_dot_product_attention_kernel(
    Q, K, V, out,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_km, stride_kk,
    stride_vb, stride_vh, stride_vm, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    num_heads, seq_len, head_dim,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the position in the batch
    batch_idx = tl.program_id(0)
    # Compute the position in the head
    head_idx = tl.program_id(1)
    # Compute the position in the sequence
    seq_idx = tl.program_id(2)

    # Compute the offset for Q, K, V, and out
    q_offset = batch_idx * stride_qb + head_idx * stride_qh + seq_idx * stride_qm
    k_offset = batch_idx * stride_kb + head_idx * stride_kh + seq_idx * stride_km
    v_offset = batch_idx * stride_vb + head_idx * stride_vh + seq_idx * stride_vm
    o_offset = batch_idx * stride_ob + head_idx * stride_oh + seq_idx * stride_om

    # Load Q, K, V
    q = tl.load(Q + q_offset, mask=tl.arange(0, BLOCK_SIZE) < head_dim, other=0.0)
    k = tl.load(K + k_offset, mask=tl.arange(0, BLOCK_SIZE) < head_dim, other=0.0)
    v = tl.load(V + v_offset, mask=tl.arange(0, BLOCK_SIZE) < head_dim, other=0.0)

    # Compute attention scores
    scores = tl.dot(q, k, allow_tf32=True)
    scores = scores / tl.sqrt(tl.float32(head_dim))

    # Apply softmax
    softmax_scores = tl.softmax(scores, axis=1)

    # Compute output
    out = tl.dot(softmax_scores, v)
    tl.store(out + o_offset, out)

# Triton kernel launcher
def scaled_dot_product_attention(Q, K, V):
    # Get shapes
    batch_size, num_heads, seq_len, head_dim = Q.shape
    # Compute grid dimensions
    grid = (batch_size, num_heads, seq_len)
    # Allocate output
    out = torch.empty_like(Q)
    # Launch kernel
    scaled_dot_product_attention_kernel[grid](
        Q, K, V, out,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        num_heads, seq_len, head_dim,
        BLOCK_SIZE=64,
        dtype=Q.dtype
    )
    return out

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        # Ensure inputs are on the correct device and dtype
        Q = Q.to(device='cuda', dtype=torch.float16)
        K = K.to(device='cuda', dtype=torch.float16)
        V = V.to(device='cuda', dtype=torch.float16)
        # Compute scaled dot product attention
        return scaled_dot_product_attention(Q, K, V)