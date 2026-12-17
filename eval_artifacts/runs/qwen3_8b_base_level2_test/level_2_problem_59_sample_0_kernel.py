import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with Swish activation
@triton.jit
def matmul_swish_kernel(
    A, B, C,  # Input and output matrices
    M, N, K,  # Matrix dimensions
    stride_am, stride_ak,  # Strides for A
    stride_bk, stride_bn,  # Strides for B
    stride_cm, stride_cn,  # Strides for C
    scaling_factor,  # Scaling factor
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the matrix
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, BLOCK_SIZE)
    num_block_n = tl.cdiv(N, BLOCK_SIZE)
    num_block_k = tl.cdiv(K, BLOCK_SIZE)

    # Compute the block index
    block_m = pid // (num_block_n * num_block_k)
    block_n = (pid // num_block_k) % num_block_n
    block_k = pid % num_block_k

    # Compute the offset for the current block
    offs_m = block_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = block_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_k = block_k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Load A and B
    a = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak, mask=offs_k[None, :] < K)
    b = tl.load(B + offs_k[None, :] * stride_bk + offs_n[:, None] * stride_bn, mask=offs_k[None, :] < K)

    # Compute the matrix multiplication
    c = tl.dot(a, b)

    # Apply Swish activation
    c = c * tl.sigmoid(c)

    # Apply scaling factor
    c = c * scaling_factor

    # Store the result
    tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c, mask=offs_m[:, None] < M)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Ensure input is contiguous and of correct type
        x = x.contiguous()
        batch_size = x.size(0)
        in_features = self.in_features
        out_features = self.out_features

        # Allocate output tensor
        output = torch.empty((batch_size, out_features), device=x.device, dtype=x.dtype)

        # Launch Triton kernel
        grid = (triton.cdiv(in_features, 128), triton.cdiv(out_features, 128), triton.cdiv(in_features, 128))
        matmul_swish_kernel[grid](
            x, x, output,
            in_features, out_features, in_features,
            x.stride(1), x.stride(2),
            output.stride(1), output.stride(2),
            self.scaling_factor,
            128
        )

        return output