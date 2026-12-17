import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication with sigmoid and sum
@triton.jit
def matmul_sigmoid_sum_kernel(
    A, B, C,  # Input and output tensors
    M, N, K,  # Matrix dimensions
    stride_am, stride_ak,  # Strides for A
    stride_bk, stride_bn,  # Strides for B
    stride_cm, stride_cn,  # Strides for C
    num_warps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Define the block size and the number of warps
    # Each thread handles a single element of the output matrix
    # We use a block size of 128 for better performance
    # We use FP32 for accumulation and then cast back to the original dtype
    # This kernel is designed for matrix multiplication with sigmoid and sum

    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    block_m = pid // (tl.num_programs(axis=0) // tl.num_programs(axis=1))
    block_n = pid % (tl.num_programs(axis=0) // tl.num_programs(axis=1))

    # Compute the block start and end indices
    m_start = block_m * BLOCK_SIZE
    n_start = block_n * BLOCK_SIZE
    m_end = m_start + BLOCK_SIZE
    n_end = n_start + BLOCK_SIZE

    # Initialize the accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over the matrix elements
    for k in range(0, K, BLOCK_SIZE):
        # Load the A matrix block
        a = tl.load(A + m_start + k * stride_ak, mask=(m_start + k * BLOCK_SIZE < M) & (k * BLOCK_SIZE < K), other=0.0)
        # Load the B matrix block
        b = tl.load(B + k * stride_bk + n_start, mask=(k * BLOCK_SIZE < K) & (n_start + BLOCK_SIZE < N), other=0.0)
        # Compute the dot product
        acc += tl.dot(a, b)
    
    # Apply sigmoid
    acc = tl.sigmoid(acc)
    
    # Sum the result
    acc = tl.sum(acc, axis=1)
    
    # Store the result
    tl.store(C + m_start, acc, mask=(m_start + BLOCK_SIZE < M))

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        # Ensure input is of the correct shape
        batch_size = x.shape[0]
        input_size = x.shape[1]
        hidden_size = self.hidden_size

        # Allocate output tensor
        output = torch.empty(batch_size, 1, dtype=x.dtype, device=x.device)

        # Launch the Triton kernel
        grid = (batch_size, 1)
        matmul_sigmoid_sum_kernel[grid](x, x, output,  # Input and output tensors
                                        input_size, hidden_size, input_size,  # M, N, K
                                        x.stride(0), x.stride(1),  # stride_am, stride_ak
                                        x.stride(1), x.stride(0),  # stride_bk, stride_bn
                                        output.stride(0), output.stride(1),  # stride_cm, stride_cn
                                        num_warps=4,  # Number of warps
                                        BLOCK_SIZE=128,  # Block size
                                        dtype=x.dtype)

        return output