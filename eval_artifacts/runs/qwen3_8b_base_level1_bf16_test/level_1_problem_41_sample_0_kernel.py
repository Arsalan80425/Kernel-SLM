import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Max Pooling 1D
@triton.jit
def max_pool_1d_kernel(
    x_ptr,  # pointer to input tensor
    out_ptr,  # pointer to output tensor
    kernel_size: tl.int32,
    stride: tl.int32,
    padding: tl.int32,
    dilation: tl.int32,
    batch_size: tl.int32,
    num_features: tl.int32,
    sequence_length: tl.int32,
    BLOCK_SIZE: tl.constexpr,
    RETURN_INDICES: tl.constexpr,
):
    # Each thread handles a single output element
    pid = tl.program_id(0)
    # Compute the output index
    out_idx = pid
    # Compute the input indices for the current output
    # We need to find the maximum value in the window [start_idx, start_idx + kernel_size - 1]
    start_idx = (out_idx * stride) - padding
    start_idx = tl.max(start_idx, 0)
    end_idx = start_idx + kernel_size - 1
    end_idx = tl.min(end_idx, sequence_length - 1)
    # Compute the input indices in the window
    input_indices = tl.arange(0, kernel_size)
    input_indices = start_idx + input_indices
    # Load the input values
    input_values = tl.load(x_ptr + input_indices, mask=input_indices < sequence_length, other=-float('inf'))
    # Find the maximum value and its index
    max_val = tl.max(input_values)
    max_idx = tl.argmax(input_values)
    # Compute the output index in the input tensor
    input_idx = out_idx * num_features + max_idx
    # Store the output value
    tl.store(out_ptr + input_idx, max_val)
    # If return_indices is True, store the index
    if RETURN_INDICES:
        tl.store(out_ptr + num_features * batch_size + input_idx, max_idx)

# Triton kernel launcher
def max_pool_1d_launcher(
    x: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    return_indices: bool,
):
    batch_size = x.size(0)
    num_features = x.size(1)
    sequence_length = x.size(2)
    output_sequence_length = (sequence_length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    output_size = batch_size * num_features * output_sequence_length
    output = torch.empty((batch_size, num_features, output_sequence_length), dtype=x.dtype, device=x.device)
    if return_indices:
        indices = torch.empty((batch_size, num_features, output_sequence_length), dtype=torch.int64, device=x.device)
    else:
        indices = None
    # Launch the kernel
    grid = (output_sequence_length,)
    max_pool_1d_kernel[grid](
        x,
        output,
        kernel_size,
        stride,
        padding,
        dilation,
        batch_size,
        num_features,
        sequence_length,
        16,
        return_indices,
    )
    if return_indices:
        return output, indices
    else:
        return output

# Custom CUDA C++ kernel for Max Pooling 1D
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void max_pool_1d_kernel(
    const float* x,
    float* out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int batch_size,
    int num_features,
    int sequence_length,
    int output_sequence_length,
    bool return_indices,
    int* indices)
{
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    if (pid >= output_sequence_length) return;
    int out_idx = pid;
    int start_idx = (out_idx * stride) - padding;
    start_idx = max(start_idx, 0);
    int end_idx = start_idx + kernel_size - 1;
    end_idx = min(end_idx, sequence_length - 1);
    int input_indices[kernel_size];
    for (int i = 0; i < kernel_size; ++i) {
        input_indices[i] = start_idx + i;
    }
    float max_val = -INFINITY;
    int max_idx = 0;
    for (int i = 0; i < kernel_size; ++i) {
        float val = x[input_indices[i]];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    int input_idx = out_idx * num_features + max_idx;
    out[input_idx] = max_val;
    if (return_indices) {
        indices[input_idx] = max_idx;
    }
}
"""

# Load the CUDA C++ kernel
def load_custom_kernel():
    return load_inline(
        name="max_pool_1d",
        cpp_sources=cpp_sources,
        cuda_sources="",
        functions=["max_pool_1d_kernel"],
        verbose=False
    )

# Custom Max Pooling 1D layer
class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        num_features = x.size(1)
        sequence_length = x.size(2)
        output_sequence_length = (sequence_length + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        output = torch.empty((batch_size, num_features, output_sequence_length), dtype=x.dtype, device=x.device)
        indices = None
        if self.return_indices:
            indices = torch.empty((batch_size, num_features, output_sequence_length), dtype=torch.int64, device=x.device)
        # Launch the kernel
        if x.dtype == torch.bfloat16:
            # Use Triton kernel for BF16
            output, indices = max_pool_1d_launcher(x, self.kernel_size, self.stride, self.padding, self.dilation, self.return_indices)
        else:
            # Use CUDA C++ kernel for FP32
            kernel = load_custom_kernel()
            kernel(max_pool_1d_kernel, (output_sequence_length,), (128,), (x, output, self.kernel_size, self.stride, self.padding, self.dilation, batch_size, num_features, sequence_length, output_sequence_length, self.return_indices, indices))
        if self.return_indices:
            return output, indices
        else:
            return output