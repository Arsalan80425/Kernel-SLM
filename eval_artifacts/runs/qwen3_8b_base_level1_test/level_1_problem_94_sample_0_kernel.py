import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for mean squared error
@triton.jit
def mse_kernel(x, y, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + mask, mask=mask)
    y_block = tl.load(y + block_start + mask, mask=mask)

    # Compute squared error
    error = x_block - y_block
    squared_error = error * error

    # Accumulate
    tl.store(out + block_start, tl.sum(squared_error, axis=0), mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.register_buffer('dummy', torch.tensor(0.0))  # Placeholder for Triton kernel

    def forward(self, predictions, targets):
        # Ensure inputs are on the same device and dtype
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        batch_size = predictions.size(0)
        n_elements = predictions.numel()

        # Allocate output buffer
        out = torch.empty((batch_size,), device=predictions.device, dtype=predictions.dtype)

        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        mse_kernel[grid](predictions, targets, out, n_elements, 128)

        # Compute mean
        return torch.mean(out)

# Example usage
batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    scale = torch.rand(())
    return [torch.rand(batch_size, *input_shape)*scale, torch.rand(batch_size, *input_shape)]

def get_init_inputs():
    return []