import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for KL divergence computation
@triton.jit
def kl_div_kernel(
    predictions_ptr, targets_ptr,
    output_ptr,
    batch_size, seq_len,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    # Compute the index
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_end < seq_len

    # Load predictions and targets
    predictions = tl.load(predictions_ptr + block_start, mask=mask, dtype=dtype)
    targets = tl.load(targets_ptr + block_start, mask=mask, dtype=dtype)

    # Compute KL divergence for each element
    kl = predictions * (tl.log(predictions) - targets)
    kl = tl.where(predictions == 0, 0.0, kl)  # Avoid log(0) for predictions = 0

    # Sum and store
    sum_kl = tl.sum(kl, axis=0)
    tl.store(output_ptr + pid, sum_kl)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.BLOCK_SIZE = 1024  # Tune based on your GPU memory and performance

    def forward(self, predictions, targets):
        # Ensure inputs are in the same dtype
        dtype = predictions.dtype
        batch_size, seq_len = predictions.shape

        # Allocate output
        output = torch.empty(batch_size, dtype=dtype, device=predictions.device)

        # Launch Triton kernel
        grid = (batch_size,)
        kl_div_kernel[grid, (self.BLOCK_SIZE,)](
            predictions, targets,
            output,
            batch_size, seq_len,
            self.BLOCK_SIZE,
            dtype
        )

        # Compute batch mean
        return torch.mean(output)