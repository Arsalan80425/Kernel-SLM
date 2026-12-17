import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Smooth L1 Loss
@triton.jit
def smooth_l1_kernel(
    predictions,
    targets,
    output,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    predictions_block = tl.load(predictions + block_start, mask=mask, dtype=tl.float32)
    targets_block = tl.load(targets + block_start, mask=mask, dtype=tl.float32)

    # Compute Smooth L1 Loss
    diff = predictions_block - targets_block
    abs_diff = tl.abs(diff)
    loss = tl.where(abs_diff < 1.0, 0.5 * abs_diff * abs_diff, abs_diff - 0.5)

    # Store result
    tl.store(output + block_start, loss, mask=mask)

def get_grid(n_elements):
    return (triton.cdiv(n_elements, 128),)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        # Ensure inputs are on the same device and dtype
        predictions = predictions.to(device=predictions.device, dtype=torch.float32)
        targets = targets.to(device=targets.device, dtype=torch.float32)

        # Compute Smooth L1 Loss using Triton kernel
        n_elements = predictions.numel()
        output = torch.empty_like(predictions, dtype=torch.float32)

        # Launch Triton kernel
        smooth_l1_kernel[get_grid(n_elements)](
            predictions,
            targets,
            output,
            n_elements,
            BLOCK_SIZE=128,
        )

        # Cast back to original dtype
        return output.to(dtype=predictions.dtype)