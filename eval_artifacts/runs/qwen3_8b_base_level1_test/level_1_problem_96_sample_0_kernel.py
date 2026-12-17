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
    predictions_block = tl.load(predictions + block_start, mask=mask)
    targets_block = tl.load(targets + block_start, mask=mask)

    # Compute Smooth L1 Loss
    diff = predictions_block - targets_block
    abs_diff = tl.abs(diff)
    loss = tl.where(abs_diff < 1.0, 0.5 * abs_diff * abs_diff, abs_diff - 0.5)

    # Store result
    tl.store(output + block_start, loss, mask=mask)

def smooth_l1_launch(predictions, targets, output):
    n_elements = predictions.numel()
    grid = (triton.cdiv(n_elements, 128),)
    smooth_l1_kernel[grid](predictions, targets, output, n_elements, 128)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, predictions, targets):
        # Ensure inputs are on the same device and dtype
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        output = torch.empty_like(predictions)
        smooth_l1_launch(predictions, targets, output)
        return output