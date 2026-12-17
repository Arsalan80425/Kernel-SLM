import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for KL Divergence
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

    # Compute log(predictions)
    log_predictions = tl.math.log(predictions)

    # Compute KL divergence: sum(log(p) - p * log(p) + p * log(q) - q * log(q)) / (batch_size * seq_len)
    # We compute this in a single pass to avoid intermediate storage
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(BLOCK_SIZE):
        if mask[i]:
            p = predictions[i]
            q = targets[i]
            log_p = log_predictions[i]
            term1 = log_p - p * log_p
            term2 = q * tl.math.log(q)
            acc[i] = term1 - term2

    # Sum and normalize
    total = tl.sum(acc, axis=0)
    avg = total / (batch_size * seq_len)
    tl.store(output_ptr + pid, avg)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.BLOCK_SIZE = 128  # Tuned for A100 SM80

    def forward(self, predictions, targets):
        # Ensure inputs are in BF16
        if predictions.dtype != torch.bfloat16 or targets.dtype != torch.bfloat16:
            predictions = predictions.to(torch.bfloat16)
            targets = targets.to(torch.bfloat16)

        batch_size = predictions.size(0)
        seq_len = predictions.size(1)

        # Allocate output
        output = torch.empty(batch_size, dtype=torch.float32, device=predictions.device)

        # Launch kernel
        grid = (batch_size,)
        kl_div_kernel[grid, (self.BLOCK_SIZE,)](
            predictions, targets,
            output,
            batch_size, seq_len,
            self.BLOCK_SIZE,
            predictions.dtype
        )

        # Average over batch
        return output.mean()