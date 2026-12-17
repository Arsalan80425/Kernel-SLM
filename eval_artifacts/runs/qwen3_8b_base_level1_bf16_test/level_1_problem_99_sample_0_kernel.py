import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Triplet Margin Loss
@triton.jit
def triplet_margin_loss_kernel(
    anchor_ptr, positive_ptr, negative_ptr,
    anchor_shape, positive_shape, negative_shape,
    margin, output_ptr,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the index in the batch dimension
    pid = tl.program_id(0)
    batch_idx = pid

    # Compute the index in the feature dimension
    idx = tl.arange(0, BLOCK_SIZE)
    mask = idx < tl.numel(idx)

    # Load anchor, positive, and negative values
    anchor = tl.load(anchor_ptr + batch_idx * anchor_shape[1] + idx, mask=mask)
    positive = tl.load(positive_ptr + batch_idx * positive_shape[1] + idx, mask=mask)
    negative = tl.load(negative_ptr + batch_idx * negative_shape[1] + idx, mask=mask)

    # Compute triplet loss
    dist_pos = tl.abs(anchor - positive)
    dist_neg = tl.abs(anchor - negative)
    loss = tl.maximum(margin - dist_neg + dist_pos, 0.0)

    # Store the loss
    tl.store(output_ptr + batch_idx, loss)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super(ModelNew, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        # Ensure inputs are on the same device and dtype
        device = anchor.device
        dtype = anchor.dtype

        # Check input shapes
        batch_size = anchor.size(0)
        feature_dim = anchor.size(1)

        # Output shape
        output_shape = (batch_size,)

        # Allocate output
        output = torch.empty(output_shape, device=device, dtype=dtype)

        # Launch Triton kernel
        grid = (batch_size,)
        triplet_margin_loss_kernel[grid](
            anchor, positive, negative,
            torch.tensor(anchor.shape, device=device), torch.tensor(positive.shape, device=device), torch.tensor(negative.shape, device=device),
            self.margin, output,
            BLOCK_SIZE=feature_dim
        )

        return output