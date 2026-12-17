import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for computing hinge loss
@triton.jit
def hinge_loss_kernel(
    predictions_ptr, targets_ptr, output_ptr,
    predictions_shape, targets_shape,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the index in the batch
    pid = tl.program_id(0)
    # Compute the index in the predictions tensor
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Check if index is within bounds
    mask = idx < predictions_shape[0]
    # Load predictions and targets
    predictions = tl.load(predictions_ptr + idx, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + idx, mask=mask, other=0.0)
    # Compute hinge loss term
    loss = tl.where(predictions * targets < 1.0, 1.0 - predictions * targets, 0.0)
    # Sum the loss
    total_loss = tl.sum(loss, axis=0)
    # Store the result
    tl.store(output_ptr + pid, total_loss)

# Custom CUDA C++ kernel for computing hinge loss
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void hinge_loss_kernel(
    const float* predictions,
    const float* targets,
    float* output,
    int batch_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch_size) return;
    float loss = max(0.0f, 1.0f - predictions[idx] * targets[idx]);
    output[idx] = loss;
}
"""

def load_hinge_loss_kernel():
    return load_inline(
        name="hinge_loss_kernel",
        cpp_sources=cpp_sources,
        cuda_sources="",
        functions=["hinge_loss_kernel"],
        verbose=False
    )

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.hinge_loss_kernel = load_hinge_loss_kernel()

    def forward(self, predictions, targets):
        # Ensure inputs are on the same device
        predictions = predictions.contiguous()
        targets = targets.contiguous()
        batch_size = predictions.shape[0]
        # Allocate output
        output = torch.empty(batch_size, device=predictions.device, dtype=predictions.dtype)
        # Launch kernel
        grid_size = (batch_size + 255) // 256  # 256 threads per block
        self.hinge_loss_kernel(
            torch.tensor([batch_size], device=predictions.device),
            predictions,
            targets,
            output,
            grid=(grid_size, 1, 1),
            block=(256, 1, 1)
        )
        # Compute mean
        return torch.mean(output)