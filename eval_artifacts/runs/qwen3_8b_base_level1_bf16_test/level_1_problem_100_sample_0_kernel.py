import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for computing hinge loss
@triton.jit
def hinge_loss_kernel(
    predictions_ptr, targets_ptr, output_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    predictions = tl.load(predictions_ptr + block_start + mask, mask=mask, dtype=tl.bfloat16)
    targets = tl.load(targets_ptr + block_start + mask, mask=mask, dtype=tl.bfloat16)

    # Compute hinge loss
    loss = 1.0 - predictions * targets
    loss = tl.where(loss > 0, loss, 0.0)
    loss = tl.to_float(loss)  # Convert to FP32 for accumulation

    # Reduce
    tl.store(output_ptr + pid, loss.sum())

# Custom CUDA C++ kernel for hinge loss
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void hinge_loss_kernel(
    const half* predictions,
    const half* targets,
    float* output,
    int n_elements
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int n_blocks = (n_elements + blockDim.x - 1) / blockDim.x;
    __shared__ float shared_loss[1024];

    float loss = 0.0f;
    for (int i = tid; i < n_elements; i += blockDim.x * n_blocks) {
        float p = __half2float(predictions[i]);
        float t = __half2float(targets[i]);
        loss += max(0.0f, 1.0f - p * t);
    }

    shared_loss[threadIdx.x] = loss;
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 1; i < blockDim.x; i++) {
            shared_loss[0] += shared_loss[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_loss[0];
    }
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="hinge_loss_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["hinge_loss_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, predictions, targets):
        # Ensure inputs are on the same device
        predictions = predictions.to(device=predictions.device)
        targets = targets.to(device=targets.device)

        # Check input shapes
        if predictions.dim() != 2 or targets.dim() != 1:
            raise ValueError("predictions must be 2D and targets must be 1D")
        if predictions.size(1) != 1:
            raise ValueError("predictions must have 1 class for binary classification")
        if predictions.size(0) != targets.size(0):
            raise ValueError("predictions and targets must have the same batch size")

        # Cast to BF16
        predictions = predictions.to(torch.bfloat16)
        targets = targets.to(torch.bfloat16)

        # Compute hinge loss using Triton kernel
        n_elements = predictions.size(0)
        BLOCK_SIZE = 1024
        n_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE

        # Allocate output buffer
        output = torch.zeros(n_blocks, dtype=torch.float32, device=predictions.device)

        # Launch Triton kernel
        grid = (n_blocks,)
        hinge_loss_kernel[grid, (BLOCK_SIZE,)](
            predictions.data_ptr(),
            targets.data_ptr(),
            output.data_ptr(),
            n_elements
        )

        # Sum the block results
        total_loss = output.sum()

        # Cast back to input dtype
        return total_loss.to(dtype=predictions.dtype)