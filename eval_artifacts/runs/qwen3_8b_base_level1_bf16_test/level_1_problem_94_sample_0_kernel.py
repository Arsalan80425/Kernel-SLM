import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for mean squared error
@triton.jit
def mse_kernel(x, y, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + tl.arange(0, BLOCK_SIZE), mask=mask, dtype=tl.bfloat16)
    y_block = tl.load(y + block_start + tl.arange(0, BLOCK_SIZE), mask=mask, dtype=tl.bfloat16)

    # Compute squared error
    diff = x_block - y_block
    squared_error = diff * diff

    # Accumulate result
    tl.store(out + pid, tl.sum(squared_error, axis=0))

# Custom CUDA C++ kernel for mean squared error
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void mse_kernel_bfloat16(const half* x, const half* y, half* out, int n_elements) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n_elements; i += stride) {
        half diff = x[i] - y[i];
        out[i] = diff * diff;
    }
}
"""

def load_mse_kernel():
    return load_inline(
        name="mse_kernel",
        cpp_sources=cpp_sources,
        cuda_sources=[],
        functions=["mse_kernel_bfloat16"],
        verbose=False
    )

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.mse_kernel = load_mse_kernel()

    def forward(self, predictions, targets):
        # Ensure inputs are bfloat16
        predictions = predictions.to(torch.bfloat16)
        targets = targets.to(torch.bfloat16)

        # Compute MSE using custom CUDA kernel
        batch_size = predictions.size(0)
        input_size = predictions.size(1) if len(predictions.shape) > 1 else 1
        total_elements = batch_size * input_size

        # Allocate output
        output = torch.empty(batch_size, input_size, dtype=torch.bfloat16, device=predictions.device)

        # Launch kernel
        grid_size = (total_elements + 255) // 256  # 256 threads per block
        self.mse_kernel.launch(
            args=(predictions.data_ptr(), targets.data_ptr(), output.data_ptr(), total_elements),
            grid=(grid_size, 1, 1),
            block=(256, 1, 1)
        )

        # Compute mean
        mean = torch.mean(output, dim=1)
        return mean