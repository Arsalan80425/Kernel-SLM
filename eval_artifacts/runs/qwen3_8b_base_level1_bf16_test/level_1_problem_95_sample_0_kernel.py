import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for cross entropy loss
@triton.jit
def cross_entropy_kernel(
    predictions_ptr, targets_ptr,
    output_ptr,
    num_classes, batch_size,
    BLOCK_SIZE: tl.constexpr,
    dtype: tl.constexpr
):
    pid = tl.program_id(0)
    block_size = tl.num_programs(0)
    num_elements = num_classes * batch_size
    num_blocks = (num_elements + block_size - 1) // block_size

    # Compute the start and end indices for this block
    start = pid * block_size
    end = min(start + block_size, num_elements)

    # Initialize output
    output = tl.zeros((block_size,), dtype=tl.float32)

    # Load predictions and targets
    for i in range(start, end):
        idx = i % num_classes
        batch_idx = i // num_classes
        # Get prediction and target
        pred = tl.load(predictions_ptr + i, dtype=dtype)
        target = tl.load(targets_ptr + batch_idx, dtype=tl.int32)
        if target == idx:
            # Correct prediction, add log probability
            log_prob = -torch.log(pred)
            output += log_prob
        else:
            # Incorrect prediction, add 0
            pass

    # Store output
    tl.store(output_ptr + pid * block_size, output)

# Custom CUDA C++ kernel for cross entropy loss
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void cross_entropy_kernel(
    const half* predictions,
    const int* targets,
    float* output,
    int num_classes,
    int batch_size
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_elements = num_classes * batch_size;
    int num_blocks = (num_elements + blockDim.x - 1) / blockDim.x;

    __shared__ float shared_output[256];

    for (int i = tid; i < num_elements; i += blockDim.x * num_blocks) {
        int idx = i % num_classes;
        int batch_idx = i / num_classes;
        float pred = __half2float(predictions[i]);
        int target = targets[batch_idx];

        if (target == idx) {
            float log_prob = -logf(pred);
            shared_output[threadIdx.x] = log_prob;
        } else {
            shared_output[threadIdx.x] = 0.0f;
        }

        __syncthreads();

        float block_sum = 0.0f;
        for (int j = 0; j < blockDim.x; j++) {
            block_sum += shared_output[j];
        }

        __syncthreads();

        output[blockIdx.x] += block_sum;
    }
}
"""

# Load the CUDA C++ kernel
cross_entropy_cuda = load_inline(
    name="cross_entropy_cuda",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["cross_entropy_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.num_classes = 4096
        self.batch_size = 32768
        self.dim = 1

    def forward(self, predictions, targets):
        # Ensure inputs are in BF16
        predictions = predictions.to(torch.bfloat16)
        targets = targets.to(torch.int32)

        # Compute cross entropy loss using Triton kernel
        num_classes = self.num_classes
        batch_size = self.batch_size
        num_elements = num_classes * batch_size

        # Allocate output
        output = torch.zeros(batch_size, device=predictions.device, dtype=torch.float32)

        # Launch Triton kernel
        grid = (num_elements + 256 - 1) // 256
        cross_entropy_kernel[grid, 256](
            predictions,
            targets,
            output,
            num_classes,
            batch_size
        )

        # Average loss across batch
        loss = output.mean()

        # Cast back to BF16 if needed
        if predictions.dtype == torch.bfloat16:
            loss = loss.to(torch.bfloat16)

        return loss