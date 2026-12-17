import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for cross entropy loss
@triton.jit
def cross_entropy_kernel(
    predictions_ptr, targets_ptr, output_ptr,
    num_classes, batch_size, stride_pred, stride_target, stride_output,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < num_classes

    # Load predictions and targets
    predictions = tl.load(predictions_ptr + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)
    targets = tl.load(targets_ptr + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)

    # Compute log probabilities
    exp_predictions = tl.exp(predictions)
    sum_exp = tl.sum(exp_predictions, axis=0)
    log_sum_exp = tl.log(sum_exp)

    # Compute negative log likelihood
    neg_log_likelihood = -tl.gather(log_sum_exp, targets)

    # Store output
    tl.store(output_ptr + block_start, neg_log_likelihood)

# Custom CUDA C++ kernel for cross entropy loss
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void cross_entropy_kernel(
    const float* predictions,
    const int* targets,
    float* output,
    int num_classes,
    int batch_size,
    int stride_pred,
    int stride_target,
    int stride_output
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_elements = num_classes * batch_size;
    if (tid >= num_elements) return;

    int batch_idx = tid / num_classes;
    int class_idx = tid % num_classes;

    float max_val = -INFINITY;
    for (int i = 0; i < num_classes; ++i) {
        if (predictions[batch_idx * stride_pred + i] > max_val) {
            max_val = predictions[batch_idx * stride_pred + i];
        }
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < num_classes; ++i) {
        sum_exp += expf(predictions[batch_idx * stride_pred + i] - max_val);
    }

    float log_sum_exp = logf(sum_exp) + max_val;
    int target_class = targets[batch_idx * stride_target];
    float neg_log_likelihood = -log_sum_exp + predictions[batch_idx * stride_pred + target_class];

    output[batch_idx * stride_output] = neg_log_likelihood;
}
"""

# Load the CUDA C++ kernel
cross_entropy_cuda = load_inline(
    name="cross_entropy_cuda",
    cpp_sources=cpp_sources,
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
        # Ensure input shapes match
        assert predictions.shape[0] == targets.shape[0], "Batch sizes must match"
        assert predictions.shape[1] == self.num_classes, "Number of classes must match"
        assert targets.shape[0] == self.batch_size, "Batch size must match"

        # Compute cross entropy loss using custom CUDA kernel
        output = torch.empty(self.batch_size, dtype=predictions.dtype, device=predictions.device)
        if predictions.dtype == torch.float32:
            cross_entropy_cuda.cross_entropy_kernel(
                predictions, targets, output,
                self.num_classes, self.batch_size,
                predictions.stride(0), targets.stride(0), output.stride(0),
                grid=(self.batch_size, ), block=(self.num_classes, )
            )
        else:
            # For BF16, use Triton kernel with FP32 intermediate steps
            # Convert to FP32 for computation
            predictions_fp32 = predictions.to(torch.float32)
            targets = targets.to(torch.int32)
            output = torch.empty(self.batch_size, dtype=torch.float32, device=predictions.device)
            cross_entropy_kernel[(self.batch_size, )](
                predictions_fp32, targets, output,
                self.num_classes, self.batch_size,
                predictions_fp32.stride(0), targets.stride(0), output.stride(0),
                BLOCK_SIZE=self.num_classes
            )
            # Convert back to original dtype
            output = output.to(predictions.dtype)

        return output.mean()