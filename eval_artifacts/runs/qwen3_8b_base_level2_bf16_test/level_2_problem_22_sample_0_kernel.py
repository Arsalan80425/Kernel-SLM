import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication and subsequent operations
@triton.jit
def matmul_and_ops_kernel(
    x_ptr,  # pointer to input tensor
    weight_ptr,  # pointer to weight tensor
    scale_factor,  # scale factor
    clamp_min,  # clamp min
    clamp_max,  # clamp max
    out_ptr,  # pointer to output tensor
    batch_size,  # batch size
    input_size,  # input size
    hidden_size,  # hidden size
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position within the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    num_block_per_batch = (input_size + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_block_per_hidden = (hidden_size + BLOCK_SIZE - 1) // BLOCK_SIZE

    # Compute the offset for the current block
    offset = pid * BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE

    # Load weights
    weight = tl.load(weight_ptr + offset, mask=mask)
    weight = weight * scale_factor

    # Initialize output
    out = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Compute matrix multiplication
    for i in range(num_block_per_batch):
        x = tl.load(x_ptr + i * BLOCK_SIZE + offset, mask=mask)
        out += tl.dot(x, weight)

    # Clamp the output
    out = tl.where(out < clamp_min, clamp_min, out)
    out = tl.where(out > clamp_max, clamp_max, out)

    # Compute logsumexp
    logsumexp = tl.math.log(tl.math.sum(tl.exp(out), axis=0, keepdim=True))

    # Compute Mish activation
    mish = out * tl.math.tanh(tl.math.nn.functional.mish(out))

    # Store the result
    tl.store(out_ptr + pid * hidden_size, mish)

# Triton kernel launcher
def matmul_and_ops_launcher(x, weight, scale_factor, clamp_min, clamp_max, out):
    batch_size, input_size = x.shape
    hidden_size = weight.shape[1]
    num_block = (input_size + 128 - 1) // 128
    grid = (num_block,)
    matmul_and_ops_kernel[grid](
        x, weight, scale_factor, clamp_min, clamp_max, out,
        batch_size, input_size, hidden_size, 128
    )

# Custom CUDA C++ kernel for matrix multiplication and operations
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_and_ops_kernel(
    const half* x,
    const half* weight,
    float scale_factor,
    float clamp_min,
    float clamp_max,
    half* out,
    int batch_size,
    int input_size,
    int hidden_size
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int num_threads = blockDim.x * gridDim.x;
    int num_elements = batch_size * hidden_size;

    for (int i = tid; i < num_elements; i += num_threads) {
        int batch_idx = i / hidden_size;
        int hidden_idx = i % hidden_size;

        float sum = 0.0f;
        for (int j = 0; j < input_size; j++) {
            sum += __half2float(x[batch_idx * input_size + j]) * __half2float(weight[j * hidden_size + hidden_idx]);
        }

        sum *= scale_factor;

        // Clamp
        if (sum < clamp_min) sum = clamp_min;
        if (sum > clamp_max) sum = clamp_max;

        // LogSumExp
        float exp_sum = 0.0f;
        for (int k = 0; k < hidden_size; k++) {
            float val = 0.0f;
            for (int l = 0; l < input_size; l++) {
                val += __half2float(x[batch_idx * input_size + l]) * __half2float(weight[l * hidden_size + k]);
            }
            val *= scale_factor;
            if (val < clamp_min) val = clamp_min;
            if (val > clamp_max) val = clamp_max;
            exp_sum += std::exp(val);
        }
        float log_sum_exp = std::log(exp_sum);

        // Mish
        float mish_val = log_sum_exp * std::tanh(std::log(std::exp(log_sum_exp) + 1.0f) / 2.0f);

        out[i] = __float2half(mish_val);
    }
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="matmul_and_ops",
    cpp_sources=cpp_sources,
    functions=["matmul_and_ops_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size, dtype=torch.bfloat16))
    
    def forward(self, x):
        batch_size, input_size = x.shape
        hidden_size = self.hidden_size
        out = torch.empty(batch_size, hidden_size, dtype=torch.bfloat16, device=x.device)
        
        # Launch Triton kernel
        matmul_and_ops_launcher(x, self.weight, self.scale_factor, self.clamp_min, self.clamp_max, out)
        
        return out