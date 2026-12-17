import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_kernel(
    const float* matmul_out,
    float* output,
    int input_size,
    int hidden_size,
    float scale_factor,
    float clamp_min,
    float clamp_max
) {
    extern __shared__ float shm[];
    
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    // Load and process elements
    float val = -INFINITY;
    for (int i = tid; i < input_size; i += blockDim.x) {
        int idx = row * input_size + i;
        float x = matmul_out[idx];
        x = fmaxf(x * scale_factor, x);
        x = fminf(x, clamp_max);
        x = fmaxf(x, clamp_min);
        val = fmaxf(val, x);
    }
    
    // Max reduction
    val = block_reduce_max(val);
    if (tid == 0) {
        shm[0] = val;
    }
    __syncthreads();
    
    // Sum reduction
    float sum = 0.0f;
    for (int i = tid; i < input_size; i += blockDim.x) {
        int idx = row * input_size + i;
        float x = matmul_out[idx];
        x = fmaxf(x * scale_factor, x);
        x = fminf(x, clamp_max);
        x = fmaxf(x, clamp_min);
        sum += x;
    }
    sum = block_reduce_sum(sum);
    
    // Compute logsumexp
    float max_val = shm[0];
    float sum_exp = expf(sum - max_val);
    float log_sum_exp = max_val + logf(sum_exp);
    
    // Compute Mish
    float mish = log_sum_exp * (tanhf(log_sum_exp + 3.0f) / (log_sum_exp + 3.0f));
    output[row] = log_sum_exp * mish;
}

torch::Tensor fused_forward_cuda(
    torch::Tensor matmul_out,
    float scale_factor,
    float clamp_min,
    float clamp_max
) {
    int batch_size = matmul_out.size(0);
    int input_size = matmul_out.size(1);
    int hidden_size = matmul_out.size(1);
    
    auto output = torch::empty({batch_size, 1}, matmul_out.options());
    
    const int block_size = 256;
    const int sdm = (input_size + block_size - 1) / block_size;
    size_t smem = sdm * sizeof(float);
    
    fused_kernel<<<batch_size, block_size, smem>>>(
        matmul_out.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        hidden_size,
        scale_factor,
        clamp_min,
        clamp_max
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_forward_cuda(torch::Tensor matmul_out, float scale_factor, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_forward_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_forward_cuda(
            self.matmul(x),
            self.scale_factor,
            self.clamp_min,
            self.clamp_max
        )