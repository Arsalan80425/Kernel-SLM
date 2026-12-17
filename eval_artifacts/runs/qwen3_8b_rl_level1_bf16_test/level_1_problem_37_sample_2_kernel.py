import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for Frobenius norm normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void frobenius_norm_kernel(const float* input, float* output, int N, int M) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int num_elements = N * M;
    float sum = 0.0f;

    // Compute sum of squares
    for (int i = tid; i < num_elements; i += blockDim.x) {
        int idx = i % M;
        int j = i / M;
        int n = j / N;
        int m = j % N;
        int batch_idx = blockIdx.x;
        int input_idx = batch_idx * N * M + n * M + m;
        sum += input[input_idx] * input[input_idx];
    }

    sum = block_reduce_sum(sum);

    if (tid == 0) {
        sdata[0] = sum;
    }
    __syncthreads();

    // Compute norm and normalize
    float sum_total = sdata[0];
    float norm = sqrtf(sum_total);
    for (int i = tid; i < num_elements; i += blockDim.x) {
        int idx = i % M;
        int j = i / M;
        int n = j / N;
        int m = j % N;
        int output_idx = batch_idx * N * M + n * M + m;
        output[output_idx] /= norm;
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    int N = input.size(-2);
    int M = input.size(-1);
    auto output = torch::empty_like(input);
    int num_blocks = input.numel() / (N * M);
    int block_size = 256;
    size_t shared_mem_size = sizeof(float);
    frobenius_norm_kernel<<<num_blocks, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        M
    );
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm_extension = load_inline(
    name='frobenius_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm_extension.frobenius_norm_cuda(x)