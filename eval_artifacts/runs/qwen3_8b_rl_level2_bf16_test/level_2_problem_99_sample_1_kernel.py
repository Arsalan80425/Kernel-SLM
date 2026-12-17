import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused linear, GELU, and softmax operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_gelu_softmax_kernel(const float* input, float* output, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;

    int row = idx / cols;
    int col = idx % cols;

    float x = input[idx];

    // GELU approximation
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    float gelu = x * cdf;

    // Softmax for row
    float thread_val = gelu;

    // Compute max using warp reductions
    thread_val = warp_reduce_max(thread_val);

    __shared__ float shared_max[32];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shared_max[warp_id] = thread_val;
    }
    __syncthreads();
    if (warp_id == 0) {
        thread_val = (lane_id < blockDim.x / WARP_SIZE) ? shared_max[lane_id] : -INFINITY;
        thread_val = warp_reduce_max(thread_val);
        if (lane_id == 0) {
            float row_max = thread_val;
            // Compute sum of exp(x - row_max)
            thread_val = warp_reduce_sum(expf(gelu - row_max));
            if (lane_id == 0) {
                float row_sum = thread_val;
                // Final softmax value
                output[idx] = expf(gelu - row_max) / row_sum;
            }
        }
    }
}

torch::Tensor fused_gelu_softmax_cuda(torch::Tensor input) {
    int rows = input.size(0);
    int cols = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (rows * cols + block_size - 1) / block_size;
    fused_gelu_softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), rows, cols);
    return output;
}

__global__ void linear_cuda(const float* input, const float* weight, const float* bias, float* output, int M, int K, int N) {
    int row = blockIdx.x;
    if (row >= M) return;

    float acc = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        acc += input[row * K + k] * weight[k * N + threadIdx.y];
    }
    acc += bias[threadIdx.y];
    output[row * N + threadIdx.y] = acc;
}

torch::Tensor linear_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    torch::Tensor output = torch::empty({M, N}, input.options());
    dim3 block(N, 32);
    dim3 grid(M);
    linear_cuda<<<grid, block>>>(input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), M, K, N);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_softmax_cuda(torch::Tensor input);
torch::Tensor linear_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_softmax_cuda', 'linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = fused_ops.linear_cuda(x, self.linear.weight, self.linear.bias)
        return fused_ops.fused_gelu_softmax_cuda(x)