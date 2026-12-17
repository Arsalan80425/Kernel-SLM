import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + sigmoid + sum
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_linear_sigmoid_sum_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                                int input_size, int hidden_size, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    float sum = 0.0f;
    for (int j = threadIdx.x; j < input_size; j += blockDim.x) {
        int input_idx = row * input_size + j;
        float val = input[input_idx] * weight[j * hidden_size + row] + bias[row];
        sum += __sigmoidf(val);
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[row] = sum;
    }
}

torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int input_size = input.size(1);
    int hidden_size = weight.size(0);
    int num_rows = input.size(0);

    auto output = torch::empty({num_rows, 1}, input.options());

    int block_size = 256;
    int grid_size = (num_rows + block_size - 1) / block_size;

    fused_linear_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        hidden_size,
        num_rows
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        return fused_ops.fused_linear_sigmoid_sum_cuda(x, self.linear.weight, self.linear.bias)