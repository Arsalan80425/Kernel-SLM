import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Frobenius norm kernel
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void sum_squares_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (int i = idx; i < num_elements; i += blockDim.x * gridDim.x) {
        sum += input[i] * input[i];
    }
    output[idx] = sum;
}

__global__ void sum_reduce_kernel(float* input, int num_blocks) {
    extern __shared__ float sdata[];
    int block_idx = blockIdx.x;
    int tid = threadIdx.x;
    if (tid == 0) {
        sdata[0] = input[block_idx];
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                sdata[tid] += sdata[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            input[block_idx] = sdata[0];
        }
    }
}

__global__ void frobenius_norm_kernel(const float* input, float* output, float norm_value, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] / norm_value;
    }
}

torch::Tensor sum_squares_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    sum_squares_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor sum_reduce_cuda(torch::Tensor input) {
    int num_blocks = input.size(0);
    float* output = new float[num_blocks];
    sum_reduce_kernel<<<1, num_blocks, num_blocks * sizeof(float)>>>(input.data_ptr<float>(), num_blocks);
    auto result = torch::from_blob(output, {num_blocks});
    delete[] output;
    return result;
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    float norm_value = sum_reduce_cuda(sum_squares_cuda(input)).item<float>();
    frobenius_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), norm_value, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor sum_squares_cuda(torch::Tensor input);
torch::Tensor sum_reduce_cuda(torch::Tensor input);
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm = load_inline(
    name='frobenius_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm.frobenius_norm_cuda(x)