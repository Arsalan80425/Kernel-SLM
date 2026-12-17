import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused sum reduction
source = """
#include <torch/extension.h>

__global__ void sum_reduce_kernel(const float* input, float* output, 
                                  int reduce_dim_size, 
                                  int input_stride_reduce, 
                                  int input_stride_rest, 
                                  int output_stride_reduce, 
                                  int output_stride_rest,
                                  int num_elements) {
    int tid = threadIdx.x;
    int block_size = blockDim.x;
    int batch = blockIdx.x / dim2;
    int d2 = blockIdx.x % dim2;

    extern __shared__ float shm[];
    float* partial_sums = shm;
    
    int total_elements = reduce_dim_size;
    int stride = input_stride_reduce;

    float sum = 0.0f;
    for (int i = tid; i < total_elements; i += block_size) {
        sum += input[batch * input_stride_rest + i * stride + d2 * input_stride_rest];
    }
    
    partial_sums[tid] = sum;
    __syncthreads();

    for (int s = block_size/2; s>0; s>>=1) {
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid+s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[batch * output_stride_rest + d2 * output_stride_reduce] = partial_sums[0];
    }
}

torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim) {
    int reduce_dim_size = input.size(dim);
    int dim_size = input.dim();
    int64_t num_elements = input.numel() / reduce_dim_size;

    auto output = torch::empty({reduce_dim_size}, input.options());
    int input_stride_reduce = input.stride(dim);
    int input_stride_rest = input.stride(dim) * reduce_dim_size;
    int output_stride_reduce = output.stride(0);
    int output_stride_rest = output.stride(0) * reduce_dim_size;

    int block_size = 256;
    dim3 grid(num_elements);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);

    sum_reduce_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        reduce_dim_size,
        input_stride_reduce,
        input_stride_rest,
        output_stride_reduce,
        output_stride_rest,
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor sum_reduce_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
sum_reduce_extension = load_inline(
    name='sum_reduce_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sum_reduce_extension.sum_reduce_cuda(x, self.dim)