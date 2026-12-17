import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax
source = """
#include <torch/extension.h>

__global__ void softmax_kernel(const float *input, float *output, int num_elements) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Load input values into shared memory
    sdata[tid] = (tid < num_elements) ? input[row * num_elements + tid] : -INFINITY;
    __syncthreads();

    // Max reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        sdata[0] = sdata[0] + 0.0000000001f; // Avoid log(0)
    }
    __syncthreads();

    // Sum reduction
    float sum = sdata[tid];
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sum = sdata[0];
    }
    __syncthreads();

    // Compute softmax
    for (int i = tid; i < num_elements; i += stride) {
        output[row * num_elements + i] = expf(sdata[i] - sum);
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    
    int batch_size = input.size(0);
    int num_elements = input.size(1);
    
    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = batch_size;
    
    softmax_kernel<<<grid_size, block_size, num_elements * sizeof(float)>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
fused_softmax_cuda = load_inline(
    name='fused_softmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_softmax_cuda.softmax_cuda(x, 1)