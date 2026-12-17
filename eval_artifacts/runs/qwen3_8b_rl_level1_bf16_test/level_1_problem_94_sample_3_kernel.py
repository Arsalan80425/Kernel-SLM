import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MSE computation
source = """
#include <torch/extension.h>

__global__ void mse_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    extern __shared__ float sdata[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) {
        return;
    }
    float diff = predictions[idx] - targets[idx];
    diff *= diff;
    sdata[threadIdx.x] = diff;
    __syncthreads();

    // Block reduction
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        sdata[0] /= num_elements;
        output[blockIdx.x] = sdata[0];
    }
}

torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty({predictions.numel() / targets.numel()}, predictions.options());
    int num_elements = predictions.numel() / targets.numel();
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    size_t shared_mem = block_size * sizeof(float);
    
    mse_kernel<<<num_blocks, block_size, shared_mem>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
mse_extension = load_inline(
    name='mse_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mse_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return mse_extension.mse_cuda(predictions, targets)