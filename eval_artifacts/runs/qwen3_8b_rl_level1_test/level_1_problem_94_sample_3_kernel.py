import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused MSE CUDA kernel
source = """
#include <torch/extension.h>

__global__ void mse_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float diff = predictions[idx] - targets[idx];
        output[idx] = diff * diff;
    }
}

__global__ void sum_kernel(float* input, float* output, int num_elements) {
    extern __shared__ float shm[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        shm[threadIdx.x] = input[idx];
    } else {
        shm[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shm[threadIdx.x] += shm[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shm[0];
    }
}

torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty_like(predictions);
    int num_elements = predictions.numel();
    
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    
    mse_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    auto sum_output = torch::zeros({num_blocks}, output.options());
    sum_kernel<<<1, block_size, block_size * sizeof(float)>>>(
        output.data_ptr<float>(),
        sum_output.data_ptr<float>(),
        num_elements
    );

    float total_sum = sum_output.sum().item<float>();
    return torch::div(total_sum, static_cast<float>(num_elements));
}
"""

cpp_src = """
torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_mse = load_inline(
    name='fused_mse',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mse_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_mse.mse_cuda(predictions, targets)