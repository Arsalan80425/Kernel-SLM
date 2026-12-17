import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MSE computation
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
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx];
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx % stride == 0) {
            output[idx] += output[idx + stride];
        }
    }
}

__global__ void final_reduce(float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx];
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx % stride == 0) {
            output[idx] += output[idx + stride];
        }
    }
}

torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int num_elements = predictions.numel();
    auto output = torch::empty_like(predictions);
    
    // First pass: compute squared differences
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mse_kernel<<<grid_size, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    
    // Second pass: sum all elements
    torch::Tensor sum_tensor = torch::empty(num_elements, output.options());
    sum_kernel<<<grid_size, block_size>>>(output.data_ptr<float>(), sum_tensor.data_ptr<float>(), num_elements);
    
    // Final reduction
    int num_blocks = (num_elements + block_size - 1) / block_size;
    final_reduce<<<num_blocks, block_size>>>(sum_tensor.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    
    return output;
}
"""

cpp_src = """
torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mse_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_ops.mse_cuda(predictions, targets)