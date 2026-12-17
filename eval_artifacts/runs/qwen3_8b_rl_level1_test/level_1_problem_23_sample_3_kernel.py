import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for softmax
source = """
#include <torch/extension.h>

__global__ void softmax_kernel(const float *input, float *output, int row_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Load and find max
    float max_val = -INFINITY;
    for (int i = tid; i < row_size; i += stride) {
        max_val = fmaxf(max_val, input[row * row_size + i]);
    }

    // Load and normalize
    for (int i = tid; i < row_size; i += stride) {
        output[row * row_size + i] = expf(input[row * row_size + i] - max_val);
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int row_size = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    
    int block_size = 256;
    int grid_size = batch_size;
    
    softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        row_size
    );
    
    // Normalize
    extern __global__ void normalize_kernel(float *input, int size) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < size) {
            float sum = 0.0f;
            for (int i = idx; i < size; i += blockDim.x * gridDim.x) {
                sum += input[i];
            }
            float inv_sum = 1.0f / sum;
            for (int i = idx; i < size; i += blockDim.x * gridDim.x) {
                input[i] *= inv_sum;
            }
        }
    }
    
    int total_elements = batch_size * row_size;
    int block_size_norm = 256;
    int grid_size_norm = (total_elements + block_size_norm - 1) / block_size_norm;
    
    normalize_kernel<<<grid_size_norm, block_size_norm>>>(
        output.data_ptr<float>(),
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
softmax_extension = load_inline(
    name='softmax_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_extension.softmax_cuda(x)