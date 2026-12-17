import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused max+sum reduction and log_softmax computation
source = """
#include <torch/extension.h>

__global__ void log_softmax_kernel(const float* input, float* output, int dim, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float max_val = -INFINITY;
        for (int j = 0; j < dim; ++j) {
            int input_idx = idx * dim + j;
            max_val = fmaxf(max_val, input[input_idx]);
        }
        
        float sum_exp = 0.0f;
        for (int j = 0; j < dim; ++j) {
            int input_idx = idx * dim + j;
            sum_exp += expf(input[input_idx] - max_val);
        }
        
        float sum_log = logf(sum_exp);
        for (int j = 0; j < dim; ++j) {
            int output_idx = idx * dim + j;
            output[output_idx] = input[idx * dim + j] - max_val - sum_log;
        }
    }
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() >= 1, "Input must have at least 1 dimension");
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Invalid dim argument");
    
    int size = input.size(dim);
    int total_elements = input.numel() / input.size(dim);
    torch::Tensor output = torch::empty_like(input);
    
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    log_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(dim),
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
log_softmax_ext = load_inline(
    name='log_softmax_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['log_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax_ext.log_softmax_cuda(x, self.dim)