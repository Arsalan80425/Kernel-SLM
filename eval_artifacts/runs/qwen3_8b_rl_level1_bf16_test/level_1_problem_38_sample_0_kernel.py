import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_norm_kernel(const float* input, float* output, int B, int D) {
    int batch = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < D; i += block_size) {
        sum += fabsf(input[batch * D + i]);
    }

    __shared__ float shared_sum[1];
    shared_sum[0] = sum;
    __syncthreads();

    if (tid == 0) {
        shared_sum[0] = (block_size > D) ? shared_sum[0] : (sum / (D - block_size));
        output[batch] = 1.0f / shared_sum[0];
    }

    __syncthreads();
    if (tid == 0) {
        output[batch] = 1.0f / shared_sum[0];
    }
}

torch::Tensor l1_norm_cuda(torch::Tensor input) {
    int B = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty(B, input.options().dtype(torch::kFloat32));
    
    const int block_size = 256;
    int grid_size = B;
    l1_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), B, D);
    return output;
}
"""

cpp_src = """
torch::Tensor l1_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_l1_norm = load_inline(
    name='fused_l1_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_l1_norm.l1_norm_cuda(x)