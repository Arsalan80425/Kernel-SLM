import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Frobenius normalization
source = """
#include <torch/extension.h>

__global__ void frobenius_norm_kernel(const float* input, float* output, int num_elements, int batch_size, int features, int dim1, int dim2) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= num_elements) return;

    float val = input[idx];
    sdata[tid] = val * val;
    __syncthreads();

    // Block reduction to sum squares
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        // Compute total sum and normalize factor
        float sum = sdata[0];
        float norm = sqrtf(sum / (batch_size * features * dim1 * dim2));
        // Broadcast norm to all threads
        sdata[0] = norm;
        __syncthreads();
    }

    output[idx] = input[idx] / sdata[0];
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int batch_size = input.size(0);
    int features = input.size(1);
    int dim1 = input.size(2);
    int dim2 = input.size(3);

    const int block_size = 256;
    dim3 grid((num_elements + block_size - 1) / block_size);
    frobenius_norm_kernel<<<grid, block_size, block_size*sizeof(float)>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        batch_size,
        features,
        dim1,
        dim2
    );

    return output;
}
"""

cpp_src = """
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