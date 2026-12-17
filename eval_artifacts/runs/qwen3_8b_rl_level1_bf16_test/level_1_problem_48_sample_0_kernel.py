import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float* input, float* output, int batch_size, int dim_size, int total_elements) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int elements_per_batch = total_elements / batch_size;
    int idx_in_batch = threadIdx.x;

    if (idx_in_batch >= dim_size) return;

    int input_idx = batch_idx * elements_per_batch + idx_in_batch * elements_per_batch / dim_size;
    float sum = 0.0f;

    // Compute sum over the reduced dimension
    for (int i = 0; i < elements_per_batch; i += blockDim.x) {
        sum += input[input_idx + i];
    }

    // Block reduction to compute total sum
    __shared__ float shared[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    sum = (threadIdx.x < (blockDim.x + 1)/2) ? sum + shared[lane] : sum;
    __syncthreads();

    shared[lane] = (threadIdx.x < blockDim.x/2) ? sum : 0.0f;
    __syncthreads();

    if (lane == 0) {
        shared[wid] = sum;
    }
    __syncthreads();

    sum = (threadIdx.x < 32) ? shared[lane] : 0.0f;
    __syncthreads();

    if (wid == 0) {
        shared[lane] = sum;
    }
    __syncthreads();

    if (lane == 0) {
        sum = (threadIdx.x < 32) ? shared[lane] : 0.0f;
        output[batch_idx * dim_size + idx_in_batch] = sum / elements_per_batch;
    }
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    auto sizes = input.sizes().vec();
    int batch_size = 1;
    for (int i = 0; i < dim; ++i) {
        batch_size *= sizes[i];
    }
    int dim_size = 1;
    for (int i = dim + 1; i < sizes.size(); ++i) {
        dim_size *= sizes[i];
    }
    int total_elements = input.numel();

    auto output = torch::empty({batch_size, dim_size}, input.options());
    dim3 grid(batch_size);
    dim3 block(256);
    mean_kernel<<<grid, block>>>(input.const_data_ptr<float>(), output.mutable_data_ptr<float>(), batch_size, dim_size, total_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
mean_extension = load_inline(
    name='mean_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mean_extension.mean_cuda(x, self.dim)