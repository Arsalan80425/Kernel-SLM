import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MSE computation
source = """
#include <torch/extension.h>

__global__ void mse_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    extern __shared__ float shared_sum[];
    int tid = threadIdx.x;
    int block_idx = blockIdx.x;
    int grid_size = gridDim.x;
    int block_size = blockDim.x;

    int start_idx = block_idx * (num_elements / grid_size) * block_size + tid;
    float sum = 0.0f;

    for (int i = start_idx; i < num_elements; i += grid_size * block_size) {
        float diff = predictions[i] - targets[i];
        sum += diff * diff;
    }

    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_sum[0] = 0.0f;
        for (int i = 0; i < block_size; ++i) {
            shared_sum[0] += shared_sum[i];
        }
        output[0] = shared_sum[0] / num_elements;
    }
}

torch::Tensor mse_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty({}, predictions.options());
    int num_elements = predictions.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    size_t shared_mem = block_size * sizeof(float);
    
    mse_kernel<<<grid_size, block_size, shared_mem>>>(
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
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return mse_extension.mse_cuda(predictions, targets)