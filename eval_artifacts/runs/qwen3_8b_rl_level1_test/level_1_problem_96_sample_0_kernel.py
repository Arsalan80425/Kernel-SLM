import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Smooth L1 Loss reduction
source = """
#include <torch/extension.h>

__global__ void smooth_l1_kernel(const float* predictions, const float* targets, float* output, int num_elements) {
    extern __shared__ float sdata[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float error = predictions[idx] - targets[idx];
    float loss = (fabsf(error) <= 1.0f) ? 0.5f * error * error : 0.5f * (fabsf(error) - 1.0f);
    sdata[threadIdx.x] = loss;
    __syncthreads();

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

torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty({1}, predictions.options());
    int num_elements = predictions.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    smooth_l1_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor smooth_l1_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
smooth_l1_cuda = load_inline(
    name='smooth_l1_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['smooth_l1_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return smooth_l1_cuda.smooth_l1_cuda(predictions, targets)