import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused hinge loss
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int M, int N) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int total_elements = M * N;

    float sum = 0.0f;

    for (int i = idx; i < total_elements; i += blockDim.x) {
        int m = i / N;
        int n = i % N;
        float val = predictions[i];
        float target = targets[m];
        sum += fmaxf(0.0f, 1.0f - val * target);
    }

    shared[tid] = sum;
    __syncthreads();

    // Block reduction
    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }

    if (tid == 0) shared[0] /= total_elements;
    __syncthreads();

    *output = shared[0];
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int M = targets.size(0);
    int N = predictions.size(1);
    auto output = torch::empty({}, predictions.options());
    
    int block_size = 256;
    int grid_size = (M * N + block_size - 1) / block_size;
    
    hinge_loss_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        predictions.contiguous().data_ptr<float>(),
        targets.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        M, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
hinge_loss = load_inline(
    name='hinge_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return hinge_loss.hinge_loss_cuda(predictions, targets)