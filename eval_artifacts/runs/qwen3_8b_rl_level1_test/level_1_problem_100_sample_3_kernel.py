import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused hinge loss computation
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float prod = predictions[idx] * targets[idx];
        float val = fmaxf(0.0f, 1.0f - prod);
        output[idx] = val;
    }
}

__global__ void reduction_kernel(const float* input, float* output, int size) {
    extern __shared__ float sdata[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        sdata[threadIdx.x] = input[idx];
    } else {
        sdata[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[0] = sdata[0] / size;
    }
}

torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    auto output = torch::empty_like(predictions);
    int batch_size = predictions.size(0);
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    
    hinge_loss_kernel<<<grid_size, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size
    );

    auto sum_output = torch::empty({1}, predictions.options());
    reduction_kernel<<<1, block_size, block_size * sizeof(float)>>>(
        output.data_ptr<float>(),
        sum_output.data_ptr<float>(),
        batch_size
    );

    return sum_output;
}
"""

cpp_src = """
torch::Tensor hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
hinge_loss_ext = load_inline(
    name='hinge_loss_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return hinge_loss_ext.hinge_loss_cuda(predictions, targets)