import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU and Softmax
source = """
#include <torch/extension.h>

__global__ void fused_gelu_softmax_kernel(const float* input, float* output, int num_rows, int features) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    // Compute GELU and store in shared memory
    __shared__ float shared[1024];
    int idx = threadIdx.x;
    float x = input[row * features + idx];
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    shared[idx] = gelu;
    __syncthreads();

    // Compute row max
    float max_val = -INFINITY;
    for (int s = idx; s < features; s += blockDim.x) {
        max_val = fmaxf(max_val, shared[s]);
    }
    __syncthreads();
    max_val = (blockIdx.x == 0) ? max_val : 0.0f;
    __syncthreads();

    // Compute softmax
    for (int s = idx; s < features; s += blockDim.x) {
        float exp_val = expf(shared[s] - max_val);
        output[row * features + s] = exp_val / (expf(shared[s] - max_val) + expf(shared[s] - max_val));
    }
}

torch::Tensor fused_gelu_softmax_cuda(torch::Tensor input) {
    int num_rows = input.size(0);
    int features = input.size(1);
    auto output = torch::empty_like(input);
    
    const int block_size = 1024;
    int grid_size = (num_rows + block_size - 1) / block_size;
    
    fused_gelu_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_rows,
        features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_gelu_softmax_cuda(self.linear(x))