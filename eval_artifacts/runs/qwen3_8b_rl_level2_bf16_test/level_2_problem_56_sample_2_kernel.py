import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused sigmoid sum CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_sigmoid_sum_kernel(const float* input, float* output, int num_elements, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float sum = 0.0f;
        for (int i = idx * num_elements; i < (idx + 1) * num_elements; i += blockDim.x * gridDim.x) {
            float val = input[i];
            sum += 1.0f / (1.0f + expf(-val));
        }
        output[idx] = sum;
    }
}

torch::Tensor fused_sigmoid_sum_cuda(torch::Tensor input) {
    auto output = torch::empty({input.size(0), 1}, input.options());
    int batch_size = input.size(0);
    int num_elements = input.size(1);
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    fused_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        batch_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_sigmoid_sum_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        x = self.linear(x)
        return fused_ops.fused_sigmoid_sum_cuda(x)