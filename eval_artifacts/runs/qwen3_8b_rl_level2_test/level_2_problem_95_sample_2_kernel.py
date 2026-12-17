import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, const float* add_value, float* output, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * K) return;

    const int n = idx / K;
    const int k = idx % K;

    float val = input[n * K + k] + add_value[k];

    // Swish: x * sigmoid(x)
    float swish = val * (1.0f / (1.0f + expf(-val)));

    // Tanh
    float tanh_val = tanhf(swish);

    // GELU: tanh(x * (sqrt(2/pi) * (x + 0.044715 * x^3)))
    float gelu = tanhf(0.7978845608f * (val + 0.044715f * val * val * val));

    // Hardtanh: clamp between -1 and 1
    output[n * K + k] = fminf(fmaxf(gelu, -1.0f), 1.0f);
}

torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor add_value) {
    auto output = torch::empty_like(input);
    const int N = input.size(0);
    const int K = input.size(1);
    const int total_elements = N * K;

    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    fused_activation_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        add_value.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor add_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))

    def forward(self, x):
        x = self.matmul(x)
        return fused_ops.fused_activation_cuda(x, self.add_value)