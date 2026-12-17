import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_act_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        
        // LogSumExp (8192 elements)
        float max_val = -INFINITY;
        for (int i = 0; i < 8192; ++i) {
            max_val = fmaxf(max_val, val + i);
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < 8192; ++i) {
            sum_exp += expf(val + i - max_val);
        }
        val = logf(sum_exp) + max_val;

        // LeakyReLU (twice)
        val = fmaxf(val * 0.01f, val);
        val = fmaxf(val * 0.01f, val);

        // GELU (twice)
        float gelu1 = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        float gelu2 = 0.5f * gelu1 * (1.0f + tanhf(0.7978845608f * (gelu1 + 0.044715f * gelu1 * gelu1 * gelu1)));
        output[idx] = gelu2;
    }
}

torch::Tensor fused_act_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_act_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_act_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_act = load_inline(
    name='fused_act',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        x = fused_act.fused_act_cuda(x)
        return x