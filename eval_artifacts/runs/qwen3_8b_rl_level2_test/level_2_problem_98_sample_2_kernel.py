import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + avg_pool + gelu + scale + max reduction
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* matmul_weights, const float* matmul_bias, const float* input, float* output, 
                             float scale_factor, int batch_size, int in_features, int out_features, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int b = idx / out_features;
    int f = idx % out_features;

    float sum = 0.0f;
    for(int i=0; i<kernel_size; ++i) {
        int input_idx = b * in_features + f * kernel_size + i;
        sum += input[input_idx];
    }

    float avg = sum / kernel_size;
    float gelu = 0.5f * avg * (1.0f + tanhf(0.7978845608f * (avg + 0.044715f * avg * avg * avg)));

    output[idx] = gelu * scale_factor;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias, 
                             float scale_factor, int kernel_size) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = matmul_weights.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());
    int total_elements = batch_size * out_features;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scale_factor,
        batch_size,
        in_features,
        out_features,
        kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor matmul_weights, torch::Tensor matmul_bias, 
                             float scale_factor, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.matmul(x)
        x = fused_ops.fused_ops_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scale_factor,
            self.avg_pool.kernel_size[0]
        )
        return x