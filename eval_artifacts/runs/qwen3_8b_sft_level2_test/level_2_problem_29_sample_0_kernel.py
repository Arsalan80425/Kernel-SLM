import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + Mish + Mish
source = """
#include <torch/extension.h>
#include <math.h>

__global__ void mish_mish_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                 int in_features, int out_features, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int b = idx / out_features;
    int f = idx % out_features;

    float sum = 0.0f;
    for(int i=0; i<in_features; ++i) {
        sum += input[b * in_features + i] * weight[i * out_features + f];
    }
    float linear = sum + bias[f];

    // First Mish
    float x = linear;
    float softplus = log1pf(expf(x));
    float mish1 = x * tanhf(softplus);

    // Second Mish
    x = mish1;
    softplus = log1pf(expf(x));
    float mish2 = x * tanhf(softplus);

    output[idx] = mish2;
}

torch::Tensor mish_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == weight.size(0), "Input size mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(1), "Bias size mismatch");

    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(1);
    
    auto output = torch::empty({batch_size, out_features}, input.options());
    
    int total_elements = batch_size * out_features;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    mish_mish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor mish_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
mish_mish_extension = load_inline(
    name='mish_mish_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return mish_mish_extension.mish_mish_cuda(x, self.linear.weight, self.linear.bias)