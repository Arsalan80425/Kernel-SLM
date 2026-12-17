import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + Mish + Mish
source = """
#include <torch/extension.h>

__global__ void mish_mish_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                 int in_features, int out_features, int batch_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int index = row * in_features + tid;

    if (row >= batch_size || tid >= in_features) return;

    float sum = 0.0f;
    for (int i = tid; i < in_features; i += blockDim.x) {
        sum += input[row * in_features + i] * weight[i * out_features + (row % batch_size) * in_features + tid];
    }
    sum += bias[tid];

    // First Mish
    float x = sum;
    float s = log1pf(expf(x));
    float t = tanhf(s);
    float mish1 = x * t;

    // Second Mish
    x = mish1;
    s = log1pf(expf(x));
    t = tanhf(s);
    output[index] = x * t;
}

torch::Tensor mish_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int in_features, int out_features, int batch_size) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == in_features, "Input features mismatch");
    TORCH_CHECK(weight.size(1) == in_features, "Weight features mismatch");
    TORCH_CHECK(bias.size(0) == out_features, "Bias size mismatch");

    auto output = torch::empty({batch_size, out_features}, input.options());
    int num_blocks = batch_size * out_features;
    int block_size = 256;

    mish_mish_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mish_mish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int in_features, int out_features, int batch_size);
"""

# Load the CUDA extension
mish_mish_ext = load_inline(
    name='mish_mish_ext',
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
        return mish_mish_ext.mish_mish_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.linear.in_features,
            self.linear.out_features,
            x.size(0)
        )