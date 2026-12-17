import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear + subtract + multiply + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_linear_act_kernel(const float* input, const float* weight, const float* bias,
                                        float subtract_value, float multiply_value, float* output,
                                        int batch_size, int in_features, int out_features) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < in_features; i += stride) {
        sum += input[row * in_features + i] * weight[i * out_features + row];
    }
    sum += bias[row];

    // Block-wide sum using shared memory
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        sum = sdata[0];
    }
    __syncthreads();

    // Apply operations and write output
    for (int i = tid; i < out_features; i += stride) {
        float val = sum * multiply_value - subtract_value;
        output[row * out_features + i] = fmaxf(val, 0.0f);
    }
}

torch::Tensor fused_linear_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    float subtract_value, float multiply_value) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());
    const int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);

    fused_linear_act_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_value,
        multiply_value,
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    float subtract_value, float multiply_value);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_act_cuda(
            x, self.linear.weight, self.linear.bias,
            self.subtract_value, self.multiply_value
        )