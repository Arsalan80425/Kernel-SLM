import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused linear + sigmoid, linear, and logsumexp
source = """
#include <torch/extension.h>

__global__ void linear_sigmoid_kernel(const float* input, const float* weight, const float* bias, float* output, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += input[idx * K + k] * weight[k];
        }
        sum += bias[0];
        output[idx] = 1.0f / (1.0f + expf(-sum));
    }
}

torch::Tensor linear_sigmoid_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    torch::Tensor output = torch::empty({M}, input.options());
    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    linear_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K
    );
    return output;
}

__global__ void linear_kernel(const float* input, const float* weight, const float* bias, float* output, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += input[idx * K + k] * weight[k];
        }
        sum += bias[0];
        output[idx] = sum;
    }
}

torch::Tensor linear_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    torch::Tensor output = torch::empty({M}, input.options());
    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;
    linear_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K
    );
    return output;
}

__global__ void logsumexp_kernel(const float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float max_val = -INFINITY;
        for (int i = idx; i < N; i += blockDim.x) {
            max_val = fmaxf(max_val, input[i]);
        }
        float sum = 0.0f;
        for (int i = idx; i < N; i += blockDim.x) {
            sum += expf(input[i] - max_val);
        }
        output[idx] = max_val + logf(sum);
    }
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    torch::Tensor output = torch::empty({N}, input.options());
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    logsumexp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N
    );
    return output;
}
"""

cpp_src = """
torch::Tensor linear_sigmoid_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor linear_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
torch::Tensor logsumexp_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['linear_sigmoid_cuda', 'linear_cuda', 'logsumexp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = custom_ops.linear_sigmoid_cuda(x, self.linear1.weight, self.linear1.bias)
        x = custom_ops.linear_cuda(x, self.linear2.weight, self.linear2.bias)
        x = custom_ops.logsumexp_cuda(x)
        return x