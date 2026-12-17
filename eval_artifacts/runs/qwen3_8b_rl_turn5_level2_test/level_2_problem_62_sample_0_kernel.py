import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, group norm, leaky ReLU, and element-wise sum
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                 int M, int K, int N, int group_size, float eps, float negative_slope) {
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = M * N;
    if (thread_idx >= total_elements) return;

    int element_idx = thread_idx;
    int m = element_idx / N;
    int n = element_idx % N;

    // Linear layer computation
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = m * K + k;
        sum += input[input_idx] * weight[k];
    }
    sum += bias[n];

    // Group normalization
    int group_id = n / group_size;
    int c_in_group = n % group_size;

    float sum_sq = 0.0f;
    for (int k = 0; k < K; ++k) {
        int input_idx = m * K + k;
        float val = input[input_idx] * weight[k] + bias[n];
        sum_sq += val * val;
    }

    float mean = sum / K;
    float var = sum_sq / K - mean * mean;
    float inv_std = rsqrtf(var + eps);

    // Leaky ReLU and element-wise sum
    float x = (sum + bias[n] - mean) * inv_std;
    float leaky = x > 0 ? x : x * negative_slope;
    output[element_idx] = leaky + leaky;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                             int group_size, float eps, float negative_slope) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());
    int total_elements = M * N;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, K, N, group_size, eps, negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                             int group_size, float eps, float negative_slope);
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
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.fc.weight,
            self.fc.bias,
            self.gn.num_groups,
            self.gn.eps,
            self.leaky_relu.negative_slope
        )