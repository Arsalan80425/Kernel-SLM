import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for optimized operations
source = """
#include <torch/extension.h>

__global__ void group_norm_leaky_relu_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, float negative_slope, int N, int C, int H, int W, int group_size) {
    int group_idx = blockIdx.x;
    int n = group_idx / (C * H * W);
    int c = (group_idx / (H * W)) % C;
    int hw = group_idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    int element_idx = n * C * H * W + c * H * W + h * W + w;
    int group_elements = group_size * H * W;
    int num_elements = (C / group_size) * H * W;

    float sum = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        int idx = element_idx + i * group_elements;
        sum += input[idx];
    }
    float mean = sum / num_elements;

    sum = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        int idx = element_idx + i * group_elements;
        sum += (input[idx] - mean) * (input[idx] - mean);
    }
    float inv_std = rsqrtf(sum / num_elements + eps);

    for (int i = 0; i < num_elements; ++i) {
        int idx = element_idx + i * group_elements;
        float val = (input[idx] - mean) * inv_std * gamma[i] + beta[i];
        val = (val > 0) ? val : val * negative_slope;
        output[idx] = val * 2.0f;
    }
}

torch::Tensor group_norm_leaky_relu_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, float negative_slope) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = C / 16;

    auto output = torch::empty_like(input);
    int total_groups = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_groups + block_size - 1) / block_size;

    group_norm_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        negative_slope,
        N,
        C,
        H,
        W,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_leaky_relu_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, float negative_slope);
"""

# Load the CUDA extension
group_norm_leaky_relu = load_inline(
    name='group_norm_leaky_relu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        x = self.fc(x)
        gamma = self.gn.weight
        beta = self.gn.bias
        x = group_norm_leaky_relu.group_norm_leaky_relu_cuda(x, gamma, beta, self.gn.eps, self.leaky_relu.negative_slope)
        return x