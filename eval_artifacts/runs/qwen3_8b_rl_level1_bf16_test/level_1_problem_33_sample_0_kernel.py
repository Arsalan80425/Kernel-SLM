import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void batchnorm2d_kernel(const float* input, float* output, const float* gamma, const float* beta, const float* running_mean, const float* running_var, float eps, int N, int C, int H, int W) {
    int n = blockIdx.x / C;
    int c = blockIdx.x % C;
    int tid = threadIdx.x;

    if (n >= N || c >= C) return;

    int total_elements = H * W;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < total_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = ((n * C + c) * H + h) * W + w;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    __shared__ float s_sum[256], s_sum_sq[256];
    s_sum[tid] = sum;
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sum_sq[tid] += s_sum_sq[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mean = s_sum[0] / total_elements;
        float var = (s_sum_sq[0] / total_elements) - (mean * mean);
        running_mean[c] = mean;
        running_var[c] = var;
    }
    __syncthreads();

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    for (int i = tid; i < total_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = ((n * C + c) * H + h) * W + w;
        float val = input[idx];
        float normalized = (val - mean) * inv_std;
        output[idx] = normalized * gamma[c] + beta[c];
    }
}

torch::Tensor batchnorm2d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    dim3 grid(N * C);
    dim3 block(256);

    batchnorm2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm2d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

batchnorm_extension = load_inline(
    name='batchnorm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['batchnorm2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return batchnorm_extension.batchnorm2d_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )