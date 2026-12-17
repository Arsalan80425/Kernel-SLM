import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for optimized operations
source = """
#include <torch/extension.h>

__global__ void bmm_kernel(const float* x, const float* weight, float* output, int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += x[row * K + k] * weight[k * N];
    }
    output[row] = sum;
}

__global__ void instance_norm_kernel(const float* input, float* output, float* mean, float* var, int N, int H, int W, float eps) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;

    float sum = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int w = 0; w < W; ++w) {
            int idx = n * H * W + h * W + w;
            sum += input[idx];
        }
    }
    mean[h] = sum / (N * W);

    sum = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int w = 0; w < W; ++w) {
            int idx = n * H * W + h * W + w;
            sum += (input[idx] - mean[h]) * (input[idx] - mean[h]);
        }
    }
    var[h] = sum / (N * W) + eps;

    for (int n = 0; n < N; ++n) {
        for (int w = 0; w < W; ++w) {
            int idx = n * H * W + h * W + w;
            output[idx] = (input[idx] - mean[h]) / sqrtf(var[h]);
        }
    }
}

__global__ void fused_ops_kernel(const float* x, const float* y, float* output, int B, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * F) return;

    int b = idx / F;
    int f = idx % F;

    float sum = 0.0f;
    for (int i = 0; i < F; ++i) {
        sum += x[b * F + i] * y[b * F + i];
    }
    output[b * F + f] = sum;
}

torch::Tensor bmm_cuda(torch::Tensor x, torch::Tensor weight) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    torch::Tensor output = torch::empty({M}, x.options());
    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    bmm_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), M, K, N);
    return output;
}

torch::Tensor instance_norm_cuda(torch::Tensor input, float eps) {
    int N = input.size(0);
    int H = input.size(1);
    int W = input.size(2);

    torch::Tensor output = torch::empty_like(input);
    torch::Tensor mean = torch::empty({H}, input.options());
    torch::Tensor var = torch::empty({H}, input.options());

    int block_size = 256;
    int grid_size = (H + block_size - 1) / block_size;

    instance_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(),
                                                    mean.data_ptr<float>(), var.data_ptr<float>(), N, H, W, eps);
    return output;
}

torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y) {
    int B = x.size(0);
    int F = x.size(1);

    torch::Tensor output = torch::empty({B, F}, x.options());
    int block_size = 256;
    int grid_size = (B * F + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), output.data_ptr<float>(), B, F);
    return output;
}
"""

cpp_src = """
torch::Tensor bmm_cuda(torch::Tensor x, torch::Tensor weight);
torch::Tensor instance_norm_cuda(torch::Tensor input, float eps);
torch::Tensor fused_ops_cuda(torch::Tensor x, torch::Tensor y);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['bmm_cuda', 'instance_norm_cuda', 'fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        x = fused_ops.bmm_cuda(x, self.bmm.weight)
        x = fused_ops.instance_norm_cuda(x, self.instance_norm.eps)
        x = fused_ops.fused_ops_cuda(x, y)
        return x