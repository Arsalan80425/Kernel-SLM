import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused batchnorm, add, divide, and Swish
source = """
#include <torch/extension.h>

__global__ void fused_bn_add_div_swish_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    const float* bias,
    float divide_value,
    float* output,
    int N,
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    float sum = 0.0f;
    for (int n = 0; n < N; ++n) {
        int idx = n * C + c;
        float x = input[idx];
        float normalized = (x - mean) * inv_std;
        normalized = normalized * gamma[c] + beta[c];
        normalized += bias[c];
        normalized /= divide_value;
        output[idx] = normalized * (1.0f + tanhf(normalized));
        sum += output[idx];
    }

    __shared__ float s_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    s_sum[lane] = (threadIdx.x < N) ? sum : 0.0f;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            s_sum[lane] += s_sum[lane + s];
        }
        __syncthreads();
    }

    if (lane == 0) {
        s_sum[0] /= N;
        mean = s_sum[0];
        var = 0.0f;
        for (int n = 0; n < N; ++n) {
            int idx = n * C + c;
            float x = input[idx];
            float normalized = (x - mean) * inv_std;
            normalized = normalized * gamma[c] + beta[c];
            normalized += bias[c];
            normalized /= divide_value;
            var += (normalized - s_sum[0]) * (normalized - s_sum[0]);
        }
        var /= N;
        running_mean[c] = mean;
        running_var[c] = var;
    }
}

torch::Tensor fused_bn_add_div_swish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    torch::Tensor bias,
    float divide_value
) {
    int N = input.size(0);
    int C = input.size(1);
    auto output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = (C + block_size - 1) / block_size;

    fused_bn_add_div_swish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        bias.data_ptr<float>(),
        divide_value,
        output.data_ptr<float>(),
        N,
        C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_add_div_swish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    torch::Tensor bias,
    float divide_value
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_add_div_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.divide_value = divide_value

    def forward(self, x):
        return fused_ops.fused_bn_add_div_swish_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.bias,
            self.divide_value
        )