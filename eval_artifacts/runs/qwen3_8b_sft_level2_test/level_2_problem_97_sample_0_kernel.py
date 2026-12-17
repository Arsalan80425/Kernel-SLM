import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused batch norm, add, divide, and Swish activation
source = """
#include <torch/extension.h>

__global__ void fused_bn_add_div_swish_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    float* running_mean,
    float* running_var,
    float eps,
    float divide_value,
    int C,
    int N,
    float* saved_mean,
    float* saved_var,
    const float* bias,
    int B
) {
    int c = blockIdx.x;
    int n = threadIdx.x;

    if (n >= N) return;

    float x = input[n * C + c];
    float inv_std = 1.0f / sqrtf(running_var[c] + eps);

    // BatchNorm computation
    float normalized = (x - running_mean[c]) * inv_std;
    normalized = normalized * gamma[c] + beta[c];

    // Add bias and divide
    float val = normalized + bias[c];
    val /= divide_value;

    // Swish activation
    val = val * (1.0f / (1.0f + expf(-val)));

    output[n * C + c] = val;
}

torch::Tensor fused_bn_add_div_swish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    float divide_value,
    torch::Tensor saved_mean,
    torch::Tensor saved_var,
    torch::Tensor bias
) {
    auto output = torch::empty_like(input);
    int C = input.size(1);
    int N = input.size(0);
    int B = input.numel() / (C * N);

    dim3 grid(C);
    dim3 block(N);

    fused_bn_add_div_swish_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        divide_value,
        C,
        N,
        saved_mean.mutable_data_ptr<float>(),
        saved_var.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        B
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
    float divide_value,
    torch::Tensor saved_mean,
    torch::Tensor saved_var,
    torch::Tensor bias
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
            self.divide_value,
            self.bn.track_running_stats ? self.bn.running_mean : torch::zeros_like(self.bn.running_mean),
            self.bn.track_running_stats ? self.bn.running_var : torch::zeros_like(self.bn.running_var),
            self.bias
        )