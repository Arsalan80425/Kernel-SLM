import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_gn_leaky_relu_add_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    float eps,
    float negative_slope,
    int N,
    int C,
    int H,
    int W,
    int group_size
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h = blockIdx.z;

    if (n >= N || c >= C || h >= H) return;

    int num_elements = W / group_size;
    float sum_sq = 0.0f;

    // Compute sum of squares
    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int idx = n * C * H * W + c * H * W + h * W + i;
        float val = input[idx];
        sum_sq += val * val;
    }

    sum_sq = warp_reduce_sum(sum_sq);

    if (threadIdx.x == 0) {
        float mean = sum_sq / num_elements;
        float inv_std = rsqrtf(mean + eps);
        float gamma_val = gamma[c];
        float beta_val = beta[c];
        float slope = negative_slope;
        float inv_std_gamma = gamma_val * inv_std;
    }

    // Apply normalization, activation, and add
    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int idx = n * C * H * W + c * H * W + h * W + i;
        float val = input[idx];
        float normalized = (val * inv_std_gamma) + beta_val;
        float activated = (normalized > 0) ? normalized : normalized * slope;
        output[idx] = activated + activated;
    }
}

torch::Tensor fused_gn_leaky_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float negative_slope
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = W / gamma.size(0);

    auto output = torch::empty_like(input);

    dim3 grid(N, C, H);
    dim3 block(256);

    fused_gn_leaky_relu_add_kernel<<<grid, block>>>(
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
torch::Tensor fused_gn_leaky_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float negative_slope
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gn_leaky_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return fused_ops.fused_gn_leaky_relu_add_cuda(
            self.fc(x),
            self.gn.weight,
            self.gn.bias,
            self.gn.eps,
            self.leaky_relu.negative_slope
        )