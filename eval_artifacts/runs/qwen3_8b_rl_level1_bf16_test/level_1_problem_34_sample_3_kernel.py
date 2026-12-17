import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for InstanceNorm2d
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void instance_norm_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    float eps,
    int N, int C, int H, int W
) {
    int c = blockIdx.x;
    int num_elements = H * W;
    float sum_x = 0.0f;
    float sum_x2 = 0.0f;

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = ((N * C + c) * H + h) * W + w;
        float val = input[idx];
        sum_x += val;
        sum_x2 += val * val;
    }

    sum_x = block_reduce_sum(sum_x);
    sum_x2 = block_reduce_sum(sum_x2);

    float mean = sum_x / num_elements;
    float var = (sum_x2 - sum_x * mean) / num_elements;

    float inv_std = rsqrtf(var + eps);

    if (threadIdx.x == 0) {
        float gamma_val = gamma[c];
        float beta_val = beta[c];
        shared[0] = mean;
        shared[1] = inv_std;
        shared[2] = gamma_val;
        shared[3] = beta_val;
    }
    __syncthreads();

    float mean_val = shared[0];
    float inv_std_val = shared[1];
    float gamma_val = shared[2];
    float beta_val = shared[3];

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = ((N * C + c) * H + h) * W + w;
        float val = input[idx];
        float normalized = (val - mean_val) * inv_std_val * gamma_val + beta_val;
        output[idx] = normalized;
    }
}

torch::Tensor instance_norm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = C;

    instance_norm_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.contiguous().data_ptr<float>(),
        beta.contiguous().data_ptr<float>(),
        eps,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
instance_norm_cuda = load_inline(
    name='instance_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['instance_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return instance_norm_cuda.instance_norm_cuda(
            x,
            self.inorm.weight,
            self.inorm.bias,
            self.inorm.eps
        )