import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GroupNorm CUDA kernel
source = """
#include <torch/extension.h>

__global__ void groupnorm_kernel(const float* input, float* output, const float* gamma, const float* beta,
                                 int B, int C, int G, int C_per_G, int H, int W, float eps, float* sum, float* sum_sq,
                                 int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    // Compute group index
    int g = c / C_per_G;
    int c_in_group = c % C_per_G;

    // Calculate group start index
    int start = n * G * C_per_G * H * W + g * C_per_G * H * W + c_in_group * H * W;
    int end = start + H * W;

    float s = 0.0f, sq = 0.0f;
    for (int i = start; i < end; i += blockDim.x * gridDim.x) {
        float val = input[i];
        s += val;
        sq += val * val;
    }

    // Atomic operations for reduction
    __shared__ float s_shared[256];
    __shared__ float sq_shared[256];

    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    s_shared[lane] = s;
    sq_shared[lane] = sq;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (lane < s) {
            s_shared[lane] += s_shared[lane + s];
            sq_shared[lane] += sq_shared[lane + s];
        }
        __syncthreads();
    }

    if (lane == 0) {
        atomicAdd(&sum[wid], s_shared[0]);
        atomicAdd(&sum_sq[wid], sq_shared[0]);
    }

    __syncthreads();

    if (wid == 0 && lane == 0) {
        float mean = sum_shared[0] / C_per_G;
        float var = (sum_sq_shared[0] / C_per_G) - (mean * mean);
        sum_shared[0] = mean;
        sum_sq_shared[0] = var;
    }

    __syncthreads();

    if (wid == 0 && lane == 0) {
        sum_shared[0] = sum_shared[0] / C_per_G;
        sum_sq_shared[0] = sum_sq_shared[0] / C_per_G;
    }

    __syncthreads();

    float mean = sum_shared[0];
    float var = sum_sq_shared[0];

    // Normalize and apply affine
    int output_idx = n * C * H * W + c * H * W + h * W + w;
    float normalized = (input[output_idx] - mean) / sqrtf(var + eps);
    output[output_idx] = gamma[g] * normalized + beta[g];
}

torch::Tensor groupnorm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int B = input.size(0);
    int C = input.size(1);
    int G = num_groups;
    int C_per_G = C / G;
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = B * C * H * W;

    auto output = torch::empty_like(input);
    auto sum = torch::zeros({G * H * W}, input.options());
    auto sum_sq = torch::zeros({G * H * W}, input.options());

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    groupnorm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        B, C, G, C_per_G, H, W, eps,
        sum.mutable_data_ptr<float>(),
        sum_sq.mutable_data_ptr<float>(),
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor groupnorm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
groupnorm_cuda = load_inline(
    name='groupnorm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return groupnorm_cuda.groupnorm_cuda(x, self.gn.num_groups, self.gn.weight, self.gn.bias, self.gn.eps)