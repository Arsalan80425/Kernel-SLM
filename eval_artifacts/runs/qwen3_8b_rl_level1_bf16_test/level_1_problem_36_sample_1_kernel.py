import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

__global__ void rms_norm_kernel(const float* input, float* output, float* sum_rms, int B, int F, int S) {
    int batch = blockIdx.x;
    int spatial = blockIdx.y;
    int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    // Load feature elements into shared memory
    for (int f = tid; f < F; f += blockDim.x) {
        int idx = batch * F * S + f * S + spatial;
        s_sum[f] = __ldg(input + idx);
    }
    __syncthreads();

    // Compute sum of squares
    for (int f = tid; f < F; f += blockDim.x) {
        s_sum[f] = s_sum[f] * s_sum[f];
    }
    __syncthreads();

    // Block reduction for sum
    float sum = 0.0f;
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sum = s_sum[0];
    }
    __syncthreads();

    // Compute RMS and normalize
    float rms = rsqrtf(sum / F + 1e-5f);
    for (int f = tid; f < F; f += blockDim.x) {
        int idx = batch * F * S + f * S + spatial;
        output[idx] = __ldg(input + idx) * rms;
    }
}

torch::Tensor rms_norm_cuda(torch::Tensor input, float eps) {
    int B = input.size(0);
    int F = input.size(1);
    int S = input.numel() / (B * F);
    auto output = torch::empty_like(input);
    auto sum_rms = torch::empty({B, S}, input.options());

    dim3 grid(B, S);
    dim3 block(F);
    size_t shmem = F * sizeof(float);
    
    rms_norm_kernel<<<grid, block, shmem>>>(
        input.contiguous().view(B, F, S).data_ptr<float>(),
        output.data_ptr<float>(),
        sum_rms.data_ptr<float>(),
        B, F, S
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rms_norm_cuda(torch::Tensor input, float eps);
"""

# Load the CUDA extension
rms_norm = load_inline(
    name='rms_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['rms_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm.rms_norm_cuda(x, self.eps)