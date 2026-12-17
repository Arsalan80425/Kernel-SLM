import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused KL divergence kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void kl_div_kernel(const float *predictions, const float *targets, float *output, int batch_size, int N) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float sum_pred = 0.0f;
    float sum_log_pred_target = 0.0f;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float p = predictions[batch_idx * N + i];
        float t = targets[batch_idx * N + i];
        sum_pred += p;
        sum_log_pred_target += logf(p) * t;
    }

    sum_pred = block_reduce_sum(sum_pred);
    sum_log_pred_target = block_reduce_sum(sum_log_pred_target);

    if (threadIdx.x == 0) {
        float log_avg_pred = logf(sum_pred) / batch_size;
        output[batch_idx] = (sum_log_pred_target - sum_pred * log_avg_pred) / batch_size;
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int N = predictions.size(1);
    torch::Tensor output = torch::empty(batch_size, predictions.options());

    const int block_size = 256;
    kl_div_kernel<<<batch_size, block_size>>>(
        predictions.contiguous().data_ptr<float>(),
        targets.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_kl = load_inline(
    name='fused_kl',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['kl_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_kl.kl_div_cuda(predictions, targets)