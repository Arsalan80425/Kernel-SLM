import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused KL divergence computation
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* output, int batch_size, int input_size) {
    extern __shared__ float sdata[];

    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;

    // Each thread processes input_size elements
    float sum_pred = 0.0f;
    float sum_target = 0.0f;

    for (int i = tid; i < input_size; i += blockDim.x) {
        int idx = batch_idx * input_size + i;
        float p = predictions[idx];
        float t = targets[idx];
        sum_pred += p;
        sum_target += t;
    }

    // Warp-level reduction
    sum_pred = warp_reduce_sum(sum_pred);
    sum_target = warp_reduce_sum(sum_target);

    __shared__ float shared_sum_pred[WARP_SIZE];
    __shared__ float shared_sum_target[WARP_SIZE];

    if (tid < WARP_SIZE) {
        shared_sum_pred[tid] = sum_pred;
        shared_sum_target[tid] = sum_target;
    }

    __syncthreads();

    if (tid == 0) {
        float total_sum_pred = warp_reduce_sum(shared_sum_pred[0]);
        float total_sum_target = warp_reduce_sum(shared_sum_target[0]);

        // Compute KL divergence
        float kl = 0.0f;
        for (int i = tid; i < input_size; i += blockDim.x) {
            int idx = batch_idx * input_size + i;
            float p = predictions[idx];
            float t = targets[idx];
            if (p > 0.0f) {
                kl += p * (logf(p) - logf(t));
            }
        }

        kl = warp_reduce_sum(kl);

        // Final reduction
        float total_kl = warp_reduce_sum(kl);

        // Compute batch mean
        if (tid == 0) {
            *output = total_kl / (total_sum_pred * total_sum_target);
        }
    }
}

torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = predictions.size(0);
    int input_size = predictions.numel() / batch_size;

    auto output = torch::empty(batch_size, predictions.options());

    const int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);

    size_t shared_mem_size = 2 * WARP_SIZE * sizeof(float);
    kl_div_kernel<<<grid, block, shared_mem_size>>>(
        predictions.contiguous().data_ptr<float>(),
        targets.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size
    );

    return output.mean();
}
"""

cpp_src = """
torch::Tensor kl_div_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the custom CUDA extension
kl_div_extension = load_inline(
    name='kl_div_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['kl_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return kl_div_extension.kl_div_cuda(predictions, targets)