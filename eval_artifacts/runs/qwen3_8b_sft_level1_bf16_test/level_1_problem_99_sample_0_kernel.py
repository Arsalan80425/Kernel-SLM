import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Triplet Margin Loss computation
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, int batch_size, float margin) {
    float sum = 0.0f;
    for (int i = blockIdx.x; i < batch_size; i += gridDim.x) {
        float a = anchor[i * dim];
        float p = positive[i * dim];
        float n = negative[i * dim];
        sum += max(0.0f, (a - p) + margin - n);
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        output[0] = sum / batch_size;
    }
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);
    auto output = torch::empty({}, anchor.options());
    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    triplet_margin_loss_kernel<<<grid_size, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        margin
    );
    return output;
}
"""

cpp_src = """
torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss_extension = load_inline(
    name='triplet_loss_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_margin_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.loss_fn = nn.TripletMarginLoss(margin=margin)

    def forward(self, anchor, positive, negative):
        return triplet_loss_extension.triplet_margin_loss_cuda(anchor, positive, negative, self.loss_fn.margin)