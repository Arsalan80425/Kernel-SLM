import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused cross entropy loss
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>

__global__ void cross_entropy_kernel(const float* predictions, const int* targets, float* output, int num_samples, int num_classes) {
    extern __shared__ float smem[];
    float* thread_sum = smem + threadIdx.x;
    float* block_sum = smem + blockDim.x * 2;

    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= num_samples) return;

    float max_val = -INFINITY;
    for (int i = 0; i < num_classes; ++i) {
        max_val = fmaxf(max_val, predictions[sample * num_classes + i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < num_classes; ++i) {
        float val = predictions[sample * num_classes + i] - max_val;
        sum += expf(val);
    }
    float log_sum = logf(sum);

    float loss = -logf(expf(predictions[sample * num_classes + targets[sample]] - max_val) / sum);
    thread_sum[threadIdx.x] = loss;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            thread_sum[threadIdx.x] += thread_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        block_sum[blockIdx.x] = thread_sum[0];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            float total_loss = block_sum[0];
            for (int s = blockDim.x/2; s > 0; s >>= 1) {
                total_loss += thread_sum[s];
                __syncthreads();
            }
            *output = total_loss / num_samples;
        }
    }
}

torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int num_samples = predictions.size(0);
    int num_classes = predictions.size(1);
    torch::Tensor output = torch::empty({}, predictions.options());

    int block_size = 256;
    dim3 grid((num_samples + block_size - 1) / block_size);
    size_t shared_mem = block_size * sizeof(float);

    cross_entropy_kernel<<<grid, block_size, shared_mem>>>(
        predictions.const_data_ptr<float>(),
        targets.const_data_ptr<int64_t>(),
        output.mutable_data_ptr<float>(),
        num_samples,
        num_classes
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""

cpp_src = """
torch::Tensor cross_entropy_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
cross_entropy_cuda = load_inline(
    name='cross_entropy_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cross_entropy_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return cross_entropy_cuda.cross_entropy_cuda(predictions, targets)