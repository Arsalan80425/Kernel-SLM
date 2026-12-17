import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused hinge loss computation
source = """
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int num_elements, int num_classes) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elements; i += blockDim.x * gridDim.x) {
        int batch = i / num_classes;
        int class_idx = i % num_classes;
        float prediction = predictions[batch * num_classes + class_idx];
        float target = targets[batch];
        float val = 1.0f - prediction * target;
        val = fmaxf(val, 0.0f);
        sum += val;
    }

    __shared__ float shared_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shared_sum[lane] = (wid < (num_elements + 31) / 256) ? sum : 0.0f;
    __syncthreads();

    sum = (threadIdx.x < (num_elements + 31) / 256) ? shared_sum[lane] : 0.0f;
    __syncthreads();

    if (wid == 0) {
        sum = (threadIdx.x < (num_elements + 31) / 256) ? sum : 0.0f;
        __syncthreads();
        sum = (threadIdx.x < (num_elements + 31) / 256) ? sum : 0.0f;
        __syncthreads();
        sum = (threadIdx.x < (num_elements + 31) / 256) ? sum : 0.0f;
        __syncthreads();
        sum = (threadIdx.x < (num_elements + 31) / 256) ? sum : 0.0f;
        __syncthreads();

        if (lane == 0) {
            output[0] = sum / num_elements;
        }
    }
}

torch::Tensor fused_hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets) {
    int batch_size = targets.size(0);
    int num_classes = predictions.size(1);
    int num_elements = batch_size * num_classes;

    auto output = torch::empty({}, predictions.options());
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    hinge_loss_kernel<<<grid_size, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), num_elements, num_classes);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_hinge_loss_cuda(torch::Tensor predictions, torch::Tensor targets);
"""

# Load the CUDA extension
fused_hinge_loss = load_inline(
    name='fused_hinge_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hinge_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        return fused_hinge_loss.fused_hinge_loss_cuda(predictions, targets)