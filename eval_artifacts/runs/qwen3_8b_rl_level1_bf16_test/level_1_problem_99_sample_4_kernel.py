import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_loss_kernel(const float* anchor, const float* positive, const float* negative, float* loss, float margin, int batch_size, int input_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float dist_pos = 0.0f;
        for (int i = 0; i < input_size; ++i) {
            float diff = anchor[idx * input_size + i] - positive[idx * input_size + i];
            dist_pos += diff * diff;
        }
        dist_pos = sqrtf(dist_pos);

        float dist_neg = 0.0f;
        for (int i = 0; i < input_size; ++i) {
            float diff = anchor[idx * input_size + i] - negative[idx * input_size + i];
            dist_neg += diff * diff;
        }
        dist_neg = sqrtf(dist_neg);

        float loss_val = max(0.0f, dist_pos - dist_neg + margin);
        loss[idx] = loss_val;
    }
}

torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int input_size = anchor.size(1);
    torch::Tensor loss = torch::zeros(batch_size, anchor.options());
    const int block_size = 256;
    int num_blocks = (batch_size + block_size - 1) / block_size;
    triplet_loss_kernel<<<num_blocks, block_size>>>(anchor.const_data_ptr<float>(), positive.const_data_ptr<float>(), negative.const_data_ptr<float>(), loss.mutable_data_ptr<float>(), margin, batch_size, input_size);
    return loss;
}
"""

cpp_src = """
torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss_ext = load_inline(
    name='triplet_loss_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin  # Preserve parameter name for state dict compatibility

    def forward(self, anchor, positive, negative):
        return triplet_loss_ext.triplet_loss_cuda(anchor, positive, negative, self.margin)