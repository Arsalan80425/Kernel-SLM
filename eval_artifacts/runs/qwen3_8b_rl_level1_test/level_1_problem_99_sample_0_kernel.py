import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_loss_kernel(const float* anchor, const float* positive, const float* negative, float margin, float* output, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float loss = fmaxf(0.0f, (positive[idx] - anchor[idx]) - negative[idx] + margin);
        output[idx] = loss;
    }
}

torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    auto output = torch::empty({batch_size}, anchor.options());
    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    triplet_loss_kernel<<<grid_size, block_size>>>(anchor.data_ptr<float>(), positive.data_ptr<float>(), negative.data_ptr<float>(), margin, output.data_ptr<float>(), batch_size);
    return output;
}
"""

cpp_src = """
torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss = load_inline(
    name='triplet_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.loss_fn = nn.TripletMarginLoss(margin=margin)

    def forward(self, anchor, positive, negative):
        return triplet_loss.triplet_loss_cuda(anchor, positive, negative, self.loss_fn.margin)