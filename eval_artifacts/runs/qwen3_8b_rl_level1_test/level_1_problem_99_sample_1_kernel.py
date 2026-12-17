import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for TripletMarginLoss
source = """
#include <torch/extension.h>

__global__ void triplet_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, 
                                    int batch_size, int dim, float margin) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float a = anchor[idx * dim];
    float p = positive[idx * dim];
    float n = negative[idx * dim];

    float dist_ap = (a - p) * (a - p);
    float dist_an = (a - n) * (a - n);

    float loss = fmaxf(0.0f, (fminf(dist_ap, dist_an) - dist_ap + margin));
    output[idx] = loss;
}

torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);
    auto output = torch::zeros({batch_size}, anchor.options());

    const int block_size = 256;
    int num_blocks = (batch_size + block_size - 1) / block_size;

    triplet_loss_kernel<<<num_blocks, block_size>>>(
        anchor.contiguous().data_ptr<float>(),
        positive.contiguous().data_ptr<float>(),
        negative.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, dim, margin
    );

    return output.sum();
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
        self.margin = margin  # Keep original parameter name for state dict compatibility

    def forward(self, anchor, positive, negative):
        return triplet_loss_ext.triplet_loss_cuda(anchor, positive, negative, self.margin)