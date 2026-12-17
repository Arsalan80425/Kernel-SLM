import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(
    const float* anchor,
    const float* positive,
    const float* negative,
    float* output,
    int batch_size,
    int dim,
    float margin
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float anchor_pos = 0.0f;
        for (int i = 0; i < dim; ++i) {
            int anchor_idx = idx * dim + i;
            int positive_idx = idx * dim + i;
            int negative_idx = idx * dim + i;
            anchor_pos += (anchor[anchor_idx] - positive[positive_idx]) * (anchor[anchor_idx] - positive[positive_idx]);
        }
        anchor_pos = sqrtf(anchor_pos);

        float anchor_neg = 0.0f;
        for (int i = 0; i < dim; ++i) {
            int anchor_idx = idx * dim + i;
            int positive_idx = idx * dim + i;
            int negative_idx = idx * dim + i;
            anchor_neg += (anchor[anchor_idx] - negative[negative_idx]) * (anchor[anchor_idx] - negative[negative_idx]);
        }
        anchor_neg = sqrtf(anchor_neg);

        float loss = fmaxf(anchor_pos - anchor_neg + margin, 0.0f);
        output[idx] = loss;
    }
}

torch::Tensor triplet_margin_loss_cuda(
    torch::Tensor anchor,
    torch::Tensor positive,
    torch::Tensor negative,
    float margin
) {
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);
    auto output = torch::empty(batch_size, anchor.options());

    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;

    triplet_margin_loss_kernel<<<grid_size, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim,
        margin
    );

    return output;
}
"""

cpp_src = """
torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss_cuda = load_inline(
    name='triplet_loss_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_margin_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        return triplet_loss_cuda.triplet_margin_loss_cuda(anchor, positive, negative, self.margin)