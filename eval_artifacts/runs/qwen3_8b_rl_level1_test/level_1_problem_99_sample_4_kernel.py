import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, int num_triplets, float margin) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_triplets) return;

    float d_ap = 0.0f, d_an = 0.0f;
    for (int i = 0; i < dim; ++i) {
        int idx = index * dim * 3 + i;
        float a = anchor[idx];
        float p = positive[idx];
        float n = negative[idx];
        d_ap += (a - p) * (a - p);
        d_an += (a - n) * (a - n);
    }

    float d_ap_sq = sqrtf(d_ap);
    float d_an_sq = sqrtf(d_an);
    float loss = fmaxf(d_ap_sq - d_an_sq + margin, 0.0f);
    output[index] = loss;
}

torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int num_triplets = anchor.size(0);
    auto output = torch::empty(num_triplets, anchor.options());
    int block_size = 256;
    int grid_size = (num_triplets + block_size - 1) / block_size;
    triplet_loss_kernel<<<grid_size, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        num_triplets,
        margin
    );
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
        self.margin = margin

    def forward(self, anchor, positive, negative):
        return triplet_loss.triplet_loss_cuda(anchor, positive, negative, self.margin)