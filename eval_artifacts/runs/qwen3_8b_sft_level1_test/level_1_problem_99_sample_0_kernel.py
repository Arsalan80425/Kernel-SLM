import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative,
                                          float* output, float margin, int num_triplets, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_triplets) return;

    const float* a = anchor + idx * dim;
    const float* p = positive + idx * dim;
    const float* n = negative + idx * dim;

    float dist_ap = 0.0f;
    float dist_an = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff_ap = a[i] - p[i];
        float diff_an = a[i] - n[i];
        dist_ap += diff_ap * diff_ap;
        dist_an += diff_an * diff_an;
    }

    dist_ap = sqrtf(dist_ap);
    dist_an = sqrtf(dist_an);

    float loss = (dist_ap - dist_an + margin) > 0.0f ? (dist_ap - dist_an + margin) : 0.0f;
    output[idx] = loss;
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int num_triplets = anchor.size(0);
    int dim = anchor.size(1);
    
    auto output = torch::empty(num_triplets, anchor.options());
    
    const int block_size = 256;
    int grid_size = (num_triplets + block_size - 1) / block_size;
    
    triplet_margin_loss_kernel<<<grid_size, block_size>>>(
        anchor.const_data_ptr<float>(),
        positive.const_data_ptr<float>(),
        negative.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        margin,
        num_triplets,
        dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss = load_inline(
    name='triplet_loss',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_margin_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.loss_fn = torch.nn.TripletMarginLoss(margin=margin)

    def forward(self, anchor, positive, negative):
        return triplet_loss.triplet_margin_loss_cuda(anchor, positive, negative, self.loss_fn.margin)