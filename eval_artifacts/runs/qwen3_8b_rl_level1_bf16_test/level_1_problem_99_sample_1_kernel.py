import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, int batch_size, int dim, float margin) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const float* a = anchor + idx * dim;
    const float* p = positive + idx * dim;
    const float* n = negative + idx * dim;

    float sum_ap = 0.0f;
    float sum_an = 0.0f;

    for (int i = 0; i < dim; ++i) {
        float diff_ap = a[i] - p[i];
        sum_ap += diff_ap * diff_ap;

        float diff_an = a[i] - n[i];
        sum_an += diff_an * diff_an;
    }

    float loss = fmaxf(0.0f, margin + sum_ap - sum_an);
    output[idx] = loss;
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);
    
    auto output = torch::empty(batch_size, anchor.options());
    
    const int block_size = 256;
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

# Compile and load the CUDA extension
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
        self.loss_fn = nn.TripletMarginLoss(margin=margin)  # Maintain original submodule for state_dict compatibility

    def forward(self, anchor, positive, negative):
        return triplet_loss_extension.triplet_margin_loss_cuda(anchor, positive, negative, self.loss_fn.margin)