import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, 
                                          int batch_size, int input_dim, float margin) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const float* a = anchor + idx * input_dim;
    const float* p = positive + idx * input_dim;
    const float* n = negative + idx * input_dim;

    float sum_ap = 0.0f, sum_an = 0.0f;
    for (int i = 0; i < input_dim; ++i) {
        float diff_ap = a[i] - p[i];
        float diff_an = a[i] - n[i];
        sum_ap += diff_ap * diff_ap;
        sum_an += diff_an * diff_an;
    }

    float dist_ap = sqrtf(sum_ap);
    float dist_an = sqrtf(sum_an);

    float loss = dist_ap - dist_an + margin;
    if (loss < 0.0f) loss = 0.0f;
    output[idx] = loss;
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int input_dim = anchor.size(1);
    
    auto output = torch::empty({batch_size}, anchor.options());
    
    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    
    triplet_margin_loss_kernel<<<grid_size, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_dim,
        margin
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
        self.loss_fn = nn.TripletMarginLoss(margin=margin)  # Maintain original submodule for state_dict compatibility

    def forward(self, anchor, positive, negative):
        return triplet_loss.triplet_margin_loss_cuda(anchor, positive, negative, self.loss_fn.margin)