import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_loss_kernel(const float* anchor, const float* positive, const float* negative, 
                                   float* output, int num_elements, float margin, int batch_size) {
    int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= batch_size) return;

    float sum_sq = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        float a = anchor[i * batch_size + sample_idx];
        float p = positive[i * batch_size + sample_idx];
        float n = negative[i * batch_size + sample_idx];
        sum_sq += (a - p)*(a - p) - (a - n)*(a - n);
    }
    float loss = fmaxf(0.0f, (sum_sq - margin) / num_elements);
    output[sample_idx] = loss;
}

torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int num_elements = anchor.numel() / batch_size;
    auto output = torch::empty(batch_size, anchor.options());
    
    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    
    triplet_loss_kernel<<<grid_size, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        margin,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
triplet_loss_extension = load_inline(
    name='triplet_loss_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['triplet_loss_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.loss_fn = torch.nn.TripletMarginLoss(margin=margin)  # Preserve original submodule

    def forward(self, anchor, positive, negative):
        return triplet_loss_extension.triplet_loss_cuda(anchor, positive, negative, self.loss_fn.margin)