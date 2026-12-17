import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, float margin, int num_elements, int batch_size) {
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= batch_size) return;

    const float* a = anchor + batch_idx * num_elements;
    const float* p = positive + batch_idx * num_elements;
    const float* n = negative + batch_idx * num_elements;

    float sim_ap = 0.0f, sim_an = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        float diff_ap = a[i] - p[i];
        float diff_an = a[i] - n[i];
        sim_ap += diff_ap * diff_ap;
        sim_an += diff_an * diff_an;
    }
    sim_ap = sqrtf(sim_ap);
    sim_an = sqrtf(sim_an);

    float loss = fmaxf(margin - (sim_ap - sim_an), 0.0f);
    output[batch_idx] = loss;
}

torch::Tensor triplet_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int num_elements = anchor.numel() / batch_size;
    
    auto output = torch::empty(batch_size, anchor.options());
    
    const int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;
    
    triplet_loss_kernel<<<grid_size, block_size>>>(
        anchor.contiguous().data_ptr<float>(),
        positive.contiguous().data_ptr<float>(),
        negative.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        margin,
        num_elements,
        batch_size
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