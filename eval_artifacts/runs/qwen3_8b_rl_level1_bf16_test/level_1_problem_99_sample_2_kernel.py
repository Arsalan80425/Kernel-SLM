import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, float margin, int batch_size, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * 3 * D;
    if (idx >= total_elements) return;

    int element_index = idx % (3 * D);
    int sample_index = idx / (3 * D);
    int vector_index = element_index / D;
    int position = element_index % D;

    float a = 0.0f;
    float p = 0.0f;
    float n = 0.0f;

    if (vector_index == 0) {
        a = anchor[sample_index * D + position];
        p = positive[sample_index * D + position];
        n = negative[sample_index * D + position];
    } else if (vector_index == 1) {
        a = positive[sample_index * D + position];
        p = anchor[sample_index * D + position];
        n = negative[sample_index * D + position];
    } else {
        a = negative[sample_index * D + position];
        p = anchor[sample_index * D + position];
        n = positive[sample_index * D + position];
    }

    float ap = (a - p) * (a - p);
    float an = (a - n) * (a - n);
    float loss = ap > an ? (ap - an + margin) : (an - ap + margin);

    atomicAdd(output, loss);
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int D = anchor.size(1);
    torch::Tensor output = torch::zeros({}, anchor.options());

    int total_elements = batch_size * 3 * D;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    triplet_margin_loss_kernel<<<grid_size, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        margin,
        batch_size,
        D
    );

    output /= batch_size;
    return output;
}
"""

cpp_src = """
torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin);
"""

# Load the CUDA extension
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
        self.loss_fn = nn.TripletMarginLoss(margin=margin)

    def forward(self, anchor, positive, negative):
        return triplet_loss_extension.triplet_margin_loss_cuda(anchor, positive, negative, self.loss_fn.margin)