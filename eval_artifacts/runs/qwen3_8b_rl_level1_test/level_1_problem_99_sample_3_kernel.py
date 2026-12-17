import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for Triplet Margin Loss
source = """
#include <torch/extension.h>

__global__ void triplet_margin_loss_kernel(const float* anchor, const float* positive, const float* negative, float* output, int batch_size, int dim, float margin) {
    int sample = blockIdx.x;
    if (sample >= batch_size) return;

    float sum_anchor = 0.0f;
    float sum_positive = 0.0f;
    float sum_negative = 0.0f;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum_anchor += anchor[sample * dim + i];
        sum_positive += positive[sample * dim + i];
        sum_negative += negative[sample * dim + i];
    }

    float mean_anchor = sum_anchor / dim;
    float mean_positive = sum_positive / dim;
    float mean_negative = sum_negative / dim;

    float loss = mean_anchor - mean_positive + margin;
    loss = fmaxf(loss, 0.0f) + (mean_negative - mean_anchor);
    loss = fmaxf(loss, 0.0f);

    __shared__ float s_loss;
    s_loss = loss;

    __syncthreads();

    if (threadIdx.x == 0) {
        output[sample] = s_loss;
    }
}

torch::Tensor triplet_margin_loss_cuda(torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);

    auto output = torch::empty({batch_size}, anchor.options());

    dim3 grid(batch_size);
    dim3 block(256);

    triplet_margin_loss_kernel<<<grid, block>>>(
        anchor.contiguous().data_ptr<float>(),
        positive.contiguous().data_ptr<float>(),
        negative.contiguous().data_ptr<float>(),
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