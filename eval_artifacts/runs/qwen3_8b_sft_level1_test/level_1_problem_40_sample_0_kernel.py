import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for LayerNorm with fused mean and variance computation
source = """
#include <torch/extension.h>

__global__ void layer_norm_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                  int normalized_shape_size, const int* normalized_shape, 
                                  int total_elements, float eps) {
    const int batch_idx = blockIdx.x / normalized_shape_size;
    const int feature_idx = blockIdx.x % normalized_shape_size;
    const int num_normalized = normalized_shape_size;
    const int stride = num_normalized * input->size(1);

    const int tid = threadIdx.x;
    const int elements_per_block = num_normalized * input->size(1);
    const int elements_in_block = (elements_per_block + blockDim.x - 1) / blockDim.x;

    float sum = 0.0f, sum_sq = 0.0f;

    for (int i = tid; i < elements_in_block; i += blockDim.x) {
        const int idx = batch_idx * stride + feature_idx * num_normalized + i % num_normalized;
        const float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    __shared__ float s_sum, s_sum_sq;

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    const int lane_id = threadIdx.x % 32;
    const int num_warps = blockDim.x / 32;

    if (lane_id == 0) {
        s_sum = sum;
        s_sum_sq = sum_sq;
        __syncthreads();

        s_sum = warp_reduce_sum(s_sum);
        s_sum_sq = warp_reduce_sum(s_sum_sq);
        __syncthreads();

        if (threadIdx.x == 0) {
            s_sum = (s_sum / elements_per_block);
            s_sum_sq = (s_sum_sq / elements_per_block) - s_sum * s_sum;
        }
        __syncthreads();

        s_sum = s_sum * blockDim.x / elements_per_block;
        s_sum_sq = s_sum_sq * blockDim.x / elements_per_block;
    }

    const float mean = s_sum;
    const float var = s_sum_sq + eps;

    for (int i = tid; i < elements_per_block; i += blockDim.x) {
        const int idx = batch_idx * stride + feature_idx * num_normalized + i % num_normalized;
        const float val = input[idx];
        const float normalized = (val - mean) / sqrtf(var);
        output[idx] = normalized * weight[idx] + bias[idx];
    }
}

torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                              std::vector<int64_t> normalized_shape, float eps) {
    const int num_normalized = normalized_shape.size();
    const int total_elements = input.size(0) * input.size(1);
    const int grid_size = total_elements;
    const int block_size = 256;

    const int* normalized_shape_ptr = normalized_shape.data_ptr<int64_t>();

    torch::Tensor output = torch::empty_like(input);
    layer_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), 
        weight.data_ptr<float>(), bias.data_ptr<float>(), 
        num_normalized, normalized_shape_ptr, 
        total_elements, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                              std::vector<int64_t> normalized_shape, float eps);
"""

# Compile and load the CUDA extension
layer_norm_ext = load_inline(
    name='layer_norm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return layer_norm_ext.layer_norm_cuda(
            x, self.ln.weight, self.ln.bias, 
            list(self.ln.normalized_shape), self.ln.eps
        )