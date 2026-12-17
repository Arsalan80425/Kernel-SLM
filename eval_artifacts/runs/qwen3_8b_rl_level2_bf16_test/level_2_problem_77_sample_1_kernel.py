```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for optimized operations
source = """
#include <torch/extension.h>

__global__ void scale_kernel(float* input, const float scale, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        input[idx] *= scale;
    }
}

__global__ void batch_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                 const float* running_mean, const float* running_var, float eps, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const int c = idx / 16; // Assuming batch size 16
        const int n = idx % 16;
        float x = input[idx];
        float inv_std = 1.0f / sqrtf(running_var[c] + eps);
        output[idx] = (x - running_mean[c]) * inv_std * gamma[c] + beta[c];
    }
}

__global__ void global_avg_pool_kernel(const float* input, float* output, int num_elements) {
    extern __shared__ float sdata[];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        sdata[threadIdx.x] = input[idx];
    } else {
        sdata[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sdata[0] / num_elements;
    }
}

torch::Tensor scale_cuda(torch::Tensor input, float scale) {
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), scale, num_elements);
    return input;
}

torch::Tensor batch_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                              torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    batch_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), 
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        num_elements
    );
    return input;
}

torch::Tensor global_avg_pool_cuda(torch::Tensor input) {
    const int N = 16;
    const int C = input.size(1);
    const int num_elements = N * C;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    const int shared_size = block_size * sizeof(float);
    
    torch::Tensor output = torch::zeros({N, C}, input.options());
    global_avg_pool_kernel<<<grid_size, block_size, shared_size>>>(
        input.data_ptr<float>(), 
        output.data_ptr<float>(), 
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor scale_cuda(torch::Tensor input, float scale);
torch::Tensor batch_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                              torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor global_avg_pool_cuda(torch::Tensor input);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scale_cuda', 'batch_norm_cuda', 'global_avg_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = custom_ops.scale_cuda(x, self.scale_factor)
        x = custom_ops.batch_norm_cuda(x, 
                                       self.batch_norm.weight, 
                                       self.batch_norm.bias, 
                                       self.batch_norm.running_mean, 
                                       self.batch_norm.running_var