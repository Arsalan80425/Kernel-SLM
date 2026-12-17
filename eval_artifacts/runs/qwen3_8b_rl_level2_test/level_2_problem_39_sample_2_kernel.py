import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for scaled multiplication and fused batchnorm
source = """
#include <torch/extension.h>

__global__ void scaled_add_kernel(const float* input, const float* scale, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * scale[idx];
    }
}

__global__ void fused_batchnorm_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    float* running_mean,
    float* running_var,
    float eps,
    float* save_mean,
    float* save_var,
    int N,
    int C,
    bool training
) {
    extern __shared__ float shm[];
    int c = blockIdx.x;
    if (c >= C) return;

    const float* c_input = input + c * N;
    const float* c_gamma = gamma + c;
    const float* c_beta = beta + c;
    float* c_save_mean = save_mean + c;
    float* c_save_var = save_var + c;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float val = c_input[i];
        sum += val;
        sum_sq += val * val;
    }

    __syncthreads();

    float mean = sum / N;
    float var = (sum_sq / N) - (mean * mean);
    if (training) {
        *c_save_mean = mean;
        *c_save_var = var;
        __syncthreads();
        atomicAdd(running_mean + c, mean * (1.0f - momentum));
        atomicAdd(running_var + c, var * (1.0f - momentum));
    } else {
        mean = running_mean[c];
        var = running_var[c];
    }

    shm[0] = mean;
    shm[1] = var;
    __syncthreads();

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float val = c_input[i];
        float normalized = (val - mean) / sqrtf(var + eps);
        output[c * N + i] = normalized * c_gamma[0] + c_beta[0];
    }
}

torch::Tensor scaled_add_cuda(torch::Tensor input, torch::Tensor scale) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    scaled_add_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), scale.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor fused_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double eps,
    bool training,
    float momentum
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    int N = input.size(0);
    int C = input.size(1);
    auto output = torch::empty_like(input);
    auto save_mean = torch::empty({C}, input.options());
    auto save_var = torch::empty({C}, input.options());

    int block_size = 256;
    int num_blocks = (C + block_size - 1) / block_size;
    size_t shared_mem = 2 * sizeof(float);

    fused_batchnorm_kernel<<<num_blocks, block_size, shared_mem>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        static_cast<float>(eps),
        save_mean.data_ptr<float>(),
        save_var.data_ptr<float>(),
        N,
        C,
        training
    );

    if (training) {
        for (int i = 0; i < C; ++i) {
            running_mean[i] = (1.0f - momentum) * running_mean[i] + momentum * save_mean[i];
            running_var[i] = (1.0f - momentum) * running_var[i] + momentum * save_var[i];
        }
    }

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_add_cuda(torch::Tensor input, torch::Tensor scale);
torch::Tensor fused_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    double eps,
    bool training,
    float momentum
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_add_cuda', 'fused_batchnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        x = fused_ops.scaled_add_cuda(x, self.scale)
        return fused_ops.fused_batchnorm_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.training,
            self.bn.momentum
        )