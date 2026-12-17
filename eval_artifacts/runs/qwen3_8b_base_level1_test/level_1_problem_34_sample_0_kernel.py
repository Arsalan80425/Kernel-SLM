import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Instance Normalization
@triton.jit
def instance_norm_kernel(
    input_ptr,  # pointer to input tensor
    output_ptr,  # pointer to output tensor
    mean_ptr,  # pointer to mean buffer
    var_ptr,  # pointer to variance buffer
    gamma_ptr,  # pointer to gamma (scale) buffer
    beta_ptr,  # pointer to beta (shift) buffer
    num_features,  # number of features
    batch_size,  # batch size
    height,  # height of input
    width,  # width of input
    stride_input,  # input stride
    stride_output,  # output stride
    stride_mean,  # mean stride
    stride_var,  # variance stride
    stride_gamma,  # gamma stride
    stride_beta,  # beta stride
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the input tensor
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * height * width)

    # Load input values
    input_vals = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input_vals = input_vals.to(tl.float32)

    # Compute mean
    mean = tl.sum(input_vals) / (batch_size * height * width)
    tl.store(mean_ptr + pid, mean)

    # Compute variance
    var = tl.sum((input_vals - mean) ** 2) / (batch_size * height * width)
    tl.store(var_ptr + pid, var)

    # Compute normalized values
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    normalized = (input_vals - mean) * inv_std

    # Load gamma and beta
    gamma = tl.load(gamma_ptr + pid, mask=mask, other=1.0)
    beta = tl.load(beta_ptr + pid, mask=mask, other=0.0)

    # Apply gamma and beta
    output_vals = normalized * gamma + beta

    # Store output values
    tl.store(output_ptr + offset, output_vals, mask=mask)

# Custom CUDA C++ kernel for Instance Normalization
cpp_sources = """
#include <cuda_runtime.h>
#include <cmath>

__global__ void instance_norm_kernel(
    const float* input,
    float* output,
    const float* mean,
    const float* var,
    const float* gamma,
    const float* beta,
    int num_features,
    int batch_size,
    int height,
    int width,
    int stride_input,
    int stride_output,
    int stride_mean,
    int stride_var,
    int stride_gamma,
    int stride_beta,
    int block_size
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid * block_size + threadIdx.x;
    int total = batch_size * height * width;

    if (offset >= total) return;

    float input_val = input[offset];
    float mean_val = mean[pid];
    float var_val = var[pid];
    float gamma_val = gamma[pid];
    float beta_val = beta[pid];

    float inv_std = 1.0f / sqrtf(var_val + 1e-5);
    float normalized = (input_val - mean_val) * inv_std;
    float output_val = normalized * gamma_val + beta_val;

    output[offset] = output_val;
}
"""

# Load the CUDA C++ kernel
instance_norm_cuda = load_inline(
    name="instance_norm_cuda",
    cpp_sources=cpp_sources,
    functions=["instance_norm_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.register_buffer("gamma", torch.ones(num_features, dtype=torch.float32))
        self.register_buffer("beta", torch.zeros(num_features, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_features, height, width = x.shape
        output = torch.empty_like(x)

        # Compute mean and variance
        mean = torch.zeros(num_features, device=x.device, dtype=torch.float32)
        var = torch.zeros(num_features, device=x.device, dtype=torch.float32)

        # Compute mean and variance using Triton
        num_warps = 4
        num_stages = 2
        grid = (num_features, )
        instance_norm_kernel[grid, num_warps, num_stages](
            x.contiguous().view(-1).data_ptr(),
            output.view(-1).data_ptr(),
            mean.data_ptr(),
            var.data_ptr(),
            self.gamma.data_ptr(),
            self.beta.data_ptr(),
            num_features,
            batch_size,
            height,
            width,
            x.stride(1),
            output.stride(1),
            mean.stride(0),
            var.stride(0),
            self.gamma.stride(0),
            self.beta.stride(0),
            128
        )

        return output.view(x.shape)