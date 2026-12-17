import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Batch Normalization
@triton.jit
def batchnorm_kernel(
    input_ptr,  # pointer to input tensor
    output_ptr,  # pointer to output tensor
    mean_ptr,  # pointer to mean
    var_ptr,  # pointer to variance
    gamma_ptr,  # pointer to gamma (scale)
    beta_ptr,  # pointer to beta (shift)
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
    eps,  # epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    num_blocks = tl.num_programs(axis=0)
    block_size = tl.num_programs(axis=1)
    num_elements = num_blocks * block_size

    # Compute the offset in the output
    offset = pid * block_size + tl.arange(0, block_size)
    mask = offset < num_elements

    # Load input values
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    # Compute mean and variance
    mean = tl.sum(input) / num_elements
    var = tl.sum(tl.square(input - mean)) / num_elements
    # Compute gamma and beta
    gamma = tl.load(gamma_ptr, mask=mask, other=1.0)
    beta = tl.load(beta_ptr, mask=mask, other=0.0)
    # Normalize
    normalized = (input - mean) / tl.sqrt(var + eps)
    # Scale and shift
    output = gamma * normalized + beta
    # Store output
    tl.store(output_ptr + offset, output, mask=mask)

# Custom CUDA C++ kernel for Batch Normalization
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void batchnorm_kernel(
    const half* input,
    half* output,
    const half* mean,
    const half* var,
    const half* gamma,
    const half* beta,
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
    float eps
) {
    int batch = blockIdx.x;
    int feature = blockIdx.y;
    int h = threadIdx.x;
    int w = threadIdx.y;

    int input_idx = batch * stride_input + feature * height * width + h * width + w;
    int output_idx = batch * stride_output + feature * height * width + h * width + w;
    int mean_idx = feature * stride_mean;
    int var_idx = feature * stride_var;
    int gamma_idx = feature * stride_gamma;
    int beta_idx = feature * stride_beta;

    half val = input[input_idx];
    half mean_val = mean[mean_idx];
    half var_val = var[var_idx];
    half gamma_val = gamma[gamma_idx];
    half beta_val = beta[beta_idx];

    half normalized = (val - mean_val) / sqrtf(var_val + eps);
    half output_val = gamma_val * normalized + beta_val;

    output[output_idx] = output_val;
}
"""

# Load the CUDA C++ kernel
load_inline(
    name="batchnorm_kernel",
    cpp_sources=cpp_sources,
    functions=["batchnorm_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.register_buffer("gamma", torch.ones(num_features, dtype=torch.bfloat16))
        self.register_buffer("beta", torch.zeros(num_features, dtype=torch.bfloat16))
        self.register_buffer("running_mean", torch.zeros(num_features, dtype=torch.bfloat16))
        self.register_buffer("running_var", torch.ones(num_features, dtype=torch.bfloat16))
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        batch_size, num_features, height, width = x.shape
        output = torch.empty_like(x)

        # Launch Triton kernel
        grid = (num_features, 1)
        batchnorm_kernel[grid](x, output, self.running_mean, self.running_var, self.gamma, self.beta, num_features, batch_size, height, width, x.stride(0), output.stride(0), self.running_mean.stride(0), self.running_var.stride(0), self.gamma.stride(0), self.beta.stride(0), self.eps)

        # Cast output back to original dtype
        return output.to(x.dtype)