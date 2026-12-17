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
    offset = pid * block_size + tl.arange(0, block_size)

    # Load input values
    input = tl.load(input_ptr + offset, mask=offset < num_elements, other=0.0)
    # Compute mean and variance
    mean = tl.sum(input) / num_elements
    var = tl.sum(tl.square(input - mean)) / num_elements
    # Compute gamma and beta
    gamma = tl.load(gamma_ptr)
    beta = tl.load(beta_ptr)
    # Normalize and scale
    output = gamma * (input - mean) / tl.sqrt(var + eps) + beta
    # Store output
    tl.store(output_ptr + offset, output, mask=offset < num_elements)

# Custom BatchNorm2d implementation using Triton
class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.register_buffer('gamma', torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer('beta', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('running_mean', torch.zeros(num_features, dtype=torch.float32))
        self.register_buffer('running_var', torch.ones(num_features, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is 4D
        assert x.dim() == 4, "Input must be 4D tensor (batch, channels, height, width)"
        batch_size, num_features, height, width = x.shape
        # Ensure num_features matches
        assert num_features == self.num_features, "Number of features must match"
        # Output shape
        output_shape = (batch_size, num_features, height, width)
        # Allocate output
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        # Launch Triton kernel
        grid = (1, 1)
        batchnorm_kernel[grid](input_ptr=x.data_ptr(),
                               output_ptr=output.data_ptr(),
                               mean_ptr=self.running_mean.data_ptr(),
                               var_ptr=self.running_var.data_ptr(),
                               gamma_ptr=self.gamma.data_ptr(),
                               beta_ptr=self.beta.data_ptr(),
                               num_features=num_features,
                               batch_size=batch_size,
                               height=height,
                               width=width,
                               stride_input=x.stride(0),
                               stride_output=output.stride(0),
                               stride_mean=self.running_mean.stride(0),
                               stride_var=self.running_var.stride(0),
                               stride_gamma=self.gamma.stride(0),
                               stride_beta=self.beta.stride(0),
                               eps=self.eps,
                               BLOCK_SIZE=1024)
        return output