import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    height, width, batch_size,
    stride, padding, dilation,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_out = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    out = tl.load(out_ptr + off_out, mask=off_out < out_channels * height * width * batch_size, other=0.0)
    
    # Compute the position in the input
    off_in = tl.arange(0, BLOCK_SIZE)
    in_idx = tl.load(in_ptr + off_in, mask=off_in < in_channels * height * width * batch_size, other=0.0)
    
    # Compute the weight and bias
    weight = tl.load(weight_ptr + off_in, mask=off_in < in_channels * out_channels, other=0.0)
    bias = tl.load(bias_ptr + off_in, mask=off_in < out_channels, other=0.0)
    
    # Compute the convolution
    out = tl.dot(in_idx, weight) + bias
    tl.store(out_ptr + off_out, out)

# Triton kernel for group normalization
@triton.jit
def group_norm_kernel(
    x_ptr, mean_ptr, var_ptr, gamma_ptr, beta_ptr,
    N, C, H, W, groups,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + off, mask=off < N * C * H * W, other=0.0)
    
    # Compute the mean and variance
    mean = tl.sum(x) / (N * H * W)
    var = tl.sum((x - mean) * (x - mean)) / (N * H * W)
    
    # Compute the normalized values
    x_norm = (x - mean) / tl.sqrt(var + 1e-5)
    x_norm = x_norm * tl.load(gamma_ptr) + tl.load(beta_ptr)
    tl.store(x_ptr + off, x_norm)

# Triton kernel for activation functions
@triton.jit
def activation_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + off, mask=off < N * C * H * W, other=0.0)
    
    # Compute the activation
    x_tanh = tl.tanh(x)
    x_hard_swish = x_tanh * (x_tanh + 3.0) / 6.0
    tl.store(out_ptr + off, x_hard_swish)

# Triton kernel for log-sum-exp
@triton.jit
def logsumexp_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + off, mask=off < N * C * H * W, other=0.0)
    
    # Compute the log-sum-exp
    max_val = tl.max(x)
    x_exp = tl.exp(x - max_val)
    sum_exp = tl.sum(x_exp)
    log_sum_exp = max_val + tl.log(sum_exp)
    tl.store(out_ptr + off, log_sum_exp)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.groups = groups
        self.eps = eps

        # Define the Triton kernels
        self.conv_kernel = conv_kernel
        self.group_norm_kernel = group_norm_kernel
        self.activation_kernel = activation_kernel
        self.logsumexp_kernel = logsumexp_kernel

    def forward(self, x):
        # Convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        groups = self.groups

        # Allocate output
        x_conv = torch.empty_like(x)

        # Launch convolution kernel
        grid = (x_conv.numel() // 128 + 1, )
        self.conv_kernel[grid](x, x_conv, None, None, in_channels, out_channels, kernel_size, height, width, batch_size, 1, 0, 0, 128)

        # Group Normalization
        x_norm = torch.empty_like(x_conv)
        N, C, H, W = x_conv.shape
        mean = torch.empty((groups, C // groups, H, W), dtype=x_conv.dtype)
        var = torch.empty((groups, C // groups, H, W), dtype=x_conv.dtype)
        gamma = torch.ones((C,), dtype=x_conv.dtype)
        beta = torch.zeros((C,), dtype=x_conv.dtype)

        # Launch group normalization kernel
        grid = (C // 128 + 1, )
        self.group_norm_kernel[grid](x_conv, mean, var, gamma, beta, N, C, H, W, groups, 128)

        # Activation functions
        x_tanh = torch.empty_like(x_norm)
        x_hard_swish = torch.empty_like(x_tanh)

        # Launch tanh and hard_swish kernel
        grid = (x_tanh.numel() // 128 + 1, )
        self.activation_kernel[grid](x_norm, x_tanh, N, C, H, W, 128)
        self.activation_kernel[grid](x_tanh, x_hard_swish, N, C, H, W, 128)

        # Residual addition
        x_res = x_conv + x_hard_swish

        # LogSumExp
        x_logsumexp = torch.empty((batch_size, 1, height, width), dtype=x_res.dtype)

        # Launch log-sum-exp kernel
        grid = (x_logsumexp.numel() // 128 + 1, )
        self.logsumexp_kernel[grid](x_res, x_logsumexp, batch_size, C, height, width, 128)

        return x_logsumexp