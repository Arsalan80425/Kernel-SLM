import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose3d_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels,
    kernel_size, stride, padding, output_padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * out_channels * depth * height * width)
    offset = tl.reshape(offset, (batch_size, out_channels, depth, height, width))
    offset = tl.where(mask, offset, -1)

    # Compute the input indices
    input_indices = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input_indices = tl.reshape(input_indices, (batch_size, out_channels, depth, height, width))

    # Compute the output indices
    output_indices = tl.zeros((batch_size, out_channels, depth, height, width), dtype=tl.int32)
    for d in range(depth):
        for h in range(height):
            for w in range(width):
                for oc in range(out_channels):
                    for ic in range(in_channels):
                        for kd in range(kernel_size[0]):
                            for kh in range(kernel_size[1]):
                                for kw in range(kernel_size[2]):
                                    od = d + kd - padding[0]
                                    oh = h + kh - padding[1]
                                    ow = w + kw - padding[2]
                                    if od >= 0 and od < depth and oh >= 0 and oh < height and ow >= 0 and ow < width:
                                        output_indices[0, oc, od, oh, ow] = input_indices[0, ic, d, h, w]

    # Compute the output
    output = tl.load(output_ptr + offset, mask=mask, other=0.0)
    output = tl.reshape(output, (batch_size, out_channels, depth, height, width))
    output = output + input_indices
    output = tl.reshape(output, (batch_size, out_channels, depth, height, width))
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for layer normalization
@triton.jit
def layer_norm_kernel(
    input_ptr, output_ptr,
    norm_shape,
    eps,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * norm_shape[0] * depth * height * width)
    offset = tl.reshape(offset, (batch_size, norm_shape[0], depth, height, width))
    offset = tl.where(mask, offset, -1)

    # Compute the mean and variance
    mean = tl.zeros((batch_size, norm_shape[0], depth, height, width), dtype=tl.float32)
    var = tl.zeros((batch_size, norm_shape[0], depth, height, width), dtype=tl.float32)
    for d in range(depth):
        for h in range(height):
            for w in range(width):
                for oc in range(norm_shape[0]):
                    for b in range(batch_size):
                        mean[b, oc, d, h, w] = tl.sum(input_ptr + offset[b, oc, d, h, w], axis=0) / (depth * height * width)
                        var[b, oc, d, h, w] = tl.sum((input_ptr + offset[b, oc, d, h, w] - mean[b, oc, d, h, w]) ** 2, axis=0) / (depth * height * width)

    # Compute the output
    output = tl.load(input_ptr + offset, mask=mask, other=0.0)
    output = tl.reshape(output, (batch_size, norm_shape[0], depth, height, width))
    output = (output - mean) / tl.sqrt(var + eps)
    output = tl.reshape(output, (batch_size, norm_shape[0], depth, height, width))
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for average pooling
@triton.jit
def avg_pool3d_kernel(
    input_ptr, output_ptr,
    pool_kernel_size,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * out_channels * depth * height * width)
    offset = tl.reshape(offset, (batch_size, out_channels, depth, height, width))
    offset = tl.where(mask, offset, -1)

    # Compute the output
    output = tl.load(input_ptr + offset, mask=mask, other=0.0)
    output = tl.reshape(output, (batch_size, out_channels, depth, height, width))
    output = tl.avg(output, axis=(2, 3, 4))
    output = tl.reshape(output, (batch_size, out_channels, depth, height, width))
    tl.store(output_ptr + offset, output, mask=mask)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(
    input_ptr, output_ptr,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < (batch_size * out_channels * depth * height * width)
    offset = tl.reshape(offset, (batch_size, out_channels, depth, height, width))
    offset = tl.where(mask, offset, -1)

    # Compute the output
    input = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input = tl.reshape(input, (batch_size, out_channels, depth, height, width))
    output = input * tl.erf(input / tl.sqrt(2.0)) * 0.5
    output = tl.reshape(output, (batch_size, out_channels, depth, height, width))
    tl.store(output_ptr + offset, output, mask=mask)

# Custom CUDA C++ extension for the model
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.sum_weight = sum_weight
        self.norm_shape = norm_shape
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        # 3D Transposed Convolution
        batch_size, in_channels, depth, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        output_padding = self.output_padding

        # Allocate output
        output = torch.empty((batch_size, out_channels, depth, height, width), dtype=x.dtype, device=x.device)

        # Launch 3D Transposed Convolution kernel
        grid = (batch_size * out_channels * depth * height * width + 1023) // 1024
        conv_transpose3d_kernel[grid, 1024](x, output, in_channels, out_channels, kernel_size, stride, padding, output_padding, batch_size, depth, height, width)

        # Add sum_weight
        output = output + self.sum_weight

        # Layer Normalization
        norm_shape = self.norm_shape
        eps = 1e-5
        output = output.to(torch.float32)
        output_norm = torch.empty_like(output, dtype=torch.float32)
        layer_norm_kernel[grid, 1024](output, output_norm, norm_shape, eps, batch_size, depth, height, width)

        # Average Pooling
        pool_kernel_size = self.pool_kernel_size
        output_pool = torch.empty_like(output_norm, dtype=torch.float32)
        avg_pool3d_kernel[grid, 1024](output_norm, output_pool, pool_kernel_size, batch_size, depth, height, width)

        # GELU Activation
        output_gelu = torch.empty_like(output_pool, dtype=torch.float32)
        gelu_kernel[grid, 1024](output_pool, output_gelu, batch_size, depth, height, width)

        # Cast back to original dtype
        output_final = output_gelu.to(x.dtype)
        return output_final