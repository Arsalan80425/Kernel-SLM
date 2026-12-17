import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 1D Average Pooling
@triton.jit
def avg_pool_kernel(
    x_ptr,  # pointer to input tensor
    out_ptr,  # pointer to output tensor
    kernel_size: tl.int32,
    stride: tl.int32,
    padding: tl.int32,
    batch: tl.int32,
    in_channels: tl.int32,
    input_length: tl.int32,
    output_length: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    # Each thread handles a single output element
    pid = tl.program_id(0)
    if pid >= output_length:
        return

    # Compute the input indices for this output element
    out_idx = pid
    in_start = (out_idx * stride) - padding
    in_end = in_start + kernel_size
    in_start = tl.max(tl.int32(0), in_start)
    in_end = tl.min(input_length, in_end)

    # Compute the sum of the input values in the pooling window
    sum_val = tl.zeros(tl.int32(0), dtype=tl.float32)
    for i in range(in_start, in_end):
        in_idx = i
        in_channel = tl.arange(0, in_channels)
        in_batch = tl.arange(0, batch)
        in_offset = in_batch * in_channels * input_length + in_channel * input_length + in_idx
        x = tl.load(x_ptr + in_offset, mask=in_idx < input_length, other=0.0)
        sum_val += x

    # Compute the average and store the result
    avg = sum_val / tl.float32(kernel_size)
    out_offset = out_idx * in_channels + tl.arange(0, in_channels)
    tl.store(out_ptr + out_offset, avg)

# Custom CUDA C++ kernel for 1D Average Pooling
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void avg_pool_kernel(
    const half* x,
    half* out,
    int kernel_size,
    int stride,
    int padding,
    int batch,
    int in_channels,
    int input_length,
    int output_length
) {
    int out_idx = blockIdx.x;
    if (out_idx >= output_length) return;

    int in_start = (out_idx * stride) - padding;
    int in_end = in_start + kernel_size;
    in_start = max(0, in_start);
    in_end = min(input_length, in_end);

    float sum = 0.0f;
    for (int i = in_start; i < in_end; ++i) {
        for (int c = 0; c < in_channels; ++c) {
            int in_offset = c * input_length + i;
            int batch_offset = batch * in_channels * input_length;
            int x_idx = batch_offset + in_offset;
            sum += __half2float(x[x_idx]);
        }
    }

    float avg = sum / kernel_size;
    for (int c = 0; c < in_channels; ++c) {
        int out_offset = out_idx * in_channels + c;
        out[out_offset] = __float2half(avg);
    }
}
"""

# Load the CUDA C++ kernel
avg_pool_cuda = load_inline(
    name="avg_pool_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["avg_pool_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        batch, in_channels, input_length = x.shape
        output_length = (input_length + 2 * self.padding - self.kernel_size) // self.stride + 1

        # Allocate output tensor
        out = torch.empty((batch, in_channels, output_length), dtype=torch.bfloat16, device=x.device)

        # Launch Triton kernel
        grid = (output_length,)
        avg_pool_kernel[grid, ](
            x,
            out,
            self.kernel_size,
            self.stride,
            self.padding,
            batch,
            in_channels,
            input_length,
            output_length,
            BLOCK_SIZE=128
        )

        return out