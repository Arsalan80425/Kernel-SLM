import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D Average Pooling
@triton.jit
def avg_pool_kernel(
    input_ptr, output_ptr,
    kernel_size, stride, padding,
    batch, channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    off = off.to(tl.int64)
    output_idx = off

    # Compute the input indices
    input_idx = output_idx
    input_idx = input_idx // (width * height)
    input_idx = input_idx * (width * height)
    input_idx = input_idx + (output_idx % (width * height))

    # Compute the input coordinates
    h = (output_idx % width) + padding
    w = (output_idx // width) + padding
    h_start = h - (kernel_size // 2)
    w_start = w - (kernel_size // 2)

    # Compute the input indices for the pooling window
    h_indices = tl.arange(0, kernel_size)
    w_indices = tl.arange(0, kernel_size)
    h_indices = h_indices + h_start
    w_indices = w_indices + w_start

    # Compute the input indices for the pooling window
    input_indices = h_indices * width + w_indices
    input_indices = input_indices + (input_idx // (width * height)) * (width * height)

    # Load the input values
    input_vals = tl.load(input_ptr + input_indices, mask=input_indices < (batch * channels * height * width), other=0.0)

    # Compute the average
    avg = tl.sum(input_vals) / kernel_size

    # Store the result
    tl.store(output_ptr + output_idx, avg)

# Custom CUDA C++ kernel for 2D Average Pooling
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void avg_pool_kernel(
    const half* input,
    half* output,
    int kernel_size,
    int stride,
    int padding,
    int batch,
    int channels,
    int height,
    int width,
    int block_size
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= batch * channels * height * width) return;

    int output_idx = idx;
    int input_idx = output_idx;
    input_idx = input_idx // (width * height);
    input_idx = input_idx * (width * height);
    input_idx = input_idx + (output_idx % (width * height));

    int h = (output_idx % width) + padding;
    int w = (output_idx // width) + padding;
    int h_start = h - (kernel_size / 2);
    int w_start = w - (kernel_size / 2);

    int h_indices[kernel_size];
    int w_indices[kernel_size];
    for (int i = 0; i < kernel_size; i++) {
        h_indices[i] = h_start + i;
        w_indices[i] = w_start + i;
    }

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; i++) {
        for (int j = 0; j < kernel_size; j++) {
            int h_idx = h_indices[i];
            int w_idx = w_indices[j];
            if (h_idx >= 0 && h_idx < height && w_idx >= 0 && w_idx < width) {
                int input_idx = (input_idx // (width * height)) * (width * height) + h_idx * width + w_idx;
                sum += __half2float(input[input_idx]);
            }
        }
    }

    output[idx] = __float2half(sum / kernel_size);
}
"""

# Load the CUDA C++ kernel
avg_pool_cuda = load_inline(
    name="avg_pool_cuda",
    cpp_sources=cpp_sources,
    functions=["avg_pool_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        output_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        output_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        # Allocate output tensor
        output = torch.empty((batch, channels, output_height, output_width), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        grid = (output.numel() + 1023) // 1024  # 1024 threads per block
        avg_pool_kernel[grid, 1024](
            x,
            output,
            self.kernel_size,
            self.stride,
            self.padding,
            batch,
            channels,
            height,
            width,
            1024
        )

        # Launch CUDA C++ kernel
        # avg_pool_cuda(
        #     grid=(output.numel() + 1023) // 1024,
        #     block=(1024, 1, 1),
        #     args=[
        #         x.data_ptr(),
        #         output.data_ptr(),
        #         self.kernel_size,
        #         self.stride,
        #         self.padding,
        #         batch,
        #         channels,
        #         height,
        #         width,
        #         1024
        #     ],
        #     stream=torch.cuda.current_stream()
        # )

        return output