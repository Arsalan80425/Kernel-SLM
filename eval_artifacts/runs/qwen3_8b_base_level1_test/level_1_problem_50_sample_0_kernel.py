import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Conv2d
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_size, stride, padding,
    stride_x, stride_y, batch_size, height, width,
    num_blocks_x, num_blocks_y, num_blocks_z,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    INPUT_TYPE: tl.constexpr,
    OUTPUT_TYPE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    block_id = pid // (num_blocks_x * num_blocks_y)
    block_x = (pid // num_blocks_y) % num_blocks_x
    block_y = pid % num_blocks_y

    # Compute the position in the input
    input_offset = block_id * (num_blocks_x * num_blocks_y) * (BLOCK_SIZE * BLOCK_SIZE)
    input_offset += block_x * (BLOCK_SIZE * BLOCK_SIZE) * num_blocks_y
    input_offset += block_y * (BLOCK_SIZE * BLOCK_SIZE)

    # Compute the position in the output
    output_offset = block_id * (num_blocks_x * num_blocks_y) * (BLOCK_SIZE * BLOCK_SIZE)
    output_offset += block_x * (BLOCK_SIZE * BLOCK_SIZE) * num_blocks_y
    output_offset += block_y * (BLOCK_SIZE * BLOCK_SIZE)

    # Load input and weight
    input = tl.load(input_ptr + input_offset, mask=tl.arange(0, BLOCK_SIZE) < height, other=0.0)
    weight = tl.load(weight_ptr + block_id * GROUP_SIZE * (kernel_size * kernel_size), mask=tl.arange(0, kernel_size) < kernel_size, other=0.0)

    # Compute the output
    output = tl.dot(input, weight)
    tl.store(output_ptr + output_offset, output)

# Custom CUDA C++ kernel for Conv2d
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void conv2d_kernel(
    const float* input, const float* weight, float* output,
    int input_channels, int output_channels, int kernel_size, int stride, int padding,
    int stride_x, int stride_y, int batch_size, int height, int width,
    int num_blocks_x, int num_blocks_y, int num_blocks_z,
    int BLOCK_SIZE, int GROUP_SIZE
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int block_id = pid / (num_blocks_x * num_blocks_y);
    int block_x = (pid / num_blocks_y) % num_blocks_x;
    int block_y = pid % num_blocks_y;

    int input_offset = block_id * (num_blocks_x * num_blocks_y) * (BLOCK_SIZE * BLOCK_SIZE);
    input_offset += block_x * (BLOCK_SIZE * BLOCK_SIZE) * num_blocks_y;
    input_offset += block_y * (BLOCK_SIZE * BLOCK_SIZE);

    int output_offset = block_id * (num_blocks_x * num_blocks_y) * (BLOCK_SIZE * BLOCK_SIZE);
    output_offset += block_x * (BLOCK_SIZE * BLOCK_SIZE) * num_blocks_y;
    output_offset += block_y * (BLOCK_SIZE * BLOCK_SIZE);

    float* input_ptr = (float*)(input + input_offset);
    float* weight_ptr = (float*)(weight + block_id * GROUP_SIZE * (kernel_size * kernel_size));
    float* output_ptr = (float*)(output + output_offset);

    float* input_data = new float[BLOCK_SIZE * BLOCK_SIZE];
    float* weight_data = new float[kernel_size * kernel_size];
    float* output_data = new float[BLOCK_SIZE * BLOCK_SIZE];

    for (int i = 0; i < BLOCK_SIZE; ++i) {
        for (int j = 0; j < BLOCK_SIZE; ++j) {
            input_data[i * BLOCK_SIZE + j] = input_ptr[i * BLOCK_SIZE + j];
        }
    }

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            weight_data[i * kernel_size + j] = weight_ptr[i * kernel_size + j];
        }
    }

    for (int i = 0; i < BLOCK_SIZE; ++i) {
        for (int j = 0; j < BLOCK_SIZE; ++j) {
            float val = 0.0f;
            for (int k = 0; k < kernel_size; ++k) {
                for (int l = 0; l < kernel_size; ++l) {
                    val += input_data[i + k * BLOCK_SIZE + l] * weight_data[k * kernel_size + l];
                }
            }
            output_data[i * BLOCK_SIZE + j] = val;
        }
    }

    for (int i = 0; i < BLOCK_SIZE; ++i) {
        for (int j = 0; j < BLOCK_SIZE; ++j) {
            output_ptr[i * BLOCK_SIZE + j] = output_data[i * BLOCK_SIZE + j];
        }
    }

    delete[] input_data;
    delete[] weight_data;
    delete[] output_data;
}
"""

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.num_classes = num_classes
        self.input_channels = 3
        self.output_channels = 96
        self.kernel_size = 11
        self.stride = 4
        self.padding = 2
        self.stride_x = self.stride
        self.stride_y = self.stride
        self.batch_size = 256
        self.height = 224
        self.width = 224
        self.num_blocks_x = (self.width + self.stride - 1) // self.stride
        self.num_blocks_y = (self.height + self.stride - 1) // self.stride
        self.num_blocks_z = 1
        self.BLOCK_SIZE = 16
        self.GROUP_SIZE = self.output_channels

    def forward(self, x):
        # Custom Conv2d kernel
        input = x
        output = torch.empty(
            input.shape[0], self.output_channels, self.num_blocks_x, self.num_blocks_y,
            device=input.device, dtype=input.dtype
        )
        # Launch kernel
        grid = (self.num_blocks_x * self.num_blocks_y, 1, 1)
        block = (self.BLOCK_SIZE, 1, 1)
        conv2d_kernel[grid, block](
            input.data_ptr(), self.weight.data_ptr(), output.data_ptr(),
            self.input_channels, self.output_channels, self.kernel_size, self.stride, self.padding,
            self.stride_x, self.stride_y, self.batch_size, self.height, self.width,
            self.num_blocks_x, self.num_blocks_y, self.num_blocks_z,
            self.BLOCK_SIZE, self.GROUP_SIZE
        )
        return output

# Load the CUDA C++ kernel
conv2d_kernel_cuda = load_inline(
    name="conv2d_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv2d_kernel"],
    verbose=False
)

# Replace the forward method with the custom kernel
ModelNew.forward = conv2d_kernel_cuda