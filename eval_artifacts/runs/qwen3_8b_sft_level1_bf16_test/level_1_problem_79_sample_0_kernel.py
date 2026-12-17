import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose1d_kernel(
    const float* input,
    float* output,
    int M, int C_in, int L_in,
    int C_out, int K, int S, int P, int D,
    float* bias,
    int output_length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * output_length) return;

    // Calculate output indices
    int output_spatial = idx % output_length;
    int C_out_idx = (idx / output_length) % C_out;
    int batch = idx / (C_out * output_length);

    // Calculate input indices
    int start = (output_spatial - P) * S;
    int end = start + K * D - 1;

    // Calculate sum
    float sum = 0.0f;
    for (int i = start; i <= end; i += S) {
        if (i >= 0 && i < L_in) {
            int input_idx = batch * C_in * L_in + C_out_idx * L_in + i;
            sum += input[input_idx];
        }
    }

    // Apply bias
    if (bias) sum += bias[C_out_idx];

    // Write output
    int output_idx = batch * C_out * output_length + C_out_idx * output_length + output_spatial;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int M, int C_in, int L_in,
    int C_out, int K, int S, int P, int D,
    torch::Tensor bias,
    int output_length
) {
    auto output = torch::empty({M, C_out, output_length}, input.options());
    
    int total_elements = M * C_out * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C_in, L_in,
        C_out, K, S, P, D,
        bias ? bias.const_data_ptr<float>() : nullptr,
        output_length
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int M, int C_in, int L_in,
    int C_out, int K, int S, int P, int D,
    torch::Tensor bias,
    int output_length
);
"""

# Load the CUDA extension
conv_transpose1d = load_inline(
    name='conv_transpose1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input = x
        M, C_in, L_in = x.size()
        C_out = self.conv1d_transpose.out_channels
        K = self.conv1d_transpose.kernel_size[0]
        S = self.conv1d_transpose.stride[0]
        P = self.conv1d_transpose.padding[0]
        D = self.conv1d_transpose.dilation[0]
        bias = self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else None
        
        # Calculate output length
        output_length = (L_in - 1) * S + K - 2 * P + D * (K - 1)
        
        return conv_transpose1d.conv_transpose1d_cuda(
            input,
            M, C_in, L_in,
            C_out, K, S, P, D,
            bias,
            output_length
        )