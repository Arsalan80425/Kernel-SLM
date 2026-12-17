import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv1d with weight and bias
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output,
                              int B, int C, int L, int K, int S, int P, int G, int out_L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * G * out_L) return;

    // Calculate batch, group, and output position
    int b = idx / (G * out_L);
    int g = (idx / out_L) % G;
    int out_pos = idx % out_L;

    int c = g;
    int start = b * C * L + c * L + P;
    int end = start + K * S;

    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        int input_pos = start + i * S;
        if (input_pos < B * C * L) {
            sum += input[input_pos] * weight[i];
        }
    }

    sum += bias[g];
    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int kernel_size) {
    int B = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    int K = kernel_size;
    int S = stride;
    int P = padding;
    int G = C;  // 1x1 group for Conv1d

    int out_L = (L + 2 * P - K) / S + 1;

    auto output = torch::empty({B, G, out_L}, input.options());

    int total_elements = B * G * out_L;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, L, K, S, P, G, out_L
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int padding, int kernel_size);
"""

# Load the CUDA extension
conv1d_cuda = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_cuda.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([], device=x.device, dtype=x.dtype),
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.kernel_size[0]
        )