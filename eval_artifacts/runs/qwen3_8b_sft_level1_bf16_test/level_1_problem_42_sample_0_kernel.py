import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for MaxPool2d
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, 
                                int B, int C, int H, int W, 
                                int KH, int KW, 
                                int SH, int SW, 
                                int PH, int PW, 
                                int DH, int DW, 
                                int OH, int OW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * OH * OW) return;

    // Calculate output indices
    int n = idx / (C * OH * OW);
    int c = (idx / (OH * OW)) % C;
    int oh = (idx / OW) % OH;
    int ow = idx % OW;

    // Calculate input window start positions
    int h_start = oh * SH - PH;
    int w_start = ow * SW - PW;

    float max_val = -INFINITY;
    for (int dh = 0; dh < DH; ++dh) {
        for (int dw = 0; dw < DW; ++dw) {
            int h_in = h_start + dh * DH;
            int w_in = w_start + dw * DW;
            
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    auto sizes = input.sizes();
    int B = sizes[0], C = sizes[1], H = sizes[2], W = sizes[3];
    
    int KH = kernel_size, KW = kernel_size;
    int SH = stride, SW = stride;
    int PH = padding, PW = padding;
    int DH = dilation, DW = dilation;
    
    int OH = (H + 2*PH - DH*(KH-1) -1) / SH + 1;
    int OW = (W + 2*PW - DW*(KW-1) -1) / SW + 1;
    
    torch::Tensor output = torch::empty({B, C, OH, OW}, input.options());
    int total_elements = B * C * OH * OW;
    
    const int block_size = 256;
    dim3 grid((total_elements + block_size - 1) / block_size);
    
    maxpool2d_kernel<<<grid, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H, W, KH, KW, SH, SW, PH, PW, DH, DW, OH, OW
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation);
"""

# Compile and load the CUDA extension
maxpool2d_ext = load_inline(
    name='maxpool2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool2d_ext.maxpool2d_cuda(x, 
                                           self.maxpool.kernel_size[0], 
                                           self.maxpool.stride[0], 
                                           self.maxpool.padding[0], 
                                           self.maxpool.dilation[0])