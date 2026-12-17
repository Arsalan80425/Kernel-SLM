import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_op_kernel(const float* matmul_output, float* output, 
                                int batch_size, int input_size, 
                                float scale_factor, float clamp_min, float clamp_max) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    float sum = 0.0f;
    for(int i=0; i<input_size; i++) {
        int idx = row * input_size + i;
        float val = matmul_output[idx] * scale_factor;
        val = fmaxf(clamp_min, fminf(val, clamp_max));
        sum += val;
    }

    float log_sum = logf(sum);
    float mish = log_sum * (tanhf(log_sum * (log_sum + 3.0f)) / 6.0f);
    output[row] = log_sum * mish;
}

torch::Tensor fused_op_cuda(torch::Tensor matmul_output, float scale_factor, 
                            float clamp_min, float clamp_max) {
    int batch_size = matmul_output.size(0);
    int input_size = matmul_output.size(1);
    
    torch::Tensor output = torch::empty({batch_size, 1}, matmul_output.options());
    
    dim3 grid(batch_size);
    dim3 block(256);
    
    fused_op_kernel<<<grid, block>>>(
        matmul_output.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        scale_factor,
        clamp_min,
        clamp_max
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor matmul_output, float scale_factor, 
                            float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            self.matmul(x), 
            self.scale_factor, 
            self.clamp_min, 
            self.clamp_max
        )