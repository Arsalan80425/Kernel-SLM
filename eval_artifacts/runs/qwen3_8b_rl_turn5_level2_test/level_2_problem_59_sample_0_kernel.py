# Custom CUDA extension for fused scaled_swish kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void scaled_swish_kernel(const float* input, float scaling, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] * scaling;
        output[idx] = val * (1.0f / (1.0f + expf(-val)));
    }
}

torch::Tensor scaled_swish_cuda(torch::Tensor input, float scaling) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    scaled_swish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), scaling, output.data_ptr<float>(), num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_swish_cuda(torch::Tensor input, float scaling);
"""

# Load the CUDA extension
scaled_swish = load_inline(
    name='scaled_swish',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.matmul(x)
        x = scaled_swish.scaled_swish_cuda(x, self.scaling_factor)
        return x