import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for the custom model
@triton.jit
def model_kernel(x, y, scaling_factor, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask, dtype=tl.float32)
    y_block = tl.load(y + block_start, mask=mask, dtype=tl.float32)

    # Compute sigmoid
    sigmoid_x = tl.sigmoid(x_block)

    # Apply scaling factor
    scaled_x = sigmoid_x * scaling_factor

    # Add original x
    out_block = scaled_x + y_block

    # Store result
    tl.store(out + block_start, out_block, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        batch_size = x.size(0)
        input_size = x.size(1)
        hidden_size = self.hidden_size

        # Ensure input size matches
        assert input_size == self.input_size, "Input size mismatch"

        # Allocate output tensor
        output = torch.empty(batch_size, hidden_size, device=x.device, dtype=x.dtype)

        # Launch Triton kernel
        n_elements = hidden_size
        grid = (triton.cdiv(n_elements, 128),)
        model_kernel[grid](x, x, self.scaling_factor, output, n_elements, 128)

        return output