import torch
import torch.nn as nn
from torch.autograd import Function
import math
import adder_cuda

class AdderFunction(Function):
    @staticmethod
    def forward(ctx, X, W, stride, padding):
        # Assertions
        assert X.is_cuda and W.is_cuda
        assert X.dtype == torch.float32 and W.dtype == torch.float32
        assert X.dim() == 4 and W.dim() == 4
        assert X.size(1) == W.size(1)
        assert W.size(2) == W.size(3)

        X = X.contiguous()
        W = W.contiguous()

        N, Ci, Hi, Wi = X.size()
        Co, _, K, _ = W.size()
        Ho = (Hi + 2 * padding - K) // stride + 1
        Wo = (Wi + 2 * padding - K) // stride + 1

        # Use our Fused Forward Kernel
        out_flat = torch.empty((Co, N * Ho * Wo), device=X.device, dtype=X.dtype)
        adder_cuda.ADDER_CONV_FUSED(X, W, out_flat, stride, padding)
        
        output = out_flat.view(Co, N, Ho, Wo).permute(1, 0, 2, 3).contiguous()

        ctx.save_for_backward(X, W)
        ctx.stride = stride
        ctx.padding = padding
        return output

    @staticmethod
    def backward(ctx, grad_output):
        X, W = ctx.saved_tensors
        stride = ctx.stride
        padding = ctx.padding
        
        # Ensure grad_output is contiguous for the CUDA kernel
        # Permute grad_output to match the (Co, N*Ho*Wo) layout used in the kernel
        grad_output_p = grad_output.permute(1, 0, 2, 3).contiguous().view(W.size(0), -1)
        
        grad_W = torch.zeros_like(W)
        grad_X = torch.zeros_like(X)
        
        # Call the new Fused Backward Kernel - NO UNFOLD/FOLD!
        adder_cuda.ADDER_BACKWARD_FUSED(grad_output_p, X, W, grad_W, grad_X, stride, padding)
        
        # AdderNet Gradient Normalization
        # We normalize the weight gradient to balance the learning scale
        eta = 0.1
        norm = grad_W.norm(p=2).clamp(min=1e-12)
        grad_W = grad_W / norm * math.sqrt(W.numel()) * eta
        
        return grad_X, grad_W, None, None

class adder2d(nn.Module):
    def __init__(self, input_channel, output_channel, kernel_size, stride=1, padding=0, bias=False):
        super(adder2d, self).__init__()
        self.stride = stride
        self.padding = padding
        self.input_channel = input_channel
        self.output_channel = output_channel
        self.kernel_size = kernel_size

        self.adder = torch.nn.Parameter(nn.init.normal_(torch.randn(output_channel, input_channel, kernel_size, kernel_size)))
        self.bias = bias
        if bias:
            self.b = torch.nn.Parameter(nn.init.uniform_(torch.zeros(output_channel)))

    def forward(self, x):
        output = AdderFunction.apply(x, self.adder, self.stride, self.padding)
        if self.bias:
            output += self.b.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        return output
