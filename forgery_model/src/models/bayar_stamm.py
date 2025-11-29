import torch
from torch import nn

class BayarStammConv(nn.Module):
    """Bayar & Stamm constrained convolution layer.
    Constraint: sum of weights = 0 and center weight = -sum(others).
    Implemented by projecting weights after each forward (option for training step call).
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, padding: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.kernel_size = kernel_size
        self.register_buffer('mask_center', torch.zeros(1))  # placeholder
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            self.conv.weight.zero_()
            self.project_weights()

    @torch.no_grad()
    def project_weights(self):
        w = self.conv.weight.data  # (out,in,k,k)
        k = self.kernel_size
        center = k // 2
        for o in range(w.shape[0]):
            for i in range(w.shape[1]):
                kernel = w[o, i]
                total = kernel.sum() - kernel[center, center]
                kernel[center, center] = -total
        # Enforce zero-sum per (o,i) kernel
        # (Center just set accordingly) so sum should now be zero automatically.

    def forward(self, x):
        # Project before use (can also do after optimizer step externally)
        self.project_weights()
        return self.conv(x)

if __name__ == '__main__':
    layer = BayarStammConv(3, 8)
    dummy = torch.randn(2,3,64,64)
    out = layer(dummy)
    print(out.shape)
