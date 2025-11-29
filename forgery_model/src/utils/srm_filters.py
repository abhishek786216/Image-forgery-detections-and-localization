import torch
import torch.nn.functional as F

# A small subset of SRM-like high-pass kernels; can be expanded.
# Each kernel is 3x3; we stack them into a conv weight tensor.
_SRM_KERNELS = [
    [[0, 0, 0],[0, 1, -1],[0, 0, 0]],
    [[0, 0, 0],[0, -1, 1],[0, 0, 0]],
    [[0, 1, 0],[1, -4, 1],[0, 1, 0]],
    [[-1, 2, -1],[2, -4, 2],[-1, 2, -1]],
    [[0,-1,0],[-1,5,-1],[0,-1,0]],
    [[1,-2,1],[-2,4,-2],[1,-2,1]],
    [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
    [[2,-1,2],[-1,-4,-1],[2,-1,2]],
]

def get_srm_conv(in_channels: int = 1, device = 'cpu'):
    # Create conv applying all SRM kernels to each input channel
    # Ensure device is a torch.device object
    if not isinstance(device, torch.device):
        device = torch.device(device)
    
    k = torch.tensor(_SRM_KERNELS, dtype=torch.float32, device=device)
    num_kernels = k.size(0)
    # For grouped conv: weight shape is (out_ch, in_ch/groups, kH, kW)
    # With groups=in_channels: (num_kernels*in_channels, 1, 3, 3)
    weight = k.unsqueeze(1)  # (num_k, 1, 3, 3)
    weight = weight.repeat(in_channels, 1, 1, 1)  # (num_k*in_ch, 1, 3, 3)
    
    conv = torch.nn.Conv2d(in_channels, num_kernels * in_channels, kernel_size=3, padding=1, bias=False, groups=in_channels)
    conv = conv.to(device)
    with torch.no_grad():
        conv.weight.copy_(weight)
    conv.weight.requires_grad = False
    return conv

def apply_srm(x: torch.Tensor) -> torch.Tensor:
    # x: (B,C,H,W); operate per channel, stack responses
    conv = get_srm_conv(in_channels=x.shape[1], device=x.device)
    y = conv(x)
    return y

if __name__ == '__main__':
    dummy = torch.randn(2,3,64,64)
    res = apply_srm(dummy)
    print('Residual shape:', res.shape)
