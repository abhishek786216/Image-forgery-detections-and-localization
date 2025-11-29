import torch
from torch import nn
try:
    import timm
except ImportError:
    timm = None

class SegFormerWrapper(nn.Module):
    def __init__(self, in_channels=3, model_name='segformer_b0', num_classes=1):
        super().__init__()
        if timm is None:
            raise ImportError('timm not installed. Install timm to use SegFormer.')
        self.encoder = timm.create_model(model_name, pretrained=True, in_chans=in_channels, features_only=True)
        feat_channels = self.encoder.feature_info.channels()
        # Simple decoder: upsample last feature map progressively
        self.conv1 = nn.Conv2d(feat_channels[-1], 128, 3, padding=1)
        self.conv2 = nn.Conv2d(128, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 32, 3, padding=1)
        self.out = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        feats = self.encoder(x)
        y = feats[-1]
        y = torch.relu(self.conv1(y))
        y = torch.nn.functional.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False)
        y = torch.relu(self.conv2(y))
        y = torch.nn.functional.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False)
        y = torch.relu(self.conv3(y))
        # Final upscale to input size
        y = torch.nn.functional.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=False)
        return self.out(y)

if __name__ == '__main__':
    if timm is not None:
        model = SegFormerWrapper(in_channels=3)
        dummy = torch.randn(1,3,256,256)
        out = model(dummy)
        print(out.shape)
    else:
        print('timm not available; skip test.')
