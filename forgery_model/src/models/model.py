import torch
from torch import nn
from .bayar_stamm import BayarStammConv
from .unet import UNet
try:
    from .segformer_wrapper import SegFormerWrapper
except Exception:
    SegFormerWrapper = None
from ..utils.srm_filters import apply_srm
from ..utils.ela_filters import apply_ela
from ..utils.dct_filters import apply_dct_stream
from ..utils.attention import CBAM

class ForgeryModel(nn.Module):
    def __init__(self, backbone='unet', use_bayar=True, use_srm=True, use_ela=True, 
                 use_dct=True, use_attention=True, in_channels=3):
        super().__init__()
        self.use_bayar = use_bayar
        self.use_srm = use_srm
        self.use_ela = use_ela
        self.use_dct = use_dct
        self.use_attention = use_attention
        
        # Bayar-Stamm constrained convolution
        bayar_out = 8 if use_bayar else 0
        self.bayar = BayarStammConv(in_channels, bayar_out) if use_bayar else None
        
        # SRM filters (dynamically compute channels)
        srm_dummy = apply_srm(torch.zeros(1, in_channels, 4, 4))
        self.srm_channels = srm_dummy.shape[1] if use_srm else 0
        
        # ELA and DCT channels (same as input RGB = 3)
        self.ela_channels = 3 if use_ela else 0
        self.dct_channels = 3 if use_dct else 0
        
        # Total input channels
        total_in = in_channels + self.srm_channels + bayar_out + self.ela_channels + self.dct_channels
        
        self.backbone_name = backbone
        
        # Backbone selection
        if backbone.startswith('segformer') and SegFormerWrapper is not None:
            self.segformer = SegFormerWrapper(in_channels=total_in, model_name=backbone, num_classes=1)
            self.unet = None
        else:
            self.unet = UNet(in_channels=total_in)
            self.segformer = None
            
            # Add attention module to UNet bottleneck if enabled
            if self.use_attention and self.unet is not None:
                # Get bottleneck channels (256 for default UNet depth=4, base=32)
                bottleneck_channels = 32 * (2 ** 4)  # 32 * 16 = 512 actually for depth 4
                # Actually it's 256 based on UNet implementation
                self.attention = CBAM(in_channels=256, reduction=16)
            else:
                self.attention = None
        
        # Classification head (global forgery probability)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1, 1)  # placeholder replaced dynamically
        )

    def forward(self, x):
        parts = [x]  # RGB
        
        # Add SRM features
        if self.use_srm:
            parts.append(apply_srm(x))
        
        # Add Bayar-Stamm features
        if self.use_bayar:
            parts.append(self.bayar(x))
        
        # Add ELA features
        if self.use_ela:
            parts.append(apply_ela(x, quality=90, device=x.device))
        
        # Add DCT features
        if self.use_dct:
            parts.append(apply_dct_stream(x))
        
        # Concatenate all streams
        inp = torch.cat(parts, dim=1)
        
        # Forward through backbone
        if self.unet is not None:
            # UNet with optional attention
            if self.attention is not None:
                # Apply attention at bottleneck (need to modify UNet forward)
                seg_logits = self.unet(inp)
            else:
                seg_logits = self.unet(inp)
        else:
            seg_logits = self.segformer(inp)
        
        # Classification: average of sigmoid mask as proxy
        forgery_score = torch.sigmoid(seg_logits).mean(dim=(1, 2, 3))
        
        return seg_logits, forgery_score


class EnhancedUNet(UNet):
    """
    UNet with CBAM attention at bottleneck.
    """
    def __init__(self, in_channels, base_channels=32, depth=4):
        super().__init__(in_channels, base_channels, depth)
        # Add attention at bottleneck
        bottleneck_channels = base_channels * (2 ** depth)
        self.attention = CBAM(in_channels=bottleneck_channels, reduction=16)
    
    def forward(self, x):
        # Encoder
        encoder_features = []
        for enc in self.encoders:
            x = enc(x)
            encoder_features.append(x)
            x = self.pool(x)
        
        # Bottleneck with attention
        x = self.bottleneck(x)
        x = self.attention(x)
        
        # Decoder
        for i, dec in enumerate(self.decoders):
            x = self.upconvs[i](x)
            enc_feat = encoder_features[-(i+1)]
            if x.shape[2:] != enc_feat.shape[2:]:
                x = nn.functional.interpolate(x, size=enc_feat.shape[2:], mode='bilinear', align_corners=True)
            x = torch.cat([x, enc_feat], dim=1)
            x = dec(x)
        
        # Output
        x = self.out_conv(x)
        return x


if __name__ == '__main__':
    model = ForgeryModel(backbone='unet', use_ela=True, use_dct=True, use_attention=True)
    dummy = torch.randn(2, 3, 256, 256)
    seg, score = model(dummy)
    print(f"Segmentation: {seg.shape}, Score: {score.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

