"""
ELA (Error Level Analysis) for detecting JPEG compression inconsistencies.
Forged regions often have different compression levels than authentic regions.
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from io import BytesIO
from PIL import Image


def apply_ela(image: torch.Tensor, quality: int = 90, device=None) -> torch.Tensor:
    """
    Apply Error Level Analysis to detect compression inconsistencies.
    
    Args:
        image: Input tensor (B, 3, H, W) normalized to [0, 1]
        quality: JPEG quality for resaving (default: 90)
        device: Target device (will inherit from input if None)
    
    Returns:
        ELA tensor (B, 3, H, W) showing compression differences
    """
    if device is None:
        device = image.device
    
    batch_size = image.shape[0]
    ela_batch = []
    
    for i in range(batch_size):
        # Convert tensor to numpy (0-255)
        img_np = (image[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        # Convert to PIL Image
        pil_img = Image.fromarray(img_np)
        
        # Save as JPEG with specified quality
        buffer = BytesIO()
        pil_img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        # Reload the compressed image
        compressed_img = Image.open(buffer)
        compressed_np = np.array(compressed_img)
        
        # Compute difference (Error Level)
        ela_np = np.abs(img_np.astype(np.float32) - compressed_np.astype(np.float32))
        
        # Enhance visibility (scale to full range)
        if ela_np.max() > 0:
            ela_np = (ela_np / ela_np.max() * 255).astype(np.uint8)
        
        # Convert back to tensor
        ela_tensor = torch.from_numpy(ela_np).permute(2, 0, 1).float() / 255.0
        ela_batch.append(ela_tensor)
    
    return torch.stack(ela_batch).to(device)


class ELALayer(nn.Module):
    """
    ELA as a preprocessing layer.
    Can be used in data augmentation or as part of model input.
    """
    def __init__(self, quality: int = 90):
        super().__init__()
        self.quality = quality
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, 3, H, W) in [0, 1]
        Returns:
            ELA tensor (B, 3, H, W)
        """
        return apply_ela(x, quality=self.quality, device=x.device)


def get_ela_features(image_path: str, quality: int = 90) -> np.ndarray:
    """
    Extract ELA features from an image file.
    
    Args:
        image_path: Path to image file
        quality: JPEG quality for analysis
    
    Returns:
        ELA features as numpy array (H, W, 3)
    """
    # Load original image
    original = Image.open(image_path)
    if original.mode != 'RGB':
        original = original.convert('RGB')
    
    original_np = np.array(original)
    
    # Compress and reload
    buffer = BytesIO()
    original.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer)
    compressed_np = np.array(compressed)
    
    # Compute ELA
    ela = np.abs(original_np.astype(np.float32) - compressed_np.astype(np.float32))
    
    # Enhance
    if ela.max() > 0:
        ela = (ela / ela.max() * 255).astype(np.uint8)
    
    return ela
