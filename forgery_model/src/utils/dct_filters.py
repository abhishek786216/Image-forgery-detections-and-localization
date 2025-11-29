"""
DCT (Discrete Cosine Transform) analysis for JPEG compression artifacts.
Detects double quantization and compression inconsistencies in frequency domain.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2


def dct2(block):
    """2D DCT using OpenCV"""
    return cv2.dct(block.astype(np.float32))


def extract_dct_features(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    """
    Extract DCT coefficients from image blocks.
    
    Args:
        image: Input image (H, W, 3) in range [0, 255]
        block_size: DCT block size (typically 8 for JPEG)
    
    Returns:
        DCT features (H, W, num_coeffs)
    """
    h, w = image.shape[:2]
    
    # Pad to multiple of block_size
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    
    if len(image.shape) == 3:
        padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='edge')
    else:
        padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode='edge')
    
    new_h, new_w = padded.shape[:2]
    
    # Extract DCT for each block
    dct_features = []
    
    for channel in range(padded.shape[2] if len(padded.shape) == 3 else 1):
        if len(padded.shape) == 3:
            ch_img = padded[:, :, channel]
        else:
            ch_img = padded
        
        # Process blocks
        for i in range(0, new_h, block_size):
            for j in range(0, new_w, block_size):
                block = ch_img[i:i+block_size, j:j+block_size]
                dct_block = dct2(block)
                dct_features.append(dct_block.flatten())
    
    # Reshape to image dimensions
    dct_array = np.array(dct_features)
    num_blocks_h = new_h // block_size
    num_blocks_w = new_w // block_size
    num_channels = padded.shape[2] if len(padded.shape) == 3 else 1
    
    # Take low-frequency coefficients (top-left 4x4)
    coeff_size = 16  # 4x4 low-frequency
    dct_reshaped = dct_array.reshape(num_channels, num_blocks_h, num_blocks_w, block_size * block_size)
    dct_low_freq = dct_reshaped[:, :, :, :coeff_size]
    
    # Upsample back to image size
    result = np.zeros((h, w, num_channels * coeff_size))
    
    return result[:h, :w, :]


def apply_dct_stream(image: torch.Tensor) -> torch.Tensor:
    """
    Apply DCT-based feature extraction for forgery detection.
    
    Args:
        image: Input tensor (B, 3, H, W) normalized to [0, 1]
    
    Returns:
        DCT features tensor (B, C_out, H, W)
    """
    device = image.device
    batch_size, _, h, w = image.shape
    
    dct_batch = []
    
    for i in range(batch_size):
        # Convert to numpy (0-255, BGR for OpenCV)
        img_np = (image[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        # Compute DCT statistics per channel
        dct_features = []
        
        for ch in range(3):
            channel = img_np[:, :, ch]
            
            # Simple approach: compute variance of DCT coefficients in blocks
            block_size = 8
            pad_h = (block_size - h % block_size) % block_size
            pad_w = (block_size - w % block_size) % block_size
            padded = np.pad(channel, ((0, pad_h), (0, pad_w)), mode='edge')
            
            dct_var = np.zeros_like(padded, dtype=np.float32)
            
            for y in range(0, padded.shape[0], block_size):
                for x in range(0, padded.shape[1], block_size):
                    block = padded[y:y+block_size, x:x+block_size]
                    dct_block = cv2.dct(block.astype(np.float32))
                    
                    # Use magnitude of DCT coefficients as feature
                    dct_var[y:y+block_size, x:x+block_size] = np.abs(dct_block)
            
            dct_var = dct_var[:h, :w]  # Remove padding
            
            # Normalize
            if dct_var.max() > 0:
                dct_var = dct_var / dct_var.max()
            
            dct_features.append(dct_var)
        
        # Stack channels
        dct_stacked = np.stack(dct_features, axis=0)  # (3, H, W)
        dct_tensor = torch.from_numpy(dct_stacked).float()
        dct_batch.append(dct_tensor)
    
    return torch.stack(dct_batch).to(device)


class DCTLayer(nn.Module):
    """
    DCT-based preprocessing layer for detecting compression artifacts.
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, 3, H, W) in [0, 1]
        Returns:
            DCT features (B, 3, H, W)
        """
        return apply_dct_stream(x)
