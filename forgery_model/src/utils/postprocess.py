import cv2
import numpy as np
import torch

def postprocess_mask(logits: torch.Tensor, threshold: float = 0.5, morph: bool = True) -> np.ndarray:
    # logits: (1,1,H,W)
    probs = torch.sigmoid(logits)[0,0].detach().cpu().numpy()
    mask = (probs > threshold).astype(np.uint8)*255
    if morph:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask

def overlay_red(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    overlay = image_bgr.copy()
    red = np.zeros_like(image_bgr)
    red[:,:,2] = 255  # Red channel
    # Ensure mask is 2D
    if mask.ndim == 3:
        mask = mask[:,:,0]
    m = mask > 0
    overlay[m] = (alpha*red[m] + (1-alpha)*overlay[m]).astype(np.uint8)
    return overlay
