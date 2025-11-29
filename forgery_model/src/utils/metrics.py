import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score


def precision_recall_f1(preds, targets, threshold=0.5, eps=1e-6):
    probs = torch.sigmoid(preds)
    bin_mask = (probs > threshold).float()
    tp = (bin_mask * targets).sum(dim=(1,2,3))
    fp = (bin_mask * (1 - targets)).sum(dim=(1,2,3))
    fn = ((1 - bin_mask) * targets).sum(dim=(1,2,3))
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return precision.mean(), recall.mean(), f1.mean()


def pixel_accuracy(preds, targets, threshold=0.5):
    """
    Compute pixel-wise classification accuracy.
    
    Args:
        preds: Logits (B, 1, H, W)
        targets: Binary targets (B, 1, H, W)
        threshold: Threshold for binary classification
    
    Returns:
        Pixel accuracy as float
    """
    probs = torch.sigmoid(preds)
    bin_mask = (probs > threshold).float()
    correct = (bin_mask == targets).float().sum()
    total = targets.numel()
    return correct / total


def specificity(preds, targets, threshold=0.5, eps=1e-6):
    """
    Compute specificity (True Negative Rate).
    Measures how well the model identifies authentic regions.
    
    Args:
        preds: Logits (B, 1, H, W)
        targets: Binary targets (B, 1, H, W)
        threshold: Threshold for binary classification
        eps: Small constant for numerical stability
    
    Returns:
        Specificity as float
    """
    probs = torch.sigmoid(preds)
    bin_mask = (probs > threshold).float()
    tn = ((1 - bin_mask) * (1 - targets)).sum(dim=(1,2,3))
    fp = (bin_mask * (1 - targets)).sum(dim=(1,2,3))
    spec = (tn + eps) / (tn + fp + eps)
    return spec.mean()


def compute_auc_roc(preds, targets):
    """
    Compute AUC-ROC score.
    Threshold-independent metric measuring model's discrimination ability.
    
    Args:
        preds: Logits (B, 1, H, W)
        targets: Binary targets (B, 1, H, W)
    
    Returns:
        AUC-ROC score as float, or None if computation fails
    """
    try:
        probs = torch.sigmoid(preds).detach().cpu().numpy().flatten()
        targets_np = targets.detach().cpu().numpy().flatten()
        
        # Check if both classes are present
        if len(np.unique(targets_np)) < 2:
            return None
        
        auc = roc_auc_score(targets_np, probs)
        return auc
    except Exception:
        return None


def boundary_f1(preds, targets, threshold=0.5, dilation_radius=2, eps=1e-6):
    """
    Compute F1 score at mask boundaries.
    Measures how well the model localizes forgery edges.
    
    Args:
        preds: Logits (B, 1, H, W)
        targets: Binary targets (B, 1, H, W)
        threshold: Threshold for binary classification
        dilation_radius: Radius for boundary extraction
        eps: Small constant for numerical stability
    
    Returns:
        Boundary F1 score as float
    """
    probs = torch.sigmoid(preds)
    bin_mask = (probs > threshold).float()
    
    # Extract boundaries using morphological operations
    kernel_size = 2 * dilation_radius + 1
    
    # Dilate
    dilated_targets = F.max_pool2d(
        targets, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=dilation_radius
    )
    dilated_preds = F.max_pool2d(
        bin_mask, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=dilation_radius
    )
    
    # Erode (use negative max pooling trick)
    eroded_targets = -F.max_pool2d(
        -targets, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=dilation_radius
    )
    eroded_preds = -F.max_pool2d(
        -bin_mask, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=dilation_radius
    )
    
    # Boundary = Dilated - Eroded
    boundary_targets = (dilated_targets - eroded_targets).clamp(0, 1)
    boundary_preds = (dilated_preds - eroded_preds).clamp(0, 1)
    
    # Compute F1 on boundaries
    tp = (boundary_preds * boundary_targets).sum(dim=(1,2,3))
    fp = (boundary_preds * (1 - boundary_targets)).sum(dim=(1,2,3))
    fn = ((1 - boundary_preds) * boundary_targets).sum(dim=(1,2,3))
    
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    
    return f1.mean()


def dice_coefficient(preds, targets, threshold=0.5, eps=1e-6):
    """
    Compute Dice coefficient (similar to F1, but for segmentation).
    
    Args:
        preds: Logits (B, 1, H, W)
        targets: Binary targets (B, 1, H, W)
        threshold: Threshold for binary classification
        eps: Small constant for numerical stability
    
    Returns:
        Dice coefficient as float
    """
    probs = torch.sigmoid(preds)
    bin_mask = (probs > threshold).float()
    
    intersection = (bin_mask * targets).sum(dim=(1,2,3))
    union = bin_mask.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
    
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()

