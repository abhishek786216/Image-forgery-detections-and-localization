import torch
from torch import nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.w = bce_weight
        self.smooth = smooth

    def forward(self, preds, targets):
        bce = self.bce(preds, targets)
        probs = torch.sigmoid(preds)
        intersection = (probs * targets).sum(dim=(1,2,3))
        dice = (2*intersection + self.smooth) / (probs.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3)) + self.smooth)
        dice_loss = 1 - dice.mean()
        return self.w * bce + (1 - self.w) * dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Down-weights easy examples and focuses on hard negatives.
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, preds, targets):
        """
        Args:
            preds: Logits (B, 1, H, W)
            targets: Binary targets (B, 1, H, W)
        """
        # Compute BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
        
        # Get probabilities
        probs = torch.sigmoid(preds)
        
        # Compute focal weight: (1 - pt)^gamma
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply alpha weighting
        alpha_weight = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        
        # Combine
        focal_loss = alpha_weight * focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class EdgeLoss(nn.Module):
    """
    Edge-aware loss that penalizes errors at forgery boundaries.
    Uses Sobel filter to detect edges in ground truth mask.
    """
    def __init__(self, edge_weight=2.0):
        super().__init__()
        self.edge_weight = edge_weight
        
        # Sobel filters for edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        self.sobel_x = sobel_x.view(1, 1, 3, 3)
        self.sobel_y = sobel_y.view(1, 1, 3, 3)
    
    def forward(self, preds, targets):
        """
        Args:
            preds: Logits (B, 1, H, W)
            targets: Binary targets (B, 1, H, W)
        """
        device = preds.device
        self.sobel_x = self.sobel_x.to(device)
        self.sobel_y = self.sobel_y.to(device)
        
        # Detect edges in ground truth
        edges_x = F.conv2d(targets, self.sobel_x, padding=1)
        edges_y = F.conv2d(targets, self.sobel_y, padding=1)
        edges = torch.sqrt(edges_x ** 2 + edges_y ** 2)
        
        # Normalize edges to [0, 1]
        edges = (edges - edges.min()) / (edges.max() - edges.min() + 1e-8)
        
        # Create edge weight map (higher weight at boundaries)
        edge_map = 1.0 + (self.edge_weight - 1.0) * edges
        
        # Compute weighted BCE
        bce_loss = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
        weighted_loss = bce_loss * edge_map
        
        return weighted_loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined loss: BCE + Dice + Focal + Edge
    """
    def __init__(self, bce_dice_weight=0.5, focal_weight=0.2, edge_weight=0.3):
        super().__init__()
        self.bce_dice = BCEDiceLoss(bce_weight=0.5)
        self.focal = FocalLoss(alpha=0.25, gamma=2.0)
        self.edge = EdgeLoss(edge_weight=2.0)
        
        self.w_bce_dice = bce_dice_weight
        self.w_focal = focal_weight
        self.w_edge = edge_weight
    
    def forward(self, preds, targets):
        loss_bce_dice = self.bce_dice(preds, targets)
        loss_focal = self.focal(preds, targets)
        loss_edge = self.edge(preds, targets)
        
        total_loss = (self.w_bce_dice * loss_bce_dice + 
                      self.w_focal * loss_focal + 
                      self.w_edge * loss_edge)
        
        return total_loss


def iou_score(preds, targets, threshold=0.5, eps=1e-6):
    probs = torch.sigmoid(preds)
    bin_mask = (probs > threshold).float()
    intersection = (bin_mask * targets).sum(dim=(1,2,3))
    union = bin_mask.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3)) - intersection
    iou = (intersection + eps) / (union + eps)
    return iou.mean()

