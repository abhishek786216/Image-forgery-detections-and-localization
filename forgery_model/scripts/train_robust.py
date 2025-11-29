import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
import json
from tqdm import tqdm
from src.models.model import ForgeryModel
from src.utils.losses import CombinedLoss, iou_score
from src.utils.metrics import (precision_recall_f1, pixel_accuracy, 
                                compute_auc_roc, boundary_f1, dice_coefficient)
from src.utils.gpu import get_device, describe_device

class ForgeryDataset(Dataset):
    def __init__(self, csv_path, split='train', img_size=256):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df['split']==split].reset_index(drop=True)
        self.img_size = img_size
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row['tampered_path'])
        if img is None:
            raise RuntimeError(f"Failed reading {row['tampered_path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size, self.img_size))
        mask = (mask>0).astype(np.float32)
        img_t = torch.from_numpy(img).permute(2,0,1).float()/255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return img_t, mask_t

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-csv', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--img-size', type=int, default=256)
    ap.add_argument('--out-dir', type=str, default='forgery_model/checkpoints')
    return ap.parse_args()

def main():
    args = parse_args()
    device = get_device()
    print('Device:', describe_device())
    print(f'Training for {args.epochs} epochs with batch size {args.batch_size}')
    
    ds_train = ForgeryDataset(args.data_csv, 'train', img_size=args.img_size)
    ds_val = ForgeryDataset(args.data_csv, 'val', img_size=args.img_size)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size, num_workers=0)
    
    # Enhanced model with all features enabled
    model = ForgeryModel(
        backbone='unet', 
        use_bayar=True, 
        use_srm=True, 
        use_ela=True, 
        use_dct=True, 
        use_attention=True
    ).to(device)
    
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Combined loss: BCE+Dice+Focal+Edge
    loss_fn = CombinedLoss(bce_dice_weight=0.5, focal_weight=0.2, edge_weight=0.3)
    
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    best_iou = 0.0
    
    # Extended history tracking
    history = {
        'epoch': [], 
        'train_loss': [], 
        'val_iou': [], 
        'val_precision': [], 
        'val_recall': [], 
        'val_f1': [],
        'val_pixel_acc': [],
        'val_auc_roc': [],
        'val_boundary_f1': [],
        'val_dice': []
    }

    try:
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0
            
            pbar = tqdm(dl_train, desc=f"Epoch {epoch+1}/{args.epochs}", ncols=100)
            for img, mask in pbar:
                img, mask = img.to(device), mask.to(device)
                seg, score = model(img)
                loss = loss_fn(seg, mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item()*img.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_loss = total_loss/len(ds_train)
            
            # Validation with all metrics
            model.eval()
            ious, precs, recs, f1s, pix_accs, aucs, boundary_f1s, dices = [], [], [], [], [], [], [], []
            
            with torch.no_grad():
                for img, mask in tqdm(dl_val, desc="Validating", ncols=100, leave=False):
                    img, mask = img.to(device), mask.to(device)
                    seg, _ = model(img)
                    
                    # Basic metrics
                    ious.append(iou_score(seg, mask).item())
                    p, r, f = precision_recall_f1(seg, mask)
                    precs.append(p.item())
                    recs.append(r.item())
                    f1s.append(f.item())
                    
                    # Advanced metrics
                    pix_accs.append(pixel_accuracy(seg, mask).item())
                    
                    auc = compute_auc_roc(seg, mask)
                    if auc is not None:
                        aucs.append(auc)
                    
                    boundary_f1s.append(boundary_f1(seg, mask).item())
                    dices.append(dice_coefficient(seg, mask).item())
            
            # Compute averages
            miou = np.mean(ious) if ious else 0.0
            mprec = np.mean(precs) if precs else 0.0
            mrec = np.mean(recs) if recs else 0.0
            mf1 = np.mean(f1s) if f1s else 0.0
            mpix_acc = np.mean(pix_accs) if pix_accs else 0.0
            mauc = np.mean(aucs) if aucs else 0.0
            mboundary_f1 = np.mean(boundary_f1s) if boundary_f1s else 0.0
            mdice = np.mean(dices) if dices else 0.0
            
            # Save all metrics to history
            history['epoch'].append(epoch+1)
            history['train_loss'].append(avg_loss)
            history['val_iou'].append(miou)
            history['val_precision'].append(mprec)
            history['val_recall'].append(mrec)
            history['val_f1'].append(mf1)
            history['val_pixel_acc'].append(mpix_acc)
            history['val_auc_roc'].append(mauc)
            history['val_boundary_f1'].append(mboundary_f1)
            history['val_dice'].append(mdice)
            
            # Enhanced logging
            print(f"\nEpoch {epoch+1}/{args.epochs}")
            print(f"  Loss: {avg_loss:.4f}")
            print(f"  IoU: {miou:.4f} | Dice: {mdice:.4f} | F1: {mf1:.4f}")
            print(f"  Precision: {mprec:.4f} | Recall: {mrec:.4f}")
            print(f"  Pixel Acc: {mpix_acc:.4f} | AUC-ROC: {mauc:.4f}")
            print(f"  Boundary F1: {mboundary_f1:.4f}")
            
            if miou > best_iou:
                best_iou = miou
                ckpt_path = Path(args.out_dir) / 'best.pt'
                torch.save({'model': model.state_dict(), 'iou': best_iou, 'epoch': epoch+1}, ckpt_path)
                print(f"✓ Saved checkpoint (IoU: {best_iou:.4f})")
            
            # Save history
            history_path = Path(args.out_dir) / 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2)
    
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
        ckpt_path = Path(args.out_dir) / 'best.pt'
        torch.save({'model': model.state_dict(), 'iou': best_iou, 'epoch': epoch}, ckpt_path)
        history_path = Path(args.out_dir) / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"✓ Saved current checkpoint and history")
    
    print(f"\n✅ Training complete! Best IoU: {best_iou:.4f}")

if __name__ == '__main__':
    main()
