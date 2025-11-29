import argparse
import os
import sys
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
import cv2
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model import ForgeryModel
from src.utils.losses import BCEDiceLoss, iou_score
from src.utils.metrics import precision_recall_f1
from src.utils.gpu import get_device, describe_device
from src.utils.postprocess import postprocess_mask

class ForgeryDataset(Dataset):
    def __init__(self, csv_path, split='train', img_size=256):
        self.df = pd.read_csv(csv_path)
        self.df = self.df[self.df['split']==split].reset_index(drop=True)
        self.img_size = img_size
        self.tx = transforms.Compose([
            transforms.ToTensor(),
        ])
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
        img_t = self.tx(img)
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return img_t, mask_t

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-csv', required=True)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--img-size', type=int, default=256)
    ap.add_argument('--backbone', type=str, default='unet')
    ap.add_argument('--out-dir', type=str, default='checkpoints')
    return ap.parse_args()

def main():
    args = parse_args()
    device = get_device()
    print('Device:', describe_device())
    ds_train = ForgeryDataset(args.data_csv, 'train', img_size=args.img_size)
    ds_val = ForgeryDataset(args.data_csv, 'val', img_size=args.img_size)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=args.batch_size)
    model = ForgeryModel(backbone=args.backbone).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = BCEDiceLoss()
    best_iou = 0.0
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for img, mask in dl_train:
            img, mask = img.to(device), mask.to(device)
            seg, score = model(img)
            loss = loss_fn(seg, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()*img.size(0)
            batch_count += 1
            if batch_count % 100 == 0:
                print(f"  Batch {batch_count}/{len(dl_train)} - Loss: {loss.item():.4f}")
        avg_loss = total_loss/len(ds_train)
        # Validation
        model.eval()
        with torch.no_grad():
            ious=[]; precs=[]; recs=[]; f1s=[]
            for img, mask in dl_val:
                img, mask = img.to(device), mask.to(device)
                seg,_ = model(img)
                ious.append(iou_score(seg, mask).item())
                p,r,f = precision_recall_f1(seg, mask)
                precs.append(p.item()); recs.append(r.item()); f1s.append(f.item())
            miou = np.mean(ious); mp=np.mean(precs); mr=np.mean(recs); mf=np.mean(f1s)
        print(f"Epoch {epoch+1}/{args.epochs} loss={avg_loss:.4f} val_iou={miou:.4f} F1={mf:.4f}")
        if miou>best_iou:
            best_iou=miou
            ckpt_path = os.path.join(args.out_dir, 'best.pt')
            torch.save({'model':model.state_dict(),'iou':best_iou}, ckpt_path)
            print('Saved', ckpt_path)

if __name__ == '__main__':
    main()
