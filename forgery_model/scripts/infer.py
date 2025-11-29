import argparse
import sys
import torch
import cv2
from pathlib import Path
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model import ForgeryModel
from src.utils.postprocess import postprocess_mask, overlay_red
from src.utils.gpu import get_device, describe_device

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--backbone', default='unet')
    ap.add_argument('--img-size', type=int, default=256)
    return ap.parse_args()

def load_image(path, img_size):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f'Failed to read {path}')
    orig = img.copy()
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    tensor = torch.from_numpy(img).permute(2,0,1).float()/255.0
    return tensor.unsqueeze(0), orig

def main():
    args = parse_args()
    device = get_device()
    print('Device:', describe_device())
    model = ForgeryModel(backbone=args.backbone).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    inp, orig = load_image(args.input, args.img_size)
    inp = inp.to(device)
    with torch.no_grad():
        seg_logits, score = model(inp)
    mask = postprocess_mask(seg_logits, threshold=0.5, morph=True)
    overlay = overlay_red(orig, cv2.resize(mask, (orig.shape[1], orig.shape[0])))
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir/'overlay.png'
    mask_path = out_dir/'mask.png'
    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(mask_path), mask)
    print('Forgery probability:', float(score.item()))
    print('Saved:', overlay_path, mask_path)

if __name__ == '__main__':
    main()
