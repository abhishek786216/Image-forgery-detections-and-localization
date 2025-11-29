import argparse
import csv
import os
from pathlib import Path
import random

IMAGE_EXTS = {'.jpg','.jpeg','.png','.tif','.bmp'}

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--casia-root', required=True, help='Path to CASIA2 root containing Au/, Tp/, CASIA 2 Groundtruth/')
    ap.add_argument('--out-dir', required=True, help='Output structured directory root')
    ap.add_argument('--split-train', type=float, default=0.7)
    ap.add_argument('--split-val', type=float, default=0.15)
    ap.add_argument('--img-size', type=int, default=512)  # placeholder (resize logic can be added later)
    ap.add_argument('--seed', type=int, default=42)
    return ap.parse_args()

def main():
    args = parse_args()
    random.seed(args.seed)
    root = Path(args.casia_root)
    tp_dir = root/'Tp'
    mask_dir = root/'CASIA 2 Groundtruth'
    au_dir = root/'Au'
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    tp_files = [f for f in tp_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    for f in tp_files:
        stem = f.stem
        mask_name = stem + '_gt.png'
        mask_path = mask_dir / mask_name
        if not mask_path.exists():
            continue
        parts = stem.split('_')
        # Extract simple fields with defensive fallback
        manipulation = parts[2] if len(parts) > 2 else 'UNK'
        host_cat = parts[5] if len(parts) > 5 else 'UNK'
        donor_cat = parts[6] if len(parts) > 6 else host_cat
        variant = parts[-1]
        # Authentic pairing heuristic: host category + id inside host_cat (e.g., nat10114)
        authentic_candidate = au_dir / (host_cat + '.jpg')
        authentic_path = ''
        if authentic_candidate.exists():
            authentic_path = str(authentic_candidate)
        rows.append({
            'tampered_path': str(f),
            'mask_path': str(mask_path),
            'authentic_path': authentic_path,
            'manipulation_code': manipulation,
            'host_category': host_cat,
            'donor_category': donor_cat,
            'variant': variant
        })
    random.shuffle(rows)
    n = len(rows)
    n_train = int(n*args.split_train)
    n_val = int(n*args.split_val)
    split_marks = ['train']*n
    for i in range(n_train, n_train+n_val):
        if i < n:
            split_marks[i] = 'val'
    for i in range(n_train+n_val, n):
        split_marks[i] = 'test'
    csv_path = out_dir/'metadata.csv'
    with open(csv_path, 'w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys())+['split'])
        writer.writeheader()
        for r, s in zip(rows, split_marks):
            r2 = r.copy(); r2['split'] = s
            writer.writerow(r2)
    print('Wrote metadata:', csv_path, 'Total samples:', n)

if __name__ == '__main__':
    main()
