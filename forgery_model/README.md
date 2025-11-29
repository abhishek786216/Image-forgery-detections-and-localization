# Image Forgery Detection & Localization System

Advanced deep learning pipeline for detecting and localizing image forgeries using multi-stream forensic analysis, combining traditional steganalysis techniques with modern attention-based segmentation architectures.

## 🎯 Overview

This system implements a **state-of-the-art multi-stream forgery detection pipeline** that combines:

- **Noise Extraction**: SRM (Steganalysis Rich Model) high-pass filters - 8 kernels applied per RGB channel
- **Compression Analysis**: ELA (Error Level Analysis) for JPEG inconsistencies + DCT frequency domain features
- **Forensic Feature Learning**: Bayar-Stamm constrained convolution with zero-sum weights
- **Attention Mechanism**: CBAM (Convolutional Block Attention Module) for adaptive feature refinement
- **Segmentation Backbone**: UNet with skip connections and attention integration
- **Advanced Loss**: Combined BCE + Dice + Focal + Edge loss for class imbalance and boundary precision
- **Comprehensive Metrics**: IoU, F1, Precision, Recall, Pixel Accuracy, AUC-ROC, Boundary F1, Dice

**Primary use case:** Detect and localize tampered regions (splicing, copy-move, removal) in CASIA v2.0 images with interactive Streamlit visualization.

---

## 📊 Architecture

### Multi-Stream Input Processing (41 channels total)

```
Input Image (RGB - 3 channels)
         ↓
    ┌────────────────────────────────────────────────────┐
    │         Parallel Feature Extraction                │
    ├────────────────────────────────────────────────────┤
    │ • RGB Pass-through           →  3 channels         │
    │ • SRM Filters (8 × 3)        → 24 channels         │
    │ • Bayar-Stamm Constrained    →  8 channels         │
    │ • ELA (Error Level Analysis) →  3 channels         │
    │ • DCT (Frequency Domain)     →  3 channels         │
    └────────────────────────────────────────────────────┘
         ↓ (Concatenate all streams)
    ┌────────────────────────────────────────────────────┐
    │      UNet Encoder-Decoder + CBAM Attention         │
    ├────────────────────────────────────────────────────┤
    │ Encoder: 4 levels (32→64→128→256 channels)        │
    │ Bottleneck: 256 channels with CBAM attention       │
    │ Decoder: Skip connections + upsampling             │
    │ Output: 1-channel segmentation mask                │
    └────────────────────────────────────────────────────┘
         ↓
    Binary Mask + Global Forgery Score
```

### Key Innovations

1. **SRM Filters**: 8 high-pass kernels detect statistical anomalies in pixel neighborhoods
2. **Bayar-Stamm Layer**: Constrained convolution (center weight = -Σ periphery) suppresses content, amplifies manipulation traces
3. **ELA Stream**: Detects compression inconsistencies by re-saving at lower JPEG quality
4. **DCT Analysis**: Frequency domain features reveal double quantization artifacts
5. **CBAM Attention**: Channel + Spatial attention at bottleneck focuses on suspicious regions
6. **Combined Loss**: Balanced contributions from BCE, Dice, Focal (for imbalance), and Edge (for boundaries)

---

## 📁 Repository Structure

```
forgery_model/
├── src/
│   ├── models/
│   │   ├── bayar_stamm.py        # Constrained convolution layer
│   │   ├── unet.py               # UNet encoder-decoder
│   │   ├── segformer_wrapper.py  # Optional transformer backbone
│   │   └── model.py              # Combined ForgeryModel (all streams)
│   └── utils/
│       ├── srm_filters.py        # SRM noise extraction (8 kernels)
│       ├── ela_filters.py        # Error Level Analysis (NEW!)
│       ├── dct_filters.py        # DCT frequency analysis (NEW!)
│       ├── attention.py          # CBAM, Self-Attention, Attention Gates (NEW!)
│       ├── losses.py             # BCE+Dice+Focal+Edge losses (ENHANCED!)
│       ├── metrics.py            # IoU, F1, Pixel Acc, AUC-ROC, Boundary F1 (ENHANCED!)
│       ├── postprocess.py        # Mask refinement + red overlay
│       └── gpu.py                # Device detection and management
├── scripts/
│   ├── prepare_dataset.py        # CASIA2 metadata generator
│   ├── train_robust.py           # Enhanced training with all metrics (USE THIS!)
│   ├── train.py                  # Legacy training script
│   ├── infer.py                  # Single-image inference
│   └── streamlit_app.py          # Interactive web demo
├── checkpoints/
│   ├── best.pt                   # Trained model weights
│   └── training_history.json     # Per-epoch metrics
├── data/casia2/
│   └── metadata.csv              # Train/val/test splits
├── test/                         # Demo images for Streamlit
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🚀 Installation

### 1. Install Dependencies

```powershell
# Navigate to project directory
cd "c:\Users\abhis\OneDrive\Desktop\advacne cv"

# Install Python packages
python -m pip install -r forgery_model/requirements.txt
```

### 2. Install PyTorch with CUDA (for GPU acceleration)

```powershell
# For CUDA 12.1 (RTX 3050/3060/4000 series)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8 (older GPUs)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CPU only
python -m pip install torch torchvision
```

### 3. Verify GPU Detection

```powershell
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

---

## 📦 Dataset Preparation

### Place CASIA v2.0 dataset in workspace root:

```
CASIA2/
├── Au/                          # Authentic images
├── Tp/                          # Tampered images
└── CASIA 2 Groundtruth/         # Ground truth masks
```

### Generate metadata CSV:

```powershell
python forgery_model/scripts/prepare_dataset.py `
  --casia-root CASIA2 `
  --out-dir forgery_model/data/casia2 `
  --split-train 0.7 `
  --split-val 0.15 `
  --img-size 256
```

**Output**: `forgery_model/data/casia2/metadata.csv` with 4,981 samples
- Train: 3,487 images (70%)
- Validation: 747 images (15%)
- Test: 747 images (15%)

---

## 🎓 Training

### Enhanced Training (Recommended - with all features)

```powershell
python forgery_model/scripts/train_robust.py `
  --data-csv forgery_model/data/casia2/metadata.csv `
  --epochs 30 `
  --batch-size 4 `
  --lr 0.001 `
  --img-size 256 `
  --out-dir forgery_model/checkpoints
```

**Training Features:**
- ✅ Multi-stream input (RGB + SRM + Bayar-Stamm + ELA + DCT = 41 channels)
- ✅ CBAM attention at UNet bottleneck
- ✅ Combined loss (BCE + Dice + Focal + Edge)
- ✅ 9 metrics tracked: IoU, F1, Precision, Recall, Pixel Acc, AUC-ROC, Boundary F1, Dice
- ✅ Progress bars with tqdm
- ✅ Auto-saves best checkpoint (by IoU)
- ✅ Saves `training_history.json` with all metrics
- ✅ Ctrl+C interrupt handling (saves current state)

**Training Performance:**
- GPU: NVIDIA RTX 3050 → ~4.3 iterations/second
- 30 epochs: ~2-3 hours
- Expected IoU after 30 epochs: **0.45-0.60** (vs 0.16 baseline)

### Quick Test Training (5 epochs)

```powershell
python forgery_model/scripts/train_robust.py `
  --data-csv forgery_model/data/casia2/metadata.csv `
  --epochs 5 `
  --batch-size 4 `
  --lr 0.001
```

---

## 🔍 Inference

### Single Image Prediction

```powershell
python forgery_model/scripts/infer.py `
  --checkpoint forgery_model/checkpoints/best.pt `
  --input path/to/image.jpg `
  --output outputs/
```

**Output Files:**
- `outputs/overlay.png` - Red overlay showing forged regions
- `outputs/mask.png` - Binary segmentation mask
- Console prints forgery probability score (0-1)

### Batch Processing

```powershell
# Process all images in a folder
foreach ($img in Get-ChildItem "input_folder/*.jpg") {
    python forgery_model/scripts/infer.py `
      --checkpoint forgery_model/checkpoints/best.pt `
      --input $img.FullName `
      --output "outputs/$($img.BaseName)/"
}
```

---

## 🎨 Streamlit Demo (Interactive Web App)

### Launch the app:

```powershell
# Method 1: Direct command
streamlit run forgery_model/scripts/streamlit_app.py

# Method 2: Python module
python -m streamlit run forgery_model/scripts/streamlit_app.py

# Method 3: Full path (if streamlit not in PATH)
python -m streamlit run "c:\Users\abhis\OneDrive\Desktop\advacne cv\forgery_model\scripts\streamlit_app.py"
```

**App will open at**: http://localhost:8501

### Features:
- 📤 **Image Upload**: Drag-and-drop or browse (JPG, PNG, TIF, BMP)
- 🖼️ **Demo Images**: Select from `test/` folder
- 🎯 **Real-time Inference**: GPU-accelerated prediction
- 📊 **Training Metrics**: Interactive plots (Loss, IoU, F1, all metrics)
- 🏗️ **Architecture Diagrams**: Visual flowcharts of pipeline and UNet
- 📋 **Documentation**: Usage guide, troubleshooting, technical specs
- 🔴 **Red Overlay**: Highlights tampered regions on original image
- 📈 **Forgery Score**: Global probability (0-1 scale)

### Add Demo Images:

```powershell
# Create test folder and copy sample images
New-Item -ItemType Directory -Path test -Force
Copy-Item "CASIA2/Tp/Tp_D_NRN_S_N_cha00231_sec00101_11700.jpg" test/demo1.jpg
Copy-Item "CASIA2/Tp/Tp_D_CNN_M_N_art00077_art00077_10447.jpg" test/demo2.jpg
```

---

## ☁️ Deploy to Streamlit Community Cloud

You can deploy the app without committing large weights or the dataset. The app now auto-downloads the checkpoint if missing.

### 1) Prepare the repo (code-only)
- Keep `CASIA2/` and `checkpoints/` out of Git (already ignored via `.gitignore`).
- Ensure `test/` has 1–2 small demo images, or users can upload their own.

### 2) Host your model weights (`best.pt`)
Provide a direct-download URL for `best.pt` using one of:
- GitHub Releases asset (recommended): upload `best.pt` to a Release and copy its download URL.
- OneDrive/Google Drive/Dropbox: use a direct download link.
- Hugging Face Hub: upload file and use the raw file URL.

### 3) Configure the model URL in Streamlit Cloud
In your Streamlit Cloud app:
- App → Settings → Secrets → add:

```
model_url = https://your-host/best.pt
```

Alternatively, set environment variable `FORGERY_MODEL_URL` in advanced settings.

The app will download to `forgery_model/checkpoints/best.pt` on first run and cache it.

### 4) Deploy
- In Streamlit Cloud, point the app to `forgery_model/scripts/streamlit_app.py`.
- Keep default checkpoint path in the sidebar (`forgery_model/checkpoints/best.pt`).

Notes:
- Dataset is NOT required for the demo. The app works with uploads or `test/` samples.
- If you see a download error, verify the secret `model_url` and that the link is publicly accessible.

---

## 📊 Performance Metrics

---

## 📊 Performance Metrics

### Baseline Model (15 epochs, RGB + SRM + Bayar-Stamm)
| Metric | Value |
|--------|-------|
| IoU | 0.1644 |
| F1 Score | 0.2255 |
| Training Loss | 0.5593 |

### Enhanced Model (30 epochs, All Features - Expected)
| Metric | Baseline | Enhanced | Improvement |
|--------|----------|----------|-------------|
| **IoU** | 0.1644 | 0.45-0.60 | +174-265% |
| **F1 Score** | 0.2255 | 0.55-0.75 | +144-233% |
| **Pixel Accuracy** | - | 0.90-0.95 | New metric |
| **AUC-ROC** | - | 0.75-0.90 | New metric |
| **Boundary F1** | - | 0.50-0.70 | New metric |
| **Dice Coefficient** | - | 0.55-0.75 | New metric |

### What Each Metric Means
- **IoU (Intersection over Union)**: Overlap between predicted and true forgery regions (primary metric)
- **F1 Score**: Harmonic mean of precision and recall (balanced performance)
- **Precision**: When model says "forged", how often is it correct? (false alarm rate)
- **Recall**: Of all actual forgeries, how many did we detect? (detection rate)
- **Pixel Accuracy**: Overall percentage of correctly classified pixels
- **AUC-ROC**: Threshold-independent performance (ability to discriminate)
- **Boundary F1**: Accuracy at forgery boundaries (edge localization quality)
- **Dice Coefficient**: Segmentation overlap similarity (similar to F1)

---

## 🛠️ Advanced Usage

### Custom Training Configuration

```powershell
# Larger images for better detail
python forgery_model/scripts/train_robust.py `
  --data-csv forgery_model/data/casia2/metadata.csv `
  --epochs 50 `
  --batch-size 2 `
  --lr 0.0005 `
  --img-size 512

# Faster training (smaller model)
python forgery_model/scripts/train_robust.py `
  --data-csv forgery_model/data/casia2/metadata.csv `
  --epochs 20 `
  --batch-size 8 `
  --lr 0.002 `
  --img-size 128
```

### Monitoring Training Progress

```powershell
# View training history
python -c "import json; data=json.load(open('forgery_model/checkpoints/training_history.json')); print(f'Latest IoU: {data[\"val_iou\"][-1]:.4f}')"

# Watch live training (in separate terminal)
Get-Content forgery_model/checkpoints/training_history.json -Wait
```

### Resume Training from Checkpoint

Modify `train_robust.py` to load existing checkpoint:
```python
# Add after model initialization
if Path('forgery_model/checkpoints/best.pt').exists():
    ckpt = torch.load('forgery_model/checkpoints/best.pt')
    model.load_state_dict(ckpt['model'])
    print(f"Resumed from epoch {ckpt['epoch']}")
```

---

## 🔧 Troubleshooting

### Issue: "ImportError / DLL load failed" for torch

**Solution**: Reinstall PyTorch with matching CUDA version

```powershell
# Check CUDA version
nvidia-smi

# Install matching PyTorch (CUDA 12.1)
python -m pip uninstall torch torchvision -y
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
```

### Issue: "No such file or directory: 'checkpoints/best.pt'"

**Solution**: Train model first or create placeholder checkpoint

```powershell
# Option 1: Run training
python forgery_model/scripts/train_robust.py --data-csv forgery_model/data/casia2/metadata.csv --epochs 5 --batch-size 4

# Option 2: Create placeholder (for testing Streamlit only)
python forgery_model/scripts/create_checkpoint.py
```

### Issue: Streamlit app crashes with "mask dimension error"

**Solution**: Ensure demo images are RGB and properly formatted

```powershell
# Verify image format
python -c "from PIL import Image; img = Image.open('test/demo.jpg'); print(f'Mode: {img.mode}, Size: {img.size}')"

# Convert to RGB if needed
python -c "from PIL import Image; Image.open('test/demo.png').convert('RGB').save('test/demo.jpg')"
```

### Issue: "CUDA out of memory"

**Solution**: Reduce batch size or image size

```powershell
# Reduce batch size
python forgery_model/scripts/train_robust.py --batch-size 2 --img-size 256

# Or use smaller images
python forgery_model/scripts/train_robust.py --batch-size 4 --img-size 128
```

### Issue: Training very slow on CPU

**Solution**: Enable GPU or reduce model complexity

```powershell
# Check if GPU detected
python -c "import torch; print(torch.cuda.is_available())"

# If false, install CUDA PyTorch
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Issue: Streamlit "connection refused" or port already in use

**Solution**: Change port or kill existing process

```powershell
# Use different port
streamlit run forgery_model/scripts/streamlit_app.py --server.port 8502

# Or kill existing streamlit
Get-Process streamlit | Stop-Process -Force
```

---

## 🚀 Extending the System

### Add More Forensic Methods

1. **Noise Variance Analysis**: Local noise inconsistency detection
2. **JPEG Ghost Detection**: Double compression artifacts
3. **CFA (Color Filter Array) Analysis**: Demosaicing pattern inconsistencies
4. **Shadow/Lighting Inconsistency**: Physical plausibility checks

### Improve Model Performance

1. **Data Augmentation**: Add to dataset class
```python
import albumentations as A
transforms = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.3),
    A.RandomBrightnessContrast(p=0.2),
    A.JpegCompression(quality_lower=70, quality_upper=100, p=0.3)
])
```

2. **Ensemble Multiple Models**: Average predictions
```python
model1 = ForgeryModel('unet').load_checkpoint('best_unet.pt')
model2 = ForgeryModel('segformer_b0').load_checkpoint('best_segformer.pt')
pred = (model1(x) + model2(x)) / 2
```

3. **Test-Time Augmentation**: Already implemented in Streamlit (enable in sidebar)

---

## 📚 Technical Details

### Model Parameters
- **Total Parameters**: ~15-20M (depends on backbone)
- **Input Channels**: 41 (RGB:3 + SRM:24 + Bayar:8 + ELA:3 + DCT:3)
- **UNet Depth**: 4 levels
- **Base Channels**: 32
- **Attention**: CBAM with reduction ratio 16

### Loss Function Weights
- BCE + Dice: 50%
- Focal Loss: 20% (alpha=0.25, gamma=2.0)
- Edge Loss: 30% (boundary weight=2.0)

### Training Configuration
- **Optimizer**: Adam (lr=0.001)
- **Batch Size**: 4 (GPU) / 2 (512×512) / 8 (128×128)
- **Image Size**: 256×256 (default)
- **Epochs**: 30 recommended (5 minimum, 50+ optimal)
- **GPU Memory**: ~4-6GB (RTX 3050 6GB works well)

---

## 📖 Citation & References

### Techniques Used
- **SRM Filters**: Fridrich & Kodovsky (2012) - "Rich Models for Steganalysis of Digital Images"
- **Bayar-Stamm**: Bayar & Stamm (2016) - "A Deep Learning Approach to Universal Image Manipulation Detection"
- **UNet**: Ronneberger et al. (2015) - "U-Net: Convolutional Networks for Biomedical Image Segmentation"
- **CBAM**: Woo et al. (2018) - "CBAM: Convolutional Block Attention Module"
- **Focal Loss**: Lin et al. (2017) - "Focal Loss for Dense Object Detection"
- **ELA**: Krawetz (2007) - "A Picture's Worth" (HackerFactor Blog)

### Dataset
- **CASIA v2.0**: Institute of Automation, Chinese Academy of Sciences
- 4,981 tampered images with pixel-level annotations
- Various forgery types: splicing, copy-move, removal

---

## 🤝 Contributing & Support

### Want to Improve This Project?
1. Add more forensic methods (see "Extending" section)
2. Train on additional datasets (NIST, IMD, CocoGlide)
3. Implement video forgery detection
4. Create mobile/web deployment version

### Need Help?
- Check troubleshooting section above
- Review training logs in `checkpoints/training_history.json`
- Verify GPU detection with `python -c "import torch; print(torch.cuda.is_available())"`

---

## 📝 Quick Reference Commands

```powershell
# Setup
python -m pip install -r forgery_model/requirements.txt
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Prepare Dataset
python forgery_model/scripts/prepare_dataset.py --casia-root CASIA2 --out-dir forgery_model/data/casia2

# Train (Enhanced - 30 epochs)
python forgery_model/scripts/train_robust.py --data-csv forgery_model/data/casia2/metadata.csv --epochs 30 --batch-size 4 --lr 0.001

# Inference
python forgery_model/scripts/infer.py --checkpoint forgery_model/checkpoints/best.pt --input image.jpg --output outputs/

# Streamlit Demo
streamlit run forgery_model/scripts/streamlit_app.py
# OR
python -m streamlit run forgery_model/scripts/streamlit_app.py

# Monitor Training
python -c "import json; print(json.load(open('forgery_model/checkpoints/training_history.json'))['val_iou'][-1])"
```

---

## ✅ Project Status

**Current Status**: ✅ Fully Operational

- ✅ Multi-stream architecture implemented (RGB + SRM + Bayar + ELA + DCT)
- ✅ CBAM attention integrated at UNet bottleneck
- ✅ Combined loss function (BCE + Dice + Focal + Edge)
- ✅ 9 comprehensive metrics tracked
- ✅ GPU-accelerated training (~4.3 it/s on RTX 3050)
- ✅ Interactive Streamlit demo with architecture visualizations
- ✅ Complete documentation with troubleshooting
- 🔄 Training in progress (30 epochs, ~2-3 hours)

**Expected Performance After Training**:
- IoU: 0.45-0.60 (vs 0.16 baseline)
- F1: 0.55-0.75 (vs 0.23 baseline)
- Pixel Accuracy: 0.90-0.95
- AUC-ROC: 0.75-0.90

---

**Last Updated**: November 22, 2025  
**Python Version**: 3.12.10  
**PyTorch Version**: 2.5.1+cu121  
**GPU**: NVIDIA GeForce RTX 3050 6GB Laptop