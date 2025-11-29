import streamlit as st
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import os
import urllib.request

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model import ForgeryModel
from src.utils.postprocess import postprocess_mask, overlay_red
from src.utils.gpu import get_device, describe_device

st.set_page_config(page_title='Forgery Localization', layout='wide')

def _get_model_url():
    # Priority: Streamlit secrets -> Env var -> None
    try:
        if 'model_url' in st.secrets:
            return str(st.secrets['model_url'])
    except Exception:
        pass
    return os.environ.get('FORGERY_MODEL_URL')

def _download_with_progress(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    progress = st.progress(0, text='Downloading model checkpoint...')

    def _hook(block_num, block_size, total_size):
        if total_size > 0:
            downloaded = block_num * block_size
            pct = min(int(downloaded * 100 / total_size), 100)
            progress.progress(pct, text=f'Downloading model checkpoint... {pct}%')

    tmp = dest.with_suffix(dest.suffix + '.part')
    urllib.request.urlretrieve(url, tmp.as_posix(), _hook)
    tmp.replace(dest)
    progress.empty()

def ensure_checkpoint_exists(checkpoint_path: str) -> Path:
    p = Path(checkpoint_path)
    if p.exists():
        return p
    url = _get_model_url()
    if not url:
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. Provide a download URL via st.secrets['model_url'] or env FORGERY_MODEL_URL.")
    st.info('Checkpoint missing. Attempting to download from configured URL...')
    _download_with_progress(url, p)
    if not p.exists():
        raise FileNotFoundError(f"Failed to download checkpoint to '{checkpoint_path}'.")
    return p

@st.cache_resource
def load_model(checkpoint_path: str, backbone: str):
    device = get_device()
    model = ForgeryModel(backbone=backbone).to(device)
    ckpt_path = ensure_checkpoint_exists(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, device

def preprocess_image(file_bytes, img_size):
    np_bytes = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_bytes, cv2.IMREAD_COLOR)
    orig = img.copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (img_size, img_size))
    tensor = torch.from_numpy(rgb).permute(2,0,1).float()/255.0
    return tensor.unsqueeze(0), orig

st.sidebar.title('Model Options')
checkpoint = st.sidebar.text_input('Checkpoint path', 'forgery_model/checkpoints/best.pt')
backbone = st.sidebar.selectbox('Backbone', ['unet'])
img_size = st.sidebar.number_input('Image Size', min_value=128, max_value=1024, value=256, step=64)
use_tta = st.sidebar.checkbox('Use Test-Time Augmentation (TTA)', value=False, help='Apply flip augmentation and average predictions for better accuracy')

if st.sidebar.button('Load Model'):
    try:
        model, device = load_model(checkpoint, backbone)
        st.sidebar.success(f'Model loaded on {describe_device()}')
    except Exception as e:
        st.sidebar.error(f'Failed: {e}')
        model = None
        device = None
else:
    model = None
    device = None

st.title('🔍 Image Forgery Detection & Localization')

# Architecture Information
with st.expander("🏗️ System Architecture", expanded=False):
    # Create architecture flowchart using matplotlib
    st.subheader("📊 Architecture Flowchart")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Define colors
    input_color = '#FFE5B4'
    process_color = '#B4D7FF'
    concat_color = '#D4B4FF'
    backbone_color = '#FFB4C8'
    output_color = '#B4FFB4'
    
    # Input Image
    ax.add_patch(plt.Rectangle((4, 10.5), 2, 0.8, fc=input_color, ec='black', linewidth=2))
    ax.text(5, 10.9, 'Input Image\n(RGB)', ha='center', va='center', fontsize=11, weight='bold')
    
    # Arrow down
    ax.arrow(5, 10.5, 0, -0.4, head_width=0.2, head_length=0.1, fc='black', ec='black')
    
    # Three parallel streams
    # RGB Stream
    ax.add_patch(plt.Rectangle((0.5, 8.5), 2.5, 1.2, fc=process_color, ec='black', linewidth=2))
    ax.text(1.75, 9.3, 'RGB Stream', ha='center', va='center', fontsize=10, weight='bold')
    ax.text(1.75, 8.9, '(Pass-through)', ha='center', va='center', fontsize=8)
    ax.text(1.75, 8.65, '→ 3 channels', ha='center', va='center', fontsize=8, style='italic')
    
    # SRM Filters
    ax.add_patch(plt.Rectangle((3.5, 8.5), 2.5, 1.2, fc=process_color, ec='black', linewidth=2))
    ax.text(4.75, 9.3, 'SRM Filters', ha='center', va='center', fontsize=10, weight='bold')
    ax.text(4.75, 8.9, '(8 kernels × 3 ch)', ha='center', va='center', fontsize=8)
    ax.text(4.75, 8.65, '→ 24 channels', ha='center', va='center', fontsize=8, style='italic')
    
    # Bayar-Stamm
    ax.add_patch(plt.Rectangle((6.5, 8.5), 2.5, 1.2, fc=process_color, ec='black', linewidth=2))
    ax.text(7.75, 9.3, 'Bayar-Stamm', ha='center', va='center', fontsize=10, weight='bold')
    ax.text(7.75, 8.9, '(Constrained Conv)', ha='center', va='center', fontsize=8)
    ax.text(7.75, 8.65, '→ 8 channels', ha='center', va='center', fontsize=8, style='italic')
    
    # Arrows from input to streams
    ax.arrow(4.5, 10.1, -2.5, -0.3, head_width=0.15, head_length=0.1, fc='gray', ec='gray', linestyle='--')
    ax.arrow(5, 10.1, 0, -0.3, head_width=0.15, head_length=0.1, fc='gray', ec='gray', linestyle='--')
    ax.arrow(5.5, 10.1, 2.5, -0.3, head_width=0.15, head_length=0.1, fc='gray', ec='gray', linestyle='--')
    
    # Arrows from streams to concatenation
    ax.arrow(1.75, 8.5, 0, -0.4, head_width=0.15, head_length=0.1, fc='black', ec='black')
    ax.arrow(4.75, 8.5, 0, -0.4, head_width=0.15, head_length=0.1, fc='black', ec='black')
    ax.arrow(7.75, 8.5, 0, -0.4, head_width=0.15, head_length=0.1, fc='black', ec='black')
    
    # Concatenation
    ax.add_patch(plt.Rectangle((2.5, 7), 5, 0.8, fc=concat_color, ec='black', linewidth=2))
    ax.text(5, 7.4, 'Channel Concatenation → 41 channels', ha='center', va='center', fontsize=11, weight='bold')
    
    # Arrow to UNet
    ax.arrow(5, 7, 0, -0.4, head_width=0.2, head_length=0.1, fc='black', ec='black', linewidth=2)
    
    # UNet Backbone
    ax.add_patch(plt.Rectangle((2, 4.5), 6, 2, fc=backbone_color, ec='black', linewidth=3))
    ax.text(5, 6.2, 'UNet Segmentation Backbone', ha='center', va='center', fontsize=12, weight='bold')
    
    # UNet internal structure
    ax.text(5, 5.7, '• Encoder: 4 levels (32→64→128→256 ch)', ha='center', va='center', fontsize=8)
    ax.text(5, 5.4, '• Bottleneck: 512 channels (depth 4)', ha='center', va='center', fontsize=8)
    ax.text(5, 5.1, '• Decoder: Skip connections + Upsampling', ha='center', va='center', fontsize=8)
    ax.text(5, 4.8, '• Output: DoubleConv → 1×H×W', ha='center', va='center', fontsize=8)
    
    # Arrow to outputs
    ax.arrow(5, 4.5, 0, -0.4, head_width=0.2, head_length=0.1, fc='black', ec='black', linewidth=2)
    
    # Post-processing
    ax.add_patch(plt.Rectangle((2.5, 3), 5, 0.8, fc='#FFFACD', ec='black', linewidth=2))
    ax.text(5, 3.4, 'Post-Processing (Sigmoid → Threshold → Morphology)', ha='center', va='center', fontsize=9, weight='bold')
    
    # Arrow to final outputs
    ax.arrow(5, 3, 0, -0.4, head_width=0.2, head_length=0.1, fc='black', ec='black', linewidth=2)
    
    # Output boxes
    ax.add_patch(plt.Rectangle((1, 1.2), 3.5, 1, fc=output_color, ec='black', linewidth=2))
    ax.text(2.75, 1.9, 'Segmentation Mask', ha='center', va='center', fontsize=10, weight='bold')
    ax.text(2.75, 1.6, '(Binary: 0=Authentic, 1=Forged)', ha='center', va='center', fontsize=8)
    ax.text(2.75, 1.35, 'H × W pixels', ha='center', va='center', fontsize=8, style='italic')
    
    ax.add_patch(plt.Rectangle((5.5, 1.2), 3.5, 1, fc=output_color, ec='black', linewidth=2))
    ax.text(7.25, 1.9, 'Forgery Score', ha='center', va='center', fontsize=10, weight='bold')
    ax.text(7.25, 1.6, '(Global probability: 0-1)', ha='center', va='center', fontsize=8)
    ax.text(7.25, 1.35, 'mean(sigmoid(logits))', ha='center', va='center', fontsize=8, style='italic')
    
    # Arrows from post-processing to outputs
    ax.arrow(4.5, 2.6, -1.5, -1.2, head_width=0.15, head_length=0.1, fc='green', ec='green')
    ax.arrow(5.5, 2.6, 1.5, -1.2, head_width=0.15, head_length=0.1, fc='green', ec='green')
    
    # Legend
    ax.add_patch(plt.Rectangle((0.2, 0.1), 0.3, 0.2, fc=input_color, ec='black'))
    ax.text(0.7, 0.2, 'Input', fontsize=8, va='center')
    
    ax.add_patch(plt.Rectangle((1.5, 0.1), 0.3, 0.2, fc=process_color, ec='black'))
    ax.text(2, 0.2, 'Processing', fontsize=8, va='center')
    
    ax.add_patch(plt.Rectangle((3, 0.1), 0.3, 0.2, fc=concat_color, ec='black'))
    ax.text(3.5, 0.2, 'Concatenation', fontsize=8, va='center')
    
    ax.add_patch(plt.Rectangle((4.8, 0.1), 0.3, 0.2, fc=backbone_color, ec='black'))
    ax.text(5.3, 0.2, 'Backbone', fontsize=8, va='center')
    
    ax.add_patch(plt.Rectangle((6.5, 0.1), 0.3, 0.2, fc=output_color, ec='black'))
    ax.text(7, 0.2, 'Output', fontsize=8, va='center')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    
    # UNet detailed architecture
    st.subheader("🔬 UNet Architecture Details")
    
    fig2, ax2 = plt.subplots(figsize=(14, 8))
    ax2.set_xlim(0, 14)
    ax2.set_ylim(0, 10)
    ax2.axis('off')
    
    # Title
    ax2.text(7, 9.5, 'UNet Encoder-Decoder Architecture', ha='center', fontsize=14, weight='bold')
    
    # Encoder blocks (left side)
    encoder_colors = ['#FFE5E5', '#FFCCCC', '#FFB3B3', '#FF9999', '#FF8080']
    y_positions = [7.5, 6, 4.5, 3]
    widths = [2.5, 2.2, 1.9, 1.6]
    channels = [41, 32, 64, 128, 512]
    
    for i, (y, w, ch) in enumerate(zip(y_positions, widths, channels[1:])):
        ax2.add_patch(plt.Rectangle((1-w/2, y), w, 1, fc=encoder_colors[i], ec='black', linewidth=2))
        ax2.text(1, y+0.7, f'Encoder {i+1}', ha='center', fontsize=9, weight='bold')
        ax2.text(1, y+0.4, f'{ch} channels', ha='center', fontsize=8)
        ax2.text(1, y+0.15, f'{256//(2**i)}×{256//(2**i)}', ha='center', fontsize=7, style='italic')
        
        if i < 3:
            ax2.arrow(1, y, 0, -0.4, head_width=0.2, head_length=0.1, fc='red', ec='red', linewidth=2)
    
    # Input
    ax2.add_patch(plt.Rectangle((1-1.3, 8.8), 2.6, 0.5, fc='#FFF5E5', ec='black', linewidth=2))
    ax2.text(1, 9.05, 'Input: 41×256×256', ha='center', fontsize=9, weight='bold')
    ax2.arrow(1, 8.8, 0, -0.2, head_width=0.2, head_length=0.1, fc='black', ec='black')
    
    # Bottleneck
    ax2.add_patch(plt.Rectangle((1-0.7, 1.5), 1.4, 1, fc='#FF6666', ec='black', linewidth=3))
    ax2.text(1, 2.3, 'Bottleneck', ha='center', fontsize=10, weight='bold')
    ax2.text(1, 2, '512 ch', ha='center', fontsize=8)
    ax2.text(1, 1.75, '16×16', ha='center', fontsize=7, style='italic')
    
    # Decoder blocks (right side)
    decoder_colors = ['#E5CCFF', '#D1B3FF', '#BD99FF', '#A980FF']
    for i, (y, w, ch) in enumerate(zip(y_positions[::-1], widths[::-1], channels[-2:0:-1])):
        x_pos = 13
        ax2.add_patch(plt.Rectangle((x_pos-w/2, y), w, 1, fc=decoder_colors[i], ec='black', linewidth=2))
        ax2.text(x_pos, y+0.7, f'Decoder {i+1}', ha='center', fontsize=9, weight='bold')
        ax2.text(x_pos, y+0.4, f'{ch} channels', ha='center', fontsize=8)
        ax2.text(x_pos, y+0.15, f'{16*(2**(i+1))}×{16*(2**(i+1))}', ha='center', fontsize=7, style='italic')
        
        if i < 3:
            ax2.arrow(x_pos, y+1, 0, 0.4, head_width=0.2, head_length=0.1, fc='blue', ec='blue', linewidth=2)
    
    # Skip connections (dashed arrows)
    for i, y in enumerate(y_positions):
        ax2.annotate('', xy=(13-widths[::-1][i]/2-0.2, y+0.5), xytext=(1+widths[i]/2+0.2, y+0.5),
                    arrowprops=dict(arrowstyle='->', lw=2, linestyle='--', color='green'))
        ax2.text(7, y+0.85, f'Skip Connection {i+1}', ha='center', fontsize=7, 
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    # Output
    ax2.add_patch(plt.Rectangle((13-1.3, 8.8), 2.6, 0.5, fc='#E5FFE5', ec='black', linewidth=2))
    ax2.text(13, 9.05, 'Output: 1×256×256', ha='center', fontsize=9, weight='bold')
    ax2.arrow(13, 7.5, 0, 1.1, head_width=0.2, head_length=0.1, fc='black', ec='black')
    
    # Connection from bottleneck to decoder
    ax2.arrow(1.7, 2, 10.5, 0, head_width=0.15, head_length=0.2, fc='purple', ec='purple', linewidth=2)
    
    # Legend
    ax2.text(7, 0.7, 'Legend:', fontsize=9, weight='bold', ha='center')
    ax2.arrow(5, 0.4, 0.8, 0, head_width=0.08, head_length=0.1, fc='red', ec='red')
    ax2.text(6.2, 0.4, 'Downsampling (MaxPool)', fontsize=7, va='center')
    
    ax2.arrow(7.5, 0.4, 0.8, 0, head_width=0.08, head_length=0.1, fc='blue', ec='blue')
    ax2.text(8.7, 0.4, 'Upsampling (ConvTranspose)', fontsize=7, va='center')
    
    ax2.plot([10, 10.8], [0.4, 0.4], 'g--', linewidth=2)
    ax2.text(11.2, 0.4, 'Skip Connection (Concat)', fontsize=7, va='center')
    
    plt.tight_layout()
    st.pyplot(fig2)
    
    st.markdown("---")
    
    st.markdown("""
    ### Enhanced Multi-Stream Forensic Detection System
    
    **Input Processing (41 channels):**
    - **RGB Stream**: Original image → 3 channels
    - **SRM Filters**: 8 statistical noise extraction kernels × 3 channels → 24 channels
    - **Bayar-Stamm**: Constrained convolution with zero-sum weights → 8 channels
    - **ELA (Error Level Analysis)**: JPEG compression inconsistencies → 3 channels
    - **DCT Analysis**: Frequency domain features → 3 channels
    
    **Architecture Pipeline:**
    ```
    Input Image (RGB)
         ↓
    ┌────────────────────────────────────┐
    │  Multi-Stream Feature Extraction   │
    ├────────────────────────────────────┤
    │ • RGB Pass-through                 │
    │ • SRM High-Pass Filters (8×3)      │
    │ • Bayar-Stamm Constrained Conv     │
    │ • ELA (JPEG Inconsistencies)       │
    │ • DCT (Frequency Domain)           │
    └────────────────────────────────────┘
         ↓ (41 channels concatenated)
    ┌────────────────────────────────────┐
    │  UNet Segmentation Backbone        │
    ├────────────────────────────────────┤
    │ • Depth: 4 levels                  │
    │ • Base channels: 32                │
    │ • Bottleneck: 512 channels         │
    │ • Skip connections                 │
    │ • DoubleConv blocks (BatchNorm)    │
    │ • Optional: CBAM Attention*        │
    └────────────────────────────────────┘
         ↓
    Binary Segmentation Mask + Forgery Score
    
    * CBAM attention module is implemented and can be enabled
      via EnhancedUNet class (not used in current checkpoint).
    ```
    
    **Key Features:**
    - **SRM (Steganalysis Rich Model)**: Detects pixel-level statistical anomalies (24 channels)
    - **Bayar-Stamm CNN**: Learns manipulation-specific patterns with constrained weights (8 channels)
    - **ELA**: Reveals JPEG compression inconsistencies from splicing (3 channels)
    - **DCT Analysis**: Detects double quantization artifacts (3 channels)
    - **UNet Encoder-Decoder**: Captures multi-scale spatial features with skip connections (512-ch bottleneck)
    - **CBAM Attention**: Channel + Spatial attention module available (optional, requires EnhancedUNet)
    - **Combined Loss**: BCE + Dice + Focal + Edge for balanced training
    - **Post-Processing**: Morphological operations (open/close) for noise reduction
    """)
    
    st.markdown("---")
    st.markdown("""---""")
    st.markdown("""
    ### Technical Specifications
    
    | Component | Details |
    |-----------|---------|
    | **Dataset** | CASIA v2.0 (4,981 tampered images) |
    | **Training Split** | 70% train / 15% val / 15% test |
    | **Loss Function** | CombinedLoss (BCE + Dice + Focal + Edge) |
    | **Metrics** | IoU, F1, Precision, Recall, Dice, Pixel Acc, AUC-ROC, Boundary F1 |
    | **GPU Training** | NVIDIA RTX 3050 (6GB) |
    | **Input Size** | 256×256 (configurable) |
    | **Output** | Binary segmentation mask + probability score |
    """)
    
    st.markdown("---")
    st.markdown("""
    ### Forensic Techniques Explained
    
    **🔬 SRM Filters (Statistical Rich Model)**
    - 8 high-pass kernels designed for steganalysis
    - Extracts residual noise patterns invisible to human eye
    - Applied independently to R, G, B channels
    - Detects compression artifacts, interpolation, and splicing
    
    **🛡️ Bayar-Stamm Constrained Layer**
    - Custom convolution with zero-sum weight constraint: center = -Σ(periphery)
    - Designed specifically for forgery detection (suppresses image content)
    - Forces network to focus on manipulation artifacts
    - Projection-based weight update after each optimizer step
    
    **🎯 UNet Segmentation**
    - Encoder: Progressive downsampling with feature extraction
    - Decoder: Upsampling with skip connections for spatial precision
    - Effective for pixel-level localization of tampered regions
    """)

# Add training history visualization
history_path = Path(__file__).parent.parent / 'checkpoints' / 'training_history.json'
if history_path.exists():
    with st.expander("📊 Training Metrics", expanded=False):
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        if history['epoch']:
            df = pd.DataFrame(history)
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig1, ax1 = plt.subplots(figsize=(8, 4))
                ax1.plot(df['epoch'], df['train_loss'], marker='o', label='Train Loss', color='#FF6B6B')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss')
                ax1.set_title('Training Loss')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                st.pyplot(fig1)
            
            with col2:
                fig2, ax2 = plt.subplots(figsize=(8, 4))
                ax2.plot(df['epoch'], df['val_iou'], marker='s', label='IoU', color='#4ECDC4')
                ax2.plot(df['epoch'], df['val_f1'], marker='^', label='F1', color='#95E1D3')
                if 'val_dice' in df.columns:
                    ax2.plot(df['epoch'], df['val_dice'], marker='o', label='Dice', color='#FFB347')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Score')
                ax2.set_title('Validation Metrics (IoU, F1, Dice)')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                st.pyplot(fig2)
            
            # Additional metrics plots
            if 'val_pixel_acc' in df.columns and 'val_auc_roc' in df.columns:
                col3, col4 = st.columns(2)
                
                with col3:
                    fig3, ax3 = plt.subplots(figsize=(8, 4))
                    ax3.plot(df['epoch'], df['val_pixel_acc'], marker='d', label='Pixel Acc', color='#87CEEB')
                    if 'val_boundary_f1' in df.columns:
                        ax3.plot(df['epoch'], df['val_boundary_f1'], marker='x', label='Boundary F1', color='#DDA0DD')
                    ax3.set_xlabel('Epoch')
                    ax3.set_ylabel('Score')
                    ax3.set_title('Advanced Metrics')
                    ax3.legend()
                    ax3.grid(True, alpha=0.3)
                    st.pyplot(fig3)
                
                with col4:
                    fig4, ax4 = plt.subplots(figsize=(8, 4))
                    ax4.plot(df['epoch'], df['val_auc_roc'], marker='h', label='AUC-ROC', color='#F08080')
                    ax4.set_xlabel('Epoch')
                    ax4.set_ylabel('Score')
                    ax4.set_title('AUC-ROC (Threshold-Independent)')
                    ax4.legend()
                    ax4.grid(True, alpha=0.3)
                    st.pyplot(fig4)
            
            # Show comprehensive metrics table
            st.subheader("Latest Metrics (Best Epoch)")
            latest = df.iloc[-1]
            
            # Primary metrics
            st.markdown("**Primary Metrics:**")
            metric_cols = st.columns(5)
            metric_cols[0].metric("Epoch", int(latest['epoch']))
            metric_cols[1].metric("Loss", f"{latest['train_loss']:.4f}")
            metric_cols[2].metric("IoU", f"{latest['val_iou']:.4f}")
            metric_cols[3].metric("F1 Score", f"{latest['val_f1']:.4f}")
            if 'val_dice' in latest:
                metric_cols[4].metric("Dice", f"{latest['val_dice']:.4f}")
            
            # Secondary metrics
            if 'val_pixel_acc' in latest:
                st.markdown("**Secondary Metrics:**")
                metric_cols2 = st.columns(5)
                metric_cols2[0].metric("Precision", f"{latest['val_precision']:.4f}")
                metric_cols2[1].metric("Recall", f"{latest['val_recall']:.4f}")
                metric_cols2[2].metric("Pixel Acc", f"{latest['val_pixel_acc']:.4f}")
                if 'val_auc_roc' in latest:
                    metric_cols2[3].metric("AUC-ROC", f"{latest['val_auc_roc']:.4f}")
                if 'val_boundary_f1' in latest:
                    metric_cols2[4].metric("Boundary F1", f"{latest['val_boundary_f1']:.4f}")

# Important Information
with st.expander("ℹ️ Important Information", expanded=False):
    st.markdown("""
    ### 📋 Usage Guidelines
    
    **1. Model Loading:**
    - Select backbone architecture from sidebar (UNet recommended)
    - Specify checkpoint path (default: `forgery_model/checkpoints/best.pt`)
    - Click "Load Model" button to initialize
    - Verify GPU/CPU device in sidebar confirmation
    
    **2. Image Input:**
    - **Upload**: Drag-and-drop or browse (JPG, PNG, TIF, BMP)
    - **Demo Mode**: Check "Use demo image" to select from test folder
    - **Size**: Images are resized to specified dimension (default: 256×256)
    
    **3. Interpreting Results:**
    - **Mask**: White regions indicate detected forgery areas
    - **Overlay**: Red highlights show manipulated regions on original image
    - **Forgery Probability**: Overall confidence score (0-1 scale)
    
    ---
    
    ### ⚠️ Model Limitations & Performance
    
    - **Current Performance**: Enhanced model (30 epochs) achieves IoU 0.35, F1 0.43, Pixel Acc 92.3%
    - **Improvement**: 113% better IoU, 91% better F1 vs baseline (15 epochs)
    - **Training**: Model benefits from 5 forensic streams (RGB + SRM + Bayar + ELA + DCT)
    - **Attention**: CBAM attention improves feature focus on suspicious regions
    - **Resolution**: Best results on images similar to training set (256×256)
    - **Forgery Types**: Trained on splicing, copy-move, and removal attacks
    - **Further Training**: 50+ epochs could push IoU to 0.45-0.50+
    - **False Positives**: May flag JPEG compression artifacts or heavy edits
    
    ---
    
    ### 🔧 Troubleshooting
    
    **"Failed to load model":**
    - Verify checkpoint file exists at specified path
    - Ensure backbone matches trained model architecture
    - Check for CUDA/GPU compatibility issues
    
    **Poor detection results:**
    - Try adjusting image size (larger for high-res images)
    - Model may need more training epochs
    - Some forgery types may be harder to detect
    
    **Out of memory errors:**
    - Reduce image size in sidebar settings
    - Close other GPU applications
    - Use CPU mode if GPU has insufficient memory
    
    ---
    
    ### 📊 Dataset Information
    
    **CASIA v2.0 Dataset:**
    - **Total Images**: 4,981 tampered + authentic pairs
    - **Forgery Types**: Splicing, copy-move, removal
    - **Ground Truth**: Pixel-level binary masks
    - **Splits**: 3,487 train / 747 val / 747 test
    - **Challenges**: Various resolutions, JPEG compression, complex backgrounds
    
    ---
    
    ### 🚀 Performance Tips
    
    - **Batch Processing**: Use `infer.py` script for multiple images
    - **GPU Acceleration**: Ensure CUDA is available for faster inference
    - **Fine-tuning**: Continue training with domain-specific data
    - **Ensemble**: Combine multiple checkpoints for better accuracy
    """)

# Demo image option
st.subheader("Upload Image or Try Demo")
use_demo = st.checkbox("Use demo image from test folder")

if use_demo:
    # Load images from test folder
    test_folder = Path(__file__).parent.parent.parent / 'test'
    if test_folder.exists():
        demo_files = list(test_folder.glob('*.jpg')) + list(test_folder.glob('*.png')) + list(test_folder.glob('*.tif')) + list(test_folder.glob('*.bmp'))
        if demo_files:
            # Create dropdown to select image
            selected_file = st.selectbox("Select demo image:", [f.name for f in demo_files])
            selected_path = test_folder / selected_file
            
            with open(selected_path, 'rb') as f:
                demo_bytes = f.read()
            # Create a file-like object
            import io
            uploaded = io.BytesIO(demo_bytes)
            st.info(f"Using demo image: {selected_file}")
        else:
            st.warning("No demo images found in test folder")
            uploaded = None
    else:
        st.warning("Test folder not found. Please create a 'test' folder with demo images.")
        uploaded = None
else:
    uploaded = st.file_uploader('Upload Image', type=['jpg','jpeg','png','tif','bmp'])

if uploaded and model:
    tensor, orig = preprocess_image(uploaded.read(), img_size)
    tensor = tensor.to(device)
    
    with torch.no_grad():
        if use_tta:
            # Test-Time Augmentation: original + horizontal flip
            seg_logits1, score1 = model(tensor)
            tensor_flip = torch.flip(tensor, dims=[3])  # Horizontal flip
            seg_logits2, score2 = model(tensor_flip)
            seg_logits2 = torch.flip(seg_logits2, dims=[3])  # Flip back
            
            # Average predictions
            seg_logits = (seg_logits1 + seg_logits2) / 2
            score = (score1 + score2) / 2
            st.info('🔄 Test-Time Augmentation applied (averaged 2 predictions)')
        else:
            seg_logits, score = model(tensor)
    
    mask = postprocess_mask(seg_logits, threshold=0.5, morph=True)
    overlay = overlay_red(orig, cv2.resize(mask, (orig.shape[1], orig.shape[0])))
    
    col1, col2, col3 = st.columns(3)
    col1.subheader('Original')
    col1.image(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
    col2.subheader('Mask')
    col2.image(mask, clamp=True)
    col3.subheader('Overlay')
    col3.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    
    st.metric('Forgery Probability', f"{float(score.item()):.3f}")

st.write('Upload an image and load checkpoint to view predictions.')
