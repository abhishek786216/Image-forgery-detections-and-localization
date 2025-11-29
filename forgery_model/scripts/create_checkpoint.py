import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.models.model import ForgeryModel
from src.utils.gpu import get_device

# Create minimal checkpoint for testing
device = get_device()
print(f'Creating checkpoint on {device}...')

model = ForgeryModel(backbone='unet')
model = model.to(device)

# Save checkpoint
checkpoint_dir = Path(__file__).parent.parent / 'checkpoints'
checkpoint_dir.mkdir(exist_ok=True)
checkpoint_path = checkpoint_dir / 'best.pt'

torch.save({'model': model.state_dict(), 'iou': 0.0}, checkpoint_path)
print(f'Saved checkpoint to {checkpoint_path}')
print('Now you can run: streamlit run forgery_model/scripts/streamlit_app.py')
