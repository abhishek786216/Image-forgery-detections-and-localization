import torch

def get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

def describe_device() -> str:
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        return f"CUDA:{idx} {torch.cuda.get_device_name(idx)}"
    return "CPU"

if __name__ == '__main__':
    print('Device:', describe_device())
