# utils.py
import json, os, random
import numpy as np
import torch

def seed_everything(seed=42):
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.
    Args:
        seed: integer seed value (default=42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    """
    Count the total number of parameters in a model.
    Args:
        model: nn.Module
    Returns:
        int: number of parameters
    """
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model):
    """
    Compute the model size in megabytes.
    Includes both parameters and buffers.
    Args:
        model: nn.Module
    Returns:
        float: size in MB
    """
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / (1024 ** 2)


def save_checkpoint(model, path, extra=None):
    """
    Save a model checkpoint to disk.
    Args:
        model: nn.Module
        path: file path to save checkpoint
        extra: optional dict with additional metadata (epoch, accuracy, etc.)
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"model_state": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(model, path, device="cpu"):
    """
    Load a model checkpoint from disk.
    Args:
        model: nn.Module
        path: file path to checkpoint
        device: device to map checkpoint to ("cpu" or "cuda")
    Returns:
        checkpoint dict (including model_state and optional metadata)
    """
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state)
    return checkpoint


def save_json(data, path):
    """
    Save a Python object as a JSON file.
    Args:
        data: dict or list to save
        path: file path for JSON output
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
