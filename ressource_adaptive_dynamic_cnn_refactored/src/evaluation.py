# evaluation.py
import time
import torch

def synchronize(device):
    """
    Synchronize CUDA operations to ensure accurate timing.
    Only needed when running on GPU.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()

@torch.no_grad()
def evaluate_all_exits(model, loader, device):
    """
    Evaluate the model accuracy at each exit (exit1, exit2, final).
    Args:
        model: DynamicCNN instance
        loader: DataLoader for test set
        device: torch.device (CPU or GPU)
    Returns:
        dict with accuracy for each exit
    """
    model.eval()
    correct = {"exit1": 0, "exit2": 0, "final": 0}
    total = 0

    # Iterate over test dataset
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)  # Forward pass returns logits for all exits

        # Compare predictions with targets for each exit
        for name, logits in outputs.items():
            correct[name] += (logits.argmax(1) == targets).sum().item()
        total += targets.size(0)

    if not total:
        raise RuntimeError("No samples evaluated.")

    # Return accuracy per exit
    return {k: v / total for k, v in correct.items()}

@torch.no_grad()
def evaluate_dynamic(model, loader, device, threshold, max_batches=None):
    """
    Evaluate the dynamic model with early exits based on confidence threshold.
    Args:
        model: DynamicCNN instance
        loader: DataLoader for test set
        device: torch.device (CPU or GPU)
        threshold: confidence threshold for early exit
        max_batches: optional limit on number of batches
    Returns:
        dict with overall accuracy, latency, throughput, exit distribution
    """
    model.eval()
    total = correct = 0
    counts = {1: 0, 2: 0, 3: 0}  # Track how many samples exit at each stage

    # Synchronize before timing
    synchronize(device)
    start = time.perf_counter()

    # Iterate over test dataset
    for i, (images, targets) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, targets = images.to(device), targets.to(device)

        # Forward pass with dynamic threshold-based exit
        pred, exits, _ = model.forward_dynamic(images, threshold)

        # Count correct predictions
        correct += (pred == targets).sum().item()
        total += targets.size(0)

        # Count exit distribution
        for eid in counts:
            counts[eid] += (exits == eid).sum().item()

    # Synchronize after timing
    synchronize(device)
    elapsed = time.perf_counter() - start

    if not total:
        raise RuntimeError("No samples evaluated.")

    # Return evaluation metrics
    return {
        "accuracy": correct / total,                  # Overall accuracy
        "latency_ms": elapsed / total * 1000,         # Average latency per sample (ms)
        "throughput": total / elapsed,                # Samples per second
        "samples": total,                             # Total samples evaluated
        "exit1": counts[1] / total,                   # Fraction exiting at exit1
        "exit2": counts[2] / total,                   # Fraction exiting at exit2
        "exit3": counts[3] / total                    # Fraction exiting at final exit
    }
