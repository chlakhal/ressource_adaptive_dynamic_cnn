# evaluate.py
import argparse
import torch
from .data import get_loaders
from .evaluation import evaluate_all_exits
from .model import DynamicCNN
from .utils import count_parameters, load_checkpoint

def main():
    """
    Command-line entry point for evaluating a trained DynamicCNN model.
    Loads a checkpoint, runs evaluation on the test set, and prints accuracy for each exit.
    """

    # Parse command-line arguments
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/dynamic_cnn_fp32.pth", help="Path to model checkpoint")
    p.add_argument("--batch-size", type=int, default=256, help="Batch size for evaluation")
    p.add_argument("--workers", type=int, default=2, help="Number of data loader workers")
    a = p.parse_args()

    # Select device (GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load CIFAR-10 dataset (train loader unused here, only test loader needed)
    _, loader = get_loaders(batch_size=a.batch_size, num_workers=a.workers)

    # Initialize model and load checkpoint
    model = DynamicCNN().to(device)
    load_checkpoint(model, a.checkpoint, device)

    # Evaluate accuracy for all exits (exit1, exit2, final)
    metrics = evaluate_all_exits(model, loader, device)

    # Print results
    print("\nEvaluation\n" + "="*50)
    for k, v in metrics.items():
        print(f"{k:>8}: {v*100:.2f}%")  # Format accuracy as percentage
    print(f"Parameters: {count_parameters(model):,}")  # Print total parameter count

# Run main if executed directly
if __name__ == "__main__":
    main()
