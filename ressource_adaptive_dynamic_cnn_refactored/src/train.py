# train.py
import argparse
import torch
from tqdm import tqdm
from .data import get_loaders
from .evaluation import evaluate_all_exits
from .losses import dynamic_loss
from .model import DynamicCNN
from .utils import save_checkpoint, seed_everything

def train_one_epoch(model, loader, optimizer, device):
    """
    Train the model for one epoch.
    Args:
        model: DynamicCNN instance
        loader: DataLoader for training set
        optimizer: optimizer (AdamW)
        device: torch.device (CPU or GPU)
    Returns:
        average loss across all samples
    """
    model.train()
    total_loss = total_samples = 0

    # Iterate over training batches
    for images, targets in tqdm(loader, desc="Training", leave=False):
        images, targets = images.to(device), targets.to(device)

        # Reset gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward pass + compute dynamic loss (weighted exits)
        loss = dynamic_loss(model(images), targets)

        # Backpropagation
        loss.backward()
        optimizer.step()

        # Accumulate loss weighted by batch size
        n = images.size(0)
        total_loss += loss.item() * n
        total_samples += n

    # Return average loss per sample
    return total_loss / total_samples


def main():
    """
    Command-line entry point for training the DynamicCNN model.
    Handles argument parsing, dataset loading, training loop, evaluation, and checkpoint saving.
    """

    # Parse command-line arguments
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=128, help="Batch size for training")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--data-dir", default="./data", help="Dataset directory")
    p.add_argument("--workers", type=int, default=2, help="Number of data loader workers")
    a = p.parse_args()

    # Set random seed
    seed_everything(a.seed)

    # Select device (GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load CIFAR-10 dataset
    train_loader, test_loader = get_loaders(a.data_dir, a.batch_size, a.workers)

    # Initialize model
    model = DynamicCNN().to(device)

    # Optimizer (AdamW) + learning rate scheduler (CosineAnnealingLR)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best = 0.0  # Track best final exit accuracy

    # Training loop
    for epoch in range(1, a.epochs + 1):
        # Train one epoch
        loss = train_one_epoch(model, train_loader, opt, device)

        # Evaluate accuracy at all exits
        metrics = evaluate_all_exits(model, test_loader, device)

        # Step scheduler
        sched.step()

        # Print epoch summary
        print(f"\nEpoch {epoch}/{a.epochs} | Loss {loss:.4f}")
        for k, v in metrics.items():
            print(f"{k}: {v*100:.2f}%")

        # Save checkpoint if final exit accuracy improves
        if metrics["final"] > best:
            best = metrics["final"]
            save_checkpoint(
                model,
                "checkpoints/dynamic_cnn_fp32.pth",
                {"epoch": epoch, "accuracy": metrics, "seed": a.seed}
            )
            print("Saved best model.")

# Run main if executed directly
if __name__ == "__main__":
    main()
