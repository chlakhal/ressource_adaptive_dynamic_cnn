import argparse

import torch
from tqdm import tqdm

from .data import get_loaders
from .losses import dynamic_loss
from .model import DynamicCNN
from .utils import save_checkpoint, seed_everything


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, targets in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = dynamic_loss(outputs, targets)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate_all_exits(model, loader, device):
    model.eval()

    correct = {"exit1": 0, "exit2": 0, "final": 0}
    total = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)

        for name, logits in outputs.items():
            predictions = logits.argmax(dim=1)
            correct[name] += (predictions == targets).sum().item()

        total += targets.size(0)

    return {name: correct[name] / total for name in correct}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    train_loader, test_loader = get_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    model = DynamicCNN().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    best_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model, train_loader, optimizer, device
        )

        metrics = evaluate_all_exits(
            model, test_loader, device
        )

        scheduler.step()

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Loss: {loss:.4f}")
        print(f"Exit 1: {metrics['exit1'] * 100:.2f}%")
        print(f"Exit 2: {metrics['exit2'] * 100:.2f}%")
        print(f"Final: {metrics['final'] * 100:.2f}%")

        if metrics["final"] > best_accuracy:
            best_accuracy = metrics["final"]

            save_checkpoint(
                model,
                "checkpoints/dynamic_cnn_fp32.pth",
                {"epoch": epoch, "accuracy": metrics},
            )

            print("Saved best model.")


if __name__ == "__main__":
    main()
