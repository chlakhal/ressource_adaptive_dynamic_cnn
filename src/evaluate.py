import argparse

import torch

from .data import get_loaders
from .model import DynamicCNN
from .utils import count_parameters, load_checkpoint


@torch.no_grad()
def evaluate(model, loader, device):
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
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/dynamic_cnn_fp32.pth",
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader = get_loaders(
        batch_size=256,
        num_workers=2,
    )

    model = DynamicCNN().to(device)

    load_checkpoint(model, args.checkpoint, device)

    metrics = evaluate(model, test_loader, device)

    print("\nResults")
    print("-------")

    for name, accuracy in metrics.items():
        print(f"{name:>6}: {accuracy * 100:.2f}%")

    print("\nParameters:", f"{count_parameters(model):,}")


if __name__ == "__main__":
    main()
