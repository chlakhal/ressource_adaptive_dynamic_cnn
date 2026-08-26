# losses.py
import torch.nn.functional as F

def dynamic_loss(outputs, targets, weights=(0.25, 0.35, 1.0)):
    """
    Compute the weighted loss for the DynamicCNN model with multiple exits.
    Args:
        outputs: dict containing logits for each exit {"exit1", "exit2", "final"}
        targets: ground-truth labels
        weights: tuple of weights for each exit loss (default: 0.25, 0.35, 1.0)
                 - exit1 contributes less (0.25)
                 - exit2 contributes moderately (0.35)
                 - final exit contributes most (1.0)
    Returns:
        Weighted sum of cross-entropy losses across exits
    """

    return (
        weights[0] * F.cross_entropy(outputs["exit1"], targets)  # Loss for exit1
        + weights[1] * F.cross_entropy(outputs["exit2"], targets)  # Loss for exit2
        + weights[2] * F.cross_entropy(outputs["final"], targets)  # Loss for final exit
    )
