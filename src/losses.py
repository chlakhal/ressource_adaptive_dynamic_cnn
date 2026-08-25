import torch.nn.functional as F


def dynamic_loss(outputs, targets):
    loss_exit1 = F.cross_entropy(outputs["exit1"], targets)
    loss_exit2 = F.cross_entropy(outputs["exit2"], targets)
    loss_final = F.cross_entropy(outputs["final"], targets)

    return (
        0.25 * loss_exit1
        + 0.35 * loss_exit2
        + 1.00 * loss_final
    )
