import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Convolution -> BatchNorm -> ReLU -> MaxPool."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class EarlyExit(nn.Module):
    """Classifier attached to an intermediate feature map."""

    def __init__(self, channels: int, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class DynamicCNN(nn.Module):
    """CNN with two early exits and a final classifier."""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.block1 = ConvBlock(3, 32)
        self.block2 = ConvBlock(32, 64)
        self.block3 = ConvBlock(64, 128)
        self.block4 = ConvBlock(128, 192)

        self.exit1 = EarlyExit(64, num_classes)
        self.exit2 = EarlyExit(128, num_classes)

        self.final_pool = nn.AdaptiveAvgPool2d(1)
        self.final_classifier = nn.Linear(192, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        exit1 = self.exit1(x)

        x = self.block3(x)
        exit2 = self.exit2(x)

        x = self.block4(x)
        x = self.final_pool(x)
        x = torch.flatten(x, 1)
        final = self.final_classifier(x)

        return {
            "exit1": exit1,
            "exit2": exit2,
            "final": final,
        }

    @torch.no_grad()
    def forward_dynamic(self, x, threshold=0.90):
        """
        Dynamic inference:
        easy samples exit early; difficult samples continue.
        """
        self.eval()

        x = self.block1(x)
        x = self.block2(x)

        logits1 = self.exit1(x)
        probabilities1 = torch.softmax(logits1, dim=1)
        confidence1, prediction1 = probabilities1.max(dim=1)

        active = confidence1 < threshold
        predictions = prediction1.clone()
        exits = torch.ones_like(prediction1)

        if not active.any():
            return predictions, exits, confidence1

        active_indices = active.nonzero(as_tuple=False).squeeze(1)
        x_active = x[active_indices]

        x_active = self.block3(x_active)
        logits2 = self.exit2(x_active)

        probabilities2 = torch.softmax(logits2, dim=1)
        confidence2, prediction2 = probabilities2.max(dim=1)

        active_predictions = prediction2.clone()
        active_exits = torch.full_like(prediction2, 2)

        continue_mask = confidence2 < threshold

        if continue_mask.any():
            continue_indices = (
                continue_mask.nonzero(as_tuple=False).squeeze(1)
            )

            x_final = self.block4(
                x_active[continue_indices]
            )
            x_final = self.final_pool(x_final)
            x_final = torch.flatten(x_final, 1)

            logits_final = self.final_classifier(x_final)
            probabilities_final = torch.softmax(logits_final, dim=1)
            confidence_final, prediction_final = probabilities_final.max(dim=1)

            active_predictions[continue_indices] = prediction_final
            active_exits[continue_indices] = 3

            confidence2 = confidence2.clone()
            confidence2[continue_indices] = confidence_final

        predictions[active_indices] = active_predictions
        exits[active_indices] = active_exits

        confidence = confidence1.clone()
        confidence[active_indices] = confidence2

        return predictions, exits, confidence
