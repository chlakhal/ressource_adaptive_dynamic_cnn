# model.py
from __future__ import annotations
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """
    Convolutional block consisting of:
    - Conv2d (3x3 kernel, no bias, padding=1)
    - BatchNorm2d
    - ReLU activation
    - MaxPool2d (downsampling by factor of 2)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class EarlyExit(nn.Module):
    """
    Early exit classifier:
    - AdaptiveAvgPool2d(1): global average pooling
    - Linear layer: maps pooled features to class logits
    """
    def __init__(self, channels: int, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        return self.classifier(torch.flatten(self.pool(x), 1))


class DynamicCNN(nn.Module):
    """
    Dynamic CNN with multiple early exits.
    Architecture:
    - 4 ConvBlocks (increasing channels)
    - 2 EarlyExit classifiers (after block2 and block3)
    - Final classifier (after block4)
    """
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
        """
        Standard forward pass: returns logits for all exits.
        """
        x = self.block1(x)
        x = self.block2(x)
        exit1 = self.exit1(x)  # First early exit
        x = self.block3(x)
        exit2 = self.exit2(x)  # Second early exit
        x = self.block4(x)
        final = self.final_classifier(torch.flatten(self.final_pool(x), 1))  # Final classifier
        return {"exit1": exit1, "exit2": exit2, "final": final}

    @torch.no_grad()
    def forward_dynamic(self, x, threshold=0.90):
        """
        Dynamic forward pass with confidence-based early exits.
        Args:
            x: input tensor
            threshold: confidence threshold for early exit
        Returns:
            predictions: final predicted class indices
            exits: which exit each sample used (1, 2, or 3)
            confidence: confidence score for each prediction
        """
        self.eval()
        x = self.block1(x)
        x = self.block2(x)

        # First exit
        logits1 = self.exit1(x)
        conf1, pred1 = torch.softmax(logits1, 1).max(1)
        predictions = pred1.clone()
        exits = torch.ones_like(pred1)  # Track exit used (default = 1)
        confidence = conf1.clone()

        # If confidence >= threshold, exit early
        active = conf1 < threshold
        if not active.any():
            return predictions, exits, confidence

        # Otherwise, continue to block3 for uncertain samples
        idx = active.nonzero(as_tuple=False).squeeze(1)
        x_active = self.block3(x[idx])

        # Second exit
        logits2 = self.exit2(x_active)
        conf2, pred2 = torch.softmax(logits2, 1).max(1)
        predictions[idx] = pred2
        exits[idx] = 2
        confidence[idx] = conf2

        # If still below threshold, continue to final classifier
        cont = conf2 < threshold
        if cont.any():
            ci = cont.nonzero(as_tuple=False).squeeze(1)
            x_final = self.block4(x_active[ci])
            logits_final = self.final_classifier(
                torch.flatten(self.final_pool(x_final), 1)
            )
            conf3, pred3 = torch.softmax(logits_final, 1).max(1)
            oi = idx[ci]
            predictions[oi] = pred3
            exits[oi] = 3
            confidence[oi] = conf3

        return predictions, exits, confidence
