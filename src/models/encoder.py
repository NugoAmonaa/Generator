"""CNN encoder: a pretrained ResNet producing a spatial feature grid.

The classification head is removed and an adaptive average pool fixes the output to a
``encoded_image_size x encoded_image_size`` grid, giving the attention module a set of
annotation vectors (one per spatial location).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from ..config import Config, config


class Encoder(nn.Module):
    def __init__(self, cfg: Config = config) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoded_image_size = cfg.encoded_image_size

        backbone = self._build_backbone(cfg.encoder_backbone)
        # Drop the final avgpool and fc layers; keep the conv trunk.
        modules = list(backbone.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            (self.encoded_image_size, self.encoded_image_size)
        )

        self.fine_tune(cfg.fine_tune_encoder)

    @staticmethod
    def _build_backbone(name: str) -> nn.Module:
        if name == "resnet50":
            weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
            return torchvision.models.resnet50(weights=weights)
        if name == "resnet101":
            weights = torchvision.models.ResNet101_Weights.IMAGENET1K_V1
            return torchvision.models.resnet101(weights=weights)
        if name == "resnet18":
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            return torchvision.models.resnet18(weights=weights)
        raise ValueError(f"Unsupported encoder backbone: {name}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode a batch of images.

        Parameters
        ----------
        images: ``(B, 3, H, W)`` normalized image tensor.

        Returns
        -------
        ``(B, num_pixels, encoder_dim)`` annotation vectors, where
        ``num_pixels = encoded_image_size ** 2``.
        """
        feats = self.resnet(images)            # (B, C, h, w)
        feats = self.adaptive_pool(feats)      # (B, C, gs, gs)
        b, c, h, w = feats.size()
        feats = feats.permute(0, 2, 3, 1)      # (B, gs, gs, C)
        feats = feats.reshape(b, h * w, c)     # (B, num_pixels, C)
        return feats

    def fine_tune(self, fine_tune: bool = True) -> None:
        """Freeze the encoder; optionally unfreeze the last residual block (layer4)."""
        for p in self.resnet.parameters():
            p.requires_grad = False
        if fine_tune:
            # Unfreeze the last block(s) only (children index >= 5 -> layer2..layer4).
            for child in list(self.resnet.children())[5:]:
                for p in child.parameters():
                    p.requires_grad = True
