"""Angle-conditioned regressors returning normalized scalar speeds, shape [B]."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


SUPPORTED_MODELS = ("resnet18_gru", "r2plus1d_18", "flow_cnn", "single_frame")


def dataset_options(name, frame_selection=None):
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {name}")
    if frame_selection is None:
        frame_selection = "first" if name == "single_frame" else "all"
    if name == "single_frame":
        if frame_selection not in ("first", "middle", "last"):
            raise ValueError("single_frame needs frame_selection=first, middle, or last")
    elif frame_selection != "all":
        raise ValueError("Only single_frame supports selecting one frame")
    return {"mode": "flow" if name == "flow_cnn" else "rgb",
            "normalization": "kinetics" if name == "r2plus1d_18" else "imagenet",
            "frame_selection": frame_selection}


def regression_head(features):
    return nn.Sequential(nn.Linear(features + 1, 128), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(128, 1))


class GlobalAveragePool(nn.Module):
    """Global pooling through mean, including deterministic CUDA backward."""

    def forward(self, features):
        return features.mean(dim=tuple(range(2, features.ndim)), keepdim=True)


def load_backbone(factory, weights, pretrained):
    try:
        return factory(weights=weights if pretrained else None)
    except (OSError, RuntimeError) as exc:
        if not pretrained:
            raise
        raise RuntimeError("Unable to load pretrained weights. Populate the torch hub "
                           "cache or use --no-pretrained for a smoke run.") from exc


class BackboneRegressor(nn.Module):
    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "backbone_frozen", False):
            # Keep pretrained statistics fixed, including after layer4 is unfrozen.
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self


class ResNetGRU(BackboneRegressor):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = load_backbone(models.resnet18, models.ResNet18_Weights.DEFAULT, pretrained)
        self.backbone.fc = nn.Identity()
        self.backbone.avgpool = GlobalAveragePool()
        self.gru = nn.GRU(512, 128, batch_first=True)
        self.head = regression_head(128)

    def forward(self, frames, angle):
        batch, time, channels, height, width = frames.shape
        features = self.backbone(frames.reshape(batch * time, channels, height, width))
        _, hidden = self.gru(features.reshape(batch, time, -1))
        return self.head(torch.cat((hidden[-1], angle.reshape(batch, 1)), dim=1)).squeeze(-1)


class VideoRegressor(BackboneRegressor):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = load_backbone(models.video.r2plus1d_18,
                                      models.video.R2Plus1D_18_Weights.DEFAULT, pretrained)
        self.backbone.fc = nn.Identity()
        self.backbone.avgpool = GlobalAveragePool()
        self.head = regression_head(512)

    def forward(self, frames, angle):
        # Conv3d handles the configured sequence length; no temporal resize is needed.
        features = self.backbone(frames.permute(0, 2, 1, 3, 4).contiguous())
        return self.head(torch.cat((features, angle.reshape(-1, 1)), dim=1)).squeeze(-1)


class SingleFrameRegressor(BackboneRegressor):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = load_backbone(models.resnet18, models.ResNet18_Weights.DEFAULT, pretrained)
        self.backbone.fc = nn.Identity()
        self.backbone.avgpool = GlobalAveragePool()
        self.head = regression_head(512)

    def forward(self, frames, angle):
        features = self.backbone(frames[:, 0])
        return self.head(torch.cat((features, angle.reshape(-1, 1)), dim=1)).squeeze(-1)


class FlowCNN(nn.Module):
    def __init__(self, frames_per_pass=5):
        super().__init__()
        if frames_per_pass < 2:
            raise ValueError("flow_cnn requires at least two frames per pass")
        blocks = []
        channels = 2 * (frames_per_pass - 1)
        for output in (16, 32, 64, 128):
            blocks.extend([nn.Conv2d(channels, output, 3, padding=1, bias=False),
                           nn.BatchNorm2d(output), nn.ReLU(), nn.MaxPool2d(2)])
            channels = output
        self.features = nn.Sequential(*blocks)
        self.head = regression_head(channels)

    def forward(self, frames, angle):
        features = self.features(frames.flatten(1, 2))
        # Pool where motion occurs so the small car is not diluted by the road.
        # Magnitudes are computed in fp32; no gradients are needed through input flow.
        magnitude = frames.float().square().sum(dim=2).sqrt().mean(dim=1, keepdim=True)
        weights = F.adaptive_avg_pool2d(magnitude, features.shape[-2:]) + 1e-6
        features = (features.float() * weights).sum(dim=(2, 3)) / weights.sum(dim=(2, 3))
        return self.head(torch.cat((features, angle.reshape(-1, 1)), dim=1)).squeeze(-1)


def build_model(name, pretrained=True, freeze_backbone=True, frames_per_pass=5):
    if name == "resnet18_gru":
        model = ResNetGRU(pretrained)
    elif name == "r2plus1d_18":
        model = VideoRegressor(pretrained)
    elif name == "single_frame":
        model = SingleFrameRegressor(pretrained)
    elif name == "flow_cnn":
        return FlowCNN(frames_per_pass)
    else:
        raise ValueError(f"Unsupported model '{name}'. Supported: {', '.join(SUPPORTED_MODELS)}")
    model.backbone_frozen = freeze_backbone
    model.backbone.requires_grad_(not freeze_backbone)
    model.train()
    return model
