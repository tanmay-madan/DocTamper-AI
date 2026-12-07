"""
DocTamper ResNet34 U-Net -- exact reconstruction.

Source of truth: DocTamperAI_Clean_Segmentation.ipynb, section 7
(`DoubleConv`, `DecoderBlock`, `ResNet34UNet`). The model returns raw
logits of shape (N, 1, H, W); sigmoid is applied once, in the inference
service, never inside the model.

At inference time the ResNet34 backbone is built with weights=None: the
ImageNet weights are only an initialisation for training and are fully
overwritten by the checkpoint, so no internet download is needed.

V2 integration: add a new class (or reuse this one) and register it in
ARCHITECTURES below, then point config/model_config.py at the new
checkpoint. Nothing else in the app has to change as long as the model
maps (N,3,H,W) normalised RGB -> (N,1,H,W) logits.
"""
import torch
import torch.nn as nn
from torchvision import models


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNet34UNet(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        if pretrained:
            backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        else:
            backbone = models.resnet34(weights=None)

        self.encoder0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.encoder1 = backbone.layer1
        self.encoder2 = backbone.layer2
        self.encoder3 = backbone.layer3
        self.encoder4 = backbone.layer4

        self.decoder4 = DecoderBlock(512, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder2 = DecoderBlock(128, 64, 64)
        self.decoder1 = DecoderBlock(64, 64, 64)

        self.final_up = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.output = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        original_size = x.shape[-2:]
        e0 = self.encoder0(x)              # 1/2
        e1 = self.encoder1(self.pool(e0))  # 1/4
        e2 = self.encoder2(e1)             # 1/8
        e3 = self.encoder3(e2)             # 1/16
        e4 = self.encoder4(e3)             # 1/32

        d4 = self.decoder4(e4, e3)
        d3 = self.decoder3(d4, e2)
        d2 = self.decoder2(d3, e1)
        d1 = self.decoder1(d2, e0)

        x = nn.functional.interpolate(d1, size=original_size, mode="bilinear", align_corners=False)
        return self.output(self.final_up(x))


class ResNet34UNetV2(ResNet34UNet):
    """
    V2 = V1 U-Net + (a) 2 extra input channels (JPEG recompression error, see
    services/compression_features.py) and (b) an image-level classification head
    ("does this patch contain tampering?") on the deepest encoder features.

    forward(x) -> (segmentation_logits [N,1,H,W], patch_logit [N])
    The first conv is widened from 3 to 5 input channels; when fine-tuning from V1 the
    RGB filters are copied and the 2 new channels start at zero (see init_from_v1).
    """

    def __init__(self, pretrained: bool = False, in_channels: int = 5):
        super().__init__(pretrained=pretrained)
        old = self.encoder0[0]
        self.encoder0[0] = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.encoder0[0].weight.zero_()
            self.encoder0[0].weight[:, :3] = old.weight
        self.cls_head = nn.Sequential(
            nn.Linear(512 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        original_size = x.shape[-2:]
        e0 = self.encoder0(x)
        e1 = self.encoder1(self.pool(e0))
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        pooled = torch.cat([nn.functional.adaptive_avg_pool2d(e4, 1),
                            nn.functional.adaptive_max_pool2d(e4, 1)], dim=1).flatten(1)
        patch_logit = self.cls_head(pooled).squeeze(1)

        d4 = self.decoder4(e4, e3)
        d3 = self.decoder3(d4, e2)
        d2 = self.decoder2(d3, e1)
        d1 = self.decoder1(d2, e0)
        y = nn.functional.interpolate(d1, size=original_size, mode="bilinear", align_corners=False)
        return self.output(self.final_up(y)), patch_logit

    def init_from_v1(self, v1_state_dict: dict) -> dict:
        """Copy all compatible V1 weights; widen the first conv (new channels = 0)."""
        own = self.state_dict()
        loaded, skipped = 0, []
        for k, v in v1_state_dict.items():
            if k == "encoder0.0.weight" and v.shape[1] == 3:
                w = torch.zeros_like(own[k])
                w[:, :3] = v
                own[k] = w
                loaded += 1
            elif k in own and own[k].shape == v.shape:
                own[k] = v
                loaded += 1
            else:
                skipped.append(k)
        self.load_state_dict(own, strict=True)
        return {"loaded": loaded, "skipped": skipped, "new": [k for k in own if k.startswith("cls_head")]}


# Registry used by the localization service.
ARCHITECTURES = {
    "ResNet34UNet": ResNet34UNet,
    "ResNet34UNetV2": ResNet34UNetV2,
}


def build_doctamper_model(architecture: str = "ResNet34UNet") -> nn.Module:
    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unknown DocTamper architecture '{architecture}'. Registered: {list(ARCHITECTURES)}"
        )
    return ARCHITECTURES[architecture](pretrained=False)


def split_outputs(out):
    """Normalise model outputs to (segmentation_logits, patch_logits_or_None)."""
    if isinstance(out, (tuple, list)):
        return out[0], out[1]
    return out, None
