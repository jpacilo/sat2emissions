"""The stage-1 network: a ResNet-50 pretrained on Sentinel-2 (SSL4EO-S12, MoCo v2) with two heads.

The pretrained first convolution expects all 13 Sentinel-2 bands. For a subset of bands the
seed kept only the matching input slices of its kernel, W'[:, c] = W[:, idx[c]], so each
kept band is filtered exactly as in pretraining and the dropped bands simply contribute
nothing. The weights expect surface reflectance (digital number / 10,000) as input, which
is what :func:`sat2emissions.stage1.data.to_inputs` produces.
"""

from __future__ import annotations

import torch
from torch import nn

from sat2emissions.config import BANDS

MOCO_REPO = "torchgeo/resnet50_sentinel2_all_moco"
MOCO_FILE = "resnet50_sentinel2_all_moco-df8b932e.pth"


def load_moco_backbone() -> nn.Module:
    import timm
    from huggingface_hub import hf_hub_download

    net = timm.create_model("resnet50", in_chans=13, num_classes=0)
    state = torch.load(hf_hub_download(MOCO_REPO, MOCO_FILE), map_location="cpu", weights_only=True)
    missing, unexpected = net.load_state_dict(state, strict=False)
    if [k for k in missing if not k.startswith("fc.")] or [k for k in unexpected if not k.startswith("fc.")]:
        raise RuntimeError(f"weights do not match resnet50: missing {missing}, unexpected {unexpected}")
    return net


class MultitaskNet(nn.Module):
    """Shared backbone; a classification logit and a capacity-factor output.

    ``head="clamp"`` reproduces the seed (linear output clamped to [0, 1], which passes no
    gradient once a prediction leaves the interval); ``head="sigmoid"`` is Climate TRACE's choice.
    """

    def __init__(
        self,
        bands: tuple[str, ...] = tuple(b["band"] for b in BANDS),
        head: str = "clamp",
        pretrained: bool = True,
    ):
        super().__init__()
        moco = {b["band"]: b["moco"] for b in BANDS}
        idx = [moco[b] for b in bands]
        if pretrained:
            net = load_moco_backbone()
        else:
            import timm

            net = timm.create_model("resnet50", in_chans=13, num_classes=0)
        old = net.conv1
        new = nn.Conv2d(
            len(idx), old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None
        )
        with torch.no_grad():
            new.weight.copy_(old.weight[:, idx])
        net.conv1 = new
        self.backbone = net
        self.cls_head = nn.Linear(net.num_features, 1)
        self.reg_head = nn.Linear(net.num_features, 1)
        self.head = head

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone(x)
        logit = self.cls_head(f).squeeze(-1)
        r = self.reg_head(f).squeeze(-1)
        cf = torch.sigmoid(r) if self.head == "sigmoid" else r.clamp(0, 1)
        return logit, cf


def multitask_loss(logit, cf, y_on, y_cf, pos_weight: float, cls_w: float, reg_w: float, delta: float):
    """L = w_c * BCE(logit, on; pos_weight) + w_r * Huber_delta(cf, CF), the Huber term over labelled rows only."""
    bce = nn.functional.binary_cross_entropy_with_logits(
        logit, y_on, pos_weight=torch.tensor(pos_weight, device=logit.device)
    )
    m = y_cf >= 0
    hub = nn.functional.huber_loss(cf[m], y_cf[m], delta=delta) if m.any() else logit.sum() * 0.0
    return cls_w * bce + reg_w * hub, bce.detach(), hub.detach()
