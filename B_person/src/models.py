"""
src/models.py — model factory: ResNet-18, EfficientNet-B0, MobileNetV3-Small, DINOv2
PLAN_v4 §8: pretrained=IMAGENET1K_V1 (NOT V2 — different preprocessing)
Stage E+: DINOv2 ViT-S/14 frozen, fallback CLIP ViT-B/32
"""
from __future__ import annotations
import torch
import torch.nn as nn


def build_resnet18(num_classes: int = 24, pretrained: str = "IMAGENET1K_V1") -> nn.Module:
    from torchvision.models import resnet18, ResNet18_Weights
    w = ResNet18_Weights.IMAGENET1K_V1 if pretrained == "IMAGENET1K_V1" else ResNet18_Weights.IMAGENET1K_V2
    model = resnet18(weights=w)
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    return model


def build_efficientnet_b0(num_classes: int = 24, pretrained: str = "IMAGENET1K_V1") -> nn.Module:
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    w = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=w)
    in_f = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_f, num_classes)
    return model


def build_mobilenetv3_small(num_classes: int = 24, pretrained: str = "IMAGENET1K_V1") -> nn.Module:
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    w = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=w)
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_f, num_classes)
    return model


MODEL_BUILDERS = {
    "resnet18": build_resnet18,
    "efficientnet_b0": build_efficientnet_b0,
    "mobilenetv3_small": build_mobilenetv3_small,
}


def build_model(arch: str, num_classes: int = 24, pretrained: str = "IMAGENET1K_V1") -> nn.Module:
    if arch not in MODEL_BUILDERS:
        raise ValueError(f"Unknown arch: {arch}. Choose from {list(MODEL_BUILDERS.keys())}")
    return MODEL_BUILDERS[arch](num_classes=num_classes, pretrained=pretrained)


def last_linear(model: nn.Module) -> nn.Linear:
    """Lớp Linear cuối cùng (head) — fc của ResNet, classifier[-1] của EfficientNet/MobileNet."""
    lin = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not lin:
        raise ValueError("Model không có nn.Linear nào")
    return lin[-1]


@torch.no_grad()
def penultimate_and_logits(model: nn.Module, x: torch.Tensor):
    """
    Một lần forward → (features trước head, logits). Dùng hook trên input của Linear cuối,
    nên đúng cho ResNet-18 (512-d), EfficientNet-B0 (1280-d), MobileNetV3-Small (1024-d).
    """
    store = {}
    h = last_linear(model).register_forward_hook(lambda m, inp, out: store.__setitem__("f", inp[0]))
    try:
        logits = model(x)
    finally:
        h.remove()
    return store["f"], logits


def load_checkpoint(arch: str, ckpt_path, device="cpu") -> nn.Module:
    """Load state_dict, tự suy số lớp từ shape của head (24/27 lớp PV hoặc 27 lớp PD sau fine-tune)."""
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    head_w = [k for k in state if k.endswith(".weight") and state[k].dim() == 2][-1]
    n_out = state[head_w].shape[0]
    model = build_model(arch, num_classes=n_out)
    model.load_state_dict(state)
    return model.to(device).eval()


# ── DINOv2 / CLIP frozen feature extractor (Stage E+) ────────
class DINOv2Extractor(nn.Module):
    """
    Frozen DINOv2 ViT-S/14 feature extractor. Zero fine-tuning.
    Returns penultimate features (B, 384).
    Load via: torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    """
    def __init__(self, device="cuda"):
        super().__init__()
        self.backbone = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
        )
        self.backbone.to(device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return features

    @property
    def out_dim(self) -> int:
        return 384


class CLIPExtractor(nn.Module):
    """
    Fallback frozen CLIP ViT-B/32 feature extractor.
    Requires: pip install open_clip_torch
    """
    def __init__(self, device="cuda"):
        super().__init__()
        try:
            import open_clip
            self.model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
            )
        except ImportError:
            raise ImportError(
                "CLIPExtractor needs open_clip: pip install open_clip_torch\n"
                "Or use DINOv2Extractor as primary."
            )
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            features = self.model.encode_image(x)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    @property
    def out_dim(self) -> int:
        return 512
