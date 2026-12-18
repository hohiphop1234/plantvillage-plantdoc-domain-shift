"""
src/transforms.py — augmentation strategies S0–S3 + eval transform
PLAN_v4 §5, preprocessing §4
- All strategies: resize 256 -> crop 224 (random train / center eval), ImageNet mean/std
- S0: minimal, S1: basic aug, S2: CutMix (handled in engine), S3: field-oriented
"""
from __future__ import annotations
import random
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# DINOv2 uses different normalization (ImageNet but check spec)
DINOV2_MEAN = [0.485, 0.456, 0.406]
DINOV2_STD  = [0.229, 0.224, 0.225]
CLIP_MEAN   = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD    = [0.26862954, 0.26130258, 0.27577711]


def get_train_transform(cfg) -> T.Compose:
    """
    cfg: dict under `transform` key from YAML
    strategy: S0 | S1 | S2 | S3
    """
    tr = cfg if isinstance(cfg, dict) else {}
    strategy = tr.get("strategy", "S0")
    image_size = tr.get("image_size", 224)
    resize = tr.get("resize", 256)

    ops = []

    if strategy == "S0":
        # minimal: Resize -> RandomCrop -> (no flip)
        ops.append(T.Resize(resize))
        scale = tr.get("random_crop_scale", [0.9, 1.0])
        ops.append(T.RandomCrop(image_size))
        if tr.get("horizontal_flip", False):
            ops.append(T.RandomHorizontalFlip(p=0.5))

    elif strategy in ("S1", "S2"):
        ops.append(T.Resize(resize))
        scale = tr.get("random_crop_scale", [0.7, 1.0])
        ops.append(T.RandomResizedCrop(image_size, scale=tuple(scale)))
        if tr.get("horizontal_flip", True):
            ops.append(T.RandomHorizontalFlip(p=0.5))
        rot = tr.get("rotation", 0)
        if rot:
            ops.append(T.RandomRotation(degrees=rot))
        cj = tr.get("color_jitter", 0)
        if cj:
            ops.append(T.ColorJitter(brightness=cj, contrast=cj, saturation=cj, hue=0.05))

    elif strategy == "S3":
        ops.append(T.Resize(resize))
        scale = tr.get("random_crop_scale", [0.6, 1.0])
        ops.append(T.RandomResizedCrop(image_size, scale=tuple(scale)))
        ops.append(T.RandomHorizontalFlip(p=0.5))
        rot = tr.get("rotation", 30)
        if rot:
            ops.append(T.RandomRotation(degrees=rot))
        cj = tr.get("color_jitter", 0.4)
        if cj:
            ops.append(T.ColorJitter(brightness=cj, contrast=cj, saturation=cj, hue=0.1))
        if tr.get("gaussian_blur", False):
            k = tr.get("gaussian_blur_kernel", 5)
            sig = tr.get("gaussian_blur_sigma", [0.1, 2.0])
            ops.append(T.GaussianBlur(kernel_size=k, sigma=tuple(sig)))
        if tr.get("perspective", False):
            ops.append(T.RandomPerspective(
                distortion_scale=tr.get("perspective_distortion_scale", 0.3),
                p=tr.get("perspective_p", 0.3)))
        # RandomErasing is applied after ToTensor (see below)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    ops.append(T.ToTensor())
    ops.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    if strategy == "S3" and tr.get("random_erasing", False):
        ops.append(T.RandomErasing(
            p=tr.get("random_erasing_p", 0.3),
            scale=tuple(tr.get("random_erasing_scale", [0.02, 0.15]))))

    return T.Compose(ops)


def get_eval_transform(image_size: int = 224, resize: int = 256) -> T.Compose:
    """Eval: Resize 256 -> CenterCrop 224, no augment. Same for all strategies."""
    return T.Compose([
        T.Resize(resize),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_dinov2_eval_transform(image_size: int = 224) -> T.Compose:
    """DINOv2 spec: Resize 256 -> CenterCrop 224, ImageNet norm (check model card)."""
    return T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=DINOV2_MEAN, std=DINOV2_STD),
    ])


def get_clip_eval_transform(image_size: int = 224) -> T.Compose:
    """CLIP spec: Resize 224 with BICUBIC, CLIP mean/std."""
    return T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])
