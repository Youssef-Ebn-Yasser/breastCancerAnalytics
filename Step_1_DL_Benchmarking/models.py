"""
Deep Learning Model Factory for Stage 1 Benchmarking:
- EfficientNetV2
- ConvNeXt
- Swin Transformer

Uses `timm` when available, with automatic fallback to `torchvision.models`.
"""

import torch
import torch.nn as nn

if "Step1Config" not in globals():
    try:
        from .config import Step1Config
    except ImportError:
        from config import Step1Config

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

import torchvision.models as tv_models


def build_model(model_name: str, cfg: Step1Config) -> nn.Module:
    """
    Instantiate one of the three benchmark architectures:
    'efficientnetv2', 'convnext', or 'swin_transformer'.
    """
    key = model_name.lower().strip()
    if key not in cfg.timm_model_map:
        raise ValueError(
            f"Unsupported model '{model_name}'. Expected one of {list(cfg.timm_model_map.keys())}."
        )

    if HAS_TIMM:
        timm_id = cfg.timm_model_map[key]
        drop_path_rate = getattr(cfg, "drop_path_rate", 0.2)
        try:
            return timm.create_model(
                timm_id,
                pretrained=cfg.pretrained,
                num_classes=cfg.num_classes,
                drop_rate=cfg.drop_rate,
                drop_path_rate=drop_path_rate,
            )
        except TypeError:
            return timm.create_model(
                timm_id,
                pretrained=cfg.pretrained,
                num_classes=cfg.num_classes,
                drop_rate=cfg.drop_rate,
            )

    # Fallback to torchvision.models if timm is not installed
    if key == "efficientnetv2":
        weights = tv_models.EfficientNet_V2_S_Weights.DEFAULT if cfg.pretrained else None
        model = tv_models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=cfg.drop_rate, inplace=True),
            nn.Linear(in_features, cfg.num_classes),
        )
        return model

    if key == "convnext":
        weights = tv_models.ConvNeXt_Small_Weights.DEFAULT if cfg.pretrained else None
        model = tv_models.convnext_small(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=cfg.drop_rate),
            nn.Linear(in_features, cfg.num_classes),
        )
        return model

    if key == "swin_transformer":
        weights = tv_models.Swin_T_Weights.DEFAULT if cfg.pretrained else None
        model = tv_models.swin_t(weights=weights)
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=cfg.drop_rate),
            nn.Linear(in_features, cfg.num_classes),
        )
        return model

    raise ValueError(f"Unhandled model key: {key}")
