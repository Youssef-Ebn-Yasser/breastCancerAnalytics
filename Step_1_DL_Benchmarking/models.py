"""
Deep Learning Model Factory for Stage 1 Benchmarking:
- EfficientNetV2
- ConvNeXt
- Swin Transformer

Uses `timm` when available, with automatic fallback to `torchvision.models`.
"""

import copy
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


# ---------------------------------------------------------------------------
# Optional Domain-Specific Batch Normalization (DSBN) Utilities
# Activated ONLY when --use-dsbn is passed (default: False).
# Keeps all convolutional weights shared while maintaining separate BN
# statistics per enhancement action (A0..A5). Safe for AMP & batch_size=1.
# ---------------------------------------------------------------------------
class DomainSpecificBatchNorm2d(nn.Module):
    """Wraps nn.BatchNorm2d (including timm BatchNormAct2d) with K domain-specific BN branches."""

    def __init__(self, base_bn: nn.BatchNorm2d, num_domains: int = 6):
        super().__init__()
        self.num_domains = num_domains
        self.bns = nn.ModuleList()
        for _ in range(num_domains):
            bn = nn.BatchNorm2d(
                num_features=base_bn.num_features,
                eps=base_bn.eps,
                momentum=base_bn.momentum,
                affine=base_bn.affine,
                track_running_stats=base_bn.track_running_stats,
            )
            if base_bn.affine:
                bn.weight.data.copy_(base_bn.weight.data)
                bn.bias.data.copy_(base_bn.bias.data)
            if base_bn.track_running_stats:
                bn.running_mean.data.copy_(base_bn.running_mean.data)
                bn.running_var.data.copy_(base_bn.running_var.data)
                if hasattr(base_bn, "num_batches_tracked") and base_bn.num_batches_tracked is not None:
                    bn.num_batches_tracked.data.copy_(base_bn.num_batches_tracked.data)
            self.bns.append(bn)

        # Preserve optional drop & act from timm's fused BatchNormAct2d
        self.drop = copy.deepcopy(getattr(base_bn, "drop", None))
        self.act = copy.deepcopy(getattr(base_bn, "act", None))
        self._current_domains = None

    def set_domains(self, domain_ids: torch.Tensor):
        self._current_domains = domain_ids

    def copy_domain_stats(self, source_domain: int = 0):
        src = self.bns[source_domain]
        for d, bn in enumerate(self.bns):
            if d == source_domain:
                continue
            bn.load_state_dict(src.state_dict())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._current_domains is None:
            out = self.bns[0](x)
        else:
            domains = self._current_domains.to(x.device)
            if domains.numel() != x.size(0):
                out = self.bns[int(domains[0].item())](x)
            else:
                out = torch.empty_like(x)
                for d in torch.unique(domains).tolist():
                    d_idx = int(d) % self.num_domains
                    mask = domains == d
                    sub_x = x[mask]
                    bn = self.bns[d_idx]
                    # Guard against BatchNorm2d crash when a single sample of domain d is in a training/calibration batch
                    if bn.training and sub_x.size(0) == 1:
                        was_training = bn.training
                        bn.eval()
                        sub_y = bn(sub_x)
                        if was_training:
                            bn.train()
                    else:
                        sub_y = bn(sub_x)
                    out[mask] = sub_y.to(out.dtype)

        if self.drop is not None:
            out = self.drop(out)
        if self.act is not None:
            out = self.act(out)
        return out


def convert_to_dsbn(model: nn.Module, num_domains: int = 6) -> int:
    """Recursively replace nn.BatchNorm2d / timm BatchNormAct2d with DomainSpecificBatchNorm2d."""
    replaced = 0
    for name, child in list(model.named_children()):
        if isinstance(child, DomainSpecificBatchNorm2d):
            continue
        if isinstance(child, nn.BatchNorm2d):
            setattr(model, name, DomainSpecificBatchNorm2d(child, num_domains=num_domains))
            replaced += 1
        else:
            replaced += convert_to_dsbn(child, num_domains=num_domains)
    return replaced


def set_dsbn_domains(model: nn.Module, domain_ids: torch.Tensor) -> None:
    """Set active per-sample enhancement domain IDs on all DSBN modules before forward()."""
    for m in model.modules():
        if isinstance(m, DomainSpecificBatchNorm2d):
            m.set_domains(domain_ids)


@torch.no_grad()
def calibrate_dsbn_from_loader(model: nn.Module, loader, device: torch.device, source_domain: int = 0) -> None:
    """
    For E3 (trained only on Original/A0, tested on Agent-Enhanced):
    Clone source BN branch into all branches and run 1 unlabeled forward pass over `loader`
    to calibrate each enhancement action's running mean/var (AdaBN).
    """
    has_dsbn = False
    for m in model.modules():
        if isinstance(m, DomainSpecificBatchNorm2d):
            m.copy_domain_stats(source_domain=source_domain)
            has_dsbn = True
    if not has_dsbn:
        return

    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        if len(batch) >= 3:
            set_dsbn_domains(model, batch[2].to(device, non_blocking=True))
        model(images)

    model.eval()
