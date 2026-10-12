"""MRNet model: a 2D ImageNet backbone applied per slice, max-pooled across slices."""

import torch
from torch import nn
from torchvision import models

BACKBONES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
}


class MRNetModel(nn.Module):
    def __init__(self, backbone: str = "resnet50", num_classes: int = 3):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {list(BACKBONES)}, got {backbone!r}")
        build, weights = BACKBONES[backbone]

        self.backbone = build(weights=weights)
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, slices, 3, H, W) -> raw logits (batch, num_classes)
        batch, slices = x.shape[:2]
        features = self.backbone(x.flatten(0, 1))
        features = features.view(batch, slices, self.feature_dim)
        pooled = features.max(dim=1).values
        return self.classifier(self.dropout(pooled))


if __name__ == "__main__":
    import time

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {torch.cuda.get_device_name(0) if use_amp else 'cpu'}")

    for backbone in ["resnet50", "resnet18"]:
        model = MRNetModel(backbone).to(device).train()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n{backbone}: {n_params:,} parameters (feature_dim {model.feature_dim})")

        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        loss_fn = nn.BCEWithLogitsLoss()

        for batch_size in [8, 4, 2]:
            model.zero_grad(set_to_none=True)
            if use_amp:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            try:
                x = torch.randn(batch_size, 16, 3, 224, 224, device=device)
                y = torch.randint(0, 2, (batch_size, 3), device=device).float()

                if use_amp:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.amp.autocast(device.type, enabled=use_amp):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                if use_amp:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start

                peak = torch.cuda.max_memory_allocated() / 1024**3 if use_amp else float("nan")
                print(f"  batch {batch_size}: output {tuple(logits.shape)}, "
                      f"peak VRAM {peak:.2f} GB, fwd+bwd {elapsed:.3f} s")
            except torch.cuda.OutOfMemoryError:
                print(f"  batch {batch_size}: OOM")
            finally:
                x = y = logits = loss = None
                model.zero_grad(set_to_none=True)
                if use_amp:
                    torch.cuda.empty_cache()

        del model, scaler
        if use_amp:
            torch.cuda.empty_cache()
