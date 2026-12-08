from functools import cache
from pathlib import Path

import torch

from backend.models.stnet import STNet


CHECKPOINT = Path(__file__).resolve().parents[2] / "weights" / "stnet_final.pth"


@cache
def load_model_for_inference() -> tuple[STNet, int]:
    """Load the project's trusted local checkpoint at application startup."""
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("cfg", {})
    size = cfg.get("size", 416)
    model = STNet(
        backbone=cfg.get("backbone", "swin_tiny_patch4_window7_224"),
        img_size=size,
        window_size=cfg.get("window_size", 13),
        use_cae=cfg.get("use_cae", True),
        dec_dim=cfg.get("dec_dim", 64),
    )
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), size
