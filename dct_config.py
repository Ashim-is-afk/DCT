"""Architecture constants for the Branch-3 DCT module.

The values that define the network (patch size, channel widths, token size...)
are stored inside every checkpoint, so a checkpoint always rebuilds the exact
architecture it was trained with.
"""
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class DCTConfig:
    architecture_version: str = "dct-branch-v1"

    # ---- input / block geometry -------------------------------------------
    crop_size: int = 256          # square crop fed to the module (multiple of patch_size)
    patch_size: int = 8           # DCT block size (JPEG-style 8x8)
    quartile_fraction: float = 0.25   # fraction of blocks kept in EACH of low / high group

    # ---- DCT front-end ----------------------------------------------------
    drop_dc: bool = True          # zero the DC coefficient (block mean = scene content)

    # ---- patch CNN --------------------------------------------------------
    conv_channels: Tuple[int, int, int] = (32, 64, 64)
    patch_feature_dim: int = 128  # per-patch embedding size
    norm: str = "group"           # "group" (batch-size independent) or "batch"

    # ---- token / head -----------------------------------------------------
    token_dim: int = 512          # system-standard token size for cross-attention
    head_dropout: float = 0.1     # only used by the stand-alone classifier head

    def __post_init__(self):
        if self.patch_size < 2:
            raise ValueError("patch_size must be >= 2")
        if self.crop_size % self.patch_size != 0:
            raise ValueError(
                f"crop_size ({self.crop_size}) must be a multiple of "
                f"patch_size ({self.patch_size})"
            )
        if not (0.0 < self.quartile_fraction <= 0.5):
            raise ValueError("quartile_fraction must be in (0, 0.5]")
        if self.norm not in ("group", "batch"):
            raise ValueError("norm must be 'group' or 'batch'")
        if len(self.conv_channels) != 3:
            raise ValueError("conv_channels must have exactly 3 entries")
        if self.norm == "group" and any(c % 8 for c in self.conv_channels):
            raise ValueError("with norm='group' every conv channel count must be divisible by 8")
        n_blocks = (self.crop_size // self.patch_size) ** 2
        if int(n_blocks * self.quartile_fraction) < 1:
            raise ValueError("crop_size too small: no blocks would be selected")

    # ---- (de)serialisation: plain python types only (safe for weights_only load)
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["conv_channels"] = list(d["conv_channels"])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DCTConfig":
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in known}
        if "conv_channels" in kwargs:
            kwargs["conv_channels"] = tuple(kwargs["conv_channels"])
        return cls(**kwargs)

    @property
    def num_blocks(self) -> int:
        return (self.crop_size // self.patch_size) ** 2

    @property
    def num_selected(self) -> int:
        return max(1, int(self.num_blocks * self.quartile_fraction))
