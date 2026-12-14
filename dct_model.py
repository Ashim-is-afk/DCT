"""Branch-3 DCT sub-stream: batched block-DCT math, the model, and checkpoint helpers.

Pipeline for an input crop x [B, 1, H, W] with values in [0, 1]:
  gray crop -> pixels*255-128 -> non-overlapping 8x8 blocks -> orthonormal 2-D DCT-II per block
  -> frequency-richness score per block  sum |C[u,v]|*(u+v)/(2(p-1))  (DC excluded)
  -> keep the lowest-q and highest-q blocks (q = 25% of blocks each)
  -> log(1+|C|) (sign dropped, DC zeroed)
  -> CNN over each 8x8 coefficient map -> flatten (no spatial pooling) -> per-patch embedding
  -> mean + std over the q patches of each group -> MLP + LayerNorm -> 512-d spectral token
DCTClassifier adds a 1-logit head so the token can be trained with BCE on real/AI labels.
"""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from dct_config import DCTConfig


# ===================================================================== #
# batched block-DCT primitives (identical to scipy.fft.dctn(type=2, norm='ortho') per block)
# ===================================================================== #
def dct_matrix(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Orthonormal DCT-II matrix D [n, n]:  X_dct = D @ x  for a 1-D signal.

    D[0, i] = sqrt(1/n);  D[k, i] = sqrt(2/n) * cos(pi * (2i + 1) * k / (2n)).
    """
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    mat = math.sqrt(2.0 / n) * torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] = mat[0, :] / math.sqrt(2.0)
    return mat.to(dtype)


def frequency_weights(patch_size: int, drop_dc: bool = True) -> torch.Tensor:
    """Weight w[u, v] = (u + v) / (2 (p - 1)) in [0, 1]; 0 for DC, 1 for the highest frequency.

    Used for the block "frequency richness" score:  sum_{u,v} |C[u, v]| * w[u, v].
    """
    u = torch.arange(patch_size, dtype=torch.float32).unsqueeze(1)
    v = torch.arange(patch_size, dtype=torch.float32).unsqueeze(0)
    w = (u + v) / (2.0 * (patch_size - 1))
    if drop_dc:
        w[0, 0] = 0.0
    return w


def to_blocks(x: torch.Tensor, p: int) -> torch.Tensor:
    """[B, 1, H, W] -> [B, N, p, p] non-overlapping blocks in row-major order.

    Block n = gy * (W/p) + gx  equals  x[b, 0, gy*p:(gy+1)*p, gx*p:(gx+1)*p].
    """
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(f"expected [B, 1, H, W], got {tuple(x.shape)}")
    b, _, h, w = x.shape
    if h % p or w % p:
        raise ValueError(f"H and W must be multiples of {p}, got {(h, w)}")
    x = x.reshape(b, h // p, p, w // p, p)          # b, gy, py, gx, px
    x = x.permute(0, 1, 3, 2, 4).contiguous()       # b, gy, gx, py, px
    return x.reshape(b, (h // p) * (w // p), p, p)


def block_dct(blocks: torch.Tensor, dct_mat: torch.Tensor) -> torch.Tensor:
    """2-D orthonormal DCT-II of every block: C = D @ X @ D^T.  [B, N, p, p] -> same shape.

    C[..., u, v]: u = vertical frequency (rows), v = horizontal frequency (columns).
    """
    return torch.matmul(torch.matmul(dct_mat, blocks), dct_mat.transpose(0, 1))


def richness_scores(coefs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """[B, N, p, p] -> [B, N] weighted AC magnitude (high-frequency emphasis)."""
    return (coefs.abs() * weights).sum(dim=(-2, -1))


def select_extreme_blocks(
    coefs: torch.Tensor, scores: torch.Tensor, q: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (low, high) coefficient blocks, each [B, q, p, p].

    low  = the q blocks with the LOWEST  richness score (smooth areas)
    high = the q blocks with the HIGHEST richness score (textured / edge areas)
    A stable sort makes the choice deterministic when scores tie (e.g. flat areas).
    """
    b, n, p, _ = coefs.shape
    if q < 1 or 2 * q > n:
        raise ValueError(f"cannot select 2 x {q} blocks out of {n}")
    order = torch.sort(scores, dim=1, stable=True).indices      # ascending
    low_idx, high_idx = order[:, :q], order[:, n - q:]

    def gather(idx: torch.Tensor) -> torch.Tensor:
        return coefs.gather(1, idx[:, :, None, None].expand(-1, -1, p, p))

    return gather(low_idx), gather(high_idx)


def log_magnitude(c: torch.Tensor) -> torch.Tensor:
    """log(1 + |c|): compresses the huge dynamic range of DCT coefficients.

    The sign is discarded on purpose: shifting the crop by one pixel flips the sign of
    high-frequency coefficients, so the sign carries no artifact information, while the
    magnitude at a given (u, v) is what up-sampling artifacts change.
    """
    return torch.log1p(c.abs())


# ===================================================================== #
# model
# ===================================================================== #
def _fp32_region(device: torch.device):
    """Disable autocast around the DCT front-end: coefficients must stay in fp32."""
    if device.type in ("cuda", "cpu"):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def _make_norm(kind: str, channels: int) -> nn.Module:
    if kind == "group":
        return nn.GroupNorm(num_groups=8, num_channels=channels)
    return nn.BatchNorm2d(channels)


class PatchEncoder(nn.Module):
    """CNN over a single 8x8 map of log-DCT coefficients -> patch embedding.

    Spatial pooling is deliberately NOT used: position (u, v) in the coefficient
    map *is* the frequency, and up-sampling artifacts live at specific
    frequencies.  The conv features are flattened so that information is kept.
    """

    def __init__(self, cfg: DCTConfig):
        super().__init__()
        c1, c2, c3 = cfg.conv_channels
        p = cfg.patch_size
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1, bias=False), _make_norm(cfg.norm, c1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, padding=1, bias=False), _make_norm(cfg.norm, c2), nn.GELU(),
            nn.Conv2d(c2, c3, 3, padding=1, bias=False), _make_norm(cfg.norm, c3), nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * p * p, cfg.patch_feature_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [M, 1, p, p] -> [M, D]
        return self.proj(self.features(x))


class DCTBranch(nn.Module):
    """Image crop -> 512-d DCT spectral token."""

    def __init__(self, config: Optional[DCTConfig] = None):
        super().__init__()
        cfg = config or DCTConfig()
        self.config = cfg
        p = cfg.patch_size

        # deterministic constants -> not saved in checkpoints
        self.register_buffer("dct_mat", dct_matrix(p, torch.float32), persistent=False)
        self.register_buffer(
            "freq_weights", frequency_weights(p, cfg.drop_dc), persistent=False
        )

        self.patch_encoder = PatchEncoder(cfg)
        d = cfg.patch_feature_dim
        self.token_mlp = nn.Sequential(
            nn.Linear(4 * d, cfg.token_dim),
            nn.GELU(),
            nn.Linear(cfg.token_dim, cfg.token_dim),
            nn.LayerNorm(cfg.token_dim),
        )

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def spectral_patches(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x [B,1,H,W] in [0,1] -> (low, high), each [B, q, p, p] of log-scaled DCT coefficients."""
        cfg = self.config
        with _fp32_region(x.device):
            pix = x.float() * 255.0 - 128.0
            blocks = to_blocks(pix, cfg.patch_size)
            coefs = block_dct(blocks, self.dct_mat.float())
            scores = richness_scores(coefs, self.freq_weights.float())
            q = max(1, int(coefs.shape[1] * cfg.quartile_fraction))
            low, high = select_extreme_blocks(coefs, scores, q)
            low, high = log_magnitude(low), log_magnitude(high)
            if cfg.drop_dc:
                low[..., 0, 0] = 0.0
                high[..., 0, 0] = 0.0
        return low, high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low, high = self.spectral_patches(x)
        b, q, p, _ = low.shape

        both = torch.cat([low, high], dim=0).reshape(2 * b * q, 1, p, p)
        feats = self.patch_encoder(both).float().reshape(2 * b, q, -1)

        mean = feats.mean(dim=1)
        std = feats.var(dim=1, correction=0).add(1e-6).sqrt()
        stats = torch.cat([mean, std], dim=-1)                     # [2B, 2D]
        pooled = torch.cat([stats[:b], stats[b:]], dim=-1)         # [B, 4D] = low | high
        return self.token_mlp(pooled)                              # [B, token_dim]


class DCTClassifier(nn.Module):
    """DCTBranch + 1-logit head (logit > 0  <=>  P(AI-generated) > 0.5)."""

    def __init__(self, config: Optional[DCTConfig] = None):
        super().__init__()
        cfg = config or DCTConfig()
        self.config = cfg
        self.branch = DCTBranch(cfg)
        self.head = nn.Sequential(
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.token_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.branch(x)).squeeze(-1)

    def forward_with_token(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        token = self.branch(x)
        return self.head(token).squeeze(-1), token


# ===================================================================== #
# checkpoints (plain python types + tensors only -> safe torch.load(weights_only=True))
# ===================================================================== #
def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device must be one of: auto, cpu, cuda")


def _plain(obj: Any) -> Any:
    """Recursively convert to builtin python types."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    if hasattr(obj, "item"):          # numpy / torch scalar
        return obj.item()
    return str(obj)


def save_checkpoint(
    path: str | Path,
    model: DCTClassifier,
    epoch: int,
    metrics: Optional[Dict[str, float]] = None,
    threshold: float = 0.5,
    train_args: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture_version": model.config.architecture_version,
        "config": model.config.to_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "epoch": int(epoch),
        "metrics": _plain(metrics or {}),
        "threshold": float(threshold),
        "train_args": _plain(train_args or {}),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)                 # atomic: never leaves a half-written checkpoint
    return path


def load_dct_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> Tuple[DCTClassifier, Dict[str, Any]]:
    """Rebuild the exact trained architecture and load weights (strict).

    Returns (model in eval mode with frozen parameters, metadata dict).
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {path} with weights_only=True. Was it produced by "
            "save_checkpoint() in dct_model.py?"
        ) from exc

    if not isinstance(ckpt, dict) or "model_state" not in ckpt or "config" not in ckpt:
        raise RuntimeError("Not a DCT-branch checkpoint (missing 'model_state' / 'config').")

    cfg = DCTConfig.from_dict(ckpt["config"])
    expected = DCTConfig().architecture_version
    if cfg.architecture_version != expected:
        raise RuntimeError(
            f"Checkpoint architecture={cfg.architecture_version!r}, code expects {expected!r}."
        )

    model = DCTClassifier(cfg).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad = False

    meta = {
        "epoch": ckpt.get("epoch"),
        "metrics": ckpt.get("metrics", {}),
        "threshold": float(ckpt.get("threshold", 0.5)),
        "config": cfg,
        "train_args": ckpt.get("train_args", {}),
    }
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[LOAD] {path.name}: {n_params / 1e6:.2f}M params, "
          f"crop={cfg.crop_size}, norm={cfg.norm}, threshold={meta['threshold']:.4f}")
    return model, meta
