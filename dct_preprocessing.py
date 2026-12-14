"""Image loading, native-resolution cropping, degradations, augmentation and datasets.

Design rules (forensic reasons):
  * NEVER resize a normal-sized image to reach the crop size: resizing smears the pixel-level
    up-sampling traces this branch looks for.  We take a native-resolution crop instead.
  * Training crops use a random offset so the DCT 8x8 grid is not locked to the JPEG 8x8 grid
    of the source file (reduces the "JPEG vs PNG" shortcut).
  * Every degradation is applied identically to both classes.

Expected folder layout:   <root>/real/<group>/*.jpg    <root>/ai/<generator>/*.jpg
"""
from __future__ import annotations

import io
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from dct_config import DCTConfig

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
}

_RESAMPLE_CHOICES = (Image.BILINEAR, Image.BICUBIC, Image.LANCZOS)


# --------------------------------------------------------------------------- #
# discovery / loading
# --------------------------------------------------------------------------- #
def discover_images(input_path: str | Path, recursive: bool = False) -> List[Path]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {path.suffix}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {path}")
    it = path.rglob("*") if recursive else path.glob("*")
    images = sorted(
        p for p in it
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not images:
        raise RuntimeError(f"No supported images found in: {path}")
    return images


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image fully into memory as RGB (file handle closed afterwards)."""
    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def image_size(path: str | Path) -> Tuple[int, int]:
    """(width, height) from the header only - cheap."""
    with Image.open(path) as im:
        return im.size


def to_gray_array(img: Image.Image) -> np.ndarray:
    """RGB PIL image -> uint8 luma array [H, W] (ITU-R 601, same as torchvision Grayscale)."""
    return np.asarray(img.convert("RGB").convert("L"), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# deterministic evaluation / inference preparation
# --------------------------------------------------------------------------- #
def prepare_eval_image(img: Image.Image, crop_size: int) -> Tuple[Image.Image, bool]:
    """Centre crop at native resolution.

    Returns (cropped_rgb_image, resized_up).  If the image is smaller than the
    crop in either dimension it is bicubically up-scaled (shorter side ->
    crop_size) and ``resized_up=True`` is reported, because an up-scaled image
    is NOT a native-resolution measurement and its score is less trustworthy.
    """
    img = img.convert("RGB")
    w, h = img.size
    resized_up = False
    if min(w, h) < crop_size:
        scale = crop_size / float(min(w, h))
        nw = max(crop_size, int(math.ceil(w * scale)))
        nh = max(crop_size, int(math.ceil(h * scale)))
        img = img.resize((nw, nh), Image.BICUBIC)
        w, h = img.size
        resized_up = True
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    return img.crop((left, top, left + crop_size, top + crop_size)), resized_up


# --------------------------------------------------------------------------- #
# robustness-test degradations (applied to the FULL image, before the crop)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Degradation:
    kind: str = "none"      # none | jpeg | blur | resize | short
    value: float = 0.0      # jpeg: quality 1-100 | blur: sigma | resize: scale in (0,1]

    def __post_init__(self):
        if self.kind not in ("none", "jpeg", "blur", "resize", "short"):
            raise ValueError(f"unknown degradation kind: {self.kind}")
        if self.kind == "jpeg" and not (1 <= self.value <= 100):
            raise ValueError("jpeg quality must be in [1, 100]")
        if self.kind == "blur" and self.value <= 0:
            raise ValueError("blur sigma must be > 0")
        if self.kind == "resize" and not (0.0 < self.value <= 1.0):
            raise ValueError("resize scale must be in (0, 1]")
        if self.kind == "short" and self.value < 8:
            raise ValueError("short side must be >= 8 pixels")

    @classmethod
    def parse(cls, text: Optional[str]) -> "Degradation":
        """'none' | 'jpeg:70' | 'blur:1.5' | 'resize:0.5'"""
        if not text or text.lower() == "none":
            return cls("none", 0.0)
        try:
            kind, value = text.split(":", 1)
            return cls(kind.strip().lower(), float(value))
        except ValueError as exc:
            raise ValueError(
                f"bad degradation spec {text!r}; use none, jpeg:Q, blur:SIGMA, resize:SCALE or short:PIXELS"
            ) from exc

    def apply(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        if self.kind == "none":
            return img
        if self.kind == "jpeg":
            return _jpeg_roundtrip(img, int(round(self.value)))
        if self.kind == "blur":
            return img.filter(ImageFilter.GaussianBlur(radius=self.value))
        w, h = img.size
        if self.kind == "short":     # make the SHORTER side exactly `value` px (match another dataset's scale)
            s = self.value / float(min(w, h))
            return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        # resize (down-scale only, like a thumbnail pipeline)
        nw, nh = max(1, round(w * self.value)), max(1, round(h * self.value))
        return img.resize((nw, nh), Image.BILINEAR)

    def __str__(self) -> str:
        return "none" if self.kind == "none" else f"{self.kind}:{self.value:g}"


def _jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        return im.convert("RGB")


# --------------------------------------------------------------------------- #
# training augmentation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AugmentConfig:
    resize_p: float = 0.3
    resize_scale: Tuple[float, float] = (0.5, 1.0)
    blur_p: float = 0.3
    blur_sigma: Tuple[float, float] = (0.1, 2.0)
    jpeg_p: float = 0.5
    jpeg_quality: Tuple[int, int] = (50, 100)
    flip_p: float = 0.5
    jitter: int = 16        # extra pixels around the crop used to randomise grid alignment

    @classmethod
    def without_degradations(cls, flip_p: float = 0.5) -> "AugmentConfig":
        return cls(resize_p=0.0, blur_p=0.0, jpeg_p=0.0, flip_p=flip_p)


class TrainAugment:
    """Random-crop + (resize, blur, JPEG, flip) augmentation returning a PIL crop.

    Order: optional down-scale -> random (crop+jitter) region -> blur -> JPEG
    -> random inner crop (misaligns the 8x8 grids) -> flip.

    ``rng`` may be a ``random.Random`` or the ``random`` module (the default);
    PyTorch seeds the latter independently in every DataLoader worker.
    """

    def __init__(self, crop_size: int, config: Optional[AugmentConfig] = None):
        self.crop_size = int(crop_size)
        self.cfg = config or AugmentConfig()

    def __call__(self, img: Image.Image, rng: Any = random) -> Image.Image:
        c, cfg = self.crop_size, self.cfg
        img = img.convert("RGB")
        if min(img.size) < c:
            raise ValueError(
                f"image {img.size} is smaller than crop_size={c}; filter it out "
                "(training never up-scales images)"
            )

        # 1) random down-scale (never below the crop size)
        if rng.random() < cfg.resize_p:
            w, h = img.size
            s = max(rng.uniform(*cfg.resize_scale), c / float(min(w, h)))
            if s < 1.0:
                nw, nh = max(c, round(w * s)), max(c, round(h * s))
                img = img.resize((nw, nh), rng.choice(_RESAMPLE_CHOICES))

        # 2) outer random region of crop+jitter (jitter shrinks for small images)
        w, h = img.size
        jit = max(0, min(cfg.jitter, min(w, h) - c))
        region = c + jit
        x0 = rng.randint(0, w - region)
        y0 = rng.randint(0, h - region)
        img = img.crop((x0, y0, x0 + region, y0 + region))

        # 3) degradations on the region
        if rng.random() < cfg.blur_p:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(*cfg.blur_sigma)))
        if rng.random() < cfg.jpeg_p:
            img = _jpeg_roundtrip(img, rng.randint(*cfg.jpeg_quality))

        # 4) inner crop at a random offset
        ox = rng.randint(0, jit)
        oy = rng.randint(0, jit)
        img = img.crop((ox, oy, ox + c, oy + c))

        # 5) flip
        if rng.random() < cfg.flip_p:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return img


CLASS_DIRS = {"real": 0, "ai": 1}      # label 1 = AI-generated


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    group: str      # first sub-folder under the class directory ("_root" if none)


def collect_samples(
    root: str | Path,
    max_per_class: Optional[int] = None,
    seed: int = 0,
    allow_missing_class: bool = False,
) -> List[Sample]:
    root = Path(root)
    samples: List[Sample] = []
    for name, label in CLASS_DIRS.items():
        class_dir = root / name
        if not class_dir.is_dir() and allow_missing_class:
            continue                      # e.g. a real-only dataset has no ai/ folder
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Expected folder '{name}/' inside {root} (found: "
                f"{[p.name for p in root.iterdir()] if root.is_dir() else 'no such directory'})"
            )
        files = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not files:
            raise RuntimeError(f"No supported images under {class_dir}")
        if max_per_class is not None and len(files) > max_per_class:
            files = sorted(random.Random(seed + label).sample(files, max_per_class))
        for f in files:
            rel = f.relative_to(class_dir)
            group = rel.parts[0] if len(rel.parts) > 1 else "_root"
            samples.append(Sample(f, label, group))
    if not samples:
        raise RuntimeError(f"No real/ or ai/ image folders found in {root}")
    return samples


def collect_from_folders(
    real_dirs: Sequence[str | Path],
    ai_dirs: Sequence[str | Path],
    subdirs_are_groups: bool = False,
    max_per_class: Optional[int] = None,
    seed: int = 0,
) -> List[Sample]:
    """Build samples straight from ANY folders (searched recursively, symlinks followed).

    No real/ + ai/ layout needed.  Group name = the folder's own name, or (with
    subdirs_are_groups) the first sub-folder below it, e.g. one group per generator.
    """
    samples: List[Sample] = []
    for label, dirs in ((0, real_dirs), (1, ai_dirs)):
        items: List[Sample] = []
        for d in map(Path, dirs):
            if not d.is_dir():
                raise FileNotFoundError(f"Not a folder: {d}")
            found = []
            for dp, _, names in os.walk(d, followlinks=True):
                found += [Path(dp) / n for n in names if Path(n).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
            if not found:
                raise RuntimeError(f"No supported images under {d}")
            for f in sorted(found):
                rel = f.relative_to(d)
                group = rel.parts[0] if (subdirs_are_groups and len(rel.parts) > 1) else (d.name or "_root")
                items.append(Sample(f, label, group))
        if max_per_class is not None and len(items) > max_per_class:
            items = random.Random(seed + label).sample(items, max_per_class)
        samples += sorted(items, key=lambda x: str(x.path))
    if not samples:
        raise RuntimeError("No images given: pass real and/or AI folders")
    return samples


def filter_small(samples: Sequence[Sample], min_side: int) -> List[Sample]:
    """Drop images smaller than the crop (never up-scale for training/validation)."""
    kept, dropped, unreadable = [], 0, 0
    for s in samples:
        try:
            w, h = image_size(s.path)
        except Exception:
            unreadable += 1
            continue
        if min(w, h) >= min_side:
            kept.append(s)
        else:
            dropped += 1
    if dropped or unreadable:
        print(f"[DATA] dropped {dropped} image(s) smaller than {min_side}px "
              f"and {unreadable} unreadable image(s)")
    if not kept:
        raise RuntimeError("No usable images left after size filtering.")
    return kept


def gray_to_tensor(img) -> torch.Tensor:
    """PIL crop -> float32 tensor [1, H, W] in [0, 1] (gray, ITU-R 601)."""
    arr = to_gray_array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


class RealFakeDataset(Dataset):
    """train=True  -> random crop + augmentation;  train=False -> deterministic centre crop."""

    def __init__(
        self,
        root: str | Path,
        config: DCTConfig,
        train: bool,
        augment: Optional[AugmentConfig] = None,
        max_per_class: Optional[int] = None,
        seed: int = 0,
        skip_small: bool = True,
    ):
        self.config = config
        self.train = train
        samples = collect_samples(root, max_per_class, seed)
        if skip_small or train:
            samples = filter_small(samples, config.crop_size)
        self.samples = samples
        self.augment = TrainAugment(config.crop_size, augment) if train else None
        self.labels = np.array([s.label for s in samples], dtype=np.int64)
        self.groups = [s.group for s in samples]
        self._warned = False

    def __len__(self) -> int:
        return len(self.samples)

    def class_counts(self) -> Dict[int, int]:
        return {0: int((self.labels == 0).sum()), 1: int((self.labels == 1).sum())}

    def _load(self, idx: int):
        s = self.samples[idx]
        img = load_rgb(s.path)
        if self.train:
            crop = self.augment(img)                         # uses `random` (seeded per worker)
        else:
            crop, _ = prepare_eval_image(img, self.config.crop_size)
        return gray_to_tensor(crop), torch.tensor(float(s.label)), idx

    def __getitem__(self, idx: int):
        n = len(self.samples)
        for attempt in range(10):                            # skip unreadable files, loudly
            j = (idx + attempt) % n
            try:
                return self._load(j)
            except Exception as exc:
                if not self._warned:
                    warnings.warn(f"could not read {self.samples[j].path}: {exc}")
                    self._warned = True
        raise RuntimeError("10 consecutive unreadable images; check the dataset.")

    def sampling_weights(self, balance_groups: bool = False) -> torch.Tensor:
        """Per-sample weights giving each CLASS total weight 0.5
        (and, if balance_groups, each generator/group equal weight within its class)."""
        w = np.zeros(len(self.samples), dtype=np.float64)
        for label in (0, 1):
            idx = np.flatnonzero(self.labels == label)
            if len(idx) == 0:
                continue
            if balance_groups:
                groups = sorted({self.groups[i] for i in idx})
                for g in groups:
                    gi = [i for i in idx if self.groups[i] == g]
                    w[gi] = 0.5 / len(groups) / len(gi)
            else:
                w[idx] = 0.5 / len(idx)
        return torch.from_numpy(w)


class PathDataset(Dataset):
    """Inference dataset over explicit paths; failures are returned, not raised."""

    def __init__(self, paths: Sequence[Path], crop_size: int, degradation: Optional[Degradation] = None):
        self.paths = list(paths)
        self.crop_size = crop_size
        self.degradation = degradation or Degradation()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        try:
            img = load_rgb(self.paths[i])
            img = self.degradation.apply(img)
            crop, resized_up = prepare_eval_image(img, self.crop_size)
            return {"index": i, "x": gray_to_tensor(crop), "resized_up": resized_up, "error": None}
        except Exception as exc:
            return {"index": i, "x": None, "resized_up": False, "error": f"{type(exc).__name__}: {exc}"}


def path_collate(items):
    ok = [it for it in items if it["x"] is not None]
    return {
        "index": [it["index"] for it in ok],
        "resized_up": [it["resized_up"] for it in ok],
        "x": torch.stack([it["x"] for it in ok]) if ok else None,
        "bad": [(it["index"], it["error"]) for it in items if it["x"] is None],
    }
