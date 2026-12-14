#!/usr/bin/env python3
"""DCT-branch inference on your own image(s). Optionally export the 512-d tokens for fusion."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from dct_model import load_dct_model, resolve_device
from dct_preprocessing import Degradation, discover_images
from dct_utils import predict_paths


def build_parser():
    p = argparse.ArgumentParser(description="DCT branch inference.")
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=None,
                   help="override the checkpoint's validation-chosen threshold on P(AI)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--degrade", default="none", help="none | jpeg:Q | blur:SIGMA | resize:SCALE | short:PIXELS")
    p.add_argument("--save-tokens", action="store_true", help="also write dct_tokens.npz (for the fusion layer)")
    p.add_argument("--output-dir", default="outputs/dct_infer")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    paths = discover_images(args.input, recursive=args.recursive)
    device = resolve_device(args.device)
    model, meta = load_dct_model(args.checkpoint, device)
    threshold = args.threshold if args.threshold is not None else meta["threshold"]
    print(f"[INFO] {len(paths)} image(s) | threshold on P(AI) = {threshold:.4f} "
          f"({'CLI override' if args.threshold is not None else 'from checkpoint'})")

    preds, tokens, errors = predict_paths(
        model, device, meta["config"], paths, threshold, Degradation.parse(args.degrade),
        args.batch_size, args.num_workers, return_tokens=args.save_tokens)

    print("\n" + "=" * 88 + "\nDCT BRANCH - INFERENCE\n" + "=" * 88)
    for r in preds:
        note = "  [WARN: image smaller than crop, up-scaled]" if r["resized_up"] else ""
        print(f"{Path(r['image']).name} | P(AI)={r['probability_ai']:.4f} | thr={r['threshold']:.4f} | "
              f"{r['prediction']} | margin={r['margin']:+.4f}{note}")
    for path, msg in errors:
        print(f"[ERROR] {path}: {msg}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if preds:
        with (out / "dct_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(preds[0].keys()))
            w.writeheader()
            w.writerows(preds)
    if errors:
        (out / "dct_errors.json").write_text(json.dumps(errors, indent=2))
    if args.save_tokens and tokens is not None:
        np.savez(out / "dct_tokens.npz", names=np.array([p["image"] for p in preds]), tokens=tokens)
        print(f"[SAVED] {out / 'dct_tokens.npz'}  tokens shape {tokens.shape}")
    print("=" * 88 + f"\n[SAVED] results in {out}  ({len(preds)} ok, {len(errors)} failed)")
    return 1 if (errors and not preds) else 0


if __name__ == "__main__":
    sys.exit(main())
