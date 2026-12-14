#!/usr/bin/env python3
"""Evaluate a trained DCT branch on ANY folders of images - no preparation step needed.

  python evaluate.py --checkpoint best.pt --real /path/to/real_images --ai /path/to/ai_images
  python evaluate.py --checkpoint best.pt --real /path/to/real_images            (real-only: reports specificity)
  python evaluate.py --checkpoint best.pt --data-dir data/test                   (real/ + ai/<generator> layout)

Reports overall metrics and PER-GENERATOR accuracy (the generalisation number that matters).
--degrade tests robustness / other image sizes (jpeg:Q | blur:SIGMA | resize:SCALE | short:PIXELS).
The threshold comes from the checkpoint (chosen on the validation set) unless overridden -
never tune it on the test set you report.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dct_model import load_dct_model, resolve_device
from dct_preprocessing import Degradation, collect_from_folders, collect_samples, filter_small
from dct_utils import (average_precision, classification_report, per_class_metrics, plot_confusion_matrix,
                       plot_roc, predict_paths, roc_auc, roc_curve)


def build_parser():
    p = argparse.ArgumentParser(description="Evaluate the DCT branch.")
    p.add_argument("--data-dir", default=None, help="folder containing real/ and ai/<generator>/ (as built by prepare_data.py)")
    p.add_argument("--real", nargs="+", default=[], help="folder(s) of REAL images, searched recursively")
    p.add_argument("--ai", nargs="+", default=[], help="folder(s) of AI-generated images, searched recursively")
    p.add_argument("--ai-subdirs-are-groups", action="store_true",
                   help="with --real/--ai: report every sub-folder separately (e.g. one per generator)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--degrade", default="none", help="none | jpeg:Q | blur:SIGMA | resize:SCALE | short:PIXELS")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--limit-per-class", type=int, default=None)
    p.add_argument("--skip-small", action="store_true",
                   help="drop images smaller than the crop instead of up-scaling them")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plots", action="store_true", help="skip the ROC-curve and confusion-matrix images")
    p.add_argument("--output-dir", default="outputs/dct_eval")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    model, meta = load_dct_model(args.checkpoint, device)
    cfg = meta["config"]
    threshold = args.threshold if args.threshold is not None else meta["threshold"]
    degradation = Degradation.parse(args.degrade)

    if args.data_dir and (args.real or args.ai):
        raise SystemExit("[ERROR] use either --data-dir OR --real/--ai, not both")
    if args.data_dir:
        samples = collect_samples(args.data_dir, args.limit_per_class, args.seed, allow_missing_class=True)
    elif args.real or args.ai:
        samples = collect_from_folders(args.real, args.ai, args.ai_subdirs_are_groups, args.limit_per_class, args.seed)
    else:
        raise SystemExit("[ERROR] give --data-dir, or --real and/or --ai folders")
    if args.skip_small:
        samples = filter_small(samples, cfg.crop_size)
    by_path = {str(s.path): s for s in samples}

    preds, _, errors = predict_paths(model, device, cfg, [s.path for s in samples], threshold,
                                     degradation, args.batch_size, args.num_workers)
    if errors:
        print(f"[WARN] {len(errors)} unreadable image(s) skipped, e.g. {errors[0]}")
    if not preds:
        raise SystemExit("[ERROR] no image could be processed")

    y = np.array([by_path[p["image"]].label for p in preds])
    prob = np.array([p["probability_ai"] for p in preds])
    groups = [by_path[p["image"]].group for p in preds]
    n_up = sum(p["resized_up"] for p in preds)

    if len(set(y.tolist())) == 1:                  # real-only or ai-only dataset
        only_real = int(y[0]) == 0
        hits = (prob < threshold) if only_real else (prob >= threshold)
        name = "Real" if only_real else "AI-generated"
        per_group = defaultdict(lambda: {"n": 0, "correct": 0})
        for h, g in zip(hits, groups):
            per_group[g]["n"] += 1
            per_group[g]["correct"] += int(h)
        print("\n" + "=" * 78)
        print(f"DCT BRANCH EVALUATION (single-class set: {name} only) | degradation={degradation} | threshold={threshold:.4f}")
        print("=" * 78)
        print(f"images: {len(preds)} | up-scaled small images: {n_up}")
        print(f"\n{'Specificity (real correctly called Real)' if only_real else 'Recall (AI correctly called AI)'}"
              f" = {hits.mean():.4f}   ({int(hits.sum())} of {len(hits)})")
        print(f"{'False-positive rate (real flagged as AI)' if only_real else 'Miss rate (AI called Real)'}"
              f" = {1 - hits.mean():.4f}")
        print(f"mean P(AI) = {prob.mean():.4f}   median P(AI) = {float(np.median(prob)):.4f}")
        print("\nAUC, precision, F1 and the ROC curve need BOTH classes, so they are not computed here.")
        print("-" * 78)
        print(f"{'group':<30}{'n':>8}{'accuracy':>10}")
        for g, d in sorted(per_group.items()):
            print(f"{g:<30}{d['n']:>8}{d['correct'] / d['n']:>10.4f}")
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        tag = str(degradation).replace(":", "_")
        (out / f"summary_{tag}.json").write_text(json.dumps({
            "single_class": name, "degradation": str(degradation), "threshold": threshold,
            "n_images": len(preds), "n_up_scaled": n_up, "accuracy": float(hits.mean()),
            "mean_probability_ai": float(prob.mean()), "per_group": dict(per_group)}, indent=2))
        with (out / f"predictions_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "true_label", "group", "probability_ai", "prediction", "resized_up"])
            for p, yi, g in zip(preds, y, groups):
                w.writerow([p["image"], "ai" if yi else "real", g, f"{p['probability_ai']:.6f}", p["prediction"], p["resized_up"]])
        print(f"\n[SAVED] {out}")
        return

    rep = classification_report(y, prob, threshold)
    pc = per_class_metrics(rep)
    auc, ap = roc_auc(y, prob), average_precision(y, prob)
    summary = {"degradation": str(degradation), "threshold": threshold, "n_images": len(preds),
               "n_up_scaled": n_up, "roc_auc": auc, "average_precision": ap, **rep, "per_class": pc}

    per_group = defaultdict(lambda: {"n": 0, "correct": 0})
    for yi, pi, g in zip(y, prob, groups):
        d = per_group[(int(yi), g)]
        d["n"] += 1
        d["correct"] += int((pi >= threshold) == bool(yi))

    print("\n" + "=" * 78)
    print(f"DCT BRANCH EVALUATION | degradation={degradation} | threshold={threshold:.4f}")
    print("=" * 78)
    print(f"images: {len(preds)}  (real {int((y == 0).sum())}, AI {int((y == 1).sum())})"
          f"  | up-scaled small images: {n_up}")
    print("\nOVERALL   (positive class = AI-generated)")
    print(f"  Accuracy          {rep['accuracy']:.4f}   <- biased if the classes are unbalanced")
    print(f"  Balanced accuracy {rep['balanced_accuracy']:.4f}")
    print(f"  Precision         {rep['precision']:.4f}")
    print(f"  Recall (TPR)      {rep['recall_ai']:.4f}")
    print(f"  Specificity (TNR) {rep['specificity_real']:.4f}")
    print(f"  F1 score          {rep['f1']:.4f}")
    print(f"  ROC-AUC           {auc:.4f}")
    print(f"  Average precision {ap:.4f}")
    print("\nCONFUSION MATRIX   (rows = actual, columns = predicted)")
    print(f"{'':<14}{'pred Real':>11}{'pred AI':>11}")
    print(f"{'actual Real':<14}{rep['tn']:>11}{rep['fp']:>11}")
    print(f"{'actual AI':<14}{rep['fn']:>11}{rep['tp']:>11}")
    print("\nPER-CLASS")
    print(f"{'class':<12}{'precision':>10}{'recall':>9}{'f1':>9}{'support':>9}")
    for name in ("real", "ai", "macro_avg"):
        r = pc[name]
        print(f"{name:<12}{r['precision']:>10.4f}{r['recall']:>9.4f}{r['f1']:>9.4f}{r['support']:>9}")
    print("-" * 78)
    print("PER-GROUP ACCURACY  (real = specificity per source, ai = recall per generator)")
    print(f"{'class':<6}{'group':<28}{'n':>7}{'accuracy':>10}")
    for (label, g), d in sorted(per_group.items()):
        print(f"{'ai' if label else 'real':<6}{g:<28}{d['n']:>7}{d['correct'] / d['n']:>10.4f}")
    if n_up:
        print(f"\n[NOTE] {n_up} image(s) were smaller than {cfg.crop_size}px and were up-scaled; "
              "their scores are not native-resolution measurements (use --skip-small to exclude).")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = str(degradation).replace(":", "_")
    (out / f"summary_{tag}.json").write_text(json.dumps(
        {**summary, "per_group": {f"{'ai' if k[0] else 'real'}/{k[1]}": v for k, v in per_group.items()}}, indent=2))
    if not args.no_plots:
        label = "original images" if degradation.kind == "none" else str(degradation)
        fpr, tpr, _ = roc_curve(y, prob)
        op = (rep["fp"] / max(1, rep["fp"] + rep["tn"]), rep["recall_ai"])
        plot_roc(fpr, tpr, auc, out / f"roc_curve_{tag}.png", op, threshold,
                 title=f"ROC curve - DCT branch ({label})")
        plot_confusion_matrix(rep["tn"], rep["fp"], rep["fn"], rep["tp"], out / f"confusion_matrix_{tag}.png",
                              title=f"Confusion matrix - DCT branch ({label})")
        print(f"[PLOTS] {out / f'roc_curve_{tag}.png'}  and  {out / f'confusion_matrix_{tag}.png'}")
    with (out / f"predictions_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "true_label", "group", "probability_ai", "prediction", "resized_up"])
        for p, yi, g in zip(preds, y, groups):
            w.writerow([p["image"], "ai" if yi else "real", g, f"{p['probability_ai']:.6f}", p["prediction"], p["resized_up"]])
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
