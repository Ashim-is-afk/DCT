#!/usr/bin/env python3
"""Train the Branch-3 DCT module (token extractor + auxiliary real/AI head).

Data layout (both --train-dir and --val-dir):
    <dir>/real/...            label 0
    <dir>/ai/<generator>/...  label 1

Keep validation images disjoint from training AND from the final test set.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from dct_config import DCTConfig
from dct_model import DCTClassifier, resolve_device, save_checkpoint
from dct_preprocessing import AugmentConfig, RealFakeDataset
from dct_utils import average_precision, best_threshold_youden, classification_report, roc_auc


def build_parser():
    p = argparse.ArgumentParser(description="Train the DCT branch.")
    p.add_argument("--train-dir", required=True)
    p.add_argument("--val-dir", required=True)
    p.add_argument("--output-dir", default="outputs/dct_run")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32, help="lower to 16 on <8GB GPUs")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--norm", choices=["group", "batch"], default="group")
    p.add_argument("--conv-channels", type=int, nargs=3, default=[32, 64, 64], metavar=("C1", "C2", "C3"),
                   help="CNN widths (each divisible by 8 with --norm group)")
    p.add_argument("--patch-feature-dim", type=int, default=128, help="per-patch embedding size")
    p.add_argument("--quartile-fraction", type=float, default=0.25,
                   help="fraction of blocks kept in EACH of the low/high groups (max 0.5 = all blocks)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--amp", action="store_true", help="fp16 autocast for the CNN (CUDA only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-per-class", type=int, default=None)
    p.add_argument("--max-val-per-class", type=int, default=None)
    p.add_argument("--no-balance", action="store_true", help="plain shuffling instead of class-balanced sampling")
    p.add_argument("--balance-groups", action="store_true",
                   help="also weight every generator folder equally within its class")
    p.add_argument("--no-degradations", action="store_true",
                   help="disable resize/blur/JPEG augmentation (random crop + flip stay on)")
    p.add_argument("--jpeg-p", type=float, default=0.5)
    p.add_argument("--blur-p", type=float, default=0.3)
    p.add_argument("--resize-p", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=0, help="early stop after N epochs w/o val-AUC gain (0 = off)")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run from <output-dir>/train_state.pt")
    p.add_argument("--init-checkpoint", default=None,
                   help="FINE-TUNE: start from the weights of this checkpoint (e.g. best.pt) with a fresh optimizer. "
                        "Architecture and crop size are taken from the checkpoint. Use a lower --lr (e.g. 1e-4).")
    return p


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_loader(model, loader, device, amp):
    model.eval()
    ys, ps = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys).astype(np.int64), np.concatenate(ps)


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def main(argv=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp = bool(args.amp and device.type == "cuda")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    init_state = None
    if args.init_checkpoint:
        if args.resume:
            raise SystemExit("[ERROR] use either --resume (same run) or --init-checkpoint (fine-tune), not both")
        ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        cfg = DCTConfig.from_dict(ckpt["config"])          # architecture + crop size must match the weights
        init_state = ckpt["model_state"]
        print(f"[FINE-TUNE] weights from {args.init_checkpoint} (epoch {ckpt.get('epoch')}, "
              f"val AUC {ckpt.get('metrics', {}).get('val_auc')}); architecture/crop={cfg.crop_size} taken from it, "
              f"--crop-size/--conv-channels/--patch-feature-dim/--quartile-fraction/--norm are ignored")
    else:
        cfg = DCTConfig(crop_size=args.crop_size, norm=args.norm, conv_channels=tuple(args.conv_channels),
                        patch_feature_dim=args.patch_feature_dim, quartile_fraction=args.quartile_fraction)
    if args.no_degradations:
        aug = AugmentConfig.without_degradations()
    else:
        aug = AugmentConfig(jpeg_p=args.jpeg_p, blur_p=args.blur_p, resize_p=args.resize_p)

    train_ds = RealFakeDataset(args.train_dir, cfg, train=True, augment=aug,
                               max_per_class=args.max_train_per_class, seed=args.seed)
    val_ds = RealFakeDataset(args.val_dir, cfg, train=False,
                             max_per_class=args.max_val_per_class, seed=args.seed)
    print(f"[DATA] train {train_ds.class_counts()}  val {val_ds.class_counts()}  (0=real, 1=ai)")

    g = torch.Generator()
    g.manual_seed(args.seed)
    if args.no_balance:
        sampler, shuffle = None, True
    else:
        weights = train_ds.sampling_weights(balance_groups=args.balance_groups)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
        shuffle = False
    pin = device.type == "cuda"
    loader_kw = dict(num_workers=args.num_workers, pin_memory=pin,
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=shuffle,
                              drop_last=len(train_ds) >= args.batch_size, generator=g, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    model = DCTClassifier(cfg).to(device)
    if init_state is not None:
        model.load_state_dict(init_state, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] {n_params / 1e6:.2f}M parameters | device={device} | amp={amp}")

    decay, no_decay = [], []
    for name, prm in model.named_parameters():
        (no_decay if prm.ndim <= 1 else decay).append(prm)      # no WD on norms / biases
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_scaler(amp)
    criterion = nn.BCEWithLogitsLoss()

    start_epoch, best_auc, stale = 0, -1.0, 0
    state_path = out / "train_state.pt"
    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"--resume given but {state_path} does not exist")
        # our own file (contains optimizer state) -> weights_only=False
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_auc, stale = state["epoch"] + 1, state["best_auc"], state["stale"]
        print(f"[RESUME] from epoch {start_epoch} (best val AUC so far {best_auc:.4f})")

    hist_path = out / "history.csv"
    hist_fields = ["epoch", "train_loss", "train_acc", "val_auc", "val_ap", "val_acc@0.5",
                   "val_threshold", "val_acc@thr", "lr", "seconds"]
    if not (args.resume and hist_path.is_file()):
        with hist_path.open("w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=hist_fields).writeheader()

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss; lower --lr or disable --amp")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            n = y.shape[0]
            loss_sum += float(loss.detach()) * n
            correct += int(((logits.detach() > 0).float() == y).sum())
            seen += n

        yv, pv = predict_loader(model, val_loader, device, amp)
        auc, ap = roc_auc(yv, pv), average_precision(yv, pv)
        thr = best_threshold_youden(yv, pv)
        acc05 = classification_report(yv, pv, 0.5)["accuracy"]
        accthr = classification_report(yv, pv, thr)["accuracy"]
        row = {
            "epoch": epoch + 1, "train_loss": loss_sum / max(1, seen), "train_acc": correct / max(1, seen),
            "val_auc": auc, "val_ap": ap, "val_acc@0.5": acc05, "val_threshold": thr,
            "val_acc@thr": accthr, "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0,
        }
        with hist_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=hist_fields).writerow(row)
        print(f"[EPOCH {epoch + 1:>3}/{args.epochs}] loss={row['train_loss']:.4f} "
              f"train_acc={row['train_acc']:.4f} | val AUC={auc:.4f} AP={ap:.4f} "
              f"acc@0.5={acc05:.4f} thr*={thr:.4f} acc@thr*={accthr:.4f} | {row['seconds']:.0f}s")

        metrics = {k: v for k, v in row.items() if k != "epoch"}
        save_checkpoint(out / "last.pt", model, epoch + 1, metrics, thr, vars(args))
        improved = (not math.isnan(auc)) and auc > best_auc
        if improved:
            best_auc, stale = auc, 0
            save_checkpoint(out / "best.pt", model, epoch + 1, metrics, thr, vars(args))
            print(f"           -> new best (val AUC {best_auc:.4f}) saved to best.pt")
        else:
            stale += 1

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_auc": best_auc, "stale": stale}, state_path)

        if args.patience and stale >= args.patience:
            print(f"[STOP] no val-AUC improvement for {args.patience} epochs")
            break

    (out / "run_config.json").write_text(json.dumps({"args": vars(args), "config": cfg.to_dict()}, indent=2))
    print(f"[DONE] best val AUC {best_auc:.4f}. Use {out / 'best.pt'} for inference / fusion.")
    return best_auc


if __name__ == "__main__":
    main()
