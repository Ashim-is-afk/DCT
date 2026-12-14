#!/usr/bin/env python3
"""Build disjoint train/val/test SYMLINK folders from the Kaggle ArtiFact dataset.

ArtiFact folders are NOT pure real/fake: every <folder>/metadata.csv has
    filename, image_path, target, category
where image_path is relative to <folder>, target == 0 means REAL and any other
value (a generator code, e.g. 6) means FAKE.  Labels therefore come from the CSVs.

Output (symlinks only, nothing copied):
    <out>/{train,val,test}/real/<folder>/...
    <out>/{train,val,test}/ai/<folder>/...      <- <folder> = generator folder, used as the group

Example (Kaggle):
  python prepare_data.py \
      --root /kaggle/input/datasets/awsaf49/artifact-dataset \
      --out /kaggle/working/data --max-per-group 1500 \
      --holdout-folders stylegan3,glide
"""
import argparse
import csv
import os
import random
import shutil
from collections import Counter
from pathlib import Path


def read_metadata(csv_path: Path):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        if "image_path" not in cols or "target" not in cols:
            raise RuntimeError(f"{csv_path}: need columns image_path,target; found {cols}")
        reals, fakes, codes = [], [], Counter()
        for row in reader:
            t = int(float(row["target"]))
            (reals if t == 0 else fakes).append(row["image_path"])
            codes[t] += 1
    return reals, fakes, codes


def link(src: Path, dst_dir: Path, n: int):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{n:07d}_{src.name}"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="artifact-dataset folder containing the generator folders")
    p.add_argument("--out", required=True)
    p.add_argument("--folders", default="", help="comma list; default = every folder with a metadata.csv")
    p.add_argument("--max-per-group", type=int, default=1500, help="cap per (class, folder)")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--holdout-folders", default="",
                   help="comma list: FAKE images of these folders go ONLY to test (unseen-generator test)")
    p.add_argument("--extra-train-per-group", type=int, default=0,
                   help="add this many MORE images per (class, folder) to the TRAIN split only. "
                        "val/test stay exactly the same as without this flag; held-out folders get none.")
    p.add_argument("--overwrite", action="store_true", help="delete --out first if it already has files")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if a.val_frac < 0 or a.test_frac < 0 or a.val_frac + a.test_frac >= 1:
        raise SystemExit("val-frac + test-frac must be < 1")

    root, out = Path(a.root), Path(a.out)
    if out.exists() and any(out.iterdir()):
        if not a.overwrite:
            raise SystemExit(f"[ERROR] {out} already has files. Re-run with --overwrite to rebuild it "
                             "(stale links from an older run would otherwise mix with the new ones).")
        shutil.rmtree(out)          # removes symlinks only, never the images they point to
    avail = sorted(d.name for d in root.iterdir() if (d / "metadata.csv").is_file())
    if not avail:
        raise SystemExit(f"no <folder>/metadata.csv found under {root}")
    wanted = [f.strip() for f in a.folders.split(",") if f.strip()] or avail
    holdout = {f.strip() for f in a.holdout_folders.split(",") if f.strip()}
    bad = (set(wanted) | holdout) - set(avail)
    if bad:
        raise SystemExit(f"unknown folder(s) {sorted(bad)}; available: {avail}")

    rng = random.Random(a.seed)
    counts, n, missing_total, found_total = {}, 0, 0, 0
    print(f"{'folder':<26}{'real':>9}{'fake':>9}   target codes")
    for folder in wanted:
        reals, fakes, codes = read_metadata(root / folder / "metadata.csv")
        print(f"{folder:<26}{len(reals):>9}{len(fakes):>9}   {dict(sorted(codes.items()))}")
        for cls, rel in (("real", reals), ("ai", fakes)):
            if not rel:
                continue
            rel = list(rel)
            rng.shuffle(rel)
            held_out = cls == "ai" and folder in holdout
            want = a.max_per_group + (0 if held_out else a.extra_train_per_group)
            picked, missing = [], 0
            for r in rel:                         # image_path is relative to <folder> (fallback: <root>)
                f = next((c for c in (root / folder / r, root / r) if c.is_file()), None)
                if f is None:
                    missing += 1
                    if missing >= 50 and not picked:      # clearly wrong path convention
                        break
                else:
                    picked.append(f)
                if len(picked) >= want:
                    break
            if not picked:
                raise SystemExit(f"[ERROR] {folder}/{cls}: none of the first {missing} image_path values exist "
                                 f"(example: {root / folder / rel[0]}). Paste this line to the developer.")
            missing_total += missing
            found_total += len(picked)
            base, extra = picked[:a.max_per_group], picked[a.max_per_group:]
            if held_out:
                parts = {"test": base}
            else:   # split sizes come from the first max_per_group images only -> val/test never change
                nv, nt = int(len(base) * a.val_frac), int(len(base) * a.test_frac)
                parts = {"val": base[:nv], "test": base[nv:nv + nt], "train": base[nv + nt:] + extra}
            for split, files in parts.items():
                for f in files:
                    link(f, out / split / cls / folder, n)
                    n += 1
                counts[(split, cls, folder)] = len(files)

    print(f"\n{'split':<7}{'class':<6}{'folder':<26}{'images':>8}")
    for (s, c, g), k in sorted(counts.items()):
        print(f"{s:<7}{c:<6}{g:<26}{k:>8}")
    tot = Counter()
    for (s, c, _), k in counts.items():
        tot[(s, c)] += k
    print("\ntotals:", {f"{s}/{c}": k for (s, c), k in sorted(tot.items())})
    if missing_total:
        print(f"[WARN] {missing_total} CSV rows pointed to files that do not exist (skipped)")
    print(f"[DONE] {n} symlinks under {out}")


if __name__ == "__main__":
    main()
