"""Run:  python -m unittest test_dct -v      (from the DCT/ folder)

Torch-free tests (imaging, metrics) always run.  Torch tests are skipped only if
torch is not installed.  SciPy / scikit-learn comparisons are skipped if absent.
"""
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dct_config import DCTConfig
from dct_preprocessing import (
    AugmentConfig, Degradation, TrainAugment, discover_images, prepare_eval_image, to_gray_array,
)
import dct_utils as metrics

try:
    import torch
    HAS_TORCH = True
except ImportError:                                   # pragma: no cover
    HAS_TORCH = False

try:
    from scipy.fft import dctn
    HAS_SCIPY = True
except ImportError:                                   # pragma: no cover
    HAS_SCIPY = False


def load_script(name):
    """Load ROOT/<name>.py by path (avoids clashes with same-named installed packages)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"dct_script_{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noise_image(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


# =========================================================================== #
# torch-free
# =========================================================================== #
class ConfigTests(unittest.TestCase):
    def test_roundtrip(self):
        cfg = DCTConfig(crop_size=128, norm="batch")
        self.assertEqual(DCTConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))), cfg)

    def test_validation(self):
        with self.assertRaises(ValueError):
            DCTConfig(crop_size=250)
        with self.assertRaises(ValueError):
            DCTConfig(quartile_fraction=0.9)
        with self.assertRaises(ValueError):
            DCTConfig(norm="layer")

    def test_counts(self):
        cfg = DCTConfig()
        self.assertEqual((cfg.num_blocks, cfg.num_selected), (1024, 256))


class ImagingTests(unittest.TestCase):
    def test_center_crop_native(self):
        img = noise_image(300, 280)
        crop, up = prepare_eval_image(img, 256)
        self.assertEqual(crop.size, (256, 256))
        self.assertFalse(up)
        # exact pixels of the centre, no resampling
        ref = np.asarray(img)[12:268, 22:278]
        np.testing.assert_array_equal(np.asarray(crop), ref)

    def test_small_image_flagged(self):
        crop, up = prepare_eval_image(noise_image(100, 150), 256)
        self.assertEqual(crop.size, (256, 256))
        self.assertTrue(up)

    def test_exact_size(self):
        crop, up = prepare_eval_image(noise_image(256, 256), 256)
        self.assertFalse(up)

    def test_gray_matches_pil_luma(self):
        img = noise_image(32, 32)
        np.testing.assert_array_equal(to_gray_array(img), np.asarray(img.convert("L")))

    def test_modes_supported(self):
        for mode in ("L", "RGBA", "P"):
            img = Image.new(mode, (64, 64))
            self.assertEqual(to_gray_array(img).shape, (64, 64))

    def test_degradation_parse_and_apply(self):
        img = noise_image(128, 128)
        self.assertEqual(Degradation.parse("none").kind, "none")
        self.assertEqual(Degradation.parse("jpeg:70").value, 70)
        self.assertEqual(Degradation.parse("resize:0.5").apply(img).size, (64, 64))
        self.assertGreater(np.abs(np.asarray(Degradation.parse("jpeg:30").apply(img)).astype(int)
                                  - np.asarray(img).astype(int)).mean(), 1.0)
        blurred = np.asarray(Degradation.parse("blur:2").apply(img)).astype(float)
        self.assertLess(blurred.std(), np.asarray(img).astype(float).std())
        wide = noise_image(400, 300)
        self.assertEqual(Degradation.parse("short:200").apply(wide).size, (267, 200))
        self.assertEqual(Degradation.parse("short:200").apply(noise_image(100, 150)).size, (200, 300))
        self.assertEqual(str(Degradation.parse("short:200")), "short:200")
        for bad in ("jpeg:0", "jpeg:101", "blur:0", "resize:1.5", "foo:1", "jpeg", "short:4"):
            with self.assertRaises(ValueError):
                Degradation.parse(bad)

    def test_train_augment_shapes_and_determinism(self):
        aug = TrainAugment(64, AugmentConfig(jitter=16))
        for size in [(64, 64), (70, 90), (200, 150), (64, 300)]:
            img = noise_image(*size, seed=1)
            for s in range(15):
                out = aug(img, random.Random(s))
                self.assertEqual(out.size, (64, 64), size)
        a = aug(noise_image(150, 150), random.Random(5))
        b = aug(noise_image(150, 150), random.Random(5))
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_train_augment_rejects_small(self):
        with self.assertRaises(ValueError):
            TrainAugment(64)(noise_image(63, 100))

    def test_no_degradation_is_pure_crop(self):
        """With degradations off the output must be an exact (possibly flipped) native crop."""
        aug = TrainAugment(32, AugmentConfig.without_degradations(flip_p=0.0))
        img = noise_image(80, 80, seed=3)
        full = np.asarray(img)
        for s in range(10):
            out = np.asarray(aug(img, random.Random(s)))
            found = any(np.array_equal(out, full[y:y + 32, x:x + 32])
                        for y in range(49) for x in range(49))
            self.assertTrue(found)

    def test_grid_offsets_cover_all_residues(self):
        """Absolute crop offsets must hit every residue mod 8 (breaks JPEG-grid alignment)."""
        img = noise_image(200, 200, seed=7)                    # aperiodic -> unique crop location
        aug = TrainAugment(64, AugmentConfig.without_degradations(flip_p=0.0))
        base = np.asarray(img).astype(np.int64)
        xs_seen, ys_seen = set(), set()
        for s in range(300):
            out = np.asarray(aug(img, random.Random(s))).astype(np.int64)
            hit = [(y, x) for y in range(137) for x in range(137)
                   if np.array_equal(base[y, x], out[0, 0]) and np.array_equal(base[y:y + 64, x:x + 64], out)]
            self.assertEqual(len(hit), 1)
            ys_seen.add(hit[0][0] % 8)
            xs_seen.add(hit[0][1] % 8)
        self.assertEqual(xs_seen, set(range(8)))
        self.assertEqual(ys_seen, set(range(8)))

    def test_discover(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sub").mkdir()
            noise_image(8, 8).save(d / "a.png")
            noise_image(8, 8).save(d / "sub" / "b.jpg")
            (d / "c.txt").write_text("x")
            self.assertEqual(len(discover_images(d)), 1)
            self.assertEqual(len(discover_images(d, recursive=True)), 2)
            with self.assertRaises(FileNotFoundError):
                discover_images(d / "nope")


class MetricTests(unittest.TestCase):
    def test_auc_basic(self):
        self.assertEqual(metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(metrics.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(metrics.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertTrue(np.isnan(metrics.roc_auc([1, 1], [0.2, 0.3])))

    def test_against_sklearn(self):
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = rng.integers(0, 2, 200)
            s = np.round(rng.random(200) + 0.4 * y, 2)          # rounding creates ties
            self.assertAlmostEqual(metrics.roc_auc(y, s), roc_auc_score(y, s), places=10)
            self.assertAlmostEqual(metrics.average_precision(y, s), average_precision_score(y, s), places=2)

    def test_report(self):
        r = metrics.classification_report([0, 0, 1, 1], [0.2, 0.6, 0.4, 0.9], 0.5)
        self.assertEqual((r["tp"], r["tn"], r["fp"], r["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(r["accuracy"], 0.5)

    def test_youden(self):
        y = [0, 0, 0, 1, 1, 1]
        p = [0.05, 0.1, 0.2, 0.7, 0.8, 0.9]
        t = metrics.best_threshold_youden(y, p)
        self.assertTrue(0.2 < t <= 0.7)
        self.assertEqual(metrics.classification_report(y, p, t)["accuracy"], 1.0)
        self.assertEqual(metrics.best_threshold_youden([1, 1], [0.3, 0.4]), 0.5)

    def test_roc_curve_and_per_class_vs_sklearn(self):
        try:
            from sklearn.metrics import precision_recall_fscore_support, roc_curve as sk_roc, roc_auc_score
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 400)
        s = np.round(rng.random(400) * 0.6 + 0.35 * y, 2)             # rounding -> ties
        fpr, tpr, thr = metrics.roc_curve(y, s)
        area = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
        self.assertAlmostEqual(area, roc_auc_score(y, s), places=10)
        self.assertAlmostEqual(area, metrics.roc_auc(y, s), places=10)
        sf, st, _ = sk_roc(y, s)
        self.assertAlmostEqual(float(np.sum((sf[1:] - sf[:-1]) * (st[1:] + st[:-1]) / 2)), area, places=10)
        self.assertEqual((fpr[0], tpr[0], fpr[-1], tpr[-1]), (0.0, 0.0, 1.0, 1.0))
        rep = metrics.classification_report(y, s, 0.5)
        pc = metrics.per_class_metrics(rep)
        p, r, f, sup = precision_recall_fscore_support(y, (s >= 0.5).astype(int), labels=[0, 1], zero_division=0)
        for i, name in enumerate(("real", "ai")):
            self.assertAlmostEqual(pc[name]["precision"], p[i], places=10)
            self.assertAlmostEqual(pc[name]["recall"], r[i], places=10)
            self.assertAlmostEqual(pc[name]["f1"], f[i], places=10)
            self.assertEqual(pc[name]["support"], sup[i])
        self.assertAlmostEqual(pc["macro_avg"]["f1"], float(np.mean(f)), places=10)
        self.assertAlmostEqual(rep["precision"], p[1], places=10)
        self.assertAlmostEqual(rep["f1"], f[1], places=10)

    def test_roc_needs_both_classes(self):
        with self.assertRaises(ValueError):
            metrics.roc_curve([1, 1, 1], [0.1, 0.2, 0.3])

    def test_plots_are_written(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 200)
        s = np.clip(rng.normal(0.4 + 0.25 * y, 0.2), 0, 1)
        fpr, tpr, _ = metrics.roc_curve(y, s)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "roc.png", Path(d) / "cm.png"
            metrics.plot_roc(fpr, tpr, metrics.roc_auc(y, s), a, (0.3, 0.7), 0.45)
            rep = metrics.classification_report(y, s, 0.45)
            metrics.plot_confusion_matrix(rep["tn"], rep["fp"], rep["fn"], rep["tp"], b)
            self.assertGreater(a.stat().st_size, 5000)
            self.assertGreater(b.stat().st_size, 5000)


class DataPrepTests(unittest.TestCase):
    """prepare_data.py on a fake ArtiFact-style tree (torch-free)."""

    @staticmethod
    def make_tree(root):
        import csv
        spec = {"coco": [("real", 70)], "cycle_gan": [("real", 40), ("ai", 40)],
                "stable_diffusion": [("ai", 70)], "stylegan3": [("ai", 70)]}
        for folder, parts in spec.items():
            rows = []
            for cls, n in parts:
                for i in range(n):
                    rel = f"sub/{cls}{i}.jpg"
                    path = Path(root) / folder / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(path)
                    rows.append((os.path.basename(rel), rel, 0 if cls == "real" else 6, "c"))
            with open(Path(root) / folder / "metadata.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["filename", "image_path", "target", "category"])
                w.writerows(rows)

    @staticmethod
    def sources(out, split):
        found = {}
        for dp, _, files in os.walk(out / split):
            for f in files:
                found.setdefault(Path(dp).relative_to(out / split).as_posix(), set()).add(os.path.realpath(Path(dp) / f))
        return found

    def test_extra_only_grows_train(self):
        prep = load_script("prepare_data")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.make_tree(d / "src")
            common = ["--root", str(d / "src"), "--max-per-group", "30", "--holdout-folders", "stylegan3"]
            prep.main(common + ["--out", str(d / "a")])
            prep.main(common + ["--out", str(d / "b"), "--extra-train-per-group", "20"])
            for split in ("val", "test"):                              # identical sets
                self.assertEqual(self.sources(d / "a", split), self.sources(d / "b", split), split)
            ta, tb = self.sources(d / "a", "train"), self.sources(d / "b", "train")
            for key in ta:
                self.assertTrue(ta[key] <= tb[key], key)               # train only grows
            self.assertGreater(sum(map(len, tb.values())), sum(map(len, ta.values())))
            self.assertNotIn("ai/stylegan3", tb)                       # held-out generator: test only
            self.assertIn("ai/stylegan3", self.sources(d / "b", "test"))
            allsets = [set().union(*self.sources(d / "b", s).values()) for s in ("train", "val", "test")]
            self.assertFalse(allsets[0] & allsets[1] or allsets[0] & allsets[2] or allsets[1] & allsets[2])
            # labels come from the CSV: cycle_gan has both classes
            self.assertIn("real/cycle_gan", tb)
            self.assertIn("ai/cycle_gan", tb)

    def test_refuses_to_mix_with_old_output(self):
        prep = load_script("prepare_data")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.make_tree(d / "src")
            args = ["--root", str(d / "src"), "--max-per-group", "20", "--out", str(d / "o")]
            prep.main(args)
            with self.assertRaises(SystemExit):
                prep.main(args)
            prep.main(args + ["--overwrite"])                          # allowed, rebuilds cleanly
            n = sum(len(f) for _, _, f in os.walk(d / "o"))
            self.assertEqual(n, 20 * 5)    # 5 (class, folder) groups x 20 images, no leftovers from the first run

    def test_collect_samples_single_class(self):
        from dct_preprocessing import collect_samples
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "real" / "coco").mkdir(parents=True)
            noise_image(8, 8).save(d / "real" / "coco" / "a.png")
            with self.assertRaises(FileNotFoundError):
                collect_samples(d)                                     # default still demands both
            got = collect_samples(d, allow_missing_class=True)
            self.assertEqual([(s.label, s.group) for s in got], [(0, "coco")])
            with self.assertRaises(RuntimeError):
                collect_samples(d / "real" / "coco", allow_missing_class=True)

    def test_collect_from_folders(self):
        from dct_preprocessing import collect_from_folders
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub, n in (("realA", 5), ("realA/deep/er", 3), ("aiB/genX", 4), ("aiB/genY", 6)):
                (d / sub).mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    noise_image(8, 8, i).save(d / sub / f"{i}.png")
            (d / "aiB" / "notes.txt").write_text("x")
            link_target = d / "linked"
            os.symlink(d / "aiB", link_target)                              # symlinked folder is followed
            got = collect_from_folders([d / "realA"], [d / "aiB"])
            self.assertEqual({(s.label, s.group) for s in got}, {(0, "realA"), (1, "aiB")})
            self.assertEqual(sum(s.label == 0 for s in got), 8)             # recursive
            self.assertEqual(sum(s.label == 1 for s in got), 10)
            per = collect_from_folders([d / "realA"], [d / "aiB"], subdirs_are_groups=True)
            self.assertEqual({s.group for s in per if s.label == 1}, {"genX", "genY"})
            self.assertEqual(len(collect_from_folders([], [link_target])), 10)   # ai-only, via symlink
            lim = collect_from_folders([d / "realA"], [d / "aiB"], max_per_class=4, seed=1)
            self.assertEqual([sum(s.label == k for s in lim) for k in (0, 1)], [4, 4])
            self.assertEqual(lim, collect_from_folders([d / "realA"], [d / "aiB"], max_per_class=4, seed=1))
            with self.assertRaises(FileNotFoundError):
                collect_from_folders([d / "nope"], [])
            with self.assertRaises(RuntimeError):
                collect_from_folders([], [])


# =========================================================================== #
# torch
# =========================================================================== #
@unittest.skipUnless(HAS_TORCH, "torch not installed")
class DCTOpsTests(unittest.TestCase):
    def setUp(self):
        import dct_model
        self.ops = dct_model

    def test_matrix_orthonormal(self):
        for n in (4, 8, 16):
            d = self.ops.dct_matrix(n)
            torch.testing.assert_close(d @ d.T, torch.eye(n, dtype=torch.float64), atol=1e-12, rtol=0)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_matches_scipy_per_block(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (32, 48)).astype(np.float64) - 128
        x = torch.from_numpy(img).float()[None, None]
        coefs = self.ops.block_dct(self.ops.to_blocks(x, 8), self.ops.dct_matrix(8, torch.float32))
        n = 0
        for gy in range(4):
            for gx in range(6):
                ref = dctn(img[gy * 8:(gy + 1) * 8, gx * 8:(gx + 1) * 8], type=2, norm="ortho")
                np.testing.assert_allclose(coefs[0, n].numpy(), ref, rtol=1e-4, atol=1e-3)
                n += 1

    def test_block_layout(self):
        img = torch.arange(16 * 24, dtype=torch.float32).reshape(1, 1, 16, 24)
        blocks = self.ops.to_blocks(img, 8)
        self.assertEqual(tuple(blocks.shape), (1, 6, 8, 8))
        torch.testing.assert_close(blocks[0, 4], img[0, 0, 8:16, 8:16])       # gy=1, gx=1
        torch.testing.assert_close(blocks[0, 2], img[0, 0, 0:8, 16:24])       # gy=0, gx=2
        with self.assertRaises(ValueError):
            self.ops.to_blocks(torch.zeros(1, 1, 10, 16), 8)

    def test_parseval(self):
        """Orthonormal DCT preserves energy per block."""
        x = torch.randn(2, 1, 16, 16)
        b = self.ops.to_blocks(x, 8)
        c = self.ops.block_dct(b, self.ops.dct_matrix(8, torch.float32))
        torch.testing.assert_close((b ** 2).sum((-1, -2)), (c ** 2).sum((-1, -2)), rtol=1e-4, atol=1e-4)

    def test_richness(self):
        w = self.ops.frequency_weights(8)
        self.assertEqual(float(w[0, 0]), 0.0)
        self.assertAlmostEqual(float(w[7, 7]), 1.0)
        d = self.ops.dct_matrix(8, torch.float32)
        flat = torch.full((1, 1, 8, 8), 50.0)
        smooth = torch.linspace(0, 20, 8).repeat(8, 1)[None, None]
        checker = ((torch.arange(8)[:, None] + torch.arange(8)[None]) % 2 * 2 - 1).float()[None, None] * 20
        sc = [float(self.ops.richness_scores(self.ops.block_dct(b, d), w)) for b in (flat, smooth, checker)]
        self.assertAlmostEqual(sc[0], 0.0, places=3)           # DC ignored
        self.assertLess(sc[0], sc[1])
        self.assertLess(sc[1], sc[2])

    def test_selection(self):
        torch.manual_seed(0)
        coefs = torch.randn(3, 64, 8, 8)
        scores = torch.rand(3, 64)
        low, high = self.ops.select_extreme_blocks(coefs, scores, 16)
        self.assertEqual(tuple(low.shape), (3, 16, 8, 8))
        for b in range(3):
            order = scores[b].argsort()
            torch.testing.assert_close(low[b], coefs[b, order[:16]])
            torch.testing.assert_close(high[b], coefs[b, order[-16:]])
        with self.assertRaises(ValueError):
            self.ops.select_extreme_blocks(coefs, scores, 40)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class ModelTests(unittest.TestCase):
    def setUp(self):
        from dct_model import DCTBranch, DCTClassifier
        torch.manual_seed(0)
        self.cfg = DCTConfig(crop_size=64)
        self.Branch, self.Classifier = DCTBranch, DCTClassifier

    def test_shapes_and_finite(self):
        m = self.Branch(self.cfg).eval()
        tok = m(torch.rand(3, 1, 64, 64))
        self.assertEqual(tuple(tok.shape), (3, 512))
        self.assertTrue(torch.isfinite(tok).all())
        clf = self.Classifier(self.cfg).eval()
        self.assertEqual(tuple(clf(torch.rand(3, 1, 64, 64)).shape), (3,))
        self.assertEqual(tuple(clf(torch.rand(1, 1, 64, 64)).shape), (1,))

    def test_default_256(self):
        tok = self.Branch().eval()(torch.rand(2, 1, 256, 256))
        self.assertEqual(tuple(tok.shape), (2, 512))

    def test_degenerate_inputs_finite(self):
        m = self.Branch(self.cfg).eval()
        for x in (torch.zeros(2, 1, 64, 64), torch.ones(2, 1, 64, 64), torch.full((2, 1, 64, 64), 0.5)):
            self.assertTrue(torch.isfinite(m(x)).all())

    def test_batch_invariance_eval(self):
        m = self.Branch(self.cfg).eval()
        x = torch.rand(5, 1, 64, 64)
        with torch.no_grad():
            full = m(x)
            single = torch.cat([m(x[i:i + 1]) for i in range(5)])
        torch.testing.assert_close(full, single, rtol=1e-4, atol=1e-4)

    def test_deterministic(self):
        m = self.Branch(self.cfg).eval()
        x = torch.rand(2, 1, 64, 64)
        torch.testing.assert_close(m(x), m(x))

    def test_brightness_shift_invariance(self):
        """A constant added to a block only changes its DC term, which is dropped."""
        m = self.Branch(self.cfg).eval()
        x = torch.rand(2, 1, 64, 64) * 0.6 + 0.1
        torch.testing.assert_close(m(x), m(x + 0.2), rtol=1e-3, atol=1e-3)

    def test_sensitive_to_high_freq_content(self):
        m = self.Branch(self.cfg).eval()
        base = torch.rand(1, 1, 64, 64) * 0.2 + 0.4
        checker = ((torch.arange(64)[:, None] + torch.arange(64)[None]) % 2).float()[None, None]
        self.assertGreater(float((m(base) - m(base + 0.05 * checker)).abs().max()), 1e-3)

    def test_gradients_reach_every_parameter(self):
        clf = self.Classifier(self.cfg).train()
        loss = clf(torch.rand(4, 1, 64, 64)).sum()
        loss.backward()
        missing = [n for n, p in clf.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        self.assertEqual(missing, [])

    def test_batchnorm_variant(self):
        cfg = DCTConfig(crop_size=64, norm="batch")
        m = self.Branch(cfg).train()
        self.assertEqual(tuple(m(torch.rand(2, 1, 64, 64)).shape), (2, 512))

    def test_constants_not_in_state_dict(self):
        keys = self.Branch(self.cfg).state_dict().keys()
        self.assertFalse(any("dct_mat" in k or "freq_weights" in k for k in keys))

    def test_checkpoint_roundtrip(self):
        from dct_model import load_dct_model, save_checkpoint
        clf = self.Classifier(self.cfg).eval()
        x = torch.rand(2, 1, 64, 64)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            save_checkpoint(path, clf, epoch=3, metrics={"val_auc": np.float32(0.9)}, threshold=0.42,
                            train_args={"lr": 1e-3, "dir": Path("x")})
            loaded, meta = load_dct_model(path, torch.device("cpu"))
        self.assertEqual(meta["epoch"], 3)
        self.assertAlmostEqual(meta["threshold"], 0.42)
        self.assertEqual(meta["config"], self.cfg)
        with torch.no_grad():
            torch.testing.assert_close(clf(x), loaded(x))
        self.assertFalse(any(p.requires_grad for p in loaded.parameters()))


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class EndToEndTests(unittest.TestCase):
    """Synthetic problem: 'AI' images carry a faint pixel-level checkerboard (a stand-in for
    up-sampling artifacts) on top of the same smooth+noise content as 'real' images."""

    @staticmethod
    def make_split(root, n, seed):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:96, 0:96]
        checker = ((yy + xx) % 2 * 2 - 1).astype(np.float64)
        for cls in ("real", "ai/genA", "ai/genB"):
            (Path(root) / cls).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            for cls, amp in (("real", 0.0), ("ai/genA", 6.0), ("ai/genB", 4.0)):
                if cls != "real" and i >= n // 2:
                    continue
                base = 110 + 40 * np.sin(yy / (8 + rng.random() * 8)) + rng.normal(0, 3, (96, 96))
                arr = np.clip(base + amp * checker, 0, 255).astype(np.uint8)
                Image.fromarray(arr).convert("RGB").save(Path(root) / cls / f"{i}.png")

    def test_train_eval_infer(self):
        train_script = load_script("train")
        eval_script = load_script("evaluate")
        infer_script = load_script("infer")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.make_split(d / "train", 32, 0)
            self.make_split(d / "val", 16, 1)
            self.make_split(d / "test", 16, 2)
            out = d / "run"
            auc = train_script.main([
                "--train-dir", str(d / "train"), "--val-dir", str(d / "val"), "--output-dir", str(out),
                "--epochs", "12", "--batch-size", "8", "--num-workers", "0", "--crop-size", "64",
                "--device", "cpu", "--no-degradations", "--lr", "1e-3", "--warmup-epochs", "0.5",
                "--balance-groups",
            ])
            self.assertTrue((out / "best.pt").is_file())
            self.assertGreater(auc, 0.9, "synthetic checkerboard task should be trivially separable")

            eval_script.main(["--data-dir", str(d / "test"), "--checkpoint", str(out / "best.pt"),
                              "--device", "cpu", "--output-dir", str(d / "ev")])
            summary = json.loads(next((d / "ev").glob("summary_none.json")).read_text())
            self.assertGreater(summary["roc_auc"], 0.9)
            self.assertIn("ai/genA", summary["per_group"])
            self.assertIn("per_class", summary)
            for name in ("roc_curve_none.png", "confusion_matrix_none.png"):
                self.assertGreater((d / "ev" / name).stat().st_size, 5000, name)

            rc = infer_script.main(["--input", str(d / "test" / "real"), "--checkpoint", str(out / "best.pt"),
                                    "--device", "cpu", "--save-tokens", "--output-dir", str(d / "inf")])
            self.assertEqual(rc, 0)
            tokens = np.load(d / "inf" / "dct_tokens.npz")["tokens"]
            self.assertEqual(tokens.shape[1], 512)

            # fine-tune: weights come from best.pt, architecture from the checkpoint, fresh run in a new folder
            ft = d / "finetune"
            ft_auc = train_script.main([
                "--train-dir", str(d / "train"), "--val-dir", str(d / "val"), "--output-dir", str(ft),
                "--epochs", "1", "--batch-size", "8", "--num-workers", "0", "--device", "cpu",
                "--no-degradations", "--lr", "1e-4", "--init-checkpoint", str(out / "best.pt"),
            ])
            self.assertTrue((ft / "best.pt").is_file())
            self.assertGreater(ft_auc, 0.8, "fine-tuning from a good checkpoint must not start from scratch")
            with self.assertRaises(SystemExit):                       # --resume and --init-checkpoint are exclusive
                train_script.main(["--train-dir", str(d / "train"), "--val-dir", str(d / "val"),
                                   "--output-dir", str(ft), "--resume", "--init-checkpoint", str(out / "best.pt")])

            # resume continues instead of crashing
            train_script.main([
                "--train-dir", str(d / "train"), "--val-dir", str(d / "val"), "--output-dir", str(out),
                "--epochs", "13", "--batch-size", "8", "--num-workers", "0", "--crop-size", "64",
                "--device", "cpu", "--no-degradations", "--resume",
            ])


if __name__ == "__main__":
    unittest.main(verbosity=2)
