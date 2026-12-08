"""Train the curve network on synthetic plots plus real figures (vector ground truth).

Which real papers are used is part of the experiment and is written to the model card:
    --real-splits dev        real figures of the 15 development papers only (new + test stay unseen)
    --real-splits dev new    all non-test real figures (test stays unseen)
    --real-splits            (empty) synthetic only: no real figure seen at all

Usage (from Code/):
    python -m src.curve_model.train --name curvenet_dev --real-splits dev
    python -m src.curve_model.train --name curvenet_full --real-splits dev new

Writes models/<name>.pt and models/<name>.json (the model card: data, settings, loss curve).
"""
import argparse
import datetime
import glob
import io
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from src.common import paths
from src.curve_model.net import CurveNet, discriminative_loss

TRAIN_DIR = os.path.join(paths.DATA, "curve_train")
MODELS = os.path.join(paths.ROOT, "models")
CROP = 384


def sample_files(real_splits):
    synth = sorted(glob.glob(os.path.join(TRAIN_DIR, "synth", "*_inst.png")))
    real = [f for f in sorted(glob.glob(os.path.join(TRAIN_DIR, "real", "*_inst.png")))
            if os.path.basename(f).split("__")[0] in set(real_splits)]
    assert not any(os.path.basename(f).startswith("test__") for f in real), "test split must not be trained on"
    return synth, real


class Samples(torch.utils.data.Dataset):
    def __init__(self, synth, real, n, real_share=0.4, seed=0):
        self.synth, self.real, self.n, self.real_share, self.seed = synth, real, n, real_share if real else 0.0, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1000003 + i)
        src = self.real if rng.random() < self.real_share else self.synth
        f = src[rng.randrange(len(src))]
        img = Image.open(f.replace("_inst.png", ".png")).convert("RGB")
        inst = Image.open(f)
        s = rng.uniform(0.6, 1.4)
        if abs(s - 1) > 0.05:
            size = (max(32, int(img.width * s)), max(32, int(img.height * s)))
            img, inst = img.resize(size, Image.BILINEAR), inst.resize(size, Image.NEAREST)
        a, m = np.asarray(img), np.asarray(inst)
        H, W = m.shape
        # crop around a curve pixel most of the time
        ys, xs = np.nonzero((m > 0) & (m < 255))
        if len(ys) and rng.random() < 0.75:
            j = rng.randrange(len(ys))
            cy, cx = ys[j] + rng.randint(-CROP // 3, CROP // 3), xs[j] + rng.randint(-CROP // 3, CROP // 3)
        else:
            cy, cx = rng.randrange(H), rng.randrange(W)
        y0 = int(np.clip(cy - CROP // 2, 0, max(0, H - CROP)))
        x0 = int(np.clip(cx - CROP // 2, 0, max(0, W - CROP)))
        a, m = a[y0:y0 + CROP, x0:x0 + CROP], m[y0:y0 + CROP, x0:x0 + CROP]
        pa = np.full((CROP, CROP, 3), 255, np.uint8)
        pm = np.zeros((CROP, CROP), np.uint8)
        pa[:a.shape[0], :a.shape[1]], pm[:m.shape[0], :m.shape[1]] = a, m
        img = Image.fromarray(pa)
        # degradations seen in papers: grayscale, blur, JPEG
        if rng.random() < 0.15:
            img = img.convert("L").convert("RGB")
        if rng.random() < 0.2:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
        if rng.random() < 0.35:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=rng.randint(30, 92))
            img = Image.open(buf).convert("RGB")
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        # relabel instances 1..K so ids are compact
        ids = [int(v) for v in np.unique(pm) if 0 < v < 255]
        lab = np.zeros_like(pm)
        lab[pm == 255] = 255
        for k, v in enumerate(ids, 1):
            lab[pm == v] = k
        return x, torch.from_numpy(lab.astype(np.int64))


def losses(model, x, inst):
    logit, emb = model(x)
    valid = inst != 255
    target = ((inst > 0) & valid).float().unsqueeze(1)
    w = valid.float().unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(logit, target, weight=w, pos_weight=torch.tensor(3.0, device=x.device))
    p = torch.sigmoid(logit) * w
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    disc = discriminative_loss(emb, inst)
    return bce + dice + disc, {"bce": bce.item(), "dice": dice.item(), "disc": disc.item()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--real-splits", nargs="*", default=["dev"])
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args()
    if "test" in a.real_splits:
        ap.error("the test split is frozen: it is never used for training")

    torch.manual_seed(a.seed)
    synth, real = sample_files(a.real_splits)
    print(f"training data: {len(synth)} synthetic, {len(real)} real figures (splits: {a.real_splits or 'none'})")
    ds = Samples(synth, real, a.iters * a.batch, seed=a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CurveNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters,
                                                pct_start=0.05 if a.iters >= 200 else 0.3)
    log, t0, run = [], time.time(), {}
    model.train()
    for it, (x, inst) in enumerate(dl, 1):
        x, inst = x.to(dev, non_blocking=True), inst.to(dev, non_blocking=True)
        loss, parts = losses(model, x, inst)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + v
        if it % 200 == 0:
            avg = {k: round(v / 200, 4) for k, v in run.items()}
            log.append({"iter": it, **avg})
            print(f"iter {it}/{a.iters}  {avg}  {time.time() - t0:.0f}s")
            run = {}
    os.makedirs(MODELS, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODELS, f"{a.name}.pt"))
    card = {"name": a.name, "trained": datetime.datetime.now().isoformat(timespec="seconds"),
            "real_splits": a.real_splits, "n_synthetic": len(synth), "n_real": len(real),
            "real_figures": [os.path.basename(f)[:-9] for f in real],
            "iters": a.iters, "batch": a.batch, "crop": CROP, "lr": a.lr, "seed": a.seed, "device": dev,
            "minutes": round((time.time() - t0) / 60, 1), "loss_log": log,
            "note": "test split never used for training; synthetic data from src/curve_model/synth.py"}
    with open(os.path.join(MODELS, f"{a.name}.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1)
    print(f"saved models/{a.name}.pt ({card['minutes']} min)")


if __name__ == "__main__":
    main()
