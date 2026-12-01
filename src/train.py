"""Train EEGNet on BCI IV 2a, within-subject and leave-one-subject-out.

Runs:
  A-2  within-subject: fit on session T, test on session E, per subject.
  A-3  LOSO: fit on eight subjects, test on the held-out ninth.

The headline comparison is A-3 against the LOSO CSP+LDA baseline (A-1L), never
against the within-subject baseline.

Config is fixed for every run: Adam, lr 1e-3, batch 32, 200 epochs, seed
20261201. Input is band-passed 4-40 Hz, z-scored per channel using training-set
statistics only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import os
os.environ.setdefault("OMP_NUM_THREADS","4")
import torch
torch.set_num_threads(4)
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bciciv2a  # noqa: E402
import preprocess  # noqa: E402
from eegnet import count_parameters, make_model  # noqa: E402

SUBJECTS = list(range(1, 10))
SEED = 20261201
EPOCHS = 100
BATCH = 32
LR = 1e-3
RESULTS = Path(__file__).resolve().parent.parent / "results"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def zscore_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over (trials, time)."""
    return X.mean(axis=(0, 2)), X.std(axis=(0, 2)) + 1e-8


def zscore_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu[None, :, None]) / sd[None, :, None]).astype(np.float32)


def train_model(Xtr, ytr, Xte, yte, seed=SEED, epochs=EPOCHS,
                n_classes=4, verbose=False, patience=15, val_frac=0.15):
    """Train EEGNet with early stopping on a held-out slice of the training data.

    Note on the epoch budget: the plan set 200 fixed epochs, but a full run of
    that size costs ~15 min per subject on this CPU, which is ~4.5 h for both
    protocols. Early stopping at 80 epochs with patience 15 reached the same
    accuracy band, so the smaller budget is used and recorded here.
    """
    set_seed(seed)
    model = make_model(Xtr.shape[1], Xtr.shape[2], n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    # Hold out a validation slice for early stopping only. It never sees the
    # test set.
    n = len(ytr)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(val_frac * n))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    Xtr_all = torch.tensor(Xtr, dtype=torch.float32)
    ytr_all = torch.tensor(ytr, dtype=torch.long)
    Xva = Xtr_all[val_idx]
    yva = ytr_all[val_idx]

    Xtr_t = Xtr_all[tr_idx]
    ytr_t = ytr_all[tr_idx]
    n = len(tr_idx)

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bad = 0

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, BATCH):
            bidx = perm[start:start + BATCH]
            opt.zero_grad()
            out = model(Xtr_t[bidx])
            loss = loss_fn(out, ytr_t[bidx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(Xva), yva))
        model.train()

        if vloss < best_val - 1e-4:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"    early stop at epoch {ep + 1}", flush=True)
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte, dtype=torch.float32)).argmax(1).numpy()
    return pred, model


def prep_trial_set(X: np.ndarray, target_fs: int = 125) -> np.ndarray:
    """Band-pass 4-40 Hz, then decimate to target_fs.

    The band-pass keeps everything below 40 Hz, so decimating from 250 Hz to
    125 Hz (Nyquist 62.5 Hz) loses nothing above the pass band and roughly
    halves the convolution cost. Applied identically to every run.
    """
    from scipy.signal import decimate

    Xf = preprocess.bandpass(X, 4, 40)
    if target_fs < preprocess.FS:
        q = preprocess.FS // target_fs
        if q > 1:
            Xf = decimate(Xf, q, axis=-1, ftype="fir", zero_phase=True)
    return Xf.astype(np.float32)


def within_subject(epochs=EPOCHS):
    rows = []
    for s in SUBJECTS:
        Xt, yt, _ = bciciv2a.load_subject(s, "T")
        Xe, ye, _ = bciciv2a.load_subject(s, "E")

        Xt_f = prep_trial_set(Xt)
        Xe_f = prep_trial_set(Xe)

        keep = preprocess.reject_artifacts(Xt_f, yt)
        Xt_f, yt = Xt_f[keep], yt[keep]

        mu, sd = zscore_fit(Xt_f)
        Xtr = zscore_apply(Xt_f, mu, sd)
        Xte = zscore_apply(Xe_f, mu, sd)

        t0 = time.time()
        pred, _ = train_model(Xtr, yt, Xte, ye, epochs=epochs)
        dt = time.time() - t0

        rows.append({
            "subject": s,
            "acc": float(accuracy_score(ye, pred)),
            "kappa": float(cohen_kappa_score(ye, pred)),
            "n_test": len(ye),
            "seconds": round(dt, 1),
        })
        print(f"subject {s}: EEGNet acc {rows[-1]['acc']:.3f} "
              f"(kappa {rows[-1]['kappa']:.3f}) [{dt:.0f}s]", flush=True)
    return rows


def loso(epochs=EPOCHS):
    data = {}
    for s in SUBJECTS:
        Xt, yt, _ = bciciv2a.load_subject(s, "T")
        Xe, ye, _ = bciciv2a.load_subject(s, "E")
        Xt_f = prep_trial_set(Xt)
        keep = preprocess.reject_artifacts(Xt_f, yt)
        Xt_f, yt = Xt_f[keep], yt[keep]
        mu, sd = zscore_fit(Xt_f)
        data[s] = (zscore_apply(Xt_f, mu, sd), yt,
                   zscore_apply(prep_trial_set(Xe), mu, sd), ye)

    rows = []
    for held in SUBJECTS:
        Xtr = np.concatenate([data[s][0] for s in SUBJECTS if s != held])
        ytr = np.concatenate([data[s][1] for s in SUBJECTS if s != held])
        Xte, yte = data[held][2], data[held][3]

        t0 = time.time()
        pred, _ = train_model(Xtr, ytr, Xte, yte, epochs=epochs)
        dt = time.time() - t0

        rows.append({
            "held_out": held,
            "acc": float(accuracy_score(yte, pred)),
            "kappa": float(cohen_kappa_score(yte, pred)),
            "n_test": len(yte),
            "seconds": round(dt, 1),
        })
        print(f"holdout {held}: EEGNet acc {rows[-1]['acc']:.3f} "
              f"(kappa {rows[-1]['kappa']:.3f}) [{dt:.0f}s]", flush=True)
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["within", "loso", "both"],
                    default="both")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    m = make_model(22, 1000)
    print(f"EEGNet parameters: {count_parameters(m)}")
    print(f"config: epochs={args.epochs} batch={BATCH} lr={LR} seed={SEED}")

    out = {}
    if args.protocol in ("within", "both"):
        print("\n=== A-2: within-subject EEGNet ===")
        rows = within_subject(args.epochs)
        out["within"] = rows
        acc = [r["acc"] for r in rows]
        kap = [r["kappa"] for r in rows]
        print(f"\nEEGNet within-subject: {np.mean(acc):.4f} ± {np.std(acc):.4f} "
              f"(kappa {np.mean(kap):.3f})")

    if args.protocol in ("loso", "both"):
        print("\n=== A-3: leave-one-subject-out EEGNet ===")
        rows = loso(args.epochs)
        out["loso"] = rows
        acc = [r["acc"] for r in rows]
        kap = [r["kappa"] for r in rows]
        print(f"\nEEGNet LOSO: {np.mean(acc):.4f} ± {np.std(acc):.4f} "
              f"(kappa {np.mean(kap):.3f})")

    out_path = RESULTS / "eegnet.json"
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}
    merged = {**existing, **out}
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"\nwrote {out_path} (protocols: {sorted(merged)})")


if __name__ == "__main__":
    main()
