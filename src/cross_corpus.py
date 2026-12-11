"""Cross-corpus check: train on BCI IV 2a, test on PhysioNet eegbci.

Both corpora are reduced to the overlapping pair (left vs right hand, chance
50%). The decoder is the same EEGNet and the same preprocessing: 4-40 Hz
band-pass, decimate to 125 Hz, then per-trial per-channel z-score. Per-trial
normalization is the only scaling that is legal at test time (per-subject stats
from the test corpus would leak); the in-corpus control below uses the identical
normalization, so the comparison is apples to apples.

Reported:
  control  2a: train on subjects 1-8 (T), test on subject 9 (E)
  cross    2a -> eegbci: train on the same 1-8 (T), test on eegbci subjects
  CSP+LDA  on the same splits, as the classical reference

Run: python src/cross_corpus.py --subjects 1-10
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bciciv2a  # noqa: E402
import eegbci  # noqa: E402
import preprocess  # noqa: E402
from train import prep_trial_set, train_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TRAIN_SUBJECTS = list(range(1, 9))   # 2a subjects 1-8
CONTROL_SUBJECT = 9                  # held out in both tests
EPOCHS = 60


def trial_zscore(X: np.ndarray) -> np.ndarray:
    """Per-trial, per-channel normalization: (x - mean_t) / std_t."""
    mu = X.mean(axis=-1, keepdims=True)
    sd = X.std(axis=-1, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def load_2a_binary(subject: int, session: str = "T"):
    X, y, _ = bciciv2a.load_subject(subject, session)
    keep = y < 2  # left/right hand only
    X, y = X[keep], y[keep]
    X = trial_zscore(prep_trial_set(X))
    keep = preprocess.reject_artifacts(X, y)
    return X[keep], y[keep]


def load_eegbci_binary(subject: int):
    X, y = eegbci.load_subject(subject)
    X = trial_zscore(prep_trial_set(X))
    keep = preprocess.reject_artifacts(X, y)
    return X[keep], y[keep]


def fit_csp(Xtr, ytr):
    """CSP + LDA fitted on the training set only."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    Xtr_p = preprocess.bandpass(Xtr, 8, 30)
    csp = preprocess.CSP(n_components=6).fit(Xtr_p, ytr)
    clf = LinearDiscriminantAnalysis().fit(csp.transform(Xtr_p), ytr)
    return csp, clf


def csp_predict(csp, clf, Xte) -> np.ndarray:
    return clf.predict(csp.transform(preprocess.bandpass(Xte, 8, 30)))


def eegnet_predict(model, X) -> np.ndarray:
    import torch

    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()


def main() -> None:
    import argparse
    from sklearn.metrics import accuracy_score, cohen_kappa_score

    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-10", help="eegbci subjects, e.g. 1-10")
    args = ap.parse_args()
    lo, hi = (args.subjects.split("-") + [args.subjects])[:2]
    eeg_subjects = list(range(int(lo), int(hi) + 1))

    print("loading 2a training subjects", TRAIN_SUBJECTS, flush=True)
    parts = [load_2a_binary(s) for s in TRAIN_SUBJECTS]
    Xtr = np.concatenate([p[0] for p in parts])
    ytr = np.concatenate([p[1] for p in parts])
    print(f"  train: {Xtr.shape} left={int((ytr == 0).sum())} right={int((ytr == 1).sum())}",
          flush=True)

    print(f"loading 2a control subject {CONTROL_SUBJECT} (E)", flush=True)
    Xc, yc = load_2a_binary(CONTROL_SUBJECT, "E")
    print(f"  control: {Xc.shape}", flush=True)

    print("loading eegbci", eeg_subjects, flush=True)
    eeg = {s: load_eegbci_binary(s) for s in eeg_subjects}

    t0 = time.time()
    pred_c, model = train_model(Xtr, ytr, Xc, yc, epochs=EPOCHS, n_classes=2)
    acc_control = float(accuracy_score(yc, pred_c))
    print(f"control 2a->2a: EEGNet {acc_control:.3f} "
          f"(kappa {cohen_kappa_score(yc, pred_c):.3f}) [{time.time() - t0:.0f}s]", flush=True)
    csp, clf = fit_csp(Xtr, ytr)
    csp_control = float(accuracy_score(yc, csp_predict(csp, clf, Xc)))
    print(f"control 2a->2a: CSP+LDA {csp_control:.3f}", flush=True)

    rows = []
    for s, (Xs, ys) in eeg.items():
        t0 = time.time()
        pred = eegnet_predict(model, Xs)
        acc = float(accuracy_score(ys, pred))
        csp_acc = float(accuracy_score(ys, csp_predict(csp, clf, Xs)))
        rows.append({
            "subject": s,
            "acc": acc,
            "kappa": float(cohen_kappa_score(ys, pred)),
            "n_test": int(len(ys)),
            "csp_lda": csp_acc,
            "seconds": round(time.time() - t0, 1),
        })
        print(f"eegbci {s:03d}: EEGNet {acc:.3f} CSP+LDA {csp_acc:.3f} "
              f"({len(ys)} trials) [{time.time() - t0:.0f}s]", flush=True)

    eeg_acc = [r["acc"] for r in rows]
    eeg_csp = [r["csp_lda"] for r in rows]
    out = {
        "protocol": "train 2a (binary left/right), test eegbci",
        "chance": 0.5,
        "train_subjects": TRAIN_SUBJECTS,
        "control_subject": CONTROL_SUBJECT,
        "control": {"subject": CONTROL_SUBJECT, "acc": acc_control, "csp_lda": csp_control},
        "cross": rows,
        "summary": {
            "eegnet_mean": float(np.mean(eeg_acc)),
            "eegnet_std": float(np.std(eeg_acc)),
            "csp_mean": float(np.mean(eeg_csp)),
            "csp_std": float(np.std(eeg_csp)),
        },
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "cross_corpus.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\ncross-corpus EEGNet {out['summary']['eegnet_mean']:.3f} ± "
          f"{out['summary']['eegnet_std']:.3f} vs CSP+LDA {out['summary']['csp_mean']:.3f}",
          flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
