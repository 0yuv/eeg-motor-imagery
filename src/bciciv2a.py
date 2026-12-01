"""Download and load BCI Competition IV, dataset 2a.

Source: TU Graz / BBCI, the official competition distribution
(https://lampx.tugraz.at/~bci/database/001-2014/).

Each subject has two files:
  A<NN>T.mat  training session, labelled
  A<NN>E.mat  evaluation session, labelled (the labels are included in this
              distribution, which is what the competition used for scoring)

Layout inside each .mat: a struct with fields
  X        : (n_samples, 25)   22 EEG + 3 EOG channels
  trial    : (n_trials, 6)     [start, end, cue position in samples, ...]
  y        : (n_trials, 1)     class label 1..4
  fs       : sampling rate (250)
  classes  : {'left hand','right hand','both feet','tongue'}

The raw data is never republished. Only the processed features and weights are
saved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "bciciv2a"
BASE = "https://lampx.tugraz.at/~bci/database/001-2014"

N_SUBJECTS = 9
FS = 250
CLASSES = 4
# 22 EEG channels, in the order given in the competition documentation.
CH_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def download(subject: int, session: str = "T") -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"A{subject:02d}{session}.mat"
    dest = DATA / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    url = f"{BASE}/{name}"
    print(f"  downloading {name} ...", flush=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def load_subject(subject: int, session: str = "T"):
    """Return (X_trials, y, meta).

    The .mat holds ``data`` as a struct array. Entries 0-2 are EOG calibration
    runs with no trials. Entries 3-8 are the six motor-imagery runs, 48 trials
    each (288 total), which is the competition's labelled set.

    X_trials: (n_trials, n_channels, n_times) float32
    y:        (n_trials,) int labels 0..3
    """
    path = download(subject, session)
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    runs = mat["data"]

    eeg_parts, label_parts = [], []
    n_dropped = 0

    t0 = int(2.0 * FS)   # motor imagery window: cue + 2s
    t1 = int(6.0 * FS)   # to cue + 6s

    for run in np.atleast_1d(runs):
        trial = np.asarray(run.trial)
        yy = np.asarray(run.y)
        if trial.size == 0 or yy.size == 0:
            continue  # EOG calibration run

        X = np.asarray(run.X, dtype=np.float32)[:, :22]
        # ``trial`` is a 1-D array of cue-onset sample indices for the run.
        onset = np.asarray(trial, dtype=int).ravel()

        for on, lab in zip(onset, np.ravel(yy)):
            a, b = on + t0, on + t1
            if a >= 0 and b <= X.shape[0]:
                eeg_parts.append(X[a:b, :].T)
                label_parts.append(int(lab))
            else:
                n_dropped += 1

    X_out = np.stack(eeg_parts).astype(np.float32)
    y_out = np.asarray(label_parts, dtype=np.int64) - 1  # 0-based

    meta = {"subject": subject, "session": session, "fs": FS,
            "n_trials": len(y_out), "dropped": n_dropped}
    return X_out, y_out, meta


def main() -> None:
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-9")
    args = ap.parse_args()

    lo, hi = (args.subjects.split("-") + [args.subjects])[:2]
    subs = range(int(lo), int(hi) + 1)

    for s in subs:
        for sess in ("T", "E"):
            X, y, meta = load_subject(s, sess)
            c = Counter(y.tolist())
            print(f"subject {s:02d} session {sess}: trials={meta['n_trials']} "
                  f"shape={X.shape} classes={dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
