"""Load PhysioNet EEG Motor Movement/Imagery (eegbci) as a second corpus.

Source: https://physionet.org/content/eegmmidb/1.0.0/ (open access).
Runs 4, 8 and 12 are imagined left/right fist movements: T1 = left, T2 = right,
which is the class pair that overlaps the BCI IV 2a four-class set. Using only
that pair lets the same decoder be trained on one corpus and tested on another.

The loader produces the same tensor layout as src/bciciv2a.py:
    X: (n_trials, 22, 1000) float32 at 250 Hz, the 2a channel order
    y: (n_trials,) int, 0 = left, 1 = right

Channels are selected by name from the 64-channel montage, so the two corpora
feed the network through the same 22 electrodes. The signal is resampled from
160 Hz to 250 Hz so the shared preprocessing (4-40 Hz band-pass, decimate to
125 Hz) applies unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bciciv2a  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "eegbci"
BASE = "https://physionet.org/files/eegmmidb/1.0.0"
FS = 160
FS_OUT = 250
RUNS = (4, 8, 12)
WINDOW = (1.0, 5.0)  # seconds after the cue; matches the 4 s 2a window


def download(subject: int, run: int) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"S{subject:03d}R{run:02d}.edf"
    dest = DATA / name
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    url = f"{BASE}/S{subject:03d}/{name}"
    print(f"  downloading {name} ...", flush=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def channel_indices(raw_names: list[str]) -> list[int]:
    """Indices of the 22 2a channels in this recording, in 2a order."""
    lookup = {}
    for i, name in enumerate(raw_names):
        lookup[name.rstrip(".").lower()] = i
    missing = [ch for ch in bciciv2a.CH_NAMES if ch.rstrip(".").lower() not in lookup]
    if missing:
        raise ValueError(f"channels missing from eegbci montage: {missing}")
    return [lookup[ch.rstrip(".").lower()] for ch in bciciv2a.CH_NAMES]


def load_run(subject: int, run: int) -> tuple[np.ndarray, np.ndarray]:
    """One recording as (X, y) in the shared layout."""
    import mne
    from scipy.signal import resample_poly

    path = download(subject, run)
    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    idx = channel_indices(raw.ch_names)
    data = raw.get_data(picks=idx)  # (22, n_times) in volts

    # Resample 160 -> 250 Hz with a polyphase filter (ratio 25/16).
    data = resample_poly(data, 25, 16, axis=-1).astype(np.float32)

    a, b = (int(t * FS_OUT) for t in WINDOW)
    X, y = [], []
    onsets = {}
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        if desc in ("T1", "T2"):
            t0 = int(round(onset * FS_OUT))
            if t0 + a >= 0 and t0 + b <= data.shape[-1]:
                X.append(data[:, t0 + a:t0 + b])
                y.append(0 if desc == "T1" else 1)
        elif desc.startswith("T"):
            onsets[desc] = onsets.get(desc, 0) + 1
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64)


def load_subject(subject: int) -> tuple[np.ndarray, np.ndarray]:
    parts = [load_run(subject, run) for run in RUNS]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    return X, y


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-10")
    args = ap.parse_args()
    lo, hi = (args.subjects.split("-") + [args.subjects])[:2]
    for s in range(int(lo), int(hi) + 1):
        X, y = load_subject(s)
        print(f"subject {s:03d}: X={X.shape} left={int((y == 0).sum())} "
              f"right={int((y == 1).sum())}")


if __name__ == "__main__":
    main()
