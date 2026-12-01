"""Preprocessing and feature extraction for BCI IV 2a.

Pipeline, all fit inside the training set only:

  1. Band-pass filter (8-30 Hz for CSP, 4-40 Hz for the neural net).
  2. Epoch to the motor-imagery window (already cut in the loader).
  3. Amplitude-based artifact rejection.
  4. Feature extraction:
       - bandpower in mu (8-13 Hz) and beta (13-30 Hz) per channel
       - CSP spatial filters

The band-pass is applied with a zero-phase FIR filter, which does not shift the
signal in time.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 250


def bandpass(X: np.ndarray, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along the time axis.

    X: (n_trials, n_channels, n_times)
    """
    sos = butter(order, [lo, hi], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, X, axis=-1).astype(np.float32)


def reject_artifacts(X: np.ndarray, y: np.ndarray, z_thresh: float = 4.0):
    """Drop trials whose peak-to-peak amplitude is a z-score outlier.

    The threshold is computed on the training set. Returns kept indices.
    """
    ptp = X.reshape(X.shape[0], -1)
    ptp = ptp.max(axis=1) - ptp.min(axis=1)
    med = np.median(ptp)
    mad = np.median(np.abs(ptp - med)) + 1e-9
    z = 0.6745 * (ptp - med) / mad
    keep = np.where(np.abs(z) < z_thresh)[0]
    return keep


def bandpower_features(X: np.ndarray, fs: int = FS) -> np.ndarray:
    """Log bandpower per channel in mu and beta bands.

    X: (n_trials, n_channels, n_times) band-passed 8-30 Hz.
    Returns (n_trials, n_channels * 2).
    """
    from scipy.signal import welch

    bands = [(8, 13), (13, 30)]
    feats = []
    for lo, hi in bands:
        f, pxx = welch(X, fs=fs, nperseg=min(256, X.shape[-1]), axis=-1)
        mask = (f >= lo) & (f <= hi)
        bp = pxx[..., mask].mean(axis=-1)  # (n_trials, n_channels)
        feats.append(np.log(bp + 1e-12))
    return np.concatenate(feats, axis=1)


def _cov_trials(X: np.ndarray) -> np.ndarray:
    """Regularized spatial covariance per trial, normalized by trace."""
    n = X.shape[0]
    C = np.zeros((n, X.shape[1], X.shape[1]), dtype=np.float64)
    for i in range(n):
        Xi = X[i].astype(np.float64)
        Xi = Xi - Xi.mean(axis=1, keepdims=True)
        Ci = Xi @ Xi.T / (Xi.shape[1] - 1)
        C[i] = Ci / (np.trace(Ci) + 1e-12)
    return C


class CSP:
    """One-vs-rest Common Spatial Patterns.

    For each class, solve the generalized eigenproblem
        C_class w = lambda (C_rest + reg I) w
    and keep the ``n_components`` eigenvectors at both extremes of lambda.
    """

    def __init__(self, n_components: int = 6, reg: float = 1e-3):
        self.n_components = n_components
        self.reg = reg
        self.filters_ = {}  # class -> (n_components, n_channels)

    def fit(self, X: np.ndarray, y: np.ndarray):
        C = _cov_trials(X)
        n_classes = len(np.unique(y))
        eye = np.eye(X.shape[1])
        for c in range(n_classes):
            Cc = C[y == c].mean(axis=0)
            Cr = C[y != c].mean(axis=0)
            Cr = Cr + self.reg * np.trace(Cr) / len(Cr) * eye
            evals, evecs = np.linalg.eigh(np.linalg.solve(Cr, Cc))
            order = np.argsort(evals)[::-1]
            k = self.n_components
            idx = np.concatenate([order[:k], order[-k:]])
            self.filters_[c] = evecs[:, idx].T  # (2k, n_channels)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return log-variance features, (n_trials, n_classes * 2k)."""
        feats = []
        for c, W in self.filters_.items():
            Z = np.einsum("kc,nct->nkt", W, X)
            var = Z.var(axis=-1)
            feats.append(np.log(var + 1e-12))
        return np.concatenate(feats, axis=1)


def prepare(X: np.ndarray, y: np.ndarray, lo: float = 8, hi: float = 30,
            reject: bool = True):
    """Band-pass, reject artifacts, and return filtered X plus kept labels."""
    Xb = bandpass(X, lo, hi)
    if reject:
        keep = reject_artifacts(Xb, y)
        return Xb[keep], y[keep], keep
    return Xb, y, np.arange(len(y))
