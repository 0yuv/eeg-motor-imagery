"""Tests for preprocessing, CSP, and the EEGNet forward pass.

These run on synthetic data, so they need no dataset download.
"""

import numpy as np
import torch

import preprocess
from eegnet import count_parameters, make_model


def test_bandpass_preserves_shape_and_kills_dc():
    rng = np.random.RandomState(0)
    X = rng.randn(3, 4, 500).astype(np.float32) + 10.0  # heavy DC
    Y = preprocess.bandpass(X, 8, 30)
    assert Y.shape == X.shape
    # The DC offset should be largely removed by the band-pass.
    assert abs(Y.mean()) < 0.5


def test_artifact_rejection_drops_outliers():
    rng = np.random.RandomState(0)
    X = rng.randn(50, 2, 100).astype(np.float32)
    X[7] *= 500.0  # one huge-amplitude trial
    y = np.zeros(50, dtype=int)
    keep = preprocess.reject_artifacts(X, y)
    assert 7 not in keep
    assert len(keep) < 50


def test_bandpower_feature_shape():
    rng = np.random.RandomState(0)
    X = preprocess.bandpass(rng.randn(10, 6, 500).astype(np.float32), 8, 30)
    F = preprocess.bandpower_features(X)
    assert F.shape == (10, 12)  # 6 channels x 2 bands
    assert np.isfinite(F).all()


def test_csp_separates_two_synthetic_classes():
    # Class 0 has variance on channel 0, class 1 on channel 1.
    rng = np.random.RandomState(0)
    n, T = 80, 250
    X = np.zeros((n, 2, T), dtype=np.float32)
    y = np.zeros(n, dtype=int)
    for i in range(n):
        if i < n // 2:
            X[i, 0] = rng.randn(T)
            X[i, 1] = 0.1 * rng.randn(T)
        else:
            X[i, 0] = 0.1 * rng.randn(T)
            X[i, 1] = rng.randn(T)
            y[i] = 1

    csp = preprocess.CSP(n_components=1).fit(X, y)
    F = csp.transform(X)
    assert F.shape == (n, 4)  # 2 classes x 2 components
    # The two classes must be separable: class means differ on at least two
    # components.
    diff = np.abs(F[y == 0].mean(0) - F[y == 1].mean(0))
    assert (diff > 1.0).sum() >= 2


def test_eegnet_forward_shape_and_params():
    model = make_model(22, 500, 4)
    x = torch.randn(2, 22, 500)
    y = model(x)
    assert y.shape == (2, 4)
    assert count_parameters(model) < 10_000


def test_eegnet_accepts_unsqueezed_and_squeezed():
    model = make_model(22, 500, 4)
    a = model(torch.randn(1, 22, 500))
    b = model(torch.randn(1, 1, 22, 500))
    assert a.shape == b.shape == (1, 4)
