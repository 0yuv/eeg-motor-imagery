"""Synthetic tests for the eegbci loader (no download)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import bciciv2a  # noqa: E402
import eegbci  # noqa: E402


def _eegbci_names() -> list[str]:
    """A stand-in for mne's 64-channel eegbci montage, with trailing dots."""
    extra = ["Fp1", "Fp2", "F7", "F3", "F5", "F8", "T7", "T8", "P9", "P10"]
    return [f"{ch}." for ch in bciciv2a.CH_NAMES + extra]


def test_channel_indices_follows_2a_order():
    names = _eegbci_names()
    idx = eegbci.channel_indices(names)
    assert len(idx) == len(bciciv2a.CH_NAMES) == 22
    # Order must be the 2a order, not the montage order.
    for j, i in enumerate(idx):
        assert names[i].rstrip(".").lower() == bciciv2a.CH_NAMES[j].rstrip(".").lower()


def test_channel_indices_reports_missing():
    names = [n for n in _eegbci_names() if not n.lower().startswith("po")]
    with pytest.raises(ValueError, match="PO"):
        eegbci.channel_indices(names)


def test_window_is_four_seconds_at_250hz():
    assert eegbci.WINDOW == (1.0, 5.0)
    assert eegbci.FS_OUT == 250
    assert int((eegbci.WINDOW[1] - eegbci.WINDOW[0]) * eegbci.FS_OUT) == 1000
