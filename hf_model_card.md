---
license: mit
tags:
  - eeg
  - brain-computer-interface
  - motor-imagery
  - eegnet
library_name: pytorch
---

# eegnet-bci4-2a

An EEGNet model for four-class motor imagery decoding on BCI Competition IV,
dataset 2a.

This is a research demonstration. It is **not for clinical or medical use.**

## Results

Nine subjects, 22 EEG channels, four classes (left hand, right hand, both feet,
tongue), chance level 25%. Mean accuracy ± std across subjects:

| Protocol | CSP+LDA baseline | EEGNet (this model) |
|---|---|---|
| Within-subject (session 1 → session 2) | 0.563 ± 0.134 | 0.586 ± 0.159 |
| Leave-one-subject-out | 0.391 ± 0.103 | **0.466 ± 0.150** |

The model beats the classical CSP+LDA baseline under both protocols, and by a
wider margin cross-subject, which is the harder test. Subjects 2, 5, and 6 are
near chance for both methods; cross-subject EEG transfers poorly in general.

## Architecture

EEGNet from Lawhern et al. (2018), written from scratch in plain PyTorch. About
3,444 parameters.

## Preprocessing

- Band-pass 4–40 Hz (zero-phase Butterworth).
- Decimated to 125 Hz.
- Per-channel z-scoring using training-set statistics only.
- Epoch window: cue + 2.0 s to cue + 6.0 s.

## Data

BCI Competition IV, dataset 2a, from the official TU Graz / BBCI distribution.
Raw EEG is not redistributed here.

## Limits

- One dataset, nine subjects, large per-subject variance.
- Reduced training budget (early stopping, 15 epochs for LOSO) may under-train;
  a longer run could improve within-subject accuracy.
- Research only. Not a medical device, not a diagnostic tool.

## Provenance

Every number above came from a recorded run: fixed seeds, pinned environment,
one-command reproduction. Training code and per-subject results:
https://github.com/0yuv/eeg-motor-imagery

## Data sources and citation

- Dataset: BCI Competition IV, dataset 2a, from the official TU Graz / BBCI
  distribution. Raw EEG is not redistributed; this card ships weights and code.
- Method references: EEGNet, Lawhern et al. 2018; Common Spatial Patterns, Ramoser
  et al. 2000.

If you use this model, cite the dataset and the EEGNet paper.

## Changelog

- v0.2.0 — preprocessing, CSP, and EEGNet test suite added; within-subject baseline
  reproduced exactly.
- v0.1.0 — initial within-subject and leave-one-subject-out results.
