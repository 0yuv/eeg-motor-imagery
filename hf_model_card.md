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
| Leave-one-subject-out | 0.391 ± 0.103 | **0.457 ± 0.146** |

The model beats the classical CSP+LDA baseline under both protocols, and by a
wider margin cross-subject, which is the harder test. Subjects 2, 5, and 6 are
near chance for both methods; cross-subject EEG transfers poorly in general.

**Budget note.** The cross-subject number is the full-budget run: 100 epochs,
early stopping on a held-out slice of the training subjects, patience 15. An
earlier run at 15 epochs scored 0.466, slightly higher than the full run's 0.457.
More training did not help the cross-subject case, which points to overfitting
rather than under-training. Both runs are reported so the headline is not a
cherry-pick. The within-subject figure uses an 80-epoch budget, and every EEGNet
number is compared only against a CSP number on the same split.

## Architecture

EEGNet from Lawhern et al. (2018), written from scratch in plain PyTorch. About
3,444 parameters.

## Preprocessing

- Band-pass 4 to 40 Hz (zero-phase Butterworth).
- Decimated to 125 Hz.
- Per-channel z-scoring using training-set statistics only.
- Epoch window: cue + 2.0 s to cue + 6.0 s.

## Data

BCI Competition IV, dataset 2a, from the official TU Graz / BBCI distribution.
Raw EEG is not redistributed here. A second open corpus, PhysioNet EEG Motor
Movement/Imagery (eegbci), is used for a cross-corpus transfer check only.

## Limits

- One dataset, nine subjects, large per-subject variance.
- Cross-subject accuracy is modest (45.7%), and more training did not improve it;
  the bottleneck is transfer across subjects, not compute.
- Cross-corpus transfer is near chance: trained on 2a, the binary left/right decoder
  scores 0.530 ± 0.091 on eegbci against 0.513 for CSP+LDA (in-corpus control 0.764 /
  0.653). The within-2a results do not imply portability to another lab.
- Research only. Not a medical device, not a diagnostic tool.

## Provenance

Every number above came from a recorded run: fixed seeds, pinned environment,
one-command reproduction. Training code and per-subject results:
https://github.com/0yuv/eeg-motor-imagery

## Changelog

- 2026-12-11: cross-corpus check on PhysioNet eegbci added (negative result, 0.530 vs
  0.513).

- v0.3.0: full-budget leave-one-subject-out re-run (100 epochs); results and limits
  updated to the full-budget figures.
- v0.2.0: preprocessing, CSP, and EEGNet test suite added; within-subject baseline
  reproduced exactly.
- v0.1.0: initial within-subject and leave-one-subject-out results.
