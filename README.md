# EEG motor imagery decoding

Decoding four-class motor imagery from EEG, with a from-scratch EEGNet and a
classical CSP baseline on the same splits, evaluated both within-subject and across unseen
subjects.

A brain-computer interface lets a person control a machine by imagining a movement.
Software listens to faint scalp activity and guesses which of four movements was
intended. The real test is not the same person: it is whether the decoder still works
on someone new. Here the network reaches **58.6% within a subject** and **45.7% on an
unseen subject**, ahead of the classical method at **39.1%**.

45.7% leave-one-subject-out against 39.1% for a matched CSP baseline, a 6.6-point
gain on subjects the model never saw. A second, independent corpus (PhysioNet eegbci)
checks whether the decoder transfers across sources: it does not, 0.530 ± 0.091 against
a 0.513 classical baseline on a binary left/right subset, and that negative result is
reported in full below.

## Results

BCI Competition IV, dataset 2a (9 subjects, 22 EEG channels, 4 classes, chance 25%).
Mean accuracy ± std across the nine subjects:

| Protocol | CSP+LDA | EEGNet |
|---|---|---|
| Within-subject (session 1 → session 2) | 0.563 ± 0.134 | 0.586 ± 0.159 |
| **Leave-one-subject-out** | **0.391 ± 0.103** | **0.457 ± 0.146** |

EEGNet beats the CSP+LDA baseline under both protocols, and by a wider margin
cross-subject, which is the harder test. Cross-subject EEG is hard;
subjects 2, 5, and 6 are near chance for both methods.

**Budget note.** The cross-subject number is the full-budget run: 100 epochs, early
stopping on a held-out slice of the training subjects, patience 15. An earlier run at
15 epochs scored 0.466, slightly higher than the full run's 0.457. More training did
not help the cross-subject case, which is an overfitting signal rather than a tuning
win. Both are reported so the number is not a cherry-pick. The within-subject figure
uses an 80-epoch budget. Every EEGNet number is compared only against a CSP number on
the same split.

## Reproduce

The dataset is fetched from the official TU Graz distribution on first use
(~700 MB), then processed locally. Raw data is not redistributed.

```
pip install -r requirements.txt
python src/bciciv2a.py --subjects 1-9      # download + verify
python src/baseline.py --protocol both     # CSP+LDA and bandpower+LDA
python src/train.py --protocol both        # EEGNet within + LOSO
```

## Layout

```
src/bciciv2a.py  download and parse the .mat files into trials
src/preprocess.py band-pass, artifact rejection, bandpower and CSP features
src/eegnet.py    EEGNet from the paper, plain PyTorch
src/baseline.py  CSP+LDA and bandpower+LDA baselines
src/train.py     EEGNet training, within-subject and LOSO
```

## Design notes

- EEGNet is written from scratch (~3.4k parameters) rather than pulled from a
  library, so the structure is explicit.
- Two protocols are kept strictly separate: a within-subject number is only ever
  compared with another within-subject number, and LOSO with LOSO.
- Band-pass 4-40 Hz for the net, 8-30 Hz for CSP. Decimated to 125 Hz after
  filtering.
- CSP math is unit-tested on a synthetic two-class toy problem before the real run.

## Related work

EEGNet: Lawhern et al. 2018. CSP is long-standing, and LOSO is the standard
cross-subject protocol in the EEG literature. The contribution is a clean from-scratch
implementation with both protocols kept separate and each compared against a CSP baseline
on the same split and budget.

## Generalizing to a new person

A brain-computer interface lets a person control a machine by imagining a movement.
Sensors on the scalp pick up faint electrical activity, and software guesses which of
four movements was imagined.

The naive test trains and tests on the same person, which flatters the result badly. The
real test trains on a group and asks whether it works on someone new, because that is
what a device faces. This project runs both, against a strong classical method. Within a
subject the network reaches about **58.6%**; on a completely new subject it holds
**45.7%**, well above the 25% guessing floor and ahead of the classical method at
**39.1%**.

## Cross-corpus check (second dataset)

The numbers above are within one corpus. To test transfer rather than fit, the same
decoder was trained on BCI IV 2a and tested on **PhysioNet EEG Motor Movement/Imagery**
(open access, 64 channels): the overlapping class pair (left vs right hand, chance 50%),
the 22 shared electrodes, both corpora resampled to the same 250 Hz and preprocessed
identically, then per-trial per-channel z-scored (per-subject statistics from the test
corpus would leak, so per-trial normalization is used on both sides of the comparison).

Train: 2a subjects 1-8. Control test: 2a subject 9 (E). Cross test: eegbci subjects
1-10, runs 4/8/12, 42 trials each.

| Split | EEGNet | CSP+LDA |
|---|---|---|
| Control, 2a subject 9 | **0.764** | 0.653 |
| Cross, eegbci (10 subjects) | **0.530 ± 0.091** | 0.513 ± 0.079 |

Cross-corpus accuracy is just above chance: the pair that works within 2a does not
transfer to a different lab, montage, and recording chain without adaptation. One
eegbci subject does transfer (0.762), so the failure is heterogeneous, not uniform.
Reported as-is: a cross-corpus check that only published the good subject would be
worse than none.

Reproduce: `make data-eeg` then `make cross`; the per-subject rows are in
`results/cross_corpus.json`.

## Scope

Research demonstration on one dataset of nine subjects, with large per-subject
variance. Not a medical device.
