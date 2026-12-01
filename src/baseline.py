"""CSP+LDA and bandpower+LDA baselines for BCI IV 2a.

Two protocols, kept strictly separate:

  within-subject  fit on session T, test on session E, per subject.
  LOSO            leave one subject out: fit on eight subjects, test on the
                  ninth. This is the cross-subject generalization test the CV
                  line refers to.

The headline comparison is EEGNet-LOSO against CSP-LOSO, never EEGNet-LOSO
against a within-subject baseline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bciciv2a  # noqa: E402
import preprocess  # noqa: E402

SUBJECTS = list(range(1, 10))
RESULTS = Path(__file__).resolve().parent.parent / "results"


def load_pair(subject: int):
    Xt, yt, mt = bciciv2a.load_subject(subject, "T")
    Xe, ye, me = bciciv2a.load_subject(subject, "E")
    return (Xt, yt), (Xe, ye)


def csp_lda(Xtr, ytr, Xte):
    Xtr_f, ytr_f, _ = preprocess.prepare(Xtr, ytr)
    Xte_f = preprocess.bandpass(Xte, 8, 30)
    csp = preprocess.CSP(n_components=6).fit(Xtr_f, ytr_f)
    Ftr = csp.transform(Xtr_f)
    Fte = csp.transform(Xte_f)
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    clf.fit(Ftr, ytr_f)
    return clf.predict(Fte)


def bandpower_lda(Xtr, ytr, Xte):
    Xtr_f, ytr_f, _ = preprocess.prepare(Xtr, ytr)
    Xte_f = preprocess.bandpass(Xte, 8, 30)
    Ftr = preprocess.bandpower_features(Xtr_f)
    Fte = preprocess.bandpower_features(Xte_f)
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    clf.fit(Ftr, ytr_f)
    return clf.predict(Fte)


def within_subject():
    rows = []
    for s in SUBJECTS:
        (Xt, yt), (Xe, ye) = load_pair(s)
        pc = csp_lda(Xt, yt, Xe)
        pb = bandpower_lda(Xt, yt, Xe)
        rows.append({
            "subject": s,
            "csp_acc": accuracy_score(ye, pc),
            "csp_kappa": cohen_kappa_score(ye, pc),
            "bp_acc": accuracy_score(ye, pb),
            "bp_kappa": cohen_kappa_score(ye, pb),
            "n_test": len(ye),
        })
        print(f"subject {s}: CSP+LDA {rows[-1]['csp_acc']:.3f} "
              f"(kappa {rows[-1]['csp_kappa']:.3f})  "
              f"bandpower+LDA {rows[-1]['bp_acc']:.3f}", flush=True)
    return rows


def loso():
    """Leave one subject out for CSP+LDA and bandpower+LDA."""
    data = {}
    for s in SUBJECTS:
        (Xt, yt), (Xe, ye) = load_pair(s)
        Xc, yc, _ = preprocess.prepare(Xt, yt)
        Xe_c = preprocess.bandpass(Xe, 8, 30)
        data[s] = (Xc, yc, Xe_c, ye)

    rows = []
    for held in SUBJECTS:
        tr_X = np.concatenate([data[s][0] for s in SUBJECTS if s != held])
        tr_y = np.concatenate([data[s][1] for s in SUBJECTS if s != held])
        te_X, te_y = data[held][2], data[held][3]

        csp = preprocess.CSP(n_components=6).fit(tr_X, tr_y)
        clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        clf.fit(csp.transform(tr_X), tr_y)
        pc = clf.predict(csp.transform(te_X))

        Ftr = preprocess.bandpower_features(tr_X)
        Fte = preprocess.bandpower_features(te_X)
        clf2 = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        clf2.fit(Ftr, tr_y)
        pb = clf2.predict(Fte)

        rows.append({
            "held_out": held,
            "csp_acc": accuracy_score(te_y, pc),
            "csp_kappa": cohen_kappa_score(te_y, pc),
            "bp_acc": accuracy_score(te_y, pb),
            "bp_kappa": cohen_kappa_score(te_y, pb),
            "n_test": len(te_y),
        })
        print(f"holdout {held}: CSP+LDA {rows[-1]['csp_acc']:.3f} "
              f"bandpower+LDA {rows[-1]['bp_acc']:.3f}", flush=True)
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["within", "loso", "both"],
                    default="both")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    combined_path = RESULTS / "baseline.json"
    existing = {}
    if combined_path.exists():
        try:
            existing = json.loads(combined_path.read_text())
        except Exception:
            existing = {}

    out = {}
    if args.protocol in ("within", "both"):
        print("=== A-1: within-subject CSP+LDA and bandpower+LDA ===")
        rows = within_subject()
        out["within"] = rows
        acc = [r["csp_acc"] for r in rows]
        bp = [r["bp_acc"] for r in rows]
        print(f"\nCSP+LDA within-subject:       {np.mean(acc):.4f} "
              f"± {np.std(acc):.4f}")
        print(f"bandpower+LDA within-subject: {np.mean(bp):.4f} "
              f"± {np.std(bp):.4f}")

    if args.protocol in ("loso", "both"):
        print("\n=== A-1L: leave-one-subject-out ===")
        rows = loso()
        out["loso"] = rows
        acc = [r["csp_acc"] for r in rows]
        bp = [r["bp_acc"] for r in rows]
        print(f"\nCSP+LDA LOSO:       {np.mean(acc):.4f} ± {np.std(acc):.4f}")
        print(f"bandpower+LDA LOSO: {np.mean(bp):.4f} ± {np.std(bp):.4f}")

    # Merge with whatever the other protocol already wrote, so a single-protocol
    # run never clobbers the other protocol's results.
    merged = {**existing, **out}
    combined_path.write_text(json.dumps(merged, indent=2))
    print(f"\nwrote {combined_path} (protocols: {sorted(merged)})")


if __name__ == "__main__":
    main()
