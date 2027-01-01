"""How much does the corrected ICLabel step change the ICA HEP?

Run nEEG4speed with both variants, then compare them:

    neeg4speed run DATA -o OUT --stage W --ica --ica-corrected
    python validation/compare_ica_iclabel.py OUT --stage W [--window 200-400]

For every patient: which components each mode removed, and how the HEP moves on every EEG
channel (RMS difference over the whole average, mean amplitude in the analysis window in both
modes, their difference and the correlation of the two waveforms). Writes
OUT/ica_iclabel_comparison.csv (one row per patient x channel) and prints a cohort summary.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--stage", default="W")
ap.add_argument("--window", default="200-400", help="HEP window in ms after the R-peak")
a = ap.parse_args()
w0, w1 = (float(x) / 1000 for x in a.window.split("-"))

rows, comps = [], []
for f in sorted((a.out / "hep_ica").glob(f"*/{a.stage}/*.parquet")):
    g = a.out / "hep_ica_corrected" / f.parent.parent.name / a.stage / f.name
    if not g.exists():
        continue
    py = pd.read_parquet(f).query("kind == 'hep'")
    co = pd.read_parquet(g).query("kind == 'hep'")
    pid = f.stem
    ica = a.out / "features" / "ica" / f.parent.parent.name / a.stage / f"{pid}_ica_components.parquet"
    if ica.exists():
        c = pd.read_parquet(ica)
        extra = c[c.excluded_corrected & ~c.excluded]
        comps.append(dict(patient_id=pid, removed_python=int(c.excluded.sum()), removed_corrected=int(c.excluded_corrected.sum()),
                          extra_labels=", ".join(f"{r.iclabel_label} ({r.iclabel_max_proba:.2f})" for r in extra.itertuples())))
    for ch, p in py.groupby("channel"):
        q = co[co.channel == ch]
        if q.empty:
            continue
        m = p.merge(q[["sample", "amplitude_v"]], on="sample", suffixes=("_py", "_co"))
        x, y = m.amplitude_v_py.to_numpy() * 1e6, m.amplitude_v_co.to_numpy() * 1e6
        win = (m.time_s >= w0) & (m.time_s <= w1)
        r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
        rows.append(dict(patient_id=pid, channel=ch, rms_diff_uv=float(np.sqrt(np.mean((x - y) ** 2))),
                         win_mean_python_uv=float(x[win].mean()), win_mean_corrected_uv=float(y[win].mean()),
                         win_mean_diff_uv=float(y[win].mean() - x[win].mean()), correlation=float(r)))

if not rows:
    raise SystemExit(f"no patient has both hep_ica/ and hep_ica_corrected/ for stage {a.stage}")
d = pd.DataFrame(rows)
d.to_csv(a.out / "ica_iclabel_comparison.csv", index=False)
cp = pd.DataFrame(comps)
print(f"stage {a.stage}: {d.patient_id.nunique()} patients, {len(d)} patient x channel HEPs")
if not cp.empty:
    changed = (cp.removed_corrected > cp.removed_python).sum()
    print(f"patients where the corrected mode removed extra components: {changed} / {len(cp)}")
    print(f"components removed per patient: Python {cp.removed_python.mean():.2f}, corrected {cp.removed_corrected.mean():.2f}")
    for r in cp[cp.extra_labels != ""].itertuples():
        print(f"  {r.patient_id}: + {r.extra_labels}")
print(f"RMS difference of the HEP (µV): median {d.rms_diff_uv.median():.3f}, 95th pct {d.rms_diff_uv.quantile(.95):.3f}, max {d.rms_diff_uv.max():.3f}")
print(f"{a.window} ms mean amplitude change (µV): median |Δ| {d.win_mean_diff_uv.abs().median():.3f}, max |Δ| {d.win_mean_diff_uv.abs().max():.3f}")
print(f"waveform correlation Python vs corrected: median {d.correlation.median():.4f}, min {d.correlation.min():.4f}")
print(f"wrote {a.out / 'ica_iclabel_comparison.csv'}")
