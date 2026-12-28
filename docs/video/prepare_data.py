#!/usr/bin/env python3
"""Collect everything the explainer video draws into docs/video/video_data.npz.

Every number in the video comes from nEEG4speed itself: a `neeg4speed run` output directory
(cleaned EEG, R-peaks, HEP, cardiac-field CFA r2 per channel) and the committed benchmark
results (bench/results.json, bench/scaling.json). The brain is FreeSurfer's fsaverage5 pial
surface as shipped inside the `nilearn` package, reduced to its icosahedron-4 vertices.

    neeg4speed run bench_data/SYN2 -o vid_run --stage W          # synthetic 19-channel recording
    python3 docs/video/prepare_data.py vid_run bench_data/SYN2/SYN2-001.edf

Needs: numpy, scipy, pandas, pyarrow, mne, nibabel, nilearn.
"""
import glob
import json
import re
import sys
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.signal import welch
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EEG = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
OLD2NEW = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def one(pattern):
    hits = sorted(glob.glob(pattern))
    if not hits:
        sys.exit(f"missing: {pattern}")
    return hits[0]


def main(run_dir, edf):
    run = Path(run_dir)
    out = {}

    # ---------------------------------------------------------------- EEG: raw vs cleaned, 8 s
    seg_file = one(str(run / "segments/*/*/*.parquet"))
    seg = pd.read_parquet(seg_file)
    start_s = float(re.search(r"_(\d+)_\d+\.parquet$", seg_file).group(1))
    fs_seg = 256.0
    t0, dur = 60.0, 8.0                          # 8 s, one minute into the segment
    a, b = int(t0 * fs_seg), int((t0 + dur) * fs_seg)
    clean = np.stack([seg[c].to_numpy()[a:b] for c in EEG]) * 1e6
    ecg = seg["ECG"].to_numpy()[a:b] * 1e6
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    raw.crop(start_s + t0, start_s + t0 + dur, include_tmax=False).load_data(verbose=False)
    raw.resample(fs_seg, verbose=False)
    rawd = np.stack([raw.get_data(picks=[c])[0] for c in EEG]) * 1e6
    n = min(rawd.shape[1], clean.shape[1])
    step = 2                                     # 128 points per second is plenty to draw
    out["eeg_t"] = np.arange(0, n, step) / fs_seg
    out["eeg_raw"] = rawd[:, :n:step]
    out["eeg_clean"] = clean[:, :n:step]
    out["ecg"] = ecg[:n:step]
    out["channels"] = np.array(EEG)

    # ---------------------------------------------------------------- spectra of the cleaned EEG
    full = np.stack([seg[c].to_numpy() for c in EEG]) * 1e6
    f, p = welch(full, fs=fs_seg, nperseg=int(4 * fs_seg))
    keep = (f >= 1) & (f <= 40)
    out["psd_f"], out["psd"] = f[keep], p[:, keep]

    # ---------------------------------------------------------------- heartbeats stacked in depth
    hep = pd.read_parquet(one(str(run / "hep/*/*/*.parquet")))
    rp = hep[hep.kind == "rpeak"]["sample"].to_numpy().astype(int)
    cz = seg["Cz"].to_numpy() * 1e6
    pre, post = int(0.3 * fs_seg), int(0.6 * fs_seg)
    beats = np.array([cz[r - pre:r + post] for r in rp if r - pre >= 0 and r + post <= len(cz)])
    out["beats_t"] = np.arange(-pre, post) / fs_seg
    out["beats"] = beats[:40]
    out["beats_mean_all"] = beats.mean(0)
    out["n_beats"] = len(beats)
    for kind in ("hep_raw", "hep", "ecg_hep"):
        pv = hep[hep.kind == kind].pivot_table(index="time_s", columns="channel", values="amplitude_v") * 1e6
        out[f"{kind}_t"] = pv.index.to_numpy()
        cols = ["ECG"] if kind == "ecg_hep" else EEG
        out[kind] = np.stack([pv[c].to_numpy() for c in cols])

    # ---------------------------------------------------------------- cardiac field per channel
    cf = pd.read_parquet(one(str(run / "features/cfar/*/*/*.parquet"))).set_index("channel")
    out["r2_raw"] = cf.loc[EEG, "cfa_r2_raw"].to_numpy()
    out["r2_clean"] = cf.loc[EEG, "cfa_r2_clean"].to_numpy()

    # ---------------------------------------------------------------- electrode positions
    mont = mne.channels.make_standard_montage("standard_1020")
    pos = mont.get_positions()["ch_pos"]
    xyz = np.array([pos[OLD2NEW.get(c, c)] for c in EEG])           # head coords, metres
    info = mne.create_info([OLD2NEW.get(c, c) for c in EEG], 256.0, "eeg")
    info.set_montage(mont)
    from mne.channels.layout import _find_topomap_coords
    xy = _find_topomap_coords(info, picks=list(range(len(EEG))))
    out["elec_xy"] = xy / np.abs(xy).max() * 0.9                    # unit head disk
    trans = mne.read_trans(Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif")
    xyz_mri = mne.transforms.apply_trans(trans, xyz) * 1000.0         # fsaverage MRI space, mm
    out["elec_xyz"] = xyz_mri

    # ---------------------------------------------------------------- topographies on a disk grid
    g = np.linspace(-1, 1, 41)
    gx, gy = np.meshgrid(g, g)
    inside = gx ** 2 + gy ** 2 <= 1.0
    pts = np.c_[gx[inside], gy[inside]]
    for key in ("r2_raw", "r2_clean"):
        rbf = RBFInterpolator(out["elec_xy"], out[key], kernel="thin_plate_spline", smoothing=1e-3)
        grid = np.full(gx.shape, np.nan)
        grid[inside] = np.clip(rbf(pts), 0, 1)
        out[f"grid_{key}"] = grid
    out["grid_axis"] = g

    # ---------------------------------------------------------------- brain: fsaverage5 pial, ico4
    import nilearn
    d = Path(nilearn.__file__).parent / "datasets/data/fsaverage5"
    verts, faces, cols = [], [], []
    off = 0
    for hemi in ("left", "right"):
        pial = nib.load(d / f"pial_{hemi}.gii.gz").darrays[0].data
        sph = nib.load(d / f"sphere_{hemi}.gii.gz").darrays[0].data
        sulc = nib.load(d / f"sulc_{hemi}.gii.gz").darrays[0].data
        keep = 2562                                                 # icosahedron order 4
        s = sph[:keep] / np.linalg.norm(sph[:keep], axis=1, keepdims=True)
        tri = ConvexHull(s).simplices
        v = pial[:keep]
        # orient every triangle outward (normal away from the hemisphere centre)
        c = v.mean(0)
        nrm = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
        flip = (nrm * (v[tri].mean(1) - c)).sum(1) < 0
        tri[flip] = tri[flip][:, ::-1]
        verts.append(v)
        faces.append(tri + off)
        cols.append(sulc[:keep])
        off += keep
    bv = np.vstack(verts)
    out["brain_v"], out["brain_f"], out["brain_sulc"] = bv, np.vstack(faces), np.concatenate(cols)
    # cardiac-field r2 projected from the electrodes onto the cortex (nearest-electrode weights)
    dist = np.linalg.norm(bv[:, None, :] - xyz_mri[None, :, :], axis=2)
    w = np.exp(-(dist / 25.0) ** 2)
    w /= w.sum(1, keepdims=True) + 1e-12
    out["brain_r2_raw"] = w @ out["r2_raw"]
    out["brain_r2_clean"] = w @ out["r2_clean"]

    # ---------------------------------------------------------------- benchmarks
    res = json.load(open(REPO / "bench/results.json"))
    W = res["workloads"]
    out["wl_names"] = np.array([f"{w['project']} {w['stage'].replace('_', ' ')}" if w["workload"] == "run" else f"{w['project']} features" for w in W])
    for tool in ("python", "neeg4speed"):
        out[f"wl_wall_{tool}"] = np.array([w[tool]["wall_s"] for w in W])
        out[f"wl_cpu_{tool}"] = np.array([w[tool]["cpu_s"] for w in W])
        out[f"wl_mem_{tool}"] = np.array([w[tool]["peak_mib"] for w in W]) / 1024
    acc = [c["max_rel"] for w in W for c in w.get("accuracy", {}).get("checks", []) if c["max_rel"] is not None]
    out["worst_rel"] = max(acc)
    out["worst_rel_exact"] = max(c["max_rel"] for w in W for c in w.get("accuracy_exact", {}).get("checks", []) if c["max_rel"] is not None)
    out["values_compared"] = sum(w.get("accuracy", {}).get("summary", {}).get("values_compared", 0) for w in W)
    sc = json.load(open(REPO / "bench/scaling.json"))
    hrs = sorted(sc["hours"], key=float)
    out["sc_hours"] = np.array([float(h) for h in hrs])
    for tool in ("python", "neeg4speed"):
        out[f"sc_wall_{tool}"] = np.array([sc["hours"][h][tool]["wall_s"] for h in hrs])
        out[f"sc_mem_{tool}"] = np.array([sc["hours"][h][tool]["peak_mib"] for h in hrs]) / 1024
    np.savez_compressed(HERE / "video_data.npz", **out)
    print("wrote", HERE / "video_data.npz", {k: np.shape(v) for k, v in out.items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
