"""Export the data the Blender teaser needs to assets.json (Blender's Python has no numpy).

    python docs/video/blender/prepare_assets.py      # needs numpy, nibabel, nilearn

Reads docs/video/video_data.npz (from ../prepare_data.py) and the full-resolution fsaverage5
pial surface shipped with nilearn (10,242 vertices and 20,480 triangles per hemisphere).
"""
import json
from pathlib import Path

import nibabel as nib
import nilearn
import numpy as np

HERE = Path(__file__).parent
D = np.load(HERE.parent / "video_data.npz")
fs = Path(nilearn.__file__).parent / "datasets/data/fsaverage5"

verts, faces, sulc, off = [], [], [], 0
for hemi in ("left", "right"):
    g = nib.load(fs / f"pial_{hemi}.gii.gz")
    v, f = g.darrays[0].data.astype(float), g.darrays[1].data.astype(int)
    verts.append(v)
    faces.append(f + off)
    sulc.append(nib.load(fs / f"sulc_{hemi}.gii.gz").darrays[0].data)
    off += len(v)
V, F, S = np.vstack(verts), np.vstack(faces), np.concatenate(sulc)

# cardiac-field r2 projected from the electrodes onto the cortex (Gaussian weights, 25 mm)
E = D["elec_xyz"]
w = np.exp(-(np.linalg.norm(V[:, None] - E[None], axis=2) / 25.0) ** 2)
w /= w.sum(1, keepdims=True) + 1e-12
c = V.mean(0)

pick = [list(map(str, D["channels"])).index(ch) for ch in ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2")]
sl = slice(0, 1024, 2)                                       # 512 points per trace
out = {
    "brain_v": np.round((V - c) / 100.0, 5).tolist(),         # mm -> Blender units (1 unit = 10 cm)
    "brain_f": F.tolist(),
    "brain_sulc": np.round((S - S.min()) / np.ptp(S), 3).tolist(),
    "brain_r2_raw": np.round(w @ D["r2_raw"], 4).tolist(),
    "brain_r2_clean": np.round(w @ D["r2_clean"], 4).tolist(),
    "elec": np.round((E - c) / 100.0, 5).tolist(),
    "eeg_raw": [np.round((D["eeg_raw"][i] - D["eeg_raw"][i].mean())[sl], 2).tolist() for i in pick],
    "eeg_clean": [np.round((D["eeg_clean"][i] - D["eeg_clean"][i].mean())[sl], 2).tolist() for i in pick],
    "wall": [float(D["wl_wall_python"].sum()), float(D["wl_wall_neeg4speed"].sum())],
    "cpu": [float(D["wl_cpu_python"].sum()), float(D["wl_cpu_neeg4speed"].sum())],
    "mem": [float(D["wl_mem_python"].max()), float(D["wl_mem_neeg4speed"].max())],
    "values_compared": float(D["values_compared"]),
    "worst_rel": float(D["worst_rel"]),
    "r2_mean": [float(D["r2_raw"].mean()), float(D["r2_clean"].mean())],
}
json.dump(out, open(HERE / "assets.json", "w"), separators=(",", ":"))
print("brain", V.shape, F.shape, "eeg ptp raw/clean µV", np.ptp(out["eeg_raw"][0]), np.ptp(out["eeg_clean"][0]))
