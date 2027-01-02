"""LinkedIn image: nEEG4speed on recordings with 27 EEG channels (Siena Scalp EEG) next to 4-channel PSG (HMC).

Numbers are read from bench/siena/wake.json and bench/hmc/wake.json (bench/benchmark.py, wake HEP workload).
The cleaning-step timing is one recording (PN06-1) through validation/dump_clean_intermediates.py and clean_check.
Run from this folder: python make_channels.py
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

BENCH = Path(__file__).resolve().parents[2] / "bench"
hmc = json.load(open(BENCH / "hmc" / "wake.json"))["workloads"][0]
sie = json.load(open(BENCH / "siena" / "wake.json"))["workloads"][0]
GIB = 1024.0
CLEAN_PY_S, CLEAN_RS_S, CLEAN_DIFF = 45.1, 8.5, 3e-16  # PN06-1, 27 EEG channels, one run

for f in fm.findSystemFonts('/usr/share/fonts/opentype/inter'):
    fm.fontManager.addfont(f)
mpl.rcParams.update({'font.family': 'Inter', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#d1d5db',
                     'axes.labelcolor': '#4b5563', 'xtick.color': '#6b7280', 'ytick.color': '#6b7280', 'axes.linewidth': 0.8,
                     'xtick.major.size': 0, 'ytick.major.size': 0})
INK, DIM, LIGHT = '#111827', '#6b7280', '#e5e7eb'
BLUE, BLUE1, PY = '#2563eb', '#93c5fd', '#b6bcc6'

W = [("4 EEG channels", "HMC sleep PSG", hmc), ("27 EEG channels", "Siena scalp EEG", sie)]
sp = sie["python"]["wall_s"] / sie["neeg4speed"]["wall_s"]
cpu = sie["python"]["cpu_s"] / sie["neeg4speed"]["cpu_s"]
mem = sie["python"]["peak_mib"] / sie["neeg4speed"]["peak_mib"]
exact_worst = sie["accuracy_exact"]["summary"]["worst_max_rel"]

fig = plt.figure(figsize=(12, 13.6), dpi=200)
fig.patch.set_facecolor('white')
T = lambda x, y, s, **k: fig.text(x, y, s, **k)

# ---- header
T(.06, .955, 'n', color=BLUE, fontsize=44, fontweight='black', va='top')
T(.06 + .033, .955, 'EEG4speed', color=INK, fontsize=44, fontweight='black', va='top')
T(.06, .902, 'More channels, bigger gain: the same pipeline on clinical EEG with 27 channels.',
  color=DIM, fontsize=15.5, va='top')
kpis = [(f'{sp:.1f}×', 'faster than the Python stack'), (f'{cpu:.1f}×', 'less CPU time'),
        (f'{mem:.1f}×', 'less memory'), (f'{exact_worst:.0e}'.replace('e-', 'e−'), 'worst difference, --exact')]
for i, (v, l) in enumerate(kpis):
    x = .06 + i * .225
    T(x, .852, v, color=BLUE if i < 3 else INK, fontsize=34, fontweight='bold', va='top')
    T(x, .802, l, color=DIM, fontsize=12.5, va='top')
T(.06, .772, f'{sie["recordings"]} recordings, {sie["hours"]:.0f} h, 27 EEG channels at 512 Hz, '
  f'{sie["accuracy"]["summary"]["values_compared"] / 1e6:.0f} million output values compared with Python.',
  color=DIM, fontsize=10.5, va='top')
fig.add_artist(plt.Line2D([.06, .94], [.75, .75], color=LIGHT, lw=1))

# ---- A: time, 4 vs 27 channels, 1 core and 4 cores
T(.06, .733, 'Time to process the same recordings', color=INK, fontsize=16, fontweight='bold', va='top')
T(.06, .712, "bar length: share of Python's time", color=DIM, fontsize=10, va='top')
ax = fig.add_axes([.25, .53, .69, .17])
h = .26
y = np.arange(len(W))[::-1] * 1.1
for yi, (name, data, w) in zip(y, W):
    p = w["python"]["wall_s"]
    r1 = w["neeg4speed_1thread"]["wall_s"]
    r4 = w["neeg4speed"]["wall_s"]
    ax.barh(yi + h, 1.0, height=h, color=PY)
    ax.barh(yi, r1 / p, height=h, color=BLUE1)
    ax.barh(yi - h, r4 / p, height=h, color=BLUE)
    ax.text(1.012, yi + h, f'Python  {p / 60:.1f} min', va='center', fontsize=10, color=DIM)
    ax.text(r1 / p + .012, yi, f'1 core  {r1 / 60:.1f} min   {p / r1:.1f}× faster', va='center', fontsize=10, color=INK)
    ax.text(r4 / p + .012, yi - h, f'4 cores  {r4 / 60:.1f} min   {p / r4:.1f}× faster', va='center', fontsize=10,
            color=BLUE, fontweight='semibold')
ax.set_yticks(y)
ax.set_yticklabels([f'{n}\n{d}\n{w["recordings"]} recordings, {w["hours"]:.0f} h' for n, d, w in W], fontsize=10.5, color=INK)
ax.set_xlim(0, 1.3)
ax.set_xticks([])
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=PY, label='Python (MNE, YASA, PyPREP, AutoReject)'), Patch(color=BLUE1, label='nEEG4speed, 1 core'),
                   Patch(color=BLUE, label='nEEG4speed, 4 cores')],
          loc='upper right', bbox_to_anchor=(1.0, 0.0), ncol=3, frameon=False, fontsize=9.5)

# ---- B: agreement per recording
T(.06, .492, 'Agreement with Python, recording by recording', color=INK, fontsize=16, fontweight='bold', va='top')


def per_rec(acc):
    worst = {}
    for c in acc["checks"]:
        v = c.get("max_rel")
        if v is None:
            v = 0.0 if c.get("discrete_equal") else 1.0
        worst[c["subject"]] = max(worst.get(c["subject"], 0.0), v)
    return np.array(sorted(worst.values()))


strips = [("4 channels\n--exact", per_rec(hmc["accuracy_exact"])), ("27 channels\n--exact", per_rec(sie["accuracy_exact"])),
          ("27 channels\ndefault", per_rec(sie["accuracy"]))]
ax = fig.add_axes([.09, .285, .40, .17])
floor = 1e-17
for k, (name, v) in enumerate(strips):
    v = np.maximum(v, floor)
    jit = (np.arange(len(v)) - len(v) / 2) / max(len(v), 1) * .45
    ax.scatter(k + jit, np.minimum(v, 20), s=40, color=BLUE, alpha=.85, edgecolor='white', linewidth=1.2, zorder=3)
ax.set_yscale('log')
ax.set_ylim(floor / 3, 60)
ax.set_yticks([floor, 1e-12, 1e-8, 1e-4, 1e-2, 1])
ax.set_yticklabels(['identical', '1e-12', '1e-8', '1e-4', '1 %', '100 %'])
ax.set_xticks(range(len(strips)))
ax.set_xticklabels([s for s, _ in strips], fontsize=9.5, color=INK)
ax.set_xlim(-.5, len(strips) - .5)
ax.set_ylabel('worst relative difference vs Python', fontsize=10.5)
ax.grid(axis='y', color='#f3f4f6')
ax.set_axisbelow(True)
n_hmc_tie = int((strips[0][1] > 1e-3).sum())
for k, line in enumerate([f'One dot per recording; cleaned EEG, R-peaks, HEP and ECG average. With 27 channels',
                          f'--exact matches Python on every recording (worst {exact_worst:.0e}); the faster default mode',
                          f'stays within {strips[2][1].max() * 100:.2f} %. The {n_hmc_tie} high 4-channel dots are PyPREP ties at the 13th–16th',
                          'digit; with 27 channels none came up.']):
    T(.09, .257 - k * .0135, line, color=DIM, fontsize=9.2, va='top')

# ---- C: memory
T(.56, .492, 'Peak memory', color=INK, fontsize=16, fontweight='bold', va='top')
ax = fig.add_axes([.58, .285, .36, .17])
x = np.arange(len(W))
bw = .36
py_mem = [w["python"]["peak_mib"] / GIB for _, _, w in W]
rs_mem = [w["neeg4speed"]["peak_mib"] / GIB for _, _, w in W]
ax.bar(x - bw / 2, py_mem, bw, color=PY)
ax.bar(x + bw / 2, rs_mem, bw, color=BLUE)
for i, (a, b) in enumerate(zip(py_mem, rs_mem)):
    ax.text(i - bw / 2, a + .2, f'{a:.1f}', ha='center', fontsize=9.5, color=DIM)
    ax.text(i + bw / 2, b + .2, f'{b:.1f}', ha='center', fontsize=9.5, color=BLUE, fontweight='semibold')
ax.set_xticks(x)
ax.set_xticklabels([n.replace(' EEG ', '\nEEG ') for n, _, _ in W], fontsize=10, color=INK)
ax.set_ylabel('GiB', fontsize=10.5)
ax.set_ylim(0, max(py_mem) * 1.2)
ax.grid(axis='y', color='#f3f4f6')
ax.set_axisbelow(True)
T(.58, .257, 'Python needs more memory as channels grow;', color=DIM, fontsize=9.2, va='top')
T(.58, .2435, 'nEEG4speed stays near 2.8 GiB.', color=DIM, fontsize=9.2, va='top')

# ---- D: why more channels help
fig.add_artist(plt.Line2D([.06, .94], [.2, .94 * 0 + .2], color=LIGHT, lw=1))
T(.06, .186, 'Why the gain grows with channels', color=INK, fontsize=16, fontweight='bold', va='top')
cards = [(f'{CLEAN_PY_S:.0f} s → {CLEAN_RS_S:.1f} s', 'Cleaning one 27-channel recording',
          [f'bad-channel search, re-referencing and', f'AutoReject: {CLEAN_PY_S / CLEAN_RS_S:.1f}× faster, same bad channels,',
           f'output equal to {CLEAN_DIFF:.0e}']),
         ('per channel', 'Cleaning cost scales with channels', ['RANSAC, interpolation and AutoReject run', 'per channel; nEEG4speed spreads them', 'over every core']),
         ('fixed', 'Staging cost does not', ['sleep staging reads only C3, C4 and Cz, so', 'with more channels cleaning dominates', 'and that is where Rust gains most'])]
for i, (big, hd, lines) in enumerate(cards):
    x0, wd = .06 + i * .30, .28
    hi = i == 0
    fig.add_artist(FancyBboxPatch((x0, .055), wd, .105, boxstyle='round,pad=0,rounding_size=0.012',
                                  fc='#eff6ff' if hi else '#f8fafc', ec='#bfdbfe' if hi else '#e5e7eb', lw=1, transform=fig.transFigure))
    T(x0 + .016, .149, big, color=BLUE if hi else INK, fontsize=17, fontweight='bold', va='top')
    T(x0 + .016, .121, hd, color=INK, fontsize=10.5, fontweight='semibold', va='top')
    for k, ln in enumerate(lines):
        T(x0 + .016, .101 - k * .0135, ln, color=DIM, fontsize=9.2, va='top')
T(.06, .028, 'github.com/nircaf/nEEG4speed', color=BLUE, fontsize=13.5, fontweight='semibold', va='center')
T(.94, .028, 'data: Siena Scalp EEG and HMC sleep PSG (PhysioNet) · wake HEP workload · 4 CPU cores · median of 3 runs',
  color=DIM, fontsize=9.5, ha='right', va='center')
fig.savefig(Path(__file__).with_name('neeg4speed-channels.png'), facecolor='white')
