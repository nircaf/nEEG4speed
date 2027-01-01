"""LinkedIn image: nEEG4speed against the Python stack on 20 real overnight PSG recordings.

Every number is read from bench/hmc/*.json, written by bench/benchmark.py on the public HMC sleep-staging
PSG set (PhysioNet). Run from this folder: python make_linkedin.py
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

HMC = Path(__file__).resolve().parents[2] / "bench" / "hmc"
light = json.load(open(HMC / "light.json"))["workloads"][0]
wake = json.load(open(HMC / "wake.json"))["workloads"][0]
rec = json.load(open(HMC / "rec.json"))["workloads"][0]
GIB = 1024.0

for f in fm.findSystemFonts('/usr/share/fonts/opentype/inter'):
    fm.fontManager.addfont(f)
mpl.rcParams.update({'font.family': 'Inter', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#d1d5db',
                     'axes.labelcolor': '#4b5563', 'xtick.color': '#6b7280', 'ytick.color': '#6b7280', 'axes.linewidth': 0.8,
                     'xtick.major.size': 0, 'ytick.major.size': 0})
INK, DIM, LIGHT = '#111827', '#6b7280', '#e5e7eb'
BLUE, PY = '#2563eb', '#b6bcc6'

# ---- numbers
W = [("Light-sleep HEP", light), ("Wake HEP", wake), ("Whole-night features", rec)]
py_s = [w["python"]["wall_s"] for _, w in W]
rs_s = [w["neeg4speed"]["wall_s"] for _, w in W]
py_mem = [w["python"]["peak_mib"] / GIB for _, w in W]
rs_mem = [w["neeg4speed"]["peak_mib"] / GIB for _, w in W]
nights = [w["recordings"] for _, w in W]
hours = [w["hours"] for _, w in W]
tot_py, tot_rs = sum(py_s), sum(rs_s)
cpu_ratio = sum(w["python"]["cpu_s"] for _, w in W) / sum(w["neeg4speed"]["cpu_s"] for _, w in W)
mem_ratio = max(py_mem) / max(rs_mem)
all_hours = max(hours)
n_all = max(nights)


def per_night(acc):
    """Worst relative difference per night over every output compared (cleaned EEG, HEP, ECG average)."""
    worst = {}
    for c in acc["checks"]:
        v = c.get("max_rel")
        if v is None:
            v = 0.0 if c.get("discrete_equal") else 1.0
        worst[c["subject"]] = max(worst.get(c["subject"], 0.0), v)
    return np.array(sorted(worst.values()))


strips = [("Light sleep\n--exact", per_night(light["accuracy_exact"])),
          ("Light sleep\ndefault", per_night(light["accuracy"])),
          ("Wake\n--exact", per_night(wake["accuracy_exact"])),
          ("Wake\ndefault", per_night(wake["accuracy"])),
          ("Whole night\nper hour", per_night(rec["accuracy"]))]
values_compared = (light["accuracy_exact"]["summary"]["values_compared"] + wake["accuracy_exact"]["summary"]["values_compared"]
                   + rec["accuracy"]["summary"]["values_compared"])

fig = plt.figure(figsize=(12, 15), dpi=200)
fig.patch.set_facecolor('white')
T = lambda x, y, s, **k: fig.text(x, y, s, **k)

# ---- header
T(.06, .955, 'n', color=BLUE, fontsize=46, fontweight='black', va='top')
T(.06 + .034, .955, 'EEG4speed', color=INK, fontsize=46, fontweight='black', va='top')
T(.06, .905, f'Native EEG analysis in one Rust binary, tested on {n_all} real overnight sleep recordings.',
  color=DIM, fontsize=15.5, va='top')

sp = [p / r for p, r in zip(py_s, rs_s)]
cpu = [w["python"]["cpu_s"] / w["neeg4speed"]["cpu_s"] for _, w in W]
mem = [p / r for p, r in zip(py_mem, rs_mem)]
rng = lambda v: f'{min(v):.1f}–{max(v):.1f}×'
kpis = [(rng(sp), 'faster than the Python stack'), (rng(cpu), 'less CPU time'),
        (rng(mem), 'less memory'), (f'{all_hours:.0f} h', f'of real PSG, {n_all} nights')]
for i, (v, l) in enumerate(kpis):
    x = .06 + i * .225
    T(x, .855, v, color=BLUE if i < 3 else INK, fontsize=34, fontweight='bold', va='top')
    T(x, .807, l, color=DIM, fontsize=12.5, va='top')
fig.add_artist(plt.Line2D([.06, .94], [.785, .785], color=LIGHT, lw=1))
per_night_s = rs_s[0] / nights[0]
for i, (hd, tx) in enumerate([('Cohorts in minutes', f'a whole night of PSG in about {per_night_s:.0f} seconds'),
                              ('Nothing to install', 'one binary: no Python, conda or pinning'),
                              ('Built for AI agents', 'tables and JSON that LLM tools can read')]):
    x = .06 + i * .3
    T(x, .768, hd, color=INK, fontsize=12.5, fontweight='bold', va='top')
    T(x, .748, tx, color=DIM, fontsize=10, va='top')
fig.add_artist(plt.Line2D([.06, .94], [.722, .722], color=LIGHT, lw=1))

# ---- A: wall time per workload
T(.06, .705, 'Time to process the same recordings', color=INK, fontsize=16, fontweight='bold', va='top')
T(.06, .684, "bar length: share of Python's time", color=DIM, fontsize=10, va='top')
ax = fig.add_axes([.25, .548, .69, .132])
labels = [f'{n}\n{k} nights, {h:.0f} h' for (n, _), k, h in zip(W, nights, hours)]
y = np.arange(len(W))[::-1]
h = .36
# each workload relative to its own Python time, so the short and long workloads read alike
ax.barh(y + h / 2, [1.0] * len(py_s), height=h, color=PY, label='Python (MNE, YASA, PyPREP, AutoReject)')
ax.barh(y - h / 2, [r / p for p, r in zip(py_s, rs_s)], height=h, color=BLUE, label='nEEG4speed')
xmax = 1.0
for i, p, r in zip(y, py_s, rs_s):
    ax.text(1.0 + xmax * .012, i + h / 2, f'{p / 60:.1f} min', va='center', fontsize=10, color=DIM)
    ax.text(r / p + xmax * .012, i - h / 2, f'{r / 60:.1f} min   {p / r:.1f}× faster', va='center', fontsize=10, color=BLUE,
            fontweight='semibold')
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=10.5, color=INK)
ax.set_xlim(0, xmax * 1.16)
ax.set_xticks([])
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=10)

# ---- B: agreement with Python, per night
T(.06, .522, 'Agreement with Python, night by night', color=INK, fontsize=16, fontweight='bold', va='top')
ax = fig.add_axes([.09, .31, .42, .178])
floor = 1e-17
for k, (name, v) in enumerate(strips):
    v = np.maximum(v, floor)
    jitter = (np.arange(len(v)) - len(v) / 2) / len(v) * .5
    many = len(v) > 30
    ax.scatter(k + jitter, np.minimum(v, 20), s=22 if many else 40, color=BLUE, alpha=.85, edgecolor='white',
               linewidth=.8 if many else 1.2, zorder=3)
ax.set_yscale('log')
ax.set_ylim(floor / 3, 60)
ax.set_yticks([floor, 1e-12, 1e-8, 1e-4, 1e-2, 1])
ax.set_yticklabels(['identical', '1e-12', '1e-8', '1e-4', '1 %', '100 %'])
ax.set_xticks(range(len(strips)))
ax.set_xticklabels([s for s, _ in strips], fontsize=9, color=INK)
ax.set_xlim(-.5, len(strips) - .5)
ax.set_ylabel('worst relative difference vs Python', fontsize=10.5)
ax.grid(axis='y', color='#f3f4f6')
ax.set_axisbelow(True)
n_deg = int((strips[3][1] > 1e-3).sum())
rec_v = strips[4][1]
n_hours, n_hours_bad = len(rec_v), int((rec_v > 1e-3).sum())
rec_good = rec_v[rec_v <= 1e-3].max()
light_default = strips[1][1].max() * 100
for k, line in enumerate([f'One dot per night (whole night: per hour), {values_compared / 1e6:.0f} million values. --exact matches Python',
                          f'to the last digits; the default mode is faster and stays within {light_default:.1f} %. {n_hours - n_hours_bad} of {n_hours} hours agree',
                          f'within {rec_good:.0e}. The dots above 1 % ({n_deg} wake nights, {n_hours_bad} hours) are ties decided at the 13th to',
                          '16th digit inside PyPREP and AutoReject; with 4 EEG channels they come up often.']):
    T(.09, .282 - k * .0135, line, color=DIM, fontsize=9.2, va='top')

# ---- C: memory
T(.56, .522, 'Peak memory', color=INK, fontsize=16, fontweight='bold', va='top')
ax = fig.add_axes([.58, .31, .36, .178])
x = np.arange(len(W))
bw = .36
ax.bar(x - bw / 2, py_mem, bw, color=PY)
ax.bar(x + bw / 2, rs_mem, bw, color=BLUE)
for i, (a, b) in enumerate(zip(py_mem, rs_mem)):
    ax.text(i - bw / 2, a + .12, f'{a:.1f}', ha='center', fontsize=9.5, color=DIM)
    ax.text(i + bw / 2, b + .12, f'{b:.1f}', ha='center', fontsize=9.5, color=BLUE, fontweight='semibold')
ax.set_xticks(x)
ax.set_xticklabels([n.replace(' ', '\n', 1) for n, _ in W], fontsize=10, color=INK)
ax.set_ylabel('GiB', fontsize=10.5)
ax.set_ylim(0, max(py_mem) * 1.2)
ax.grid(axis='y', color='#f3f4f6')
ax.set_axisbelow(True)

# ---- D: what it does
fig.add_artist(plt.Line2D([.06, .94], [.226, .226], color=LIGHT, lw=1))
T(.06, .212, 'What goes in, what comes out', color=INK, fontsize=16, fontweight='bold', va='top')
cols = [('In', ['EDF / BDF', 'BrainVision', 'CSV / text', 'live streams (LSL, TCP)']),
        ('One command', ['cleaning (PyPREP, AutoReject)', 'sleep staging (YASA)', 'heartbeat-evoked potentials',
                         'PSWE slow waves, ~500 features', 'group statistics for papers']),
        ('Out', ['Parquet + CSV tables', 'figures + dashboard', 'JSON manifest for AI agents'])]
xs, ws = [.06, .36, .70], [.26, .30, .24]
for (hd, items), x0, wd in zip(cols, xs, ws):
    hi = hd == 'One command'
    fig.add_artist(FancyBboxPatch((x0, .058), wd, .128, boxstyle='round,pad=0,rounding_size=0.012',
                                  fc='#eff6ff' if hi else '#f8fafc', ec='#bfdbfe' if hi else '#e5e7eb', lw=1,
                                  transform=fig.transFigure))
    T(x0 + .018, .173, hd, color=BLUE if hi else DIM, fontsize=11.5, fontweight='bold', va='top')
    for k, it in enumerate(items):
        T(x0 + .018, .149 - k * .0195, it, color=INK, fontsize=10.5, va='top')
for xa in (.328, .668):
    T(xa, .122, '→', color='#9ca3af', fontsize=20, ha='center', va='center')
T(.06, .03, 'github.com/nircaf/nEEG4speed', color=BLUE, fontsize=13.5, fontweight='semibold', va='center')
T(.94, .03, 'data: HMC sleep-staging PSG (PhysioNet) · 4 CPU cores · median of 3 runs (whole night: 1) · MIT / Apache-2.0',
  color=DIM, fontsize=9.5, ha='right', va='center')
fig.savefig(Path(__file__).with_name('neeg4speed-linkedin.png'), facecolor='white')
