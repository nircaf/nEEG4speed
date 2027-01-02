"""Promotional LinkedIn image for nEEG4speed.

Every number comes from bench/siena/wake.json (bench/benchmark.py on 6 Siena Scalp EEG recordings, 27 EEG channels,
4 CPU cores, median of 3 runs). The cohort line scales the measured per-recording time to 500 recordings.
Run from this folder: python make_promo.py
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

BENCH = Path(__file__).resolve().parents[2] / "bench"
w = json.load(open(BENCH / "siena" / "wake.json"))["workloads"][0]
py, rs = w["python"], w["neeg4speed"]
speed = py["wall_s"] / rs["wall_s"]
mem = py["peak_mib"] / rs["peak_mib"]
n = w["recordings"]
COHORT = 500
coh_py_h = py["wall_s"] / n * COHORT / 3600
coh_rs_h = rs["wall_s"] / n * COHORT / 3600
values_m = w["accuracy_exact"]["summary"]["values_compared"] / 1e6

for f in fm.findSystemFonts('/usr/share/fonts/opentype/inter'):
    fm.fontManager.addfont(f)
mpl.rcParams['font.family'] = 'Inter'
INK, DIM, BLUE, DEEP, PY = '#0b1220', '#5b6473', '#2563eb', '#1e3a8a', '#c4c9d2'
MONO = 'DejaVu Sans Mono'

fig = plt.figure(figsize=(12, 15), dpi=200)
fig.patch.set_facecolor('white')
T = lambda x, y, s, **k: fig.text(x, y, s, **k)
box = lambda x, y, wd, ht, **k: fig.add_artist(FancyBboxPatch((x, y), wd, ht, transform=fig.transFigure,
                                                              boxstyle='round,pad=0,rounding_size=0.014', **k))

# ---- pill + headline
box(.06, .943, .3, .03, fc='#eff6ff', ec='#bfdbfe', lw=1.2)
T(.075, .958, 'NEW   ·   OPEN SOURCE   ·   BUILT IN RUST', color=BLUE, fontsize=12.5, fontweight='bold', va='center')
T(.06, .925, 'EEG analysis,', color=INK, fontsize=66, fontweight='black', va='top')
T(.06, .852, f'{speed:.1f}× faster.', color=BLUE, fontsize=66, fontweight='black', va='top')
T(.06, .772, 'The whole Python EEG research stack (MNE, YASA, PyPREP, AutoReject)\n'
             'rebuilt in Rust. Same results. A fraction of the time. One command.',
  color=DIM, fontsize=17, va='top', linespacing=1.45)

# ---- the race
T(.06, .698, f'27-channel clinical EEG · {n} recordings · {w["hours"]:.0f} hours', color=INK, fontsize=14,
  fontweight='bold', va='top')
x0, full = .235, .56
for y, lab, secs, col in [(.645, 'Python', py["wall_s"], PY), (.593, 'nEEG4speed', rs["wall_s"], BLUE)]:
    wd = full * secs / py["wall_s"]
    box(x0, y, wd, .04, fc=col, ec='none')
    T(x0 - .015, y + .02, lab, color=BLUE if col == BLUE else INK, fontsize=17, fontweight='bold', va='center', ha='right')
    T(x0 + wd + .015, y + .02, f'{secs / 60:.1f} min', color=BLUE if col == BLUE else DIM, fontsize=22,
      fontweight='black', va='center')

# ---- terminal
box(.06, .37, .88, .19, fc='#0f172a', ec='none')
for i, c in enumerate(['#ef4444', '#f59e0b', '#22c55e']):
    fig.add_artist(plt.Circle((.085 + i * .02, .543), .0055, color=c, transform=fig.transFigure))
lines = [('$ ', '#64748b', 'neeg4speed run ./recordings -o results', '#e2e8f0'),
         ('✓ ', '#22c55e', 'read EDF / BrainVision / CSV', '#cbd5e1'),
         ('✓ ', '#22c55e', 'sleep staging (YASA)', '#cbd5e1'),
         ('✓ ', '#22c55e', 'artefact cleaning (PyPREP + AutoReject)', '#cbd5e1'),
         ('✓ ', '#22c55e', 'heartbeat-evoked potentials, ~500 features', '#cbd5e1'),
         ('→ ', '#60a5fa', 'Parquet · CSV · figures · dashboard.html', '#93c5fd')]
for k, (p, pc, s, sc) in enumerate(lines):
    y = .518 - k * .0235
    T(.085, y, p, color=pc, fontsize=14.5, family=MONO, fontweight='bold', va='center')
    T(.11, y, s, color=sc, fontsize=14.5, family=MONO, va='center')
T(.915, .3985, f'done in {rs["wall_s"] / 60:.1f} min', color='#22c55e', fontsize=14.5, family=MONO, fontweight='bold',
  ha='right', va='center')

# ---- why it matters: 2x2 tiles
tiles = [('SAME ANSWERS', '12 digits', f'--exact matches Python value for value;\n{values_m:.0f} million outputs checked'),
         ('RUNS ON A LAPTOP', f'{mem:.1f}× less RAM',
          f'{rs["peak_mib"] / 1024:.1f} GiB where Python needs {py["peak_mib"] / 1024:.1f} GiB'),
         ('COHORTS OVER LUNCH', f'{coh_py_h:.1f} h → {coh_rs_h:.1f} h', f'{COHORT} recordings at the measured rate'),
         ('MADE FOR AI AGENTS', 'one binary', 'no Python or conda to install; tables\nand JSON that LLM tools can read')]
for i, (tag, big, sub) in enumerate(tiles):
    cx, cy = .06 + (i % 2) * .45, (.205 if i < 2 else .078)
    box(cx, cy, .43, .118, fc='#f8fafc', ec='#e2e8f0', lw=1.2)
    fig.add_artist(Rectangle((cx, cy + .018), .006, .082, color=BLUE, transform=fig.transFigure))
    T(cx + .03, cy + .103, tag, color=BLUE, fontsize=11.5, fontweight='bold', va='top')
    T(cx + .03, cy + .083, big, color=INK, fontsize=29, fontweight='black', va='top')
    T(cx + .03, cy + .038, sub, color=DIM, fontsize=11.2, va='top', linespacing=1.3)
T(.06, .348, 'Why researchers will want it', color=INK, fontsize=20, fontweight='black', va='top')

# ---- call to action
fig.add_artist(Rectangle((0, 0), 1, .06, color=DEEP, transform=fig.transFigure))
T(.06, .03, '★  github.com/nircaf/nEEG4speed', color='white', fontsize=20, fontweight='black', va='center')
T(.94, .038, 'free & open source · MIT / Apache-2.0', color='#bfdbfe', fontsize=11.5, ha='right', va='center')
T(.94, .02, 'benchmark: Siena Scalp EEG (PhysioNet) · 4 CPU cores · median of 3 runs', color='#93c5fd', fontsize=9.5,
  ha='right', va='center')
fig.savefig(Path(__file__).with_name('neeg4speed-promo.png'), facecolor='white')
