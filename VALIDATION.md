# Validation: Rust vs Python

> **Latest head-to-head benchmark** (time, CPU, memory and value-by-value accuracy on 26 million outputs): [bench/results.md](bench/results.md).
> The timings in the tables below come from earlier development runs, measured inside the Python process.

These tests compare the Rust pipeline with the original Python pipeline:
`HEP_parquet_generation.py`, then `edf_cleaning.clean_mne_raw`, then
`6_hep_group_comparison._process_patient_worker`.

Python reference environment: mne 1.13.2, yasa 0.6.5 (with yasa 0.7 `find_stage_epochs` breaks), pyprep 0.9.0,
autoreject 0.5.2, wfdb 6.3.0, neurokit2 0.3.0, pynapple 0.8.5, scipy 1.18.1, numpy 2.5.3.
Machine: 4 vCPU (AVX-512).

## End-to-end (EDF in, cleaned segment and HEP out)

`validation/e2e_compare.sh` runs `neeg4speed run` and compares its output with
`run_python_reference.py` dumps. It checks the cleaned segments against the Python pickles, and the HEP, ECG-HEP and
R-peaks against the worker outputs.

| Recording | Stage | Segment (channels × samples) | Segment max rel. diff | HEP / ECG-HEP max rel. diff | Discrete outputs* | Python | Rust | Speed-up |
|---|---|---|---|---|---|---|---|---|
| SYN-001 (12 EEG, 512 Hz, 2 h) | light_sleep | 17 × 230403 | 1.6e-15 | 4.8e-15 / 4.4e-15 | identical | 19.7 s | 5.3 s | 3.7× |
| SYN-001 | W | 17 × 307203 | 2.0e-15 | 1.7e-15 / 1.4e-15 | identical | 19.2 s | 6.1 s | 3.2× |
| SYN2-001 (19 EEG, 2.5 h) | W | 24 × 307203 | 1.4e-15 | 2.2e-15 / 1.3e-15 | identical | 47.7 s | 13.6 s | 3.5× |
| SYN2-001 | N3 | no N3 found; tracker `no_segments` in both | – | – | identical | 30.3 s | 6.8 s | 4.4× |
| MULTI-001 (19 EEG, 500 Hz, 60 Hz line) + MULTI-002 (12 EEG, 256 Hz) | light_sleep | 24 × 230403, 17 × 245763 | 2.3e-15 | 3.5e-15 / 3.3e-15 | identical | 45.4 s | 18.1 s | 2.5× |

\* Discrete outputs are the line frequency, the channel renames and types, the staging candidates and the per-electrode
longest streaks, the chosen electrode, the stage counts and the segment start and end. For cleaning they are the
bad channels from each detector, the PREP outcome, the AutoReject thresholds and bad epochs, and the output channel
order and types. For HEP they are the R-peaks, the RR-cleaning log, the kept windows and the flipped channels.
The `run_status.json` reasons are compared too.

The INFO log lines that describe decisions (electrodes, streaks, stage counts, segment times, snip percentage,
patient summaries) are identical to Python's log, line for line.

`--jobs 2` gives the same outputs; MULTI drops to 16.9 s.

**Update: the cleaned segments are now bit-identical.** Two fixes made this possible. The pocketfft
port now covers every FFT length (generic radix passes and Bluestein), so the 500 Hz resample no
longer falls back to rustfft. `np_sum` now uses numpy's 8192-element blocked pairwise reduction.

| Recording | Stage | Segment max rel. diff | HEP / ECG-HEP max rel. diff | Rust |
|---|---|---|---|---|
| SYN-001 | light_sleep | **0** (bit-identical) | 3.6e-15 / 3.1e-15 | 4.0 s |
| MULTI-001 + MULTI-002 | light_sleep | **0** (bit-identical, both) | 2.9e-15 / 2.8e-15 | 11.8 s |

YASA features, probabilities and labels on MULTI-001 are now bit-identical too (before this, `nzc`
differed by 1 in some epochs and the probabilities by up to 6e-3). The remaining HEP differences of
about 3e-15 come from the HEP stage's own reductions.

## Per-stage checks (by each porting step; tools in `src/bin/*_check.rs`)

* **Preprocessing** (EDF read, line-frequency detection, notch, band-pass, resample to 256 Hz, rename): bit-identical to MNE.
  This holds because the FFT is a port of pocketfft (scipy's FFT library) that gives the same bits, and the
  complex multiplies round like numpy's FMA-based ones.
* **YASA** (4 runs: light_sleep, W ×2, N3): `prep_for_yasa` output bit-identical; all 116 float32 features identical;
  probabilities and labels identical; the electrode, streak and segment choice is identical.
* **clean_mne_raw** (5 synthetic inputs with 12 and 19 EEG channels, flat, noisy and swapped channels): every
  NoisyChannels bad set, every RANSAC decision (seeded), every PREP outcome and every AutoReject consensus,
  `n_interpolate` and bad epoch is identical. The output differs by at most 2.6e-12 relative.
* **HEP** (the reference patient plus 24 edge cases: inverted ECG, edge R-peaks, short or flat or noisy ECG,
  sampling rates of 200, 250 and 500 Hz, other montages): R-peaks, keep masks, flipped channels, the log and the
  None-vs-result outcome are all identical. The waveforms differ by at most 9e-14 relative.

## What cannot be bit-identical, and why

1. **Floating-point rounding (~1e-15 relative).** Some operations in numpy, BLAS and LAPACK do their arithmetic in a
   different order than the Rust code: matrix products, pseudo-inverses, `lfilter_zi`'s LU solve, and the
   least-squares fit in savgol. That leaves differences of about 1 ulp, which never changed a decision in these tests.
2. **RANSAC (PyPREP).** `edf_cleaning` creates `NoisyChannels` without a seed, so Python's own result depends on the
   OS-seeded global RNG and can change between Python runs. Rust uses an exact copy of numpy's legacy MT19937 with
   seed 0, so it matches Python whenever Python is seeded the same way. On these inputs the final bad set was the same
   for every seed tried.
3. **AutoReject's Bayesian optimisation.** The Gaussian-process kernel matrix is nearly singular (condition number
   about 4e11), so the proposed thresholds depend on LAPACK's exact rounding. This also differs between machines
   running Python. The chosen thresholds agreed to about 1e-12 and the bad epochs were identical on every input,
   but that is not guaranteed for every recording. Setting `NEEG4SPEED_SCIPY_OPENBLAS` / `NEEG4SPEED_NUMPY_OPENBLAS` to
   the OpenBLAS libraries that ship with scipy and numpy makes Rust call the same LAPACK routines.
4. **CPU-dependent numpy kernels.** numpy's `exp` (SVML), its dot product (the OpenBLAS AVX-512 kernel) and its FMA
   use depend on the CPU. The Rust code reproduces the AVX-512, FMA-enabled behaviour. On older CPUs, Python itself
   would differ from these results at the ulp level.
5. **PyPREP's high-frequency-noise z-score on low-passed recordings.** The z-score divides each channel's
   "noisiness" (the ratio of its >50 Hz to <50 Hz amplitude) by the spread across channels. On PSG recorded with an
   acquisition low-pass (the HMC sleep-staging set has ~1e-9 of its power above 50 Hz) and with few EEG channels,
   the re-referenced channels can have noisiness values that agree to 13 digits. The spread is then rounding noise
   and so are the z-scores: scaling the input by 1 + 1e-12, which the pipeline cancels when it standardises each
   channel, moves Python's own z for one channel from 6.45 (flagged bad) to -0.10. Whether a channel is flagged is
   therefore decided by the last bits of a filter sum, in Python too. nEEG4speed treats a spread smaller than
   1e-9 of the median as "no outlier" (z = 0). This changes nothing on recordings where PyPREP's answer is
   reproducible, and it is why some HMC nights differed from Python before the guard (up to 4 % in the cleaned
   segment, from a channel that only one side interpolated). On one HMC wake night Python's rounding flags a
   channel that the guard does not. There, Python scaled by 1 + 1e-12 differs from unscaled Python by 1.9012 %,
   exactly as much as nEEG4speed does.
6. **R-peaks on clipped beats.** `clean_ecg_high_fidelity` clips samples beyond 5 SD, which gives very tall
   R-waves a flat top. `correct_peaks` then takes the argmax of (ECG minus its moving average) over that plateau,
   where several samples can hold exactly the same value, so the choice rests on the last bit of the
   band-pass. That band-pass's `lfilter_zi` is a 4x4 solve that a 0.5 Hz cut-off makes ill-conditioned: the
   pure-Rust LU differs from numpy's LAPACK by ~1e-12, which moved one beat by 1-5 samples on 2 of 20 HMC nights.
   With `NEEG4SPEED_NUMPY_OPENBLAS` set, the filter goes through numpy's own `dgesv` and the R-peaks, the ECG and
   the HEP are bit-identical to Python on those nights. `bench/benchmark.py` sets both OpenBLAS variables when
   numpy and scipy are installed.
7. **Every EEG channel flagged bad.** With only four EEG channels (typical PSG), `fix_bad_eeg_channels` can
   flag all of them. MNE's `interpolate_bads` then has no good channel to interpolate from and returns zeros
   without an error; PyPREP finds every channel flat, fails on an empty reference-channel pick, and
   `clean_mne_raw` continues with the zeros. nEEG4speed does the same, so such a subject's cleaned EEG is all
   zeros in both (2 of 20 HMC nights). This is how the Python pipeline behaves, not a sensible result: treat
   these subjects as failed cleaning.
8. **Three of four EEG channels rebuilt from the fourth.** When `fix_bad_eeg_channels` flags three of a PSG's four
   EEG channels, MNE rebuilds them from the one left, so all four become near-copies. PyPREP then fails, as in
   Python, and AutoReject runs on channels whose epoch peak-to-peak values tie at the last bit. AutoReject's
   thresholds are themselves epoch peak-to-peak values, so one epoch out of 600 sits exactly on its threshold and
   was rejected by one side only on 3 of 20 HMC wake nights (up to 2 % in that 2-second stretch of the cleaned
   segment). The thresholds themselves agree to 6e-16. Such a recording has effectively one EEG channel; treat it
   as failed cleaning.
9. **Exactly constant windows in the feature step.** `eeg_data_to_features` computes each 5 s window's mean power
   frequency as `sum(p * f) / sum(p)`. Where the cleaned EEG is exactly constant for a whole window (seen at the
   start of an HMC hour), Python's PSD is exactly 0 and the ratio is 0/0 = NaN, which makes the channel's
   `mean_mpf` NaN. The same stretch in nEEG4speed's cleaned data varies in the last bit (the cleaned hours agree
   to 2e-13), so its PSD is about 1e-40 and the mean is finite. Given Python's own cleaned data, nEEG4speed's
   features are bit-identical, NaN included.
10. **Output container.** The cleaned segments are written as Parquet (one float64 column per channel, plus
   key-value metadata for sfreq, types and source) instead of pickled `mne.io.Raw` objects.
   `validation/pickle_to_segment_parquet.py` converts existing pickles, so Rust can resume from or re-run HEP on
   segments that Python produced.

## Reproduce

```bash
python validation/make_synthetic_edf.py data/EDF_Format/SYN/SYN-001.edf
python validation/run_python_reference.py --edf-root data/EDF_Format/SYN --stage light_sleep \
       --workdir pyref --dump pyref/py_dump
cargo build --release
validation/e2e_compare.sh target/release/neeg4speed /tmp/rust_out data/EDF_Format/SYN:light_sleep:pyref
```

## ICA variant of the HEP worker (`apply_ica=True`, `src/ica/`)

Ports `_apply_ica_ecg_removal` and the ICA path of `_process_patient_worker`: 1–100 Hz copy +
standard_1020 montage + CAR, `mne.preprocessing.ICA(method='picard', fit_params=dict(ortho=False,
extended=True), random_state=42, max_iter=500)` (python-picard 0.8.3; production uses picard when it is
installed), `find_bads_ecg(method='correlation')` with the top-score fallback, ICLabel
(mne_icalabel 0.10.0 features + the ONNX network weights exported by
`validation/export_iclabel_weights.py` to `assets/iclabel/`), `ica.apply`, then the normal HEP worker.

Note: the Python worker excludes ICLabel labels in `{'muscle', 'eye', 'heart', 'line_noise',
'channel_noise'}`, but mne_icalabel returns `'muscle artifact'`, `'eye blink'`, `'heart beat'`,
`'line noise'`, `'channel noise'`. No label ever matches, so ICLabel never adds an exclusion in Python.
The port reproduces this; the labels and probabilities are still reported in `IcaReport`.
(Had a label matched, the worker's `max(prob) > 0.5` would raise, since `prob` is a scalar, and the
worker would fall back to ECG-only, so the intended ICLabel step never ran in Python. Reported by
Saber Graf.)

Corrected mode: `--ica --ica-corrected` also writes `hep_ica_corrected/` and
`features/hep/*_hep_ica_corrected_features.parquet` from the same ICA fit, removing in addition every
component whose ICLabel class is `'muscle artifact'`, `'eye blink'`, `'heart beat'`, `'line noise'`
or `'channel noise'` with probability > 0.5 (the worker's intent). `hep_ica/` stays identical to
Python (checked byte for byte with and without the flag). The ICA component table gains
`iclabel_artefact_corrected` and `excluded_corrected`. To measure the effect on a cohort:
`python validation/compare_ica_iclabel.py OUT --stage W` (per patient: extra components removed and
their labels; per channel: RMS change of the HEP, change of the 200-400 ms mean, correlation).

Reference: `validation/ica_reference.py` (runs the real worker with spies), compared by
`src/bin/ica_check.rs`. Results (all four test segments, Python-cleaned pickles at 256 Hz):

| Segment | EEG / comps | picard iters Py / Rust | ECG inds | excluded | labels | unmixing max rel | ICLabel prob max abs | cleaned EEG max rel | HEP max rel | ECG-HEP max rel |
|---|---|---|---|---|---|---|---|---|---|---|
| SYN-001 light | 12 / 11 | 106 / 106 | [] (fallback 0) | [0] = | identical | 3.6e-7 | 7.3e-7 | 6.5e-8 | 1.3e-9 | 3.1e-15 |
| MULTI-001 light | 19 / 15 | 228 / 246 | [0] = | [0] = | identical | 1.2e-3 | 1.6e-3 | 1.3e-4 | 2.4e-6 | 1.3e-15 |
| MULTI-002 light | 12 / 11 | 101 / 104 | [] (fallback 0) | [0] = | identical | 4.0e-4 | 3.9e-4 | 2.9e-5 | 2.2e-7 | 2.8e-15 |
| SYN2-001 W | 19 / 15 | 153 / 154 | [0] = | [0] = | identical | 3.6e-4 | 2.9e-4 | 2.8e-5 | 4.5e-7 | 2.7e-15 |

Pre-whitener and PCA mean are bit-identical; PCA explained variance agrees to 3e-15 and PCA
components to 5e-13. Component order and signs after MNE's variance sort are identical in every case.
The `[ICA] ...` lines, R-peaks and flipped channels are identical.

What is not exact: picard is an iterative L-BFGS solver stopped at a gradient norm of 1e-7. Its
statistics are sums over ~2e5 samples, which Rust accumulates in a different order from
numpy/OpenBLAS (and Rust's tanh/exp differ from numpy's SIMD versions by an ulp). These 1e-16 differences
change the line-search path, so the iteration counts differ by up to 8 % and the final unmixing
matrices agree only to the solver tolerance divided by the conditioning of the problem. The synthetic
sources are close to Gaussian, so that is 1e-7 to 1e-3. Running the Rust picard on Python's exact whitened input
gives the same spread (1e-8 to 1.3e-3), so the spread comes from the solver's sensitivity and is not a
porting error. The ICLabel network runs in float32 (onnxruntime in Python), so its probabilities
differ by float32 rounding on top of the feature differences.

Timing (machine shared, load average 8–10 on 4 cores, dev build): whole ICA step Rust 11–54 s vs
Python 12–47 s; picard alone Rust 8–32 s vs Python 11–44 s. Under this load each process gets roughly
one core, so the Rust timings show almost no gain from parallelism. The cost is dominated by the
`exp`/`log1p` calls in the loss (glibc scalar; numpy uses SIMD), and ICLabel's convolutions take
3–6 s against 1–2 s for onnxruntime.

Reproduce:
```bash
python validation/ica_reference.py --pkl SEG.pkl --out ref_dir
python validation/pickle_to_segment_parquet.py SEG.pkl seg.parquet
cargo run --bin ica_check -- seg.parquet ref_dir
```

## Brain-heart coupling and network features (`src/features/{brain_heart,network,nk}.rs`)

References: `validation/network_reference.py` and `validation/brain_heart_reference.py` (real
`compute_brain_heart_coupling`, networkx 3.7, neurokit2 0.3.0), compared by
`src/bin/brain_heart_check.rs {graphs|network|bh}`.

* **networkx ports** (transitivity, global efficiency, degree assortativity, label-propagation modularity): 600/600 random and edge-case graphs give identical values and communities.
* **`compute_network_features`**: 40 random EEG windows × 5 bands are bit-identical, including zero-variance channels, duplicate channels and NaNs.
* **`compute_brain_heart_coupling`**: 15 cases, including 250/500 Hz, an inverted ECG, NaN gaps, several EDFs averaged and step 2.5 s. R-peaks, quality masks and every window of every band table are bit-identical. The flat-ECG, no-ECG and no-EEG cases fail or skip the same way as Python.
* **Not exact:** the only difference is scipy's `lfilter_zi`, which solves an ill-conditioned system with OpenBLAS. It changes the start transient of the cleaned ECG by up to 2e-8 relative, and no output changes. Setting `NEEG4SPEED_NUMPY_OPENBLAS=<numpy.libs/libscipy_openblas64_*.so>` loads numpy's own solver and makes it exact.
* **Speed:** 0.15–0.6 s in Rust vs 44–256 s in Python per patient.

## Whole-recording features (`recordings` subcommand; `src/features/{eeg_features,recording}.rs`)

Reference: `validation/eeg_features_reference.py` (real `edf_cleaning.process_file` and
`eeg_data_to_features`), compared by `src/bin/features_check.rs {features|edfmeta|recording|fft}`
and by the `neeg4speed recordings` CLI.

* **`eeg_data_to_features` on the same cleaned data:** every column (299–460 per row) and every per-window PSD/MPF value is bit-identical, with the same key order and int/float types.
* **EDF header metadata** (MNE `raw.info` keys, annotations repr, highpass/lowpass, meas_date): identical on all fixtures.
* **End-to-end from raw EDF** (`neeg4speed recordings`):

| Recording | Rows | Columns and dtypes | Worst relative diff | Rust | Python |
|---|---|---|---|---|---|
| FEAT-001 (25 min, 12 EEG) | 1 | identical (314) | 1.4e-12 (median) | 4.9 s | 67 s |
| SYN-REC (65 min, 200 Hz, 19 EEG, synthetic) | 2 chunks | identical (478) | 5.5e-13 (skewness) | 38 s | 494 s |
| SYN-001 (>60 min) | 2 chunks | identical (317) | 5.9e-12 (kurtosis) | 31 s | 388 s |

  Those differences came from the 1e-15 cleaning differences propagating through higher moments. Since the
  `np_sum` / FFT fixes, the FEAT-001 row is **bit-identical** (all 314 columns, worst relative diff 0). Channel means of zero-mean cleaned EEG are rounding noise, so they are scored relative to the channel standard deviation (worst 2.5e-16).

* **Real PSG, whole nights** (10 HMC nights, 73 h, 78 one-hour chunks; `bench/hmc/rec.json`): 59 of 78 chunks agree
  within 6.5e-8 relative (median 6e-12). In the other 19, a cleaning decision is taken at the 13th to 16th digit,
  and each of the 19 was traced with `dump_clean_intermediates.py` and `clean_check`:

  | Cause | Chunks | Signature | Python under 1e-13 input noise |
  |---|---:|---|---|
  | PyPREP HF-noise degeneracy (item 5): Python flags one channel after re-referencing | 8 | every channel's noisiness agrees to 12-13 digits | flag gone in 4 of 4 runs (HMC025 h5, HMC057 h7) and 3 of 4 (HMC057 h6) |
  | Three channels rebuilt from the fourth (item 8): one AutoReject epoch on its threshold | 8 | thresholds agree to 4-6e-16; the epoch's peak-to-peak equals the threshold to 4e-16 | tie: not decidable |
  | Cleaned hour agrees to 2e-13, a feature divides 0 by 0 or counts on a threshold (item 9) | 3 | NaN `mean_mpf` in Python only; PSWE counts differ by a few events | – |

  With 16+ EEG channels these ties are rare; PSG with four EEG channels, two of them often rebuilt, hits them in
  about a quarter of the hours. Speed on the same 10 nights: Python 2609 s, nEEG4speed 405 s (6.4×), CPU 2767 s
  against 709 s, peak memory 2.0 GiB against 1.2 GiB.

## Research tables written by the pipeline

Validated per family in `RESEARCH_FEATURES.md` (`src/bin/research_check.rs` against neurokit2 / yasa / antropy). Running them inside `neeg4speed run` leaves the stage outputs unchanged: SYN light_sleep segment max_rel 1.63e-15, HEP 4.75e-15, identical decisions.

## Patient-specific CFAR (`src/hep/cfar.rs`)

The CFAR is a new cleaning step and is checked against the reference functions of
the reference patient-specific CFAR implementation (re-implemented verbatim with numpy in
`validation/cfar_reference_check.py`) on the cleaned segment and R-peaks the pipeline saved:

| patient | EEG ch | beats | pattern \|cos\| vs `np.linalg.svd` | max abs diff | variance removed (py / rust) |
|---|---|---|---|---|---|
| SYN-001 | 12 | 544 | 0.999999999999999 | 4.4e-16 | 0.344248 / 0.344248 |
| MULTI-001 | 19 | 815 | 1.000000000000000 | 3.9e-16 | 0.114714 / 0.114714 |
| MULTI-002 | 12 | 992 | 1.000000000000000 | 2.8e-16 | 0.161074 / 0.161074 |

With CFAR on (the default), `validation/compare_hep_outputs.py` compares `kind = hep_raw` with the Python
HEP; the end-to-end results above are unchanged (segments max_rel 0, HEP ≤ 3.6e-15).

```bash
python3 validation/cfar_reference_check.py OUT MULTI light_sleep MULTI-001
```

## Input formats (`src/formats.rs`)

The same synthetic recording, converted with `neeg4speed convert`, gives these results compared with the EDF run:

| input | HEP / ECG-HEP max rel. diff vs EDF | R-peaks | recording features (worst of 291 signal features) |
|---|---|---|---|
| CSV (`%.17g`-exact µV text) | 2.9e-15 | identical (544) | 1.7e-12 |
| BrainVision IEEE_FLOAT_32 | 3.4e-10 (float32 storage) | identical (544) | 5.8e-5 (a median) |

Header-derived columns (file size, EDF header filter settings, measurement date, annotation count) differ by
construction. Means of zero-mean signals (about 1e-23 V) differ only by round-off. Unit tests cover BrainVision and
text round trips and text variants (tab, whitespace, `#` header lines, time column in s or ms).

## Segment-local processing (default) and `--exact`

Over the whole night the sleep pipeline needs only what staging reads: each candidate electrode's own filtered row,
the EOG/EMG channels staging can pick (`EOG+`, `LOC`, `ROC`, `EMG1+`, `EMG2+`) and the ECG. Every other channel (other
EEG, the candidates' unfiltered rows, EMG/EOG channels staging does not use, misc channels) is used only inside the
selected segment. By default nEEG4speed processes those channels over the segment ±300 s, not over the whole recording
(`NEEG4SPEED_DEFER_PAD` sets the padding in seconds). The ECG stays on the full-length path, so R-peaks are unchanged:

- **Filters.** The FIR filters reach about 7 s, so inside the window their output equals the full-length output.
- **Resampling.** The window starts on a whole second and its FFT padding is chosen congruent to the full-length
  padding modulo 2q (for the ratio p/q), so the resampled samples fall exactly on the full-length grid.
- **What remains.** The only remaining effect is from data more than 300 s away, which a global FFT resampler
  weights very weakly.
- **Which recordings.** It applies at native rates of 256·2ᵏ Hz. Other rates (for example 500 Hz) fall back to
  the exact path automatically.

Differences from `--exact` (and therefore from Python) on the benchmark recordings. Every discrete output (bad
channels, rejected epochs, R-peaks, segment choice) was identical in every case.

| padding | cleaned segment, median rel. | cleaned segment, max rel. | HEP max rel. |
|---|---:|---:|---:|
| 30 s | – | – | 9e-8 |
| 120 s | – | – | 4.9e-8 |
| **300 s (default)** | 5e-10 | 4e-6 to 1.1e-5 (edge samples) | ≤ 2e-7 |
| `--exact` | 0 | 0 | 0 |

Since the staging candidates' unfiltered rows and the non-EEG channels were added to the segment-local set, on
real PSG (HMC, 3 nights, light sleep) the cleaned segment differs from `--exact` by at most 7e-5 relative (the level the
default mode already had on the same nights), EOG/EMG columns by at most 2e-5 (slow drift that the 0.5 Hz high-pass
leaves is resampled differently in a window; a wider pad does not reduce it), the HEP by at most 5e-8, and R-peaks not
at all. Staging on one 7-hour night took 2.5 s instead of 4.5 s on one thread, and 1.1 to 1.5 s instead of 2.1 s on 4.
The network metrics of the brain-heart tables threshold a connectivity graph, so they can flip under such differences;
use `--exact` when those must match Python.

In the head-to-head benchmark ([bench/results.md](bench/results.md)) the default mode takes 9.5 s on SYN2 (2.5 h,
19 EEG channels), against 14.2 s with `--exact` and 69 s for Python. Peak memory is 1.7 GiB, against 1.8 GiB and
4.1 GiB.

The largest differences sit in the first and last few samples of the segment, on channels that are interpolated
afterwards. They are 1,000 times below the 99.9 % accuracy bar. `--exact` keeps the bit-identical full-length path
for audits.

## Group statistics (`stats` subcommand; `src/stats/`)

`validation/validate_stats.py` builds synthetic cohorts, runs `neeg4speed stats` and recomputes every
reported number with scipy 1.15 / statsmodels 0.15: Shapiro-Wilk, Brown-Forsythe, Welch t, Mann-Whitney U
(exact and asymptotic branches), Hedges' g, rank-biserial r, Kruskal-Wallis, Welch ANOVA
(`anova_oneway(use_var="unequal")`), ANCOVA F / p / adjusted difference and CI (`smf.ols` +
`compare_f_test`), paired t, Wilcoxon signed-rank (exact, permutation-with-ties and asymptotic
branches), post hoc tests, Spearman ρ, Benjamini-Hochberg and Holm, χ² / Fisher exact for Table 1.

| design | checked |
|---|---|
| 2 groups (40 / 35), covariates age + sex, correlation with a score | ✓ |
| 3 groups (25 / 22 / 20), covariate, post hoc | ✓ |
| small samples with ties (7 / 6) and without (6 / 5) | ✓ |
| paired pre / post: n = 30, n = 12 with ties, n = 60 | ✓ |

Result: 695 of 695 values agree (rtol 1e-6; Shapiro-Wilk p within 1e-4, as scipy uses a 7-digit normal quantile).

```bash
python3 validation/validate_stats.py --bin target/release/neeg4speed
```

## PSWE (`src/features/pswe.rs`)

Unit tests check the median-frequency interpolation and detection of a synthetic 3 Hz burst (onset,
offset, spatial extent, global event, rates). There is no Python reference implementation of this
detector to compare against, so its definition is written out in the module docs and the file metadata.
