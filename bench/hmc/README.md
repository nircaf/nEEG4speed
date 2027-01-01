# Real-PSG benchmark: HMC sleep-staging dataset

Head-to-head runs of nEEG4speed against the Python reference on the
[HMC sleep-staging PSG](https://physionet.org/content/hmc-sleep-staging/1.1/) recordings (PhysioNet): 256 Hz,
about 7 h per night, four EEG channels (F4-M1, C4-M1, O2-M1, C3-M2) plus EMG, EOG and ECG. Channel labels were
shortened to F4, C4, O2, C3, EMG, EOG, E2, ECG by rewriting the EDF header only.

| File | Workload | Data | Repeats |
|---|---|---|---|
| `light.json` | `run` light-sleep HEP (default, `--exact`, 1 thread, full) | 20 nights, 151 h | median of 3 |
| `wake.json` | `run` wake HEP (same modes) | 20 nights, 151 h | median of 3 |
| `rec.json` | `recordings` whole-night cleaning + features, per one-hour chunk | 10 of the 20 nights, 73 h | 1 |

The whole-night workload uses 10 nights and one repeat because the Python reference pickles every cleaned hour
(about 12 GB for 20 nights), which did not fit the benchmark machine's disk.

Machine: Intel Xeon 2.1 GHz, 4 cores, 16 GiB. Python: mne 1.13.2, yasa 0.6.5, pyprep 0.9.0, autoreject 0.5.2,
neurokit2 0.3.0, numpy 2.1.3, scipy 1.15.3. The per-value arrays were dropped from these copies to keep them small.

```sh
NEEG4SPEED_PY_REFERENCE=/path/to/reference python bench/benchmark.py --work W --run HMC:light_sleep --repeats 3
NEEG4SPEED_PY_REFERENCE=/path/to/reference python bench/benchmark.py --work W --run HMC:W --repeats 3
NEEG4SPEED_PY_REFERENCE=/path/to/reference python bench/benchmark.py --work W --recordings HMC10 --repeats 1
```

What differs from Python on these nights, and why, is in [VALIDATION.md](../../VALIDATION.md) (items 5 to 9 of
"What cannot be bit-identical", and "Real PSG, whole nights").
