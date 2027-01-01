Tested on real sleep recordings, not only synthetic files.

nEEG4speed is my open-source Rust rewrite of a Python EEG pipeline (MNE, YASA, PyPREP, AutoReject, NeuroKit2). It cleans the EEG, stages sleep, computes heartbeat-evoked potentials and extracts ~500 features, and it must give the same numbers as Python.

I ran it against the Python stack on 20 full-night recordings from the public HMC sleep-staging dataset on PhysioNet: 151 hours of PSG, same machine, same work, each timing the median of 3 runs.

Speed and resources:
• Light-sleep HEP, 20 nights: 6.0 min in Python, 1.7 min in nEEG4speed (3.6× faster)
• Wake HEP, 20 nights: 6.1 min, 1.4 min (4.5× faster)
• 2.2× less CPU time, half the memory (5.7 GB down to 2.8 GB)

Accuracy, checked on ~98 million output values:
• In --exact mode, all 20 light-sleep nights match Python to within 4e-14
• The default mode is faster and stays within 0.2 %
• 16 of 20 wake nights match closely. On the other 4, the pipeline is decided by rounding, in Python too. On one of them, nudging the input by one part in a trillion changes Python's own output by exactly as much as it differs from nEEG4speed.

Real data also caught 3 bugs that synthetic files never triggered (a crash, a numerically unstable check, an R-peak tie-break). They are fixed, and the details are in VALIDATION.md.

On full 7-hour nights the speed-up is about 4×, lower than the 8× on shorter synthetic files, because whole-night sleep staging dominates.

Code, benchmark script and raw results: github.com/nircaf/nEEG4speed

#EEG #SleepResearch #Neuroscience #RustLang #OpenSource #AIagents
