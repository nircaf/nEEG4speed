# Explainer video

`neeg4speed-explainer.mp4`: about 110 seconds, 1920×1080, 30 fps, no audio (made for LinkedIn feeds,
where video autoplays muted, and for the repository README).

It is made with [Manim Community Edition](https://www.manim.community/), the open-source animation
library that grew out of 3Blue1Brown's. It is one continuous 3-D scene:

1. raw EEG with an artifact, then the cleaned EEG, ECG and R-peaks
2. the traces fold into power spectra (band power, PSWE threshold)
3. every heartbeat stacked in depth (x = time from R-peak, y = beat, z = µV), collapsing into the HEP
4. scalp topography of the cardiac field (CFA r²), lifted into a 3-D landscape (z = r²), flattened by
   the patient-specific cleaning
5. the same values on the cortex (fsaverage brain)
6. total time, CPU time and peak memory against the Python stack, then per workload as 3-D bars
7. scaling with recording length, accuracy on a log scale, capabilities, links

Every value drawn comes from nEEG4speed itself. The EEG, HEP and cardiac-field numbers come from a
`neeg4speed run` on the synthetic 19-channel test recording. The benchmark numbers come from
`bench/results.json` and `bench/scaling.json`. The brain is FreeSurfer's fsaverage5 pial surface
(shipped inside `nilearn`), reduced to its icosahedron-4 vertices. The cortex panel shows electrode
values projected onto the brain for illustration; it is not a source reconstruction.

## Square cut for LinkedIn

`neeg4speed-square.mp4`: about 51 seconds, 1080×1080, 30 fps. It keeps only the main points:
raw → clean EEG, heartbeats in 3-D, the scalp cardiac field lifted and removed, the cortex, time /
CPU / memory side by side, accuracy, and the link. Source: `square.py`.

```bash
manim -r 1080,1080 --frame_rate 30 docs/video/square.py Square
```

## 3-D film (Blender)

`neeg4speed-film.mp4`: 30 seconds, 1920×1080, 24 fps, built and rendered in Blender (EEVEE with bloom,
soft shadows and depth of field). One idea per shot, each in its own part of the scene. All text and the
timing read-out are drawn over the frames afterwards (`blender/film_overlay.py`), never inside the scene.

1. one neuron: dendrites, a myelinated axon and its terminals; an action potential runs down the axon
2. a chain of neurons, each axon ending on the next cell body; the impulse hops from cell to cell
3. the brain with its EEG electrodes
4. the heart beating below the brain; each beat travels up to it (the ECG)
5. an EEG cable and an ECG cable lead to a processor
6. the Python stack runs the job (one core, slow data), its timer counting to 314 s
7. nEEG4speed runs the same job on the same clock (all cores, fast data) and finishes at 39 s: 8.1× faster;
   then 3.4× less CPU time and 2.0× less memory
8. the name, the accuracy figure and the link

```bash
python3 docs/video/blender/prepare_assets.py               # -> blender/assets.json
bash docs/video/blender/render_film.sh /tmp/film           # ~4 h on 4 CPU cores with no GPU; minutes with one
```

The processor is illustrative: Python lights one core, nEEG4speed all four. Measured CPU time divided by
wall time is about 1.3 cores for the Python stack and 3.1 for nEEG4speed, which still uses 3.4× less CPU
time in total.

## Rebuild

```bash
pip install manim nilearn nibabel mne pandas pyarrow scipy      # manim needs Cairo + Pango (libpango1.0-dev)
neeg4speed run bench_data/SYN2 -o vid_run --stage W            # any 19-channel recording with ECG
python3 docs/video/prepare_data.py vid_run bench_data/SYN2/SYN2-001.edf   # -> video_data.npz
bash docs/video/render.sh /tmp/manim_media                     # 4 parts in parallel, joined losslessly
```

`manim -qm docs/video/explainer.py Explainer` renders the whole film in one pass at 720p for previews.
The cortex section dominates the render time (10,240 shaded triangles per frame).
