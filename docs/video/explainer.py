"""nEEG4speed explainer video (Manim Community Edition).

One continuous ThreeDScene: raw EEG -> cleaning -> spectra -> heartbeats stacked in depth -> HEP
-> scalp topography -> lifted into a 3-D landscape -> cortex -> time / CPU / memory benchmarks
-> per-workload 3-D bars -> scaling -> accuracy -> capabilities -> end card.

Every value drawn comes from docs/video/video_data.npz (built by prepare_data.py from a
`neeg4speed run` output directory and the committed benchmark JSON).

    manim -qh docs/video/explainer.py Explainer            # 1920x1080, 60 fps
    manim -qm docs/video/explainer.py Explainer            # 1280x720 preview
"""
from pathlib import Path

import numpy as np
from manim import (
    DEGREES, DOWN, LEFT, ORIGIN, OUT, PI, RIGHT, TAU, UL, UP, UR, DL, DR,
    AnimationGroup, Axes, Circle, Create, Dot, Dot3D, FadeIn, FadeOut, FadeTransform, GrowFromEdge,
    LaggedStart, Line, Line3D, NumberLine, Polygon, Prism, Rectangle, ReplacementTransform,
    Succession, Surface, Text, ThreeDAxes, ThreeDScene, Transform, VGroup, VMobject, Write,
    config, interpolate_color, rate_functions, smooth, there_and_back, ManimColor, Arrow, DashedLine,
    linear, Indicate, Flash, ApplyMethod, Uncreate, Wait, UpdateFromAlphaFunc,
)

DATA = np.load(Path(__file__).with_name("video_data.npz"))
config.background_color = "#0f1115"

FONT = "Inter"
BLUE = "#58C4DD"       # nEEG4speed
ORANGE = "#F47230"     # Python
YELLOW = "#FFD866"
TEAL = "#5CD0B3"
RED = "#FC6255"
GREY = "#8A8F98"
INK = "#ECECEC"
DIM = "#5A5F68"
VIRIDIS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]


def cmap(x, stops=VIRIDIS):
    x = float(np.clip(x, 0, 1)) * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    return interpolate_color(ManimColor(stops[i]), ManimColor(stops[i + 1]), x - i)


def T(s, size=28, color=INK, weight="NORMAL", **kw):
    return Text(s, font=FONT, font_size=size, color=color, weight=weight, **kw)


def sup(n):
    table = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return str(n).translate(table)


class Explainer(ThreeDScene):
    # ------------------------------------------------------------------ helpers
    def caption(self, num, title, sub=""):
        g = VGroup(T(f"{num}", 26, BLUE, weight="BOLD"), T(title, 30, INK, weight="BOLD")).arrange(RIGHT, buff=0.25)
        if sub:
            s = T(sub, 21, GREY)
            s.next_to(g, DOWN, aligned_edge=LEFT, buff=0.12)
            g = VGroup(g, s)
        g.to_corner(UL, buff=0.45)
        return g

    def fixed_in(self, *mobs):
        self.add_fixed_in_frame_mobjects(*mobs)
        self.remove(*mobs)

    def swap_caption(self, new, run_time=0.8):
        self.fixed_in(new)
        anims = [FadeIn(new, shift=0.2 * RIGHT)]
        if getattr(self, "cap", None) is not None:
            anims.insert(0, FadeOut(self.cap, shift=0.2 * LEFT))
        self.play(*anims, run_time=run_time)
        self.cap = new

    # ------------------------------------------------------------------ scene
    def construct(self):
        self.cap = None
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)
        self.title()
        traces, eeg_axes, extras = self.eeg()
        self.spectra(traces, eeg_axes, extras)
        self.heartbeats()
        surf_group = self.topography()
        self.brain(surf_group)
        self.benchmarks()
        self.scaling()
        self.accuracy()
        self.capabilities()
        self.end_card()

    # ------------------------------------------------------------------ 1 title
    def title(self):
        name = VGroup(T("n", 96, BLUE, weight="BOLD"), T("EEG", 96, INK, weight="BOLD"), T("4", 96, YELLOW, weight="BOLD"), T("speed", 96, INK, weight="BOLD")).arrange(RIGHT, buff=0.06, aligned_edge=DOWN)
        meaning = VGroup(T("native", 30, BLUE), T("EEG", 30, INK), T("for", 30, YELLOW), T("speed", 30, INK)).arrange(RIGHT, buff=0.22)
        meaning.next_to(name, DOWN, buff=0.45)
        tag = T("EEG analysis as one fast binary  ·  the same numbers as the Python stack", 24, GREY).next_to(meaning, DOWN, buff=0.5)
        self.play(LaggedStart(*[Write(m) for m in name], lag_ratio=0.25), run_time=1.6)
        self.play(LaggedStart(*[FadeIn(m, shift=0.25 * UP) for m in meaning], lag_ratio=0.15), run_time=1.0)
        # letters fly from the meaning to the name, showing the acronym
        arrows = VGroup()
        self.play(LaggedStart(*[Indicate(name[i], color=None, scale_factor=1.12) for i in range(4)], lag_ratio=0.2), FadeIn(tag), run_time=1.2)
        self.wait(1.0)
        self.play(FadeOut(VGroup(name, meaning, tag, arrows), shift=0.4 * UP), run_time=0.8)

    # ------------------------------------------------------------------ 2 raw and cleaned EEG
    def eeg(self):
        t = DATA["eeg_t"]
        ch = [str(c) for c in DATA["channels"]]
        n = len(ch)
        ax = Axes(x_range=[0, 8, 1], y_range=[0, n + 1, 1], x_length=10.6, y_length=5.7, axis_config={"color": DIM, "include_tip": False, "stroke_width": 2},
                  x_axis_config={"include_numbers": False}, y_axis_config={"include_ticks": False}).shift(0.35 * DOWN + 0.45 * RIGHT)
        xl = VGroup(*[T(str(i), 18, GREY).next_to(ax.c2p(i, 0), DOWN, buff=0.15) for i in range(0, 9, 2)])
        xlab = T("time (s)", 20, GREY).next_to(ax.x_axis, DOWN, buff=0.45)
        labels = VGroup(*[T(c, 15, GREY).next_to(ax.c2p(0, n - i), LEFT, buff=0.15) for i, c in enumerate(ch)])
        k_raw = 0.004 / ax.y_axis.get_unit_size() * 1.0          # 100 uV ~ 0.4 scene units
        k_cln = 0.012 / ax.y_axis.get_unit_size()

        def trace(sig, i, k, color):
            pts = [ax.c2p(tt, n - i + k * v) for tt, v in zip(t, sig)]
            return VMobject(stroke_width=1.6, stroke_color=color).set_points_as_corners(pts)

        raw = VGroup(*[trace(DATA["eeg_raw"][i] - DATA["eeg_raw"][i].mean(), i, k_raw, GREY) for i in range(n)])
        cln = VGroup(*[trace(DATA["eeg_clean"][i] - DATA["eeg_clean"][i].mean(), i, k_cln, interpolate_color(ManimColor(BLUE), ManimColor(TEAL), i / n)) for i in range(n)])
        bar_len = 0.4
        bar = Line(ORIGIN, bar_len * UP, color=INK, stroke_width=3).next_to(ax, RIGHT, buff=0.25).shift(1.2 * UP)
        bar_t = T(f"{0.4 / 0.004:.0f} µV", 18, INK).next_to(bar, RIGHT, buff=0.1)
        bar_t2 = T(f"{0.4 / 0.012:.0f} µV", 18, INK).move_to(bar_t, aligned_edge=LEFT)

        self.swap_caption(self.caption("1", "Raw EEG in", "EDF · BrainVision · CSV / TSV / TXT   (synthetic 19-channel test recording)"))
        self.play(Create(ax), FadeIn(labels), FadeIn(xl), FadeIn(xlab), run_time=0.9)
        self.play(LaggedStart(*[Create(r) for r in raw], lag_ratio=0.04), FadeIn(bar), FadeIn(bar_t), run_time=2.2, rate_func=linear)
        art = Rectangle(width=ax.c2p(6, 0)[0] - ax.c2p(4, 0)[0], height=ax.y_length, stroke_color=RED, stroke_width=3, fill_color=RED, fill_opacity=0.08)
        art.move_to(ax.c2p(5, (n + 1) / 2))
        art_t = T("artifact", 20, RED).next_to(art, UP, buff=0.08)
        self.play(Create(art), FadeIn(art_t), run_time=0.7)
        self.wait(0.4)
        self.swap_caption(self.caption("2", "Cleaned", "filters · bad channels (PyPREP) · bad epochs (AutoReject) · interpolation"))
        self.play(LaggedStart(*[Transform(r, c) for r, c in zip(raw, cln)], lag_ratio=0.03), Transform(bar_t, bar_t2), FadeOut(art), FadeOut(art_t), run_time=2.0)
        # ECG and R-peaks on top
        ecg = DATA["ecg"]
        ke = 0.6 / np.ptp(ecg)
        top = n + 0.75
        ecg_line = VMobject(stroke_width=2, stroke_color=RED).set_points_as_corners([ax.c2p(tt, top + ke * (v - np.median(ecg))) for tt, v in zip(t, ecg)])
        peaks = [i for i in range(1, len(ecg) - 1) if ecg[i] > ecg[i - 1] and ecg[i] >= ecg[i + 1] and ecg[i] > np.median(ecg) + 0.5 * np.ptp(ecg)]
        dots = VGroup(*[Dot(ax.c2p(t[i], top + ke * (ecg[i] - np.median(ecg))), radius=0.05, color=YELLOW) for i in peaks])
        ecg_l = T("ECG", 15, RED).next_to(ax.c2p(0, top), LEFT, buff=0.15)
        self.play(Create(ecg_line), FadeIn(ecg_l), run_time=1.0, rate_func=linear)
        self.play(LaggedStart(*[FadeIn(d, scale=2) for d in dots], lag_ratio=0.1), run_time=0.8)
        self.wait(0.6)
        return raw, ax, VGroup(labels, xl, xlab, bar, bar_t, ecg_line, dots, ecg_l)

    # ------------------------------------------------------------------ 3 spectra
    def spectra(self, traces, ax, extras):
        f, p = DATA["psd_f"], np.log10(DATA["psd"])
        lo, hi = np.floor(p.min()), np.ceil(p.max())
        p = p - lo                                   # draw from 0 so the x axis is the bottom edge
        lo0 = lo
        hi, lo = hi - lo, 0.0
        sax = Axes(x_range=[0, 40, 5], y_range=[lo, hi, 1], x_length=10.6, y_length=5.2, axis_config={"color": DIM, "include_tip": False, "stroke_width": 2}).move_to(ax)
        xl = VGroup(*[T(str(v), 18, GREY).next_to(sax.c2p(v, lo), DOWN, buff=0.15) for v in range(0, 41, 10)])
        yl = VGroup(*[T(f"10{sup(int(v + lo0))}", 16, GREY).next_to(sax.c2p(0, v), LEFT, buff=0.12) for v in range(int(lo), int(hi) + 1)])
        xlab = T("frequency (Hz)", 20, GREY).next_to(sax.x_axis, DOWN, buff=0.45)
        ylab = T("power (µV²/Hz)", 20, GREY).rotate(PI / 2).next_to(sax.y_axis, LEFT, buff=0.75)
        n = len(p)
        curves = VGroup(*[VMobject(stroke_width=2, stroke_color=interpolate_color(ManimColor(BLUE), ManimColor(TEAL), i / n)).set_points_smoothly([sax.c2p(x, y) for x, y in zip(f, p[i])]) for i in range(n)])
        bands = [("δ", 1, 4, "#6c5ce7"), ("θ", 4, 8, "#21918c"), ("α", 8, 12, "#5ec962"), ("σ", 12, 16, "#fde725"), ("β", 16, 30, "#F47230"), ("γ", 30, 40, "#FC6255")]
        rects = VGroup()
        for name, a, b, col in bands:
            r = Rectangle(width=sax.c2p(b, lo)[0] - sax.c2p(a, lo)[0], height=sax.y_length, stroke_width=0, fill_color=col, fill_opacity=0.13)
            r.move_to(sax.c2p((a + b) / 2, (lo + hi) / 2))
            lab = T(name, 26, col, weight="BOLD").move_to(sax.c2p((a + b) / 2, hi - 0.25))
            rects.add(VGroup(r, lab))
        self.swap_caption(self.caption("3", "Spectra and features", "band power · ratios · asymmetry · 1/f slope · entropy · Hjorth · PSWE slow waves"))
        self.play(FadeOut(extras), ReplacementTransform(ax, sax), FadeIn(xl), FadeIn(yl), FadeIn(xlab), FadeIn(ylab),
                  LaggedStart(*[ReplacementTransform(tr, cv) for tr, cv in zip(traces, curves)], lag_ratio=0.02), run_time=2.2)
        self.play(LaggedStart(*[FadeIn(r) for r in rects], lag_ratio=0.12), run_time=1.3)
        # PSWE: windows whose median frequency drops below 6 Hz
        thr = DashedLine(sax.c2p(6, lo), sax.c2p(6, hi), color=YELLOW, stroke_width=3)
        thr_t = T("PSWE: median frequency < 6 Hz for ≥ 5 s", 20, YELLOW).next_to(sax.c2p(6, hi), RIGHT, buff=0.15).shift(0.55 * DOWN)
        self.play(Create(thr), FadeIn(thr_t), run_time=0.8)
        self.wait(1.0)
        self.play(FadeOut(VGroup(sax, xl, yl, xlab, ylab, curves, rects, thr, thr_t)), run_time=0.8)

    # ------------------------------------------------------------------ 4 heartbeats in depth -> HEP
    def heartbeats(self):
        bt = DATA["beats_t"]
        beats = DATA["beats"]
        base = (bt >= -0.3) & (bt < -0.05)
        beats = beats - beats[:, base].mean(1, keepdims=True)
        nb = len(beats)
        ax = ThreeDAxes(x_range=[-0.3, 0.6, 0.1], y_range=[0, nb, 10], z_range=[-20, 20, 10], x_length=7.5, y_length=6.5, z_length=3.0,
                        axis_config={"color": DIM, "include_tip": False, "stroke_width": 2}).shift(0.4 * DOWN)
        xlab = T("time from R-peak (s)", 22, GREY)
        ylab = T("heartbeat #", 22, GREY)
        zlab = T("µV", 22, GREY)
        self.swap_caption(self.caption("4", "Heartbeat-evoked potential", f"lock the EEG to each of {int(DATA['n_beats'])} R-peaks, stack them in depth, average"))
        self.move_camera(phi=64 * DEGREES, theta=-58 * DEGREES, run_time=1.2)
        self.play(Create(ax), run_time=1.0)
        xlab.move_to(ax.c2p(0.15, -6, -27))
        ylab.move_to(ax.c2p(0.72, nb / 2, -20))
        zlab.move_to(ax.c2p(-0.3, 0, 24))
        for m in (xlab, ylab, zlab):
            self.add_fixed_orientation_mobjects(m)
            self.remove(m)
        self.play(FadeIn(xlab), FadeIn(ylab), FadeIn(zlab), run_time=0.5)
        curves = VGroup()
        for i, b in enumerate(beats):
            col = interpolate_color(ManimColor(BLUE), ManimColor(TEAL), i / nb)
            curves.add(VMobject(stroke_width=1.8, stroke_color=col, stroke_opacity=0.9).set_points_as_corners([ax.c2p(x, nb - i - 0.5, np.clip(y, -20, 20)) for x, y in zip(bt, b)]))
        self.begin_ambient_camera_rotation(rate=0.05)
        self.play(LaggedStart(*[Create(c) for c in curves], lag_ratio=0.06), run_time=3.0, rate_func=linear)
        rline = Line3D(ax.c2p(0, 0, -20), ax.c2p(0, nb, -20), color=YELLOW, thickness=0.012)
        rlab = T("R-peak", 20, YELLOW).move_to(ax.c2p(0, nb + 3, -20))
        self.add_fixed_orientation_mobjects(rlab)
        self.remove(rlab)
        self.play(Create(rline), FadeIn(rlab), run_time=0.6)
        self.wait(0.6)
        self.stop_ambient_camera_rotation()
        # collapse every beat onto the front plane, then into their average
        mean = DATA["beats_mean_all"] - DATA["beats_mean_all"][base].mean()
        gain = 5.0
        avg = VMobject(stroke_width=5, stroke_color=YELLOW).set_points_smoothly([ax.c2p(x, 0, np.clip(gain * y, -20, 20)) for x, y in zip(bt, mean)])
        flat = VGroup(*[c.copy().set_points_as_corners([ax.c2p(x, 0, np.clip(y, -20, 20)) for x, y in zip(bt, b)]).set_stroke(opacity=0.22) for c, b in zip(curves, beats)])
        self.play(Transform(curves, flat), FadeOut(ylab), FadeOut(rlab), FadeOut(rline), run_time=1.4)
        lab = T(f"average of {int(DATA['n_beats'])} beats (×{gain:.0f})", 24, YELLOW).to_corner(UR, buff=0.6).shift(0.9 * DOWN)
        self.fixed_in(lab)
        self.move_camera(phi=90 * DEGREES, theta=-90 * DEGREES, run_time=1.4)
        self.play(ReplacementTransform(curves, avg), FadeIn(lab), run_time=1.4)
        self.wait(1.0)
        self.play(FadeOut(VGroup(ax, avg, xlab, zlab)), FadeOut(lab), run_time=0.8)
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)

    # ------------------------------------------------------------------ 5 topography -> 3-D landscape
    def topography(self):
        from scipy.interpolate import RBFInterpolator
        xy = DATA["elec_xy"]
        rbf_raw = RBFInterpolator(xy, DATA["r2_raw"], kernel="thin_plate_spline", smoothing=1e-3)
        rbf_cln = RBFInterpolator(xy, DATA["r2_clean"], kernel="thin_plate_spline", smoothing=1e-3)
        R = 2.6
        H = 2.2

        def val(rbf, r, th):
            return float(np.clip(rbf(np.array([[r * np.cos(th), r * np.sin(th)]]))[0], 0, 1))

        res = (14, 44)

        def surf(rbf, lift):
            s = Surface(lambda r, th: np.array([R * r * np.cos(th), R * r * np.sin(th), lift * H * val(rbf, r, th)]),
                        u_range=[0.001, 1], v_range=[0, TAU], resolution=res, stroke_width=0.4, stroke_color="#0f1115",
                        fill_opacity=1, checkerboard_colors=False)
            # colour each face by the value at its centre
            nu, nv = res
            k = 0
            for i in range(nu):
                for j in range(nv):
                    r = (i + 0.5) / nu
                    th = (j + 0.5) / nv * TAU
                    s[k].set_fill(cmap(val(rbf, r, th)), opacity=1)
                    k += 1
            return s

        flat = surf(rbf_raw, 0)
        head = Circle(radius=R, color=INK, stroke_width=3)
        nose = Polygon(R * np.array([-0.12, 0.99, 0]), R * np.array([0, 1.12, 0]), R * np.array([0.12, 0.99, 0]), color=INK, stroke_width=3)
        ears = VGroup(*[Circle(radius=0.22, color=INK, stroke_width=3).stretch(0.45, 0).move_to(R * np.array([s * 1.03, 0, 0])) for s in (-1, 1)])
        elec = VGroup(*[Dot(np.array([R * x, R * y, 0]), radius=0.06, color=INK) for x, y in xy])
        names = VGroup(*[T(str(c), 13, INK).next_to(np.array([R * x, R * y, 0]), UP, buff=0.05) for c, (x, y) in zip(DATA["channels"], xy)])
        cbar = VGroup(*[Rectangle(width=0.25, height=0.06, stroke_width=0, fill_color=cmap(v), fill_opacity=1).move_to(np.array([5.6, -1.5 + 3 * v, 0])) for v in np.linspace(0, 1, 50)])
        cbt = VGroup(T("CFA r²", 20, GREY).next_to(cbar, UP, buff=0.15), T("1", 18, GREY).next_to(cbar, RIGHT, buff=0.1).align_to(cbar, UP), T("0", 18, GREY).next_to(cbar, RIGHT, buff=0.1).align_to(cbar, DOWN))
        group = VGroup(flat, head, nose, ears, elec)
        group.shift(0.6 * LEFT)
        names.shift(0.6 * LEFT)
        self.swap_caption(self.caption("5", "On the scalp", "how strongly the heart's electric field reaches each electrode (CFA r²)"))
        self.play(Create(head), Create(nose), Create(ears), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(e, scale=2) for e in elec], lag_ratio=0.04), FadeIn(names), run_time=0.9)
        self.fixed_in(cbar, cbt)
        self.play(FadeIn(flat), FadeIn(cbar), FadeIn(cbt), elec.animate.set_color(INK), run_time=1.2)
        self.wait(0.5)
        # lift into the third dimension: z = r2
        lifted = surf(rbf_raw, 1).shift(0.6 * LEFT)
        o = np.array([-0.6 - R - 0.25, -R - 0.25, 0])
        zax = VGroup(Line3D(o, o + np.array([2 * R + 0.5, 0, 0]), color=GREY, thickness=0.01),
                     Line3D(o, o + np.array([0, 2 * R + 0.5, 0]), color=GREY, thickness=0.01),
                     Line3D(o, o + np.array([0, 0, H]), color=YELLOW, thickness=0.012))
        zt = VGroup(T("x: left → right", 20, GREY).move_to(o + np.array([R + 0.25, -0.45, 0])),
                    T("y: back → front", 20, GREY).move_to(o + np.array([-0.55, R + 0.25, 0])),
                    T("z: CFA r²", 22, YELLOW).move_to(o + np.array([-0.75, 0, H * 0.6])))
        for m in zt:
            self.add_fixed_orientation_mobjects(m)
            self.remove(m)
        self.play(FadeOut(names), run_time=0.3)
        self.move_camera(phi=62 * DEGREES, theta=-70 * DEGREES, run_time=1.6)
        self.play(Transform(flat, lifted), Create(zax), FadeIn(zt), run_time=1.8)
        self.begin_ambient_camera_rotation(rate=0.12)
        self.wait(1.4)
        self.swap_caption(self.caption("5", "Patient-specific cardiac-field removal",
                                       f"estimated from each subject's own ECG:  mean r² {DATA['r2_raw'].mean():.2f} → {DATA['r2_clean'].mean():.2f}"))
        cleaned = surf(rbf_cln, 1).shift(0.6 * LEFT)
        self.play(Transform(flat, cleaned), run_time=2.0)
        self.wait(1.2)
        self.stop_ambient_camera_rotation()
        return VGroup(flat, head, nose, ears, elec, zax, zt, cbar, cbt)

    # ------------------------------------------------------------------ 6 cortex
    def brain(self, prev):
        v = DATA["brain_v"].astype(float)
        f = DATA["brain_f"]
        c = v.mean(0)
        P = (v - c) * 0.035
        sulc = DATA["brain_sulc"]
        sv = (sulc - sulc.min()) / np.ptp(sulc)

        def colours(vals):
            out = []
            for tri in f:
                s = sv[tri].mean()
                gray = interpolate_color(ManimColor("#d9d9d9"), ManimColor("#7d7d7d"), s)
                x = vals[tri].mean()
                out.append(interpolate_color(gray, cmap(x), float(np.clip(x * 1.3, 0, 0.92))))
            return out

        def mesh(vals):
            g = VGroup()
            for tri, col in zip(f, colours(vals)):
                g.add(Polygon(*P[tri], stroke_width=0.3, stroke_color=col, fill_color=col, fill_opacity=1, shade_in_3d=True))
            return g

        raw_mesh = mesh(DATA["brain_r2_raw"])
        c_raw = [ManimColor(x) for x in colours(DATA["brain_r2_raw"])]
        c_cln = [ManimColor(x) for x in colours(DATA["brain_r2_clean"])]
        E = (DATA["elec_xyz"] - c) * 0.035
        # put each electrode just outside the cortex along its own direction
        dirs = E / np.linalg.norm(E, axis=1, keepdims=True)
        pd = P / np.linalg.norm(P, axis=1, keepdims=True)
        E = np.array([d * np.linalg.norm(P[np.argmax(pd @ d)]) * 1.06 for d in dirs])
        elec = VGroup(*[Dot3D(p, radius=0.06, color=INK, resolution=(6, 6)) for p in E])
        self.swap_caption(self.caption("6", "On the cortex", "electrode values projected onto the fsaverage brain"))
        self.play(FadeOut(prev), run_time=0.8)
        self.set_camera_orientation(phi=70 * DEGREES, theta=-115 * DEGREES)
        self.play(FadeIn(raw_mesh, scale=0.85), FadeIn(elec), run_time=1.4)
        self.begin_ambient_camera_rotation(rate=0.35)
        self.wait(2.4)
        self.swap_caption(self.caption("6", "On the cortex, after cleaning", "the cardiac field is gone; the brain signal stays"))
        def recolour(m, a):
            for face, c0, c1 in zip(m, c_raw, c_cln):
                col = interpolate_color(c0, c1, smooth(a))
                face.set_fill(col, opacity=1).set_stroke(col, width=0.3)
        self.play(UpdateFromAlphaFunc(raw_mesh, recolour), run_time=1.6)
        self.wait(2.0)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(raw_mesh), FadeOut(elec), FadeOut(self.cap), run_time=0.8)
        self.cap = None
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)

    # ------------------------------------------------------------------ 7 time, CPU, memory
    def benchmarks(self):
        py = (DATA["wl_wall_python"].sum(), DATA["wl_cpu_python"].sum(), DATA["wl_mem_python"].max())
        rs = (DATA["wl_wall_neeg4speed"].sum(), DATA["wl_cpu_neeg4speed"].sum(), DATA["wl_mem_neeg4speed"].max())
        metrics = [("total time", "s", "{:.0f} s", "faster"), ("CPU time", "s", "{:.0f} s", "less compute"), ("peak memory", "GiB", "{:.1f} GiB", "less memory")]
        base_y = -2.6
        H = 4.6
        x_py, x_rs = -3.6, -0.6
        w = 1.9

        def bars(i):
            top = max(py[i], rs[i])
            hp, hr = H * py[i] / top, H * rs[i] / top
            bp = Rectangle(width=w, height=hp, stroke_width=0, fill_color=ORANGE, fill_opacity=0.95).move_to(np.array([x_py, base_y + hp / 2, 0]))
            br = Rectangle(width=w, height=max(hr, 0.02), stroke_width=0, fill_color=BLUE, fill_opacity=0.95).move_to(np.array([x_rs, base_y + max(hr, 0.02) / 2, 0]))
            lp = T(metrics[i][2].format(py[i]), 28, INK).next_to(bp, UP, buff=0.15)
            lr = T(metrics[i][2].format(rs[i]), 28, INK, weight="BOLD").next_to(br, UP, buff=0.15)
            head = T(f"{py[i] / rs[i]:.1f}× {metrics[i][3]}", 46, BLUE, weight="BOLD").move_to(np.array([3.7, 1.2, 0]))
            sub = T(metrics[i][0], 26, GREY).next_to(head, DOWN, buff=0.25)
            return VGroup(bp, br, lp, lr), VGroup(head, sub)

        axis = Line(np.array([-5.0, base_y, 0]), np.array([0.8, base_y, 0]), color=DIM, stroke_width=2)
        names = VGroup(T("Python stack", 24, ORANGE).next_to(np.array([x_py, base_y, 0]), DOWN, buff=0.25),
                       T("nEEG4speed", 24, BLUE, weight="BOLD").next_to(np.array([x_rs, base_y, 0]), DOWN, buff=0.25))
        self.swap_caption(self.caption("7", "Same results, a fraction of the cost", "five workloads, same machine, best of three runs"))
        b0, h0 = bars(0)
        self.play(Create(axis), FadeIn(names), run_time=0.6)
        self.play(GrowFromEdge(b0[0], DOWN), GrowFromEdge(b0[1], DOWN), run_time=1.4)
        self.play(FadeIn(b0[2]), FadeIn(b0[3]), Write(h0[0]), FadeIn(h0[1]), run_time=1.0)
        self.wait(1.2)
        for i in (1, 2):
            bi, hi = bars(i)
            self.play(Transform(b0[0], bi[0]), Transform(b0[1], bi[1]), FadeTransform(b0[2], bi[2]), FadeTransform(b0[3], bi[3]),
                      FadeTransform(h0, hi), run_time=1.4)
            b0 = VGroup(b0[0], b0[1], bi[2], bi[3])
            h0 = hi
            self.wait(1.2)
        self.play(FadeOut(VGroup(b0, h0, axis, names)), run_time=0.7)
        self.bars3d()

    def bars3d(self):
        names = [str(x) for x in DATA["wl_names"]]
        py, rs = DATA["wl_wall_python"], DATA["wl_wall_neeg4speed"]
        k = 4.2 / py.max()
        ax = ThreeDAxes(x_range=[0, 5, 1], y_range=[0, 2, 1], z_range=[0, 110, 20], x_length=8, y_length=3, z_length=4.2,
                        axis_config={"color": DIM, "include_tip": False, "stroke_width": 2}).shift(0.3 * DOWN)
        self.swap_caption(self.caption("7", "Per workload", "x: workload   ·   depth: tool   ·   height: wall-clock seconds"))
        self.move_camera(phi=66 * DEGREES, theta=-58 * DEGREES, run_time=1.4)
        self.play(Create(ax), run_time=0.8)
        prisms = VGroup()
        labels = VGroup()
        for i, (a, b) in enumerate(zip(py, rs)):
            for row, val, col in ((1.4, a, ORANGE), (0.5, b, BLUE)):
                hgt = max(val * k, 0.03)
                pr = Prism(dimensions=[0.9, 0.7, hgt], fill_color=col, fill_opacity=1, stroke_width=0.5, stroke_color="#0f1115")
                pr.move_to(ax.c2p(i + 0.5, row, 0) + hgt / 2 * OUT)
                prisms.add(pr)
            lab = T(f"{a / b:.0f}×" if a / b >= 10 else f"{a / b:.1f}×", 22, YELLOW, weight="BOLD").move_to(ax.c2p(i + 0.5, 0.5, 0) + (max(b * k, 0.03) + 0.35) * OUT)
            nm = T(names[i], 17, GREY).move_to(ax.c2p(i + 0.5, -0.45, 0))
            labels.add(lab, nm)
        legend = VGroup(T("■ Python", 22, ORANGE), T("■ nEEG4speed", 22, BLUE)).arrange(RIGHT, buff=0.4).to_corner(UL, buff=0.45).shift(1.05 * DOWN)
        for m in labels:
            self.add_fixed_orientation_mobjects(m)
            self.remove(m)
        self.fixed_in(legend)
        self.play(LaggedStart(*[GrowFromEdge(p, np.array([0, 0, -1])) for p in prisms], lag_ratio=0.08), FadeIn(legend), run_time=2.0)
        self.play(FadeIn(labels), run_time=0.6)
        self.begin_ambient_camera_rotation(rate=0.1)
        self.wait(2.6)
        self.stop_ambient_camera_rotation()
        self.move_camera(phi=0, theta=-90 * DEGREES, run_time=1.2, added_anims=[FadeOut(VGroup(ax, prisms, labels)), FadeOut(legend)])

    # ------------------------------------------------------------------ 8 scaling with recording length
    def scaling(self):
        h = DATA["sc_hours"]
        py, rs = DATA["sc_wall_python"], DATA["sc_wall_neeg4speed"]
        ax = Axes(x_range=[0, 6.5, 1], y_range=[0, 110, 20], x_length=8.5, y_length=4.8, axis_config={"color": DIM, "include_tip": False, "stroke_width": 2}).shift(0.4 * DOWN + 0.6 * LEFT)
        xl = VGroup(*[T(f"{int(v)} h", 18, GREY).next_to(ax.c2p(v, 0), DOWN, buff=0.15) for v in (1, 2, 4, 6)])
        yl = VGroup(*[T(str(v), 18, GREY).next_to(ax.c2p(0, v), LEFT, buff=0.12) for v in range(0, 111, 20)])
        ylab = T("seconds", 20, GREY).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.6)
        xlab = T("recording length (19 channels, 512 Hz)", 20, GREY).next_to(ax.x_axis, DOWN, buff=0.5)

        def line(vals, col):
            pts = [ax.c2p(x, y) for x, y in zip(h, vals)]
            return VGroup(VMobject(stroke_width=5, stroke_color=col).set_points_as_corners(pts), *[Dot(p, radius=0.08, color=col) for p in pts])

        lp, lr = line(py, ORANGE), line(rs, BLUE)
        tp = T(f"Python  {py[-1]:.0f} s", 24, ORANGE).next_to(ax.c2p(h[-1], py[-1]), RIGHT, buff=0.2)
        tr = T(f"nEEG4speed  {rs[-1]:.0f} s", 24, BLUE, weight="BOLD").next_to(ax.c2p(h[-1], rs[-1]), RIGHT, buff=0.2)
        m6p, m6r = DATA["sc_mem_python"][-1], DATA["sc_mem_neeg4speed"][-1]
        self.swap_caption(self.caption("8", "Scales with the recording", f"6-hour recording: {py[-1]:.0f} s → {rs[-1]:.0f} s,  peak memory {m6p:.1f} → {m6r:.1f} GiB"))
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(ylab), FadeIn(xlab), run_time=0.8)
        self.play(Create(lp), Create(lr), run_time=1.8, rate_func=linear)
        self.play(FadeIn(tp), FadeIn(tr), run_time=0.6)
        gap = DashedLine(ax.c2p(h[-1], rs[-1]), ax.c2p(h[-1], py[-1]), color=YELLOW, stroke_width=3)
        gt = T(f"{py[-1] / rs[-1]:.1f}×", 30, YELLOW, weight="BOLD").next_to(gap, LEFT, buff=0.15)
        self.play(Create(gap), FadeIn(gt), run_time=0.7)
        self.wait(1.6)
        self.play(FadeOut(VGroup(ax, xl, yl, ylab, xlab, lp, lr, tp, tr, gap, gt)), run_time=0.7)

    # ------------------------------------------------------------------ 9 accuracy
    def accuracy(self):
        nl = NumberLine(x_range=[-16, 0, 1], length=11, color=DIM, include_tip=False, stroke_width=3).shift(0.6 * DOWN)
        labs = VGroup(*[T(f"10{sup(e)}", 18, GREY).next_to(nl.n2p(e), DOWN, buff=0.2) for e in range(-16, 1, 2)])
        title = T("largest relative difference from the Python stack", 22, GREY).next_to(nl, DOWN, buff=0.85)
        thr = Rectangle(width=nl.n2p(0)[0] - nl.n2p(-3)[0], height=0.5, stroke_width=0, fill_color=ORANGE, fill_opacity=0.25).move_to((nl.n2p(-3) + nl.n2p(0)) / 2)
        thr_t = T("below 99.9 %", 18, ORANGE).next_to(thr, UP, buff=0.12)
        e1, e2 = np.log10(DATA["worst_rel"]), np.log10(DATA["worst_rel_exact"])

        def marker(e, col, text, up):
            tri = Polygon(nl.n2p(e) + 0.12 * UP, nl.n2p(e) + 0.36 * UP + 0.13 * LEFT, nl.n2p(e) + 0.36 * UP + 0.13 * RIGHT, color=col, fill_color=col, fill_opacity=1, stroke_width=0)
            t = T(text, 22, col, weight="BOLD").next_to(nl.n2p(e), UP, buff=0.5 + (0.55 if up else 0))
            ln = Line(tri.get_top(), t.get_bottom(), color=col, stroke_width=2)
            return VGroup(tri, ln, t)

        m1 = marker(e1, BLUE, f"default: {DATA['worst_rel']:.1e}", False)
        m2 = marker(e2, TEAL, f"--exact: {DATA['worst_rel_exact']:.0e}", True)
        nv = DATA["values_compared"] / 1e6
        big = T(f"{nv:.0f} million values compared · every discrete decision identical", 26, INK).to_edge(UP, buff=1.6)
        self.swap_caption(self.caption("9", "As accurate as Python", "bad channels, rejected epochs, sleep stages and R-peaks match exactly"))
        self.play(Create(nl), FadeIn(labs), FadeIn(title), run_time=0.9)
        self.play(FadeIn(thr), FadeIn(thr_t), run_time=0.5)
        self.play(GrowFromEdge(m1, DOWN), run_time=0.8)
        self.play(GrowFromEdge(m2, DOWN), run_time=0.8)
        self.play(Write(big), run_time=1.0)
        self.wait(1.8)
        self.play(FadeOut(VGroup(nl, labs, title, thr, thr_t, m1, m2, big)), FadeOut(self.cap), run_time=0.7)
        self.cap = None

    # ------------------------------------------------------------------ 10 capabilities orbit
    def capabilities(self):
        items = ["Cleaning · PyPREP + AutoReject", "Sleep staging · YASA", "Spectral features", "PSWE slow waves",
                 "HEP + cardiac-field removal", "HRV · NeuroKit2", "Brain–heart coupling", "Group statistics + Table 1"]
        core = T("nEEG4speed", 44, BLUE, weight="BOLD")
        self.add_fixed_orientation_mobjects(core)
        self.remove(core)
        R = 3.9
        nodes = VGroup()
        spokes = VGroup()
        for i, s in enumerate(items):
            a = i / len(items) * TAU
            p = np.array([R * np.cos(a), R * np.sin(a), 0])
            t = T(s, 20, INK).move_to(p)
            self.add_fixed_orientation_mobjects(t)
            self.remove(t)
            nodes.add(t)
            spokes.add(Line(0.9 * p / np.linalg.norm(p) * 1.3, p * 0.78, color=DIM, stroke_width=2))
        self.move_camera(phi=30 * DEGREES, theta=-90 * DEGREES, run_time=1.0, added_anims=[FadeIn(core)])
        self.begin_ambient_camera_rotation(rate=0.22)
        self.play(LaggedStart(*[AnimationGroup(Create(sp), FadeIn(nd)) for sp, nd in zip(spokes, nodes)], lag_ratio=0.18), run_time=3.0)
        self.wait(2.2)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(VGroup(core, nodes, spokes)), run_time=0.8)
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)

    # ------------------------------------------------------------------ end card
    def end_card(self):
        name = VGroup(T("n", 80, BLUE, weight="BOLD"), T("EEG", 80, INK, weight="BOLD"), T("4", 80, YELLOW, weight="BOLD"), T("speed", 80, INK, weight="BOLD")).arrange(RIGHT, buff=0.05, aligned_edge=DOWN).shift(1.2 * UP)
        facts = VGroup(T("8× faster", 34, BLUE, weight="BOLD"), T("3.4× less CPU", 34, INK), T("½ the memory", 34, INK), T("Python-exact", 34, TEAL, weight="BOLD")).arrange(RIGHT, buff=0.6).next_to(name, DOWN, buff=0.55)
        url = T("github.com/nircaf/nEEG4speed", 34, INK, weight="BOLD").next_to(facts, DOWN, buff=0.7)
        sub = T("open source · for researchers and AI agents", 24, GREY).next_to(url, DOWN, buff=0.25)
        self.play(LaggedStart(*[FadeIn(m, shift=0.3 * UP) for m in name], lag_ratio=0.12), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(m, shift=0.2 * UP) for m in facts], lag_ratio=0.15), run_time=1.2)
        self.play(Write(url), FadeIn(sub), run_time=1.0)
        self.wait(2.5)


# ---------------------------------------------------------------------- parallel rendering
# Every section starts from a cleared screen, so the film can be rendered as four parts on
# four cores and joined losslessly (docs/video/render.sh). Explainer renders it in one go.
class _Part(Explainer):
    def finish(self):
        if self.cap is not None:
            self.play(FadeOut(self.cap), run_time=0.5)
            self.cap = None

    def start(self):
        self.cap = None
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)


class Part1(_Part):
    def construct(self):
        self.start()
        self.title()
        tr, ax, ex = self.eeg()
        self.spectra(tr, ax, ex)
        self.finish()


class Part2(_Part):
    def construct(self):
        self.start()
        self.heartbeats()
        g = self.topography()
        self.play(FadeOut(g), run_time=0.8)
        self.finish()


class Part3(_Part):
    def construct(self):
        self.start()
        self.brain(VGroup())


class Part4(_Part):
    def construct(self):
        self.start()
        self.benchmarks()
        self.scaling()
        self.accuracy()
        self.capabilities()
        self.end_card()
