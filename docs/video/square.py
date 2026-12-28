"""Square, short cut of the nEEG4speed explainer for LinkedIn (1080x1080, about 45 s).

Main points only: raw -> clean EEG, heartbeats in 3-D, scalp field lifted and removed,
the cortex, time / CPU / memory against Python, accuracy, link.

    manim -r 1080,1080 --frame_rate 30 docs/video/square.py Square
"""
import numpy as np
from manim import (
    DEGREES, DOWN, LEFT, ORIGIN, RIGHT, TAU, UL, UP,
    Circle, Create, Dot, Dot3D, FadeIn, FadeOut, GrowFromEdge, LaggedStart, Line, Line3D, Polygon,
    Rectangle, ReplacementTransform, Surface, ThreeDAxes, Axes, ThreeDScene, Transform, VGroup, VMobject,
    Write, config, interpolate_color, smooth, ManimColor, UpdateFromAlphaFunc, Indicate, linear,
)

from explainer import DATA, T, cmap, BLUE, ORANGE, YELLOW, TEAL, RED, GREY, INK, DIM

config.frame_width = 8.0          # square frame, 8 x 8 scene units
config.frame_height = 8.0


class Square(ThreeDScene):
    # ------------------------------------------------------------------ helpers
    def caption(self, title, sub=""):
        g = T(title, 34, INK, weight="BOLD")
        if sub:
            g = VGroup(g, T(sub, 22, GREY)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        return g.to_corner(UL, buff=0.4)

    def fixed_in(self, *mobs):
        self.add_fixed_in_frame_mobjects(*mobs)
        self.remove(*mobs)

    def swap(self, new, run_time=0.6):
        self.fixed_in(new)
        anims = [FadeIn(new, shift=0.15 * RIGHT)]
        if self.cap is not None:
            anims.insert(0, FadeOut(self.cap, shift=0.15 * LEFT))
        self.play(*anims, run_time=run_time)
        self.cap = new

    def fixed_orient(self, *mobs):
        for m in mobs:
            self.add_fixed_orientation_mobjects(m)
            self.remove(m)

    def construct(self):
        self.cap = None
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)
        self.hook()
        self.eeg()
        self.heartbeats()
        self.scalp()
        self.cortex()
        self.cost()
        self.close()

    # ------------------------------------------------------------------ hook
    def hook(self):
        name = VGroup(T("n", 84, BLUE, weight="BOLD"), T("EEG", 84, INK, weight="BOLD"), T("4", 84, YELLOW, weight="BOLD"),
                      T("speed", 84, INK, weight="BOLD")).arrange(RIGHT, buff=0.05, aligned_edge=DOWN).shift(0.9 * UP)
        meaning = VGroup(T("native", 30, BLUE), T("EEG", 30, INK), T("for", 30, YELLOW), T("speed", 30, INK)).arrange(RIGHT, buff=0.2)
        meaning.next_to(name, DOWN, buff=0.4)
        claim = VGroup(T("EEG analysis 8× faster than Python", 32, INK, weight="BOLD"),
                       T("same numbers, half the memory", 28, GREY)).arrange(DOWN, buff=0.2).next_to(meaning, DOWN, buff=0.75)
        self.play(LaggedStart(*[Write(m) for m in name], lag_ratio=0.2), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(m, shift=0.2 * UP) for m in meaning], lag_ratio=0.12),
                  LaggedStart(*[Indicate(name[i], color=None, scale_factor=1.1) for i in range(4)], lag_ratio=0.15), run_time=1.0)
        self.play(FadeIn(claim, shift=0.2 * UP), run_time=0.7)
        self.wait(1.1)
        self.play(FadeOut(VGroup(name, meaning, claim), shift=0.3 * UP), run_time=0.6)

    # ------------------------------------------------------------------ raw -> clean
    def eeg(self):
        t = DATA["eeg_t"]
        allch = [str(c) for c in DATA["channels"]]
        pick = [allch.index(c) for c in ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2") if c in allch]
        n = len(pick)
        ax = Axes(x_range=[0, 8, 1], y_range=[0, n + 1.6, 1], x_length=6.6, y_length=5.4,
                  axis_config={"color": DIM, "include_tip": False, "stroke_width": 2},
                  x_axis_config={"include_numbers": False}, y_axis_config={"include_ticks": False}).shift(0.55 * DOWN + 0.3 * RIGHT)
        labels = VGroup(*[T(allch[c], 17, GREY).next_to(ax.c2p(0, n - i), LEFT, buff=0.12) for i, c in enumerate(pick)])
        xlab = T("8 seconds", 18, GREY).next_to(ax.x_axis, DOWN, buff=0.2)
        u = ax.y_axis.get_unit_size()

        def trace(sig, i, k, col):
            return VMobject(stroke_width=1.8, stroke_color=col).set_points_as_corners([ax.c2p(tt, n - i + k * v) for tt, v in zip(t, sig)])

        raw = VGroup(*[trace(DATA["eeg_raw"][c] - DATA["eeg_raw"][c].mean(), i, 0.005 / u, GREY) for i, c in enumerate(pick)])
        cln = VGroup(*[trace(DATA["eeg_clean"][c] - DATA["eeg_clean"][c].mean(), i, 0.014 / u,
                             interpolate_color(ManimColor(BLUE), ManimColor(TEAL), i / n)) for i, c in enumerate(pick)])
        self.swap(self.caption("Raw EEG in", "EDF · BrainVision · CSV"))
        self.play(Create(ax), FadeIn(labels), FadeIn(xlab), run_time=0.6)
        self.play(LaggedStart(*[Create(r) for r in raw], lag_ratio=0.05), run_time=1.5, rate_func=linear)
        art = Rectangle(width=ax.c2p(6, 0)[0] - ax.c2p(4, 0)[0], height=ax.y_length * n / (n + 1.6) + 0.3, stroke_color=RED,
                        stroke_width=3, fill_color=RED, fill_opacity=0.08).move_to(ax.c2p(5, (n + 1) / 2))
        art_t = T("artifact", 20, RED).next_to(art, UP, buff=0.06)
        self.play(Create(art), FadeIn(art_t), run_time=0.5)
        self.swap(self.caption("Clean EEG out", "bad channels · bad epochs · interpolation"))
        self.play(LaggedStart(*[Transform(r, c) for r, c in zip(raw, cln)], lag_ratio=0.03), FadeOut(art), FadeOut(art_t), run_time=1.5)
        ecg = DATA["ecg"]
        ke, top, med = 0.6 / np.ptp(ecg), n + 0.95, np.median(ecg)
        ecg_line = VMobject(stroke_width=2.2, stroke_color=RED).set_points_as_corners([ax.c2p(tt, top + ke * (v - med)) for tt, v in zip(t, ecg)])
        pk = [i for i in range(1, len(ecg) - 1) if ecg[i] > ecg[i - 1] and ecg[i] >= ecg[i + 1] and ecg[i] > med + 0.5 * np.ptp(ecg)]
        dots = VGroup(*[Dot(ax.c2p(t[i], top + ke * (ecg[i] - med)), radius=0.055, color=YELLOW) for i in pk])
        ecg_l = T("ECG", 17, RED).next_to(ax.c2p(0, top), LEFT, buff=0.12)
        self.play(Create(ecg_line), FadeIn(ecg_l), run_time=0.8, rate_func=linear)
        self.play(LaggedStart(*[FadeIn(d, scale=2) for d in dots], lag_ratio=0.1), run_time=0.6)
        self.wait(0.4)
        self.play(FadeOut(VGroup(ax, labels, xlab, raw, ecg_line, ecg_l, dots)), run_time=0.5)

    # ------------------------------------------------------------------ heartbeats in 3-D
    def heartbeats(self):
        bt, beats = DATA["beats_t"], DATA["beats"]
        base = (bt >= -0.3) & (bt < -0.05)
        beats = beats - beats[:, base].mean(1, keepdims=True)
        nb = len(beats)
        ax = ThreeDAxes(x_range=[-0.3, 0.6, 0.1], y_range=[0, nb, 10], z_range=[-20, 20, 10], x_length=5.4, y_length=4.6, z_length=2.4,
                        axis_config={"color": DIM, "include_tip": False, "stroke_width": 2}).shift(0.5 * DOWN)
        xlab, ylab = T("time from R-peak", 20, GREY), T("heartbeat #", 20, GREY)
        self.swap(self.caption("Every heartbeat, in 3-D", f"EEG locked to {int(DATA['n_beats'])} R-peaks"))
        self.move_camera(phi=64 * DEGREES, theta=-58 * DEGREES, run_time=0.9)
        self.play(Create(ax), run_time=0.6)
        xlab.move_to(ax.c2p(0.15, -7, -28))
        ylab.move_to(ax.c2p(0.78, nb / 2, -20))
        self.fixed_orient(xlab, ylab)
        curves = VGroup(*[VMobject(stroke_width=1.8, stroke_color=interpolate_color(ManimColor(BLUE), ManimColor(TEAL), i / nb), stroke_opacity=0.9)
                          .set_points_as_corners([ax.c2p(x, nb - i - 0.5, np.clip(y, -20, 20)) for x, y in zip(bt, b)]) for i, b in enumerate(beats)])
        self.begin_ambient_camera_rotation(rate=0.07)
        self.play(FadeIn(xlab), FadeIn(ylab), LaggedStart(*[Create(c) for c in curves], lag_ratio=0.05), run_time=2.4, rate_func=linear)
        self.stop_ambient_camera_rotation()
        mean = DATA["beats_mean_all"] - DATA["beats_mean_all"][base].mean()
        gain = 5.0
        avg = VMobject(stroke_width=5, stroke_color=YELLOW).set_points_smoothly([ax.c2p(x, 0, np.clip(gain * y, -20, 20)) for x, y in zip(bt, mean)])
        flat = VGroup(*[c.copy().set_points_as_corners([ax.c2p(x, 0, np.clip(y, -20, 20)) for x, y in zip(bt, b)]).set_stroke(opacity=0.22)
                        for c, b in zip(curves, beats)])
        self.play(Transform(curves, flat), FadeOut(ylab), run_time=1.0)
        lab = T("heartbeat-evoked potential", 26, YELLOW).move_to(2.1 * UP)
        self.fixed_in(lab)
        self.move_camera(phi=90 * DEGREES, theta=-90 * DEGREES, run_time=1.0)
        self.play(ReplacementTransform(curves, avg), FadeIn(lab), run_time=1.0)
        self.wait(0.7)
        self.play(FadeOut(VGroup(ax, avg, xlab)), FadeOut(lab), run_time=0.5)
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)

    # ------------------------------------------------------------------ scalp field, lifted and removed
    def scalp(self):
        from scipy.interpolate import RBFInterpolator
        xy = DATA["elec_xy"]
        rbf_raw = RBFInterpolator(xy, DATA["r2_raw"], kernel="thin_plate_spline", smoothing=1e-3)
        rbf_cln = RBFInterpolator(xy, DATA["r2_clean"], kernel="thin_plate_spline", smoothing=1e-3)
        R, H, res = 2.0, 1.7, (14, 44)

        def val(rbf, r, th):
            return float(np.clip(rbf(np.array([[r * np.cos(th), r * np.sin(th)]]))[0], 0, 1))

        def surf(rbf, lift):
            s = Surface(lambda r, th: np.array([R * r * np.cos(th), R * r * np.sin(th), lift * H * val(rbf, r, th)]),
                        u_range=[0.001, 1], v_range=[0, TAU], resolution=res, stroke_width=0.4, stroke_color="#0f1115",
                        fill_opacity=1, checkerboard_colors=False)
            k = 0
            for i in range(res[0]):
                for j in range(res[1]):
                    s[k].set_fill(cmap(val(rbf, (i + 0.5) / res[0], (j + 0.5) / res[1] * TAU)), opacity=1)
                    k += 1
            return s

        sh = 0.4 * DOWN
        flat = surf(rbf_raw, 0).shift(sh)
        head = Circle(radius=R, color=INK, stroke_width=3).shift(sh)
        nose = Polygon(R * np.array([-0.12, 0.99, 0]), R * np.array([0, 1.12, 0]), R * np.array([0.12, 0.99, 0]), color=INK, stroke_width=3).shift(sh)
        ears = VGroup(*[Circle(radius=0.18, color=INK, stroke_width=3).stretch(0.45, 0).move_to(R * np.array([s * 1.03, 0, 0]) + sh) for s in (-1, 1)])
        elec = VGroup(*[Dot(np.array([R * x, R * y, 0]) + sh, radius=0.05, color=INK) for x, y in xy])
        cbar = VGroup(*[Rectangle(width=0.06, height=0.2, stroke_width=0, fill_color=cmap(v), fill_opacity=1).move_to(np.array([-1.5 + 3 * v, -3.55, 0]))
                        for v in np.linspace(0, 1, 50)])
        cbt = VGroup(T("0", 18, GREY).next_to(cbar, LEFT, buff=0.12), T("1", 18, GREY).next_to(cbar, RIGHT, buff=0.12),
                     T("cardiac field strength (r²)", 18, GREY).next_to(cbar, UP, buff=0.1))
        self.swap(self.caption("The heart's field on the scalp", "how much of each electrode is heartbeat"))
        self.play(Create(head), Create(nose), Create(ears), LaggedStart(*[FadeIn(e, scale=2) for e in elec], lag_ratio=0.03), run_time=0.9)
        self.fixed_in(cbar, cbt)
        self.play(FadeIn(flat), FadeIn(cbar), FadeIn(cbt), run_time=0.8)
        lifted = surf(rbf_raw, 1).shift(sh)
        o = np.array([-R - 0.2, -R - 0.2, 0]) + sh
        zax = Line3D(o, o + np.array([0, 0, H]), color=YELLOW, thickness=0.012)
        zt = T("z = r²", 22, YELLOW).move_to(o + np.array([0.45, 0, H + 0.25]))
        self.fixed_orient(zt)
        self.move_camera(phi=60 * DEGREES, theta=-70 * DEGREES, run_time=1.1)
        self.play(Transform(flat, lifted), Create(zax), FadeIn(zt), run_time=1.3)
        self.begin_ambient_camera_rotation(rate=0.14)
        self.wait(0.7)
        self.swap(self.caption("Removed, per patient", f"from their own ECG · mean r² {DATA['r2_raw'].mean():.2f} → {DATA['r2_clean'].mean():.2f}"))
        self.play(Transform(flat, surf(rbf_cln, 1).shift(sh)), run_time=1.5)
        self.wait(0.8)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(VGroup(flat, head, nose, ears, elec, zax, zt)), FadeOut(cbar), FadeOut(cbt), run_time=0.5)

    # ------------------------------------------------------------------ cortex
    def cortex(self):
        v, f = DATA["brain_v"].astype(float), DATA["brain_f"]
        c = v.mean(0)
        P = (v - c) * 0.028
        sulc = DATA["brain_sulc"]
        sv = (sulc - sulc.min()) / np.ptp(sulc)

        def colours(vals):
            out = []
            for tri in f:
                gray = interpolate_color(ManimColor("#d9d9d9"), ManimColor("#7d7d7d"), sv[tri].mean())
                x = vals[tri].mean()
                out.append(interpolate_color(gray, cmap(x), float(np.clip(x * 1.3, 0, 0.92))))
            return out

        c_raw, c_cln = colours(DATA["brain_r2_raw"]), colours(DATA["brain_r2_clean"])
        mesh = VGroup(*[Polygon(*P[tri], stroke_width=0.3, stroke_color=col, fill_color=col, fill_opacity=1, shade_in_3d=True) for tri, col in zip(f, c_raw)])
        self.set_camera_orientation(phi=70 * DEGREES, theta=-115 * DEGREES)
        self.swap(self.caption("On the cortex", "before cleaning"))
        self.play(FadeIn(mesh, scale=0.85), run_time=0.9)
        self.begin_ambient_camera_rotation(rate=0.45)
        self.wait(1.0)
        self.swap(self.caption("On the cortex", "after cleaning: the brain signal stays"))

        def recolour(m, a):
            for face, c0, c1 in zip(m, c_raw, c_cln):
                col = interpolate_color(c0, c1, smooth(a))
                face.set_fill(col, opacity=1).set_stroke(col, width=0.3)

        self.play(UpdateFromAlphaFunc(mesh, recolour), run_time=1.3)
        self.wait(1.0)
        self.stop_ambient_camera_rotation()
        self.play(FadeOut(mesh), run_time=0.5)
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES)

    # ------------------------------------------------------------------ time, CPU, memory side by side
    def cost(self):
        py = (DATA["wl_wall_python"].sum(), DATA["wl_cpu_python"].sum(), DATA["wl_mem_python"].max())
        rs = (DATA["wl_wall_neeg4speed"].sum(), DATA["wl_cpu_neeg4speed"].sum(), DATA["wl_mem_neeg4speed"].max())
        metrics = [("time", "{:.0f} s", "faster"), ("compute", "{:.0f} s", "less CPU"), ("memory", "{:.1f} GB", "less RAM")]
        base_y, Hmax, w = -2.5, 3.6, 0.78
        xs = (-2.6, 0.0, 2.6)
        axis = Line(np.array([-3.7, base_y, 0]), np.array([3.7, base_y, 0]), color=DIM, stroke_width=2)
        bars, vals, ratios, names = VGroup(), VGroup(), VGroup(), VGroup()
        for i, x in enumerate(xs):
            top = max(py[i], rs[i])
            for v, col, dx in ((py[i], ORANGE, -0.42), (rs[i], BLUE, 0.42)):
                h = Hmax * v / top * 0.82
                b = Rectangle(width=w, height=h, stroke_width=0, fill_color=col, fill_opacity=0.95).move_to(np.array([x + dx, base_y + h / 2, 0]))
                bars.add(b)
                vals.add(T(metrics[i][1].format(v), 18, INK).next_to(b, UP, buff=0.08))
            ratios.add(VGroup(T(f"{py[i] / rs[i]:.1f}×", 46, BLUE, weight="BOLD"), T(metrics[i][2], 22, INK))
                       .arrange(DOWN, buff=0.08).move_to(np.array([x, base_y + Hmax + 0.55, 0])))
            names.add(T(metrics[i][0], 24, GREY).next_to(np.array([x, base_y, 0]), DOWN, buff=0.2))
        legend = VGroup(T("■ Python stack", 22, ORANGE), T("■ nEEG4speed", 22, BLUE, weight="BOLD")).arrange(RIGHT, buff=0.5).move_to(np.array([0, -3.6, 0]))
        self.swap(self.caption("A fraction of the cost", "5 workloads · same machine · best of 3"))
        self.play(Create(axis), FadeIn(names), FadeIn(legend), run_time=0.5)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.12), run_time=1.6)
        self.play(FadeIn(vals), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * UP, scale=0.8) for r in ratios], lag_ratio=0.35), run_time=1.6)
        self.wait(2.0)
        self.play(FadeOut(VGroup(axis, bars, vals, ratios, names, legend)), run_time=0.5)

    # ------------------------------------------------------------------ accuracy + link
    def close(self):
        nv = DATA["values_compared"] / 1e6
        acc = VGroup(T(f"{nv:.0f} million values", 44, INK, weight="BOLD"), T("compared with the Python pipeline", 26, GREY),
                     T(f"worst difference: {DATA['worst_rel'] * 100:.3f} %", 34, YELLOW, weight="BOLD").shift(0.2 * DOWN),
                     T("every sleep stage, bad channel and R-peak identical", 22, GREY)).arrange(DOWN, buff=0.22)
        self.swap(self.caption("As accurate as Python"))
        self.play(LaggedStart(*[FadeIn(a, shift=0.2 * UP) for a in acc], lag_ratio=0.25), run_time=1.5)
        self.wait(1.6)
        self.play(FadeOut(acc), FadeOut(self.cap), run_time=0.5)
        self.cap = None
        name = VGroup(T("n", 80, BLUE, weight="BOLD"), T("EEG", 80, INK, weight="BOLD"), T("4", 80, YELLOW, weight="BOLD"),
                      T("speed", 80, INK, weight="BOLD")).arrange(RIGHT, buff=0.05, aligned_edge=DOWN).shift(0.8 * UP)
        sub = T("open source · for researchers and AI agents", 22, GREY).next_to(name, DOWN, buff=0.4)
        url = T("github.com/nircaf/nEEG4speed", 32, BLUE, weight="BOLD").next_to(sub, DOWN, buff=0.6)
        self.play(FadeIn(name, shift=0.2 * UP), run_time=0.7)
        self.play(FadeIn(sub), Write(url), run_time=1.0)
        self.wait(2.5)
