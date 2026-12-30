"""Draw the film's text and read-outs on the rendered frames. Nothing is placed in the 3-D world.

    python3 film_overlay.py FRAMES_DIR        # reads f_####.png, writes c_####.png

Lower-third captions per shot; during the race a timing panel at the bottom: both runs on the same
clock (frames per simulated second are equal), so nEEG4speed's bar fills 8x faster; then the title.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

D = Path(sys.argv[1])
A = json.load(open(Path(__file__).resolve().parent / "assets.json"))
PY_S, RS_S = A["wall"]                                     # 314 s and 39 s, measured
FDIR = "/usr/share/fonts/opentype/inter/"
INK, DIM = (236, 238, 242), (150, 156, 168)
BLUE, ORANGE, YELLOW, RED, VIOLET = (88, 196, 221), (244, 114, 48), (250, 204, 21), (240, 90, 90), (170, 160, 255)

CAPTIONS = [  # text, first, last, accent word colour
    ("one neuron fires", 12, 104, VIOLET),
    ("neurons pass the signal along", 116, 212, VIOLET),
    ("millions of them make the EEG", 224, 308, BLUE),
    ("the heart beats into it: the ECG", 322, 404, RED),
    ("both signals go to the computer", 414, 454, INK),
]
PY0, PY1 = 461, 566                                        # Python run: frames 461..566 for 314 s
RS0 = 573
RS1 = RS0 + round((PY1 - PY0) * RS_S / PY_S)               # same clock: 39 s takes 13 frames
STATS0, TITLE0 = 596, 641


def font(name, px):
    return ImageFont.truetype(FDIR + name, px)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def fade(n, a, b, f=8):
    return max(0.0, min(1.0, (n - a) / f, (b - n) / f))


def text_layer(size, items, glow=6):
    """items: (xy, text, font, colour, anchor). Returns RGBA with a soft glow under the text."""
    t = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(t)
    for xy, s, f, c, anc in items:
        d.text(xy, s, font=f, fill=c + (255,), anchor=anc)
    g = t.filter(ImageFilter.GaussianBlur(glow))
    return Image.alpha_composite(g, t)


def with_alpha(layer, a):
    if a >= 0.999:
        return layer
    l2 = layer.copy()
    l2.putalpha(l2.getchannel("A").point(lambda v: int(v * a)))
    return l2


def band(size, top, alpha=150):
    """A dark gradient band from y=top to the bottom of the frame."""
    w, h = size
    b = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(b)
    for y in range(top, h):
        k = min(1.0, (y - top) / 90)
        d.line([(0, y), (w, y)], fill=(4, 6, 12, int(alpha * k)))
    return b


def caption(size, text):
    w, h = size
    return text_layer(size, [((w // 2, int(h * 0.885)), text, font("Inter-SemiBold.otf", round(h * 0.045)), INK, "mm")])


def race(size, n):
    w, h = size
    s = h / 1080
    out = band(size, int(h * 0.62), 190)
    d = ImageDraw.Draw(out)
    f_name, f_time = font("Inter-SemiBold.otf", round(34 * s)), font("Inter-Bold.otf", round(40 * s))
    x0, x1 = int(w * 0.2), int(w * 0.8)
    rows = [("Python stack", ORANGE, PY0, PY1, PY_S, int(h * 0.77)), ("nEEG4speed", BLUE, RS0, RS1, RS_S, int(h * 0.88))]
    items = []
    for name, col, a, b, secs, y in rows:
        if n < a - 4:
            continue
        frac = ease((n - a) / (b - a)) if b > a else 1.0
        frac = (n - a) / (b - a) if a <= n <= b else (0.0 if n < a else 1.0)
        done = n >= b
        # scale: the full bar is Python's 314 s, so nEEG4speed's bar ends at 39/314 of it
        full = x1 - x0
        end = x0 + full * (secs / PY_S) * frac
        bh = round(18 * s)
        d.rounded_rectangle((x0, y - bh // 2, x1, y + bh // 2), bh // 2, fill=(40, 44, 54, 255))
        if end > x0 + 2:
            d.rounded_rectangle((x0, y - bh // 2, end, y + bh // 2), bh // 2, fill=col + (255,))
        t = secs * frac
        items.append(((x0, y - round(38 * s)), name, f_name, col, "ls"))
        items.append(((x1, y - round(38 * s)), f"{t:.0f} s" + ("  ✓" if done and name == "nEEG4speed" else ""), f_time, INK, "rs"))
    if n >= RS1 + 3:                                         # the speed-up, once both finished
        a = ease((n - RS1 - 3) / 8)
        items.append(((int(x0 + (x1 - x0) * RS_S / PY_S) + round(30 * s), int(h * 0.88) + round(12 * s)),
                      f"{PY_S / RS_S:.1f}× faster", font("Inter-Black.otf", round(44 * s)), YELLOW, "lm"))
    return Image.alpha_composite(out, text_layer(size, items, 4))


def stats(size):
    w, h = size
    s = h / 1080
    out = band(size, int(h * 0.62), 200)
    big, small = font("Inter-Black.otf", round(88 * s)), font("Inter-Medium.otf", round(30 * s))
    items = []
    for i, (v, lab) in enumerate((("8.1×", "faster"), ("3.4×", "less CPU time"), ("2.0×", "less memory"))):
        x = int(w * (0.25 + 0.25 * i))
        items += [((x, int(h * 0.82)), v, big, (YELLOW if i == 0 else BLUE), "mm"), ((x, int(h * 0.9)), lab, small, INK, "mm")]
    return Image.alpha_composite(out, text_layer(size, items, 5))


def title(size, n):
    w, h = size
    s = h / 1080
    shade = Image.new("RGBA", size, (4, 6, 12, int(200 * ease((n - TITLE0) / 14))))
    big = font("Inter-Black.otf", round(150 * s))
    parts = [("n", BLUE), ("EEG", INK), ("4", YELLOW), ("speed", INK)]
    tmp = ImageDraw.Draw(shade)
    widths = [tmp.textlength(p, font=big) for p, _ in parts]
    x = (w - sum(widths)) / 2
    items = []
    for (p, c), wd in zip(parts, widths):
        items.append(((x, int(h * 0.42)), p, big, c, "lm"))
        x += wd
    a2, a3 = ease((n - TITLE0 - 14) / 10), ease((n - TITLE0 - 26) / 10)
    sub = [((w // 2, int(h * 0.56)), "native EEG for speed  ·  one Rust binary  ·  open source", font("Inter-Medium.otf", round(38 * s)), DIM, "mm")]
    acc = [((w // 2, int(h * 0.64)), "26 million values checked against Python  ·  worst difference 0.001 %", font("Inter-SemiBold.otf", round(32 * s)), YELLOW, "mm"),
           ((w // 2, int(h * 0.74)), "github.com/nircaf/nEEG4speed", font("Inter-Bold.otf", round(44 * s)), BLUE, "mm")]
    out = Image.alpha_composite(shade, with_alpha(text_layer(size, items, 10), ease((n - TITLE0 - 4) / 10)))
    out = Image.alpha_composite(out, with_alpha(text_layer(size, sub, 4), a2))
    return Image.alpha_composite(out, with_alpha(text_layer(size, acc, 4), a3))


cache = {}
for f in sorted(D.glob("f_*.png")):
    n = int(f.stem[2:])
    img = Image.open(f).convert("RGBA")
    size = img.size
    for text, a, b, _ in CAPTIONS:
        if a <= n <= b:
            if text not in cache:
                cache[text] = Image.alpha_composite(band(size, int(size[1] * 0.75), 150), caption(size, text))
            img = Image.alpha_composite(img, with_alpha(cache[text], fade(n, a, b)))
    if PY0 - 4 <= n < STATS0 + 4:
        img = Image.alpha_composite(img, with_alpha(race(size, n), fade(n, PY0 - 4, STATS0 + 4, 4)))
    if STATS0 <= n < TITLE0 + 4:
        if "stats" not in cache:
            cache["stats"] = stats(size)
        img = Image.alpha_composite(img, with_alpha(cache["stats"], fade(n, STATS0, TITLE0 + 4, 6)))
    if n >= TITLE0:
        img = Image.alpha_composite(img, title(size, n))
    img.convert("RGB").save(D / f"c_{n:04d}.png")
print("overlaid", D)
