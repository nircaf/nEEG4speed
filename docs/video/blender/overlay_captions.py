"""Composite the captions onto the rendered film frames: glowing lower thirds with fades.

    python3 overlay_captions.py FRAMES_DIR      # reads f_####.png, writes c_####.png

Kept out of the 3-D scene so that neurons, cables or chips can never cover the text.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

D = Path(sys.argv[1])
INK = (236, 238, 242)
BLUE = (88, 196, 221)
CAPTIONS = [  # text, first frame, last frame, colour
    ("an EEG is millions of neurons firing", 14, 128, INK),
    ("nEEG4speed reads that signal from the scalp", 170, 282, BLUE),
    ("raw EEG in  →  clean EEG, features and statistics out", 292, 366, INK),
    ("same job, same machine", 384, 458, INK),
]
FADE = 10


def layer(text, color, size):
    w, h = size
    FONT = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", round(46 * h / 1080))
    txt = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(txt)
    box = d.textbbox((0, 0), text, font=FONT)
    x, y = (w - (box[2] - box[0])) // 2, int(h * 0.86) - (box[3] - box[1]) // 2
    # a soft dark band behind the text for contrast, then a coloured glow, then the text
    band = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(band).rounded_rectangle((x - 34, y - 16, x + box[2] - box[0] + 34, y + box[3] - box[1] + 30), 22, fill=(5, 8, 14, 120))
    band = band.filter(ImageFilter.GaussianBlur(10))
    glow = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((x, y), text, font=FONT, fill=color + (255,))
    glow = glow.filter(ImageFilter.GaussianBlur(9))
    d.text((x, y), text, font=FONT, fill=color + (255,))
    out = Image.alpha_composite(band, glow)
    return Image.alpha_composite(out, txt)


cache = {}
for f in sorted(D.glob("f_*.png")):
    n = int(f.stem[2:])
    img = Image.open(f).convert("RGBA")
    for text, a, b, col in CAPTIONS:
        if a <= n <= b:
            alpha = min(1.0, (n - a) / FADE, (b - n) / FADE)
            if text not in cache:
                cache[text] = layer(text, col, img.size)
            lay = cache[text].copy()
            lay.putalpha(lay.getchannel("A").point(lambda v: int(v * max(alpha, 0.0))))
            img = Image.alpha_composite(img, lay)
    img.convert("RGB").save(D / f"c_{n:04d}.png")
print("captioned", D)
