"""Render assets/logo.png (shield + document + magnifier). Run once; output is committed."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


def make_logo(size: int = 512) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    # gradient shield
    grad = Image.new("RGBA", (s, s))
    gd = ImageDraw.Draw(grad)
    for y in range(s):
        t = y / s
        gd.line([(0, y), (s, y)], fill=(int(59 + (34 - 59) * t), int(130 + (211 - 130) * t), int(246 + (238 - 246) * t), 255))
    shield = Image.new("L", (s, s), 0)
    sd = ImageDraw.Draw(shield)
    sd.polygon([(s * .5, s * .04), (s * .9, s * .18), (s * .86, s * .58), (s * .5, s * .96),
                (s * .14, s * .58), (s * .1, s * .18)], fill=255)
    shield = shield.filter(ImageFilter.GaussianBlur(1))
    img.paste(grad, (0, 0), shield)
    d = ImageDraw.Draw(img)
    # document
    d.rounded_rectangle((s * .3, s * .22, s * .64, s * .7), radius=s * .03, fill=(10, 15, 30, 255))
    for i, w in enumerate([.26, .2, .24, .14, .22]):
        y = s * (.3 + i * .07)
        d.rounded_rectangle((s * .35, y, s * (.35 + w), y + s * .025), radius=s * .01, fill=(34, 211, 238, 255))
    # magnifier
    cx, cy, r = s * .6, s * .6, s * .12
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 255, 255, 255), width=int(s * .035))
    d.line((cx + r * .7, cy + r * .7, cx + r * 1.7, cy + r * 1.7), fill=(255, 255, 255, 255), width=int(s * .05))
    return img


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
    make_logo().save(out)
    print("Wrote", out)
