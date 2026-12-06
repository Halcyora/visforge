"""Seeded, pure Pillow + NumPy image perturbations (post-render)."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance

WHITE = (255, 255, 255)


def apply_low_contrast_noise(img: Image.Image, seed: int) -> Image.Image:
    """Faded thermal-print look: low contrast, warm-gray tint, Gaussian + speckle noise, JPEG q=35."""
    rng = np.random.default_rng(seed)
    img = img.convert("RGB")
    img = ImageEnhance.Contrast(img).enhance(0.55)
    tint = Image.new("RGB", img.size, (236, 232, 220))
    img = Image.blend(img, tint, 0.30)

    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    arr += rng.normal(0.0, 12.0, size=(h, w, 1)).astype(np.float32)
    speckle = rng.random((h, w)) < 0.004
    arr[speckle] = rng.uniform(80, 180, size=(int(speckle.sum()), 1)).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=35)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def apply_rotation_skew(img: Image.Image, seed: int) -> Image.Image:
    """Tilted phone-scan look: rotate +/-4..7 deg, keystone perspective, slight border crop.

    Content is never cut off: rotation expands the canvas and the perspective quad maps
    outward (white fill) before resizing back to the original resolution.
    """
    rng = np.random.default_rng(seed)
    img = img.convert("RGB")
    w, h = img.size
    angle = float(rng.uniform(4.0, 7.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    rotated = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=WHITE)
    rw, rh = rotated.size

    j = rng.uniform(0.0, 0.04, size=8)
    quad = (
        -j[0] * rw, -j[1] * rh,              # upper-left
        -j[2] * rw, rh * (1 + j[3]),         # lower-left
        rw * (1 + j[4]), rh * (1 + j[5]),    # lower-right
        rw * (1 + j[6]), -j[7] * rh,         # upper-right
    )
    skewed = rotated.transform(
        (rw, rh), Image.Transform.QUAD, tuple(float(v) for v in quad),
        resample=Image.Resampling.BICUBIC, fillcolor=WHITE,
    )
    cx, cy = int(rw * 0.008), int(rh * 0.008)
    cropped = skewed.crop((cx, cy, rw - cx, rh - cy))
    shaded = Image.blend(cropped, Image.new("RGB", cropped.size, (246, 244, 239)), 0.12)
    return shaded.resize((w, h), Image.Resampling.LANCZOS)
