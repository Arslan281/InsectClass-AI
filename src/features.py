"""Deterministic color and texture descriptors for both feedforward classifiers."""
import numpy as np


def histogram(index, bins, weight=None):
    n = len(index)
    offsets = np.arange(n)[:, None] * bins
    ids = index.reshape(n, -1) + offsets
    values = None if weight is None else weight.ravel()
    counts = np.bincount(ids.ravel(), weights=values, minlength=n * bins).reshape(n, bins)
    return np.sqrt(counts / np.maximum(counts.sum(1, keepdims=True), 1e-8))


def describe(images):
    x = np.asarray(images, dtype=np.float32)
    if images.dtype == np.uint8:
        x = x / 255
    n = len(x)
    r, g, b = x.transpose(3, 0, 1, 2)
    gray = 0.299*r + 0.587*g + 0.114*b
    parts = []
    for sl in (slice(None), slice(16, 48)):
        region = x[:, sl, sl]
        quant = np.minimum((region * 5).astype(np.int32), 4)
        parts.append(histogram(quant @ np.array([25, 5, 1], np.int32), 125))
        for signal in (r, g, b, r-g+0.5, g-b+0.5, r-b+0.5):
            parts.append(histogram(np.clip(signal[:, sl, sl]*16, 0, 15).astype(np.int32), 16))

    # Uniform local binary patterns at two radii. Non-uniform patterns share bin 9.
    for d in (1, 3):
        center = gray[:, d:-d, d:-d]
        ones = np.zeros_like(center, dtype=np.uint8)
        changes = np.zeros_like(ones)
        for i, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
            y, z = d*(1+dy), d*(1+dx)
            bit = gray[:, y:y+64-2*d, z:z+64-2*d] >= center
            if i == 0:
                first = bit
            else:
                changes += bit != last
            ones += bit
            last = bit
        changes += first != last
        code = np.where(changes <= 2, ones, 9)
        parts.extend([histogram(code, 10), histogram(code[:, 16:40, 16:40], 10)])
    dy, dx = np.gradient(gray, axis=(1, 2))
    magnitude = np.hypot(dx, dy)
    # Mirror-invariant orientations and pooled spatial statistics.
    angle = np.minimum((np.arctan2(abs(dy), abs(dx)) * (16 / np.pi)).astype(np.int32), 7)
    parts.append(histogram(np.minimum((magnitude * 40).astype(np.int32), 15), 16))
    for row in range(0, 64, 16):
        for col in (0, 16):
            a = np.s_[:, row:row+16, col:col+16]
            mirror = np.s_[:, row:row+16, 48-col:64-col]
            def pair(arr):
                return np.concatenate([arr[a], arr[mirror]], axis=2)
            block = pair(x)
            parts.extend([block.mean((1,2)), block.std((1,2)), histogram(pair(angle), 8, pair(magnitude))])
    return np.concatenate(parts, axis=1).astype(np.float32)


def extract(images):
    return np.vstack([describe(images[i:i+64]) for i in range(0, len(images), 64)])
