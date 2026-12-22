"""Fixed descriptors shared by the advanced ANN experiments and API."""
import numpy as np
from src.features import describe, histogram


def extended(images, include_patterns=True):
    x = images.astype(np.float32)
    if images.dtype == np.uint8:
        x /= 255.
    n = len(x)
    parts = [describe(x)]
    r, g, b = x.transpose(3, 0, 1, 2)
    luminance = 0.299*r + 0.587*g + 0.114*b
    hi, lo = x.max(-1), x.min(-1)
    sat = (hi-lo)/(hi+0.01)
    hue = np.arctan2(1.73205*(g-b), 2*r-g-b)
    yy, xx = np.ogrid[-32:32, -32:32]
    radius = (yy+0.5)**2 + (xx+0.5)**2
    for mask in (radius < 16**2, (radius >= 16**2) & (radius < 26**2), radius >= 26**2):
        for value in (sat, hi, lo, luminance):
            parts.append(histogram(np.minimum((value[:, mask]*12).astype(int), 11), 12))
        parts.append(histogram(np.floor(hue[:, mask]*(12/np.pi)).astype(int) % 24, 24, sat[:, mask]))
    # Multi-scale local contrast, gradients and directional transitions.
    for scale in (1, 2, 4):
        size = 64//scale
        z = luminance.reshape(n, size, scale, size, scale).mean((2, 4))
        dy, dx = np.gradient(z, axis=(1, 2))
        mag = np.hypot(dx, dy)
        orientation = (np.arctan2(dy, dx)*(12/np.pi)).astype(int) % 12
        lap = abs(4*z[:, 1:-1, 1:-1] - z[:, :-2, 1:-1] - z[:, 2:, 1:-1]
                  - z[:, 1:-1, :-2] - z[:, 1:-1, 2:])
        for cut in (0, size//4):
            sl = np.s_[:, cut:size-cut, cut:size-cut]
            parts.append(histogram(orientation[sl], 12, mag[sl]))
            for a in (mag, lap):
                bins = np.minimum(np.log1p(a[sl]*200)*3, 15).astype(int)
                parts.append(histogram(bins, 16))
        for axis in (1, 2):
            diff = np.abs(np.diff(z, axis=axis))
            parts.append(histogram(np.minimum(np.log1p(diff*200)*3, 15).astype(int), 16))
        if not include_patterns:
            continue
        # A full 8-bit local pattern retains edge/corner structure discarded by uniform LBP.
        center = z[:, 1:-1, 1:-1]
        code = np.zeros(center.shape, np.uint8)
        for y, x0 in ((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)):
            code = (code << 1) | (z[:, y:y+size-2, x0:x0+size-2] > center)
        parts.append(histogram(code, 256))
    return np.hstack(parts).astype(np.float32)


def compact(x):
    # Skip the three high-dimensional 256-bin pattern histograms.
    return np.hstack([x[:, :826]] + [x[:, 826+i*376:946+i*376] for i in range(3)])


def representations(images, kinds):
    result = {"pixels": images}
    if "compact" in kinds or "extended" in kinds:
        full = extended(images, include_patterns="extended" in kinds)
        if "extended" in kinds:
            result["extended"] = full
        if "compact" in kinds:
            result["compact"] = compact(full) if "extended" in kinds else full
        result["original"] = full[:, :610]
    elif "original" in kinds:
        result["original"] = describe(images)
    return result
