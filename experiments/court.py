"""Locate the main court in a raised end view. Only project ground contacts."""

from itertools import product

import cv2
import numpy as np

HALF = 23.77 / 2
SINGLE = 8.23 / 2
DOUBLE = 10.97 / 2
SERVICE = 6.40
# x grows toward image right. y runs from the net toward the near baseline.
CORNERS = np.float32(
    [[-DOUBLE, -HALF], [DOUBLE, -HALF], [DOUBLE, HALF], [-DOUBLE, HALF]]
)
LINES = np.float32(
    [
        *(([x, -HALF], [x, HALF]) for x in (-DOUBLE, -SINGLE, SINGLE, DOUBLE)),
        *(([-DOUBLE, y], [DOUBLE, y]) for y in (-HALF, HALF)),
        *(([-SINGLE, y], [SINGLE, y]) for y in (-SERVICE, SERVICE)),
        ([0, -SERVICE], [0, SERVICE]),
    ]
)


def project(matrix, points):
    pts = np.array(points, dtype=np.float64)
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), matrix).reshape(pts.shape)


def from_corners(corners):
    """Four outer doubles corners ordered far left, far right, near right, near left."""
    xy = np.asarray(corners, dtype=np.float32)
    if (
        xy.shape != (4, 2)
        or not np.isfinite(xy).all()
        or not cv2.isContourConvex(xy)
        or xy[0, 0] >= xy[1, 0]
        or xy[3, 0] >= xy[2, 0]
        or max(xy[:2, 1]) >= min(xy[2:, 1])
        or cv2.contourArea(xy) < 100
    ):
        raise ValueError("Invalid court corners or order")
    return cv2.getPerspectiveTransform(CORNERS, xy)


def candidates(gray):
    """Horizontal baselines and converging sidelines in a centered end-court view."""
    h, w = gray.shape
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    groups = {key: [] for key in ("left", "right", "far", "near")}
    if lines is None:
        return groups
    for segment in sorted(
        lines.reshape(-1, 4), key=lambda s: -np.linalg.norm(s[2:] - s[:2])
    ):
        x, y, u, v = map(float, segment)
        if abs(u - x) > 0.10 * w and abs(v - y) < 0.14 * abs(u - x):
            if max(x, u) < 0.37 * w or min(x, u) > 0.63 * w:
                continue
            slope = (v - y) / (u - x)
            intercept = y - slope * x
            level = (intercept + slope * w / 2) / h
            if 0.06 < level < 0.35:
                key = "far"
            elif 0.56 < level < 0.98:
                key = "near"
            else:
                continue
            anchors = np.array([intercept + slope * z * w for z in (0.25, 0.75)])
        elif abs(v - y) > 0.16 * h and 0.23 < abs((u - x) / (v - y)) < 1.6:
            slope = (u - x) / (v - y)
            intercept = x - slope * y
            level = (intercept + slope * h * 0.5) / w
            if slope < 0 and 0.03 < level < 0.41:
                key = "left"
            elif slope > 0 and 0.59 < level < 0.97:
                key = "right"
            else:
                continue
            anchors = np.array([intercept + slope * z * h for z in (0.25, 0.75)])
        else:
            continue
        group = groups[key]
        if len(group) < 5 and all(np.max(abs(anchors - a)) > 7 for _, _, a in group):
            group.append((slope, intercept, anchors))
    return groups


def intersection(side, base):
    a, b, _ = side
    c, d, _ = base
    x = (b + a * d) / (1 - a * c)
    return x, c * x + d


def sample(image, xy, outside):
    x, y = np.rint(xy).astype(int).T
    h, w = image.shape
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    out = np.full(len(x), outside, dtype=float)
    out[ok] = image[y[ok], x[ok]]
    return out


def line_support(matrix, distance):
    # Equal weight for each line. A large nearby baseline alone cannot win.
    model = np.linspace(LINES[:, 0], LINES[:, 1], 42, axis=1)
    pixels = project(matrix, model)
    d = sample(distance, pixels.reshape(-1, 2), 20).reshape(len(LINES), -1)
    return np.mean(np.exp(-0.5 * (d / 3) ** 2), axis=1)


def refine(matrix, contrast):
    """Iteratively move grid samples to nearby stripe centers across each line."""
    for radius in (10, 6, 4):
        grid = project(matrix, LINES)
        along = grid[:, 1] - grid[:, 0]
        normal = along[:, ::-1] * [1, -1] / np.linalg.norm(along, axis=1)[:, None]
        xy = np.linspace(grid[:, 0], grid[:, 1], 50, axis=1)
        shifts = np.arange(-radius, radius + 1)
        scan = (
            xy[:, :, None, :] + shifts[None, None, :, None] * normal[:, None, None, :]
        )
        weights = sample(contrast, scan.reshape(-1, 2), 0).reshape(scan.shape[:-1])
        sums = weights.sum(axis=2)
        ok = sums > 20
        if ok.sum() < 100:
            return None
        offsets = (weights * shifts).sum(axis=2) / np.maximum(1, sums)
        targets = xy + offsets[:, :, None] * normal[:, None, :]
        source = project(np.linalg.inv(matrix), xy[ok])
        matrix, _ = cv2.findHomography(source, targets[ok], 0)
        if matrix is None or not np.isfinite(matrix).all():
            return None
    return matrix


def detect(frame):
    """Return court-to-image homography and stripe support. Abstain on poor fits."""
    h, w = frame.shape[:2]
    scale = 960 / w
    gray = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
        (960, round(h * scale)),
        interpolation=cv2.INTER_AREA,
    )
    contrast = cv2.subtract(gray, cv2.GaussianBlur(gray, (21, 21), 0))
    contrast[(gray < 136) | (contrast < 19)] = 0
    distance = cv2.distanceTransform((contrast == 0).astype(np.uint8), cv2.DIST_L2, 3)
    choices = candidates(gray)
    best, score = None, 0.0
    for left, right, top, bottom in product(
        *(choices[k] for k in ("left", "right", "far", "near"))
    ):
        corners = np.float32(
            [
                intersection(left, top),
                intersection(right, top),
                intersection(right, bottom),
                intersection(left, bottom),
            ]
        )
        far, near = (
            (corners[1, 0] - corners[0, 0]) / 960,
            (corners[2, 0] - corners[3, 0]) / 960,
        )
        if not (0.16 < far < 0.53 and 0.52 < near < 1.34 and 1.55 < near / far < 5.0):
            continue
        try:
            matrix = from_corners(corners)
        except ValueError:
            continue
        value = line_support(matrix, distance).mean()
        if value > score:
            best, score = matrix, value
    if best is None or score < 0.46:
        return None, 0.0
    matrix = refine(best, contrast)
    if matrix is None:
        return None, 0.0
    support = line_support(matrix, distance)
    if support.mean() < 0.67 or np.min(support[:6]) < 0.42:
        return None, 0.0
    return np.diag([1 / scale, h / len(gray), 1]) @ matrix, float(support.mean())
