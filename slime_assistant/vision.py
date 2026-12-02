from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float
    label: str

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2


@dataclass
class Template:
    label: str
    image: np.ndarray

    def __post_init__(self):
        if self.image is None or min(self.image.shape[:2]) < 12:
            raise ValueError("기준 이미지는 가로·세로 12픽셀 이상이어야 합니다.")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        if float(self.gray.std()) < 5:
            raise ValueError("단색에 가까운 이미지입니다. 슬라임 전체 윤곽을 포함해 주세요.")
        if max(self.image.shape[:2]) > 500:
            raise ValueError("기준 이미지가 너무 큽니다. 슬라임 부분만 작게 잘라 주세요.")
        # Precompute HSV histogram and rough HSV bounds once per template so 8~9 windows
        # do not recompute them inside every detection loop.
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        self.hsv_hist = hist
        pixels = hsv.reshape(-1, 3)
        saturated = pixels[(pixels[:, 1] >= 40) & (pixels[:, 2] >= 35)]
        sample = saturated if len(saturated) >= 24 else pixels
        q_low = np.percentile(sample, 10, axis=0)
        q_high = np.percentile(sample, 90, axis=0)
        self.hsv_lower = np.array([max(0, int(q_low[0]) - 12), max(30, int(q_low[1]) - 35), max(30, int(q_low[2]) - 40)], np.uint8)
        self.hsv_upper = np.array([min(179, int(q_high[0]) + 12), min(255, int(q_high[1]) + 35), min(255, int(q_high[2]) + 40)], np.uint8)

    @classmethod
    def load(cls, path: Path):
        data = np.fromfile(str(path), dtype=np.uint8)
        return cls(path.stem, cv2.imdecode(data, cv2.IMREAD_COLOR))


def normalized_roi(frame, roi):
    """Normalized ROI keeps the same field of view on differently sized windows."""
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, round(roi[0] * w)))
    y1 = max(0, min(h - 1, round(roi[1] * h)))
    x2 = max(x1 + 1, min(w, round(roi[2] * w)))
    y2 = max(y1 + 1, min(h, round(roi[3] * h)))
    return frame[y1:y2, x1:x2], (x1, y1)


def iou(a: Detection, b: Detection):
    x = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    y = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    intersection = x * y
    return intersection / max(1, a.w * a.h + b.w * b.h - intersection)


def slice_window(desktop_frame, desktop_rect, window_rect):
    """Slice a single client window from a single whole-screen capture."""
    x1 = window_rect['left'] - desktop_rect['left']
    y1 = window_rect['top'] - desktop_rect['top']
    x2 = x1 + window_rect['width']
    y2 = y1 + window_rect['height']
    h, w = desktop_frame.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        raise ValueError('창 영역이 전체 캡처 범위를 벗어났습니다.')
    return desktop_frame[y1:y2, x1:x2]


def z_ui_active(frame, z_ui_roi, threshold=.55):
    """Estimate whether the Z skill HUD icon is visually active/lit in z_ui_roi."""
    if z_ui_roi is None:
        return False, 0.0
    patch, _ = normalized_roi(frame, z_ui_roi)
    if patch.size == 0:
        return False, 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    v_mean = float(v.mean()) / 255.0
    v_top = float(np.percentile(v, 85)) / 255.0
    score = 0.65 * v_top + 0.35 * v_mean
    return score >= threshold, score


def motion_snapshot(frame, roi):
    """Tiny downscaled grayscale ROI snapshot for ultra-fast stuck detection."""
    crop, _ = normalized_roi(frame, roi)
    if crop.size == 0:
        return None
    small = cv2.resize(crop, (96, 54), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


DEFAULT_GROUND_ROI = (.30, .72, .70, .90)


def ground_signature(frame, ground_roi=DEFAULT_GROUND_ROI):
    """Capture color histogram, brightness, and texture of safe ground ahead of feet."""
    patch, _ = normalized_roi(frame, ground_roi)
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return {
        'hist': hist,
        'v_mean': float(hsv[:, :, 2].mean()) / 255.0,
        'std': float(gray.std()),
    }


def cliff_ahead(frame, safe_ground, ground_roi=DEFAULT_GROUND_ROI, threshold=.58, detections=()):
    """Heuristic cliff/void check: compares lower-center ground pixels against safe ground."""
    if safe_ground is None:
        return False, 0.0
    h, w = frame.shape[:2]
    gx1 = round(ground_roi[0] * w)
    gy1 = round(ground_roi[1] * h)
    gx2 = round(ground_roi[2] * w)
    gy2 = round(ground_roi[3] * h)
    g_area = max(1, (gx2 - gx1) * (gy2 - gy1))
    # Do not mistake a close slime standing right at our feet for a cliff drop-off.
    for d in detections:
        ox = max(0, min(gx2, d.x + d.w) - max(gx1, d.x))
        oy = max(0, min(gy2, d.y + d.h) - max(gy1, d.y))
        if (ox * oy) / g_area >= .30:
            return False, 0.0
    sig = ground_signature(frame, ground_roi)
    if sig is None:
        return False, 0.0
    dist = float(cv2.compareHist(safe_ground['hist'], sig['hist'], cv2.HISTCMP_BHATTACHARYYA))
    if not math.isfinite(dist):
        dist = 0.0
    # Smooth sky/void suddenly replacing textured terrain is a strong cliff signal.
    if safe_ground['std'] >= 12.0 and sig['std'] < 6.0 and abs(sig['v_mean'] - safe_ground['v_mean']) > .18:
        dist = max(dist, .85)
    return dist >= threshold, dist


def frame_motion(prev_snap, curr_snap):
    """Mean absolute pixel difference (0..255) between two motion snapshots."""
    if prev_snap is None or curr_snap is None or prev_snap.shape != curr_snap.shape:
        return 255.0
    return float(cv2.absdiff(prev_snap, curr_snap).mean())


class Detector:
    """Multi-scale template matching and fast HSV color-blob detection; no game API access."""

    def __init__(self, templates, max_width=800, mode='template'):
        self.templates = list(templates)
        self.mode = mode
        if mode == 'fast_template':
            self.max_width = min(max_width, 480)
            self.scales = (.75, 1.0, 1.3)
        else:
            self.max_width = max_width
            self.scales = (.65, .8, 1.0, 1.2, 1.45)
        self._needle_cache = {}
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _needle(self, idx, template, tw, th):
        key = (idx, tw, th)
        needle = self._needle_cache.get(key)
        if needle is None:
            if len(self._needle_cache) > 256:
                self._needle_cache.clear()
            needle = cv2.resize(template.gray, (tw, th))
            self._needle_cache[key] = needle
        return needle

    def _detect_color_blob(self, crop, ox, oy, threshold):
        """Ultra-fast HSV color-blob detection for 8~9 tiled windows (experimental)."""
        ratio = min(1.0, 480 / max(1, crop.shape[1]))
        small = cv2.resize(crop, None, fx=ratio, fy=ratio) if ratio < 1 else crop
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sh, sw = small.shape[:2]
        min_area = max(36, int(sh * sw * .0008))
        max_area = int(sh * sw * .35)
        max_dist = max(.20, min(.75, 1.15 - threshold * .75))
        found = []
        for template in self.templates:
            mask = cv2.inRange(hsv, template.hsv_lower, template.hsv_upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area or area > max_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                if min(bw, bh) < 8:
                    continue
                aspect = bw / max(1, bh)
                if aspect < .35 or aspect > 3.0:
                    continue
                patch_hsv = hsv[y:y + bh, x:x + bw]
                bh_hist = cv2.calcHist([patch_hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
                cv2.normalize(bh_hist, bh_hist)
                dist = float(cv2.compareHist(template.hsv_hist, bh_hist, cv2.HISTCMP_BHATTACHARYYA))
                if not math.isfinite(dist) or dist > max_dist:
                    continue
                score = max(0.0, min(1.0, 1.0 - dist))
                found.append(Detection(round(x / ratio) + ox, round(y / ratio) + oy,
                                       round(bw / ratio), round(bh / ratio), score,
                                       template.label))
        picked = []
        for candidate in sorted(found, key=lambda d: d.score, reverse=True):
            if all(iou(candidate, prev) < .3 for prev in picked):
                picked.append(candidate)
        return picked[:20]

    def detect(self, frame, roi, threshold=.84):
        if not self.templates:
            return []
        crop, (ox, oy) = normalized_roi(frame, roi)
        if self.mode == 'color_blob':
            return self._detect_color_blob(crop, ox, oy, threshold)
        ratio = min(1.0, self.max_width / crop.shape[1])
        small = cv2.resize(crop, None, fx=ratio, fy=ratio) if ratio < 1 else crop
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        found = []
        for idx, template in enumerate(self.templates):
            for scale in self.scales:
                tw = round(template.gray.shape[1] * scale * ratio)
                th = round(template.gray.shape[0] * scale * ratio)
                if min(tw, th) < 10 or tw > gray.shape[1] or th > gray.shape[0]:
                    continue
                needle = self._needle(idx, template, tw, th)
                scores = cv2.matchTemplate(gray, needle, cv2.TM_CCOEFF_NORMED)
                for _ in range(3):
                    _, score, _, pos = cv2.minMaxLoc(scores)
                    if not math.isfinite(score) or score < threshold:
                        break
                    x, y = pos
                    # Grayscale alone confuses differently colored background objects.
                    patch = small[y:y + th, x:x + tw]
                    patch_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    bh = cv2.calcHist([patch_hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
                    cv2.normalize(bh, bh)
                    color_distance = cv2.compareHist(template.hsv_hist, bh, cv2.HISTCMP_BHATTACHARYYA)
                    if color_distance < .65:
                        found.append(Detection(round(x / ratio) + ox, round(y / ratio) + oy,
                                               round(tw / ratio), round(th / ratio), score,
                                               template.label))
                    scores[max(0, y - th // 2): min(scores.shape[0], y + th // 2 + 1),
                           max(0, x - tw // 2): min(scores.shape[1], x + tw // 2 + 1)] = -1
        picked = []
        for candidate in sorted(found, key=lambda d: d.score, reverse=True):
            if all(iou(candidate, prev) < .3 for prev in picked):
                picked.append(candidate)
        return picked[:20]


class Tracker:
    def __init__(self):
        self.last = None
        self.hits = 0

    def reset(self):
        self.last = None
        self.hits = 0

    def update(self, detections, shape):
        if not detections:
            self.reset()
            return None, 0
        h, w = shape[:2]
        # Choose from the current image; previous identity does not own the target.
        # History only confirms stability before inputs are allowed.
        anchor = (w / 2, h / 2)
        target = min(detections, key=lambda d: math.dist(d.center, anchor) / max(w, h) - .10 * d.score)
        same = self.last and self.last.label == target.label and math.dist(self.last.center, target.center) < max(w, h) * .15
        self.hits = self.hits + 1 if same else 1
        self.last = target
        return target, self.hits


def preview(frame, detections, target, roi, z_ui_roi=None, z_lit=False, ground_roi=None, cliff_danger=False):
    canvas = frame.copy()
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (round(roi[i] * (w if i % 2 == 0 else h)) for i in range(4))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 180, 30), 2)
    if ground_roi is not None:
        gx1, gy1, gx2, gy2 = (round(ground_roi[i] * (w if i % 2 == 0 else h)) for i in range(4))
        g_color = (40, 60, 255) if cliff_danger else (220, 190, 90)
        cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), g_color, 2)
        if cliff_danger:
            cv2.putText(canvas, 'CLIFF!', (gx1 + 4, max(16, gy1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, g_color, 2)
    if z_ui_roi is not None:
        zx1, zy1, zx2, zy2 = (round(z_ui_roi[i] * (w if i % 2 == 0 else h)) for i in range(4))
        z_color = (40, 255, 120) if z_lit else (140, 140, 140)
        cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), z_color, 2)
        cv2.putText(canvas, 'Z:ON' if z_lit else 'Z:OFF', (zx1, max(14, zy1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, z_color, 1)
    for d in detections:
        color = (0, 240, 255) if d is target else (40, 220, 60)
        cv2.rectangle(canvas, (d.x, d.y), (d.x + d.w, d.y + d.h), color, 2)
        cv2.putText(canvas, f"{d.score:.2f}", (d.x, max(15, d.y - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    cv2.drawMarker(canvas, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
    return canvas


def dashboard(windows, pictures, labels):
    """Each tile is a separate preview, never fed back into target detection."""
    columns = min(3, max(1, math.ceil(math.sqrt(len(windows)))))
    rows = math.ceil(len(windows) / columns)
    cell_w, cell_h = 320, 224
    canvas = np.full((rows * cell_h, columns * cell_w, 3), (43, 33, 23), np.uint8)
    for n, window in enumerate(windows):
        left, top = (n % columns) * cell_w, (n // columns) * cell_h
        frame = pictures.get(window.hwnd)
        if frame is not None:
            ratio = min(cell_w / frame.shape[1], 192 / frame.shape[0])
            resized = cv2.resize(frame, (max(1, round(frame.shape[1] * ratio)), max(1, round(frame.shape[0] * ratio))))
            h, w = resized.shape[:2]
            canvas[top + 30:top + 30 + h, left:left + w] = resized
        label = f'#{n+1} PID {window.pid} | {labels.get(window.hwnd, "WAIT")}'
        cv2.putText(canvas, label, (left + 5, top + 19), cv2.FONT_HERSHEY_SIMPLEX, .40, (230, 230, 230), 1)
    return canvas
