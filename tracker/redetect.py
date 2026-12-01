"""Appearance memory for verified reacquisition and drift detection.

The memory keeps the frame-1 appearance (the anchor) plus a few recent snapshots
taken while tracking confidently, each at the target's size at that moment. It
answers two questions for the engine:

  similarity(box)   does this box still look like the target?  (drift check,
                    and verification before any re-lock)
  search(region)    where in this region does the target appear? (re-detection
                    after a loss, across scales, using every remembered look)

All matching is normalized cross-correlation on grayscale patches, so it works
the same for every matcher backend.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .components import intersect

Box = Tuple[float, float, float, float]


class AppearanceMemory:
    def __init__(self, max_recent: int = 7, every: int = 5, max_side: int = 640) -> None:
        self.max_recent = max_recent   # recent snapshots kept besides the anchor
        self.every = every             # frames between snapshots
        self.max_side = max_side       # search regions are downscaled to this for speed
        self.anchor: Optional[np.ndarray] = None
        self.recent: List[Tuple[int, np.ndarray]] = []   # (frame index, patch)
        self.last_add = -10 ** 9
        self.now = 0

    # ---- bank ----
    @staticmethod
    def _crop(gray: np.ndarray, box: Box) -> Optional[np.ndarray]:
        x, y, w, h = intersect(tuple(int(round(v)) for v in box), (0, 0, gray.shape[1], gray.shape[0]))
        if w < 4 or h < 4:
            return None
        return gray[y:y + h, x:x + w].copy()

    def reset(self, gray: np.ndarray, box: Box) -> None:
        self.anchor = self._crop(gray, box)
        self.recent = []
        self.last_add = 0
        self.now = 0

    def add(self, gray: np.ndarray, box: Box, frame_idx: int) -> None:
        if frame_idx - self.last_add < self.every:
            return
        p = self._crop(gray, box)
        if p is None:
            return
        self.recent.append((frame_idx, p))
        if len(self.recent) > self.max_recent:
            self.recent.pop(0)
        self.last_add = frame_idx

    def templates(self, min_age: int = 0) -> List[np.ndarray]:
        """Anchor plus recent looks; min_age keeps only looks at least that many frames old."""
        old = [p for i, p in self.recent if self.now - i >= min_age]
        return ([self.anchor] if self.anchor is not None else []) + old

    # ---- queries ----
    def similarity(self, gray: np.ndarray, box: Box, min_age: int = 0) -> float:
        """Best NCC of any remembered look inside `box` (small shifts allowed).

        min_age > 0 compares only against looks at least that old, so a slow slide
        off the target can't drag the reference along with it."""
        return self.similarities(gray, box, min_age)[1]

    def similarities(self, gray: np.ndarray, box: Box, min_age: int) -> Tuple[float, float]:
        """(similarity to every look, similarity to looks at least min_age old), in one pass."""
        x, y, w, h = (int(round(v)) for v in box)
        w, h = max(4, w), max(4, h)
        px, py = max(2, int(0.15 * w)), max(2, int(0.15 * h))
        wx, wy, ww, wh = intersect((x - px, y - py, w + 2 * px, h + 2 * py),
                                   (0, 0, gray.shape[1], gray.shape[0]))
        if ww <= w or wh <= h:
            return 0.0, 0.0
        window = gray[wy:wy + wh, wx:wx + ww]
        best_all = best_old = -1.0
        looks = ([(-10 ** 9, self.anchor)] if self.anchor is not None else []) + self.recent
        for i, t in looks:
            v = float(cv2.matchTemplate(window, cv2.resize(t, (w, h)), cv2.TM_CCOEFF_NORMED).max())
            best_all = max(best_all, v)
            if self.now - i >= min_age:
                best_old = max(best_old, v)
        return best_all, best_old

    COARSE_SIDE = 24   # coarse pass: the target's shorter side is shrunk to about this,
    COARSE_LONG = 40   # its longer side to at most this,
    COARSE_MIN = 12    # and its shorter side to no less than this
    REFINE_TOP = 3     # distinct coarse candidates re-checked at the fine resolution

    def search(self, gray: np.ndarray, region, scales=(0.7, 0.85, 1.0, 1.2)) -> Tuple[Optional[Box], float, float]:
        """Best location of any remembered look in `region`, at several scales.

        Coarse to fine: every look and scale is matched on a small copy of the region
        (the target about COARSE_SIDE px across), then the few best places are
        re-checked at the fine resolution, which gives the returned score. Returns
        (box, score, distinctiveness); distinctiveness is how far the best coarse peak
        stands above the next-best place for the same look."""
        rx, ry, rw, rh = intersect(tuple(int(v) for v in region), (0, 0, gray.shape[1], gray.shape[0]))
        if rw < 8 or rh < 8:
            return None, 0.0, 0.0
        looks = self.templates()
        if not looks:
            return None, 0.0, 0.0
        full = gray[ry:ry + rh, rx:rx + rw]
        kf = min(1.0, self.max_side / max(rw, rh))          # fine resolution (as before)
        short = max(1.0, min(min(t.shape[:2]) for t in looks) * min(scales))
        long_ = max(1.0, min(max(t.shape[:2]) for t in looks) * min(scales))
        # coarse resolution: shorter side about COARSE_SIDE px (longer side at most
        # COARSE_LONG), but never under COARSE_MIN px, or thin targets lose their shape
        kc = min(kf, max(self.COARSE_MIN / short,
                         min(self.COARSE_SIDE / short, self.COARSE_LONG / long_)))
        fine = full if kf >= 1.0 else cv2.resize(full, (max(8, int(rw * kf)), max(8, int(rh * kf))),
                                                 interpolation=cv2.INTER_AREA)
        coarse = fine if kc >= kf else cv2.resize(full, (max(8, int(rw * kc)), max(8, int(rh * kc))),
                                                  interpolation=cv2.INTER_AREA)

        # coarse pass: best place for every (look, scale)
        cands = []   # (score, margin, look index, scale, centre in region px)
        for li, t in enumerate(looks):
            th0, tw0 = t.shape[:2]
            for s in scales:
                tw, th = int(round(tw0 * s * kc)), int(round(th0 * s * kc))
                if tw < 4 or th < 4 or tw >= coarse.shape[1] or th >= coarse.shape[0]:
                    continue
                r = cv2.matchTemplate(coarse, cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA),
                                      cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(r)
                r[max(0, loc[1] - th):loc[1] + th + 1, max(0, loc[0] - tw):loc[0] + tw + 1] = -1.0
                margin = float(mx) - float(r.max())
                cands.append((float(mx), margin, li, s,
                              ((loc[0] + tw / 2) / kc, (loc[1] + th / 2) / kc)))
        if not cands:
            return None, 0.0, 0.0
        cands.sort(key=lambda c: -c[0])

        # keep the best few distinct places
        top = []
        for c in cands:
            size = max(looks[c[2]].shape[:2]) * c[3]
            if all(np.hypot(c[4][0] - o[4][0], c[4][1] - o[4][1]) > 0.5 * size for o in top):
                top.append(c)
            if len(top) >= self.REFINE_TOP:
                break

        # fine pass: around each place, every look at the neighbouring scales
        best, best_box, best_margin = -1.0, None, 0.0
        step = 1.0 / kc   # one coarse pixel, in region px
        for _, margin, li0, s0, (cx, cy) in top:
            for li, t in enumerate(looks):
                th0, tw0 = t.shape[:2]
                for s in scales:
                    if abs(s - s0) > 0.2:
                        continue
                    tw, th = int(round(tw0 * s * kf)), int(round(th0 * s * kf))
                    if tw < 4 or th < 4:
                        continue
                    pad = int(np.ceil(2 * step * kf)) + 2
                    x0 = int(round(cx * kf - tw / 2)) - pad
                    y0 = int(round(cy * kf - th / 2)) - pad
                    wx, wy, ww, wh = intersect((x0, y0, tw + 2 * pad, th + 2 * pad),
                                               (0, 0, fine.shape[1], fine.shape[0]))
                    if ww <= tw or wh <= th:
                        continue
                    r = cv2.matchTemplate(fine[wy:wy + wh, wx:wx + ww], cv2.resize(t, (tw, th)),
                                          cv2.TM_CCOEFF_NORMED)
                    _, mx, _, loc = cv2.minMaxLoc(r)
                    if mx > best:
                        best, best_margin = float(mx), margin
                        best_box = (rx + (wx + loc[0]) / kf, ry + (wy + loc[1]) / kf, tw / kf, th / kf)
        return best_box, best, best_margin
