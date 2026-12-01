"""Matcher interface plus the NCC (v1) and CSRT/KCF (cv2.Tracker) backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .components import clamp01, intersect
from .types import MatchResult


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def compute_psr(response: np.ndarray, peak_xy: Tuple[int, int]) -> float:
    """Peak-to-sidelobe ratio: (peak - mean_sidelobe) / (std_sidelobe + eps)."""
    px, py = peak_xy
    peak_val = float(response[py, px])
    mask = np.ones(response.shape, dtype=bool)
    win = 5  # exclude an 11x11 window around the peak
    mask[max(0, py - win):py + win + 1, max(0, px - win):px + win + 1] = False
    side = response[mask]
    if side.size < 8:
        return 0.0
    return (peak_val - float(side.mean())) / (float(side.std()) + 1e-6)


def gray_patch(gray: np.ndarray, box) -> Optional[np.ndarray]:
    x, y, w, h = intersect(tuple(int(round(v)) for v in box), (0, 0, gray.shape[1], gray.shape[0]))
    if w < 4 or h < 4:
        return None
    return gray[y:y + h, x:x + w].copy()


# A short-term look (last frame's target) only counts if the patch has real
# structure: a box sliding onto plain sky matches its previous frame perfectly too.
MIN_CONTRAST = 0.35   # fraction of the frame-1 target's contrast


class IMatcher(ABC):
    """Backend-agnostic matcher contract. The engine only sees this."""

    @abstractmethod
    def set_template(self, frame: np.ndarray, box: Tuple[int, int, int, int]) -> None:
        """Capture the reference template (working + pristine original)."""

    @abstractmethod
    def update_template(self, frame: np.ndarray, box: Tuple[int, int, int, int],
                        alpha: float) -> None:
        """Slowly blend current appearance into the working template."""

    @abstractmethod
    def use_original_template(self) -> None:
        """Restore the working template to the pristine original (on loss)."""

    def set_motion_hint(self, velocity: Tuple[float, float]) -> None:
        """Optional: predicted velocity (px/frame)."""

    def set_reacquiring(self, reacquiring: bool) -> None:
        """Optional: supervisor is in re-detection mode."""

    def observe(self, frame: np.ndarray, box: Tuple[int, int, int, int]) -> None:
        """Optional: the box the engine accepted this frame (short-term appearance)."""

    @abstractmethod
    def match(self, frame: np.ndarray, search_region: Tuple[int, int, int, int],
              expected_size: Tuple[int, int], scales: List[float]) -> MatchResult:
        """Search inside search_region; returned box is in full-frame coords."""

    @abstractmethod
    def has_template(self) -> bool: ...


# --------------------------------------------------------------------------
class TemplateMatcher(IMatcher):
    """Normalized cross-correlation baseline (v1)."""

    def __init__(self) -> None:
        self.original: Optional[np.ndarray] = None
        self.working: Optional[np.ndarray] = None
        self.recent: Optional[np.ndarray] = None   # the target as it looked last frame
        self.min_std = 0.0

    def has_template(self) -> bool:
        return self.working is not None

    def set_template(self, frame, box):
        gray = to_gray(frame)
        x, y, w, h = intersect(box, (0, 0, gray.shape[1], gray.shape[0]))
        if w < 4 or h < 4:
            return
        self.original = gray[y:y + h, x:x + w].copy()
        self.working = self.original.copy()
        self.recent = None
        self.min_std = MIN_CONTRAST * float(self.original.std())

    def observe(self, frame, box):
        p = gray_patch(to_gray(frame), box)
        if p is not None and self.original is not None:
            self.recent = p if float(p.std()) >= self.min_std else None

    def use_original_template(self):
        if self.original is not None:
            self.working = self.original.copy()
        self.recent = None

    def update_template(self, frame, box, alpha):
        if self.working is None:
            return
        gray = to_gray(frame)
        x, y, w, h = intersect(box, (0, 0, gray.shape[1], gray.shape[0]))
        if w < 4 or h < 4:
            return
        patch = cv2.resize(gray[y:y + h, x:x + w], (self.working.shape[1], self.working.shape[0]))
        self.working = cv2.addWeighted(self.working, 1.0 - alpha, patch, alpha, 0.0)

    def match(self, frame, search_region, expected_size, scales):
        out = MatchResult()
        if self.working is None:
            return out
        gray = to_gray(frame)
        rx, ry, rw, rh = intersect(search_region, (0, 0, gray.shape[1], gray.shape[0]))
        if rw < 8 or rh < 8:
            return out
        roi_img = gray[ry:ry + rh, rx:rx + rw]

        # NCC is biased toward smaller templates (a part of the target often scores
        # a little higher than the whole), which made the box shrink every frame.
        # So a different size has to beat the current size by a clear margin.
        SCALE_MARGIN = 0.03
        cands = []
        for s in scales:
            tw = max(4, int(round(expected_size[0] * s)))
            th = max(4, int(round(expected_size[1] * s)))
            if tw >= roi_img.shape[1] or th >= roi_img.shape[0]:
                continue  # template must fit the ROI
            tmpl = cv2.resize(self.working, (tw, th))
            resp = cv2.matchTemplate(roi_img, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, mx_loc = cv2.minMaxLoc(resp)
            cands.append((s, mx, mx_loc, (tw, th), resp))
        if not cands:
            return out
        best = max(cands, key=lambda c: c[1])
        same = min(cands, key=lambda c: abs(c[0] - 1.0))   # the current size
        if best is not same and best[1] < same[1] + SCALE_MARGIN:
            best = same
        # The target as it looked last frame: follows fast appearance change
        # (rotation, a turn into a new pose) that the slow working template lags.
        if self.recent is not None:
            tw, th = expected_size
            if tw < roi_img.shape[1] and th < roi_img.shape[0]:
                resp = cv2.matchTemplate(roi_img, cv2.resize(self.recent, (tw, th)), cv2.TM_CCOEFF_NORMED)
                _, mx, _, mx_loc = cv2.minMaxLoc(resp)
                if mx > best[1]:
                    best = (1.0, mx, mx_loc, (tw, th), resp)
        _, best_val, best_loc, best_size, best_resp = best

        out.box = (float(rx + best_loc[0]), float(ry + best_loc[1]),
                   float(best_size[0]), float(best_size[1]))
        out.ncc = float(best_val)
        out.psr = compute_psr(best_resp, best_loc)
        out.valid = True
        return out


# --------------------------------------------------------------------------
class CvTrackerMatcher(IMatcher):
    """CSRT or KCF via cv2.Tracker, adapted to IMatcher.

    The OpenCV tracker proposes a box; we then verify it with a small template
    search around that box. The search corrects small offsets (OpenCV's KCF reports
    the previous frame's position, a lag of one frame of motion) and gives an honest
    quality score. On loss we do NOT restart the tracker at a guessed spot (that
    makes it follow the background); instead we re-detect the original target in
    the widened search region and restart the tracker only where it is found.
    """

    REDETECT_MIN = 0.7   # same bar the engine uses to re-lock, so we never restart on a reject

    def __init__(self, kind: str = "csrt") -> None:
        self.kind = kind.lower()
        self.tracker = None
        self.original: Optional[np.ndarray] = None   # pristine frame-1 template (gray)
        self.working: Optional[np.ndarray] = None    # slowly updated recent appearance
        self.recent: Optional[np.ndarray] = None     # the target as it looked last frame
        self.min_std = 0.0
        self.reacquiring = False

    KCF_DETECT = 0.3     # OpenCV's default (0.5) makes KCF give up as soon as the target
                         # turns or changes look; the verification below judges quality

    def _make(self):
        if self.kind == "kcf":
            params = cv2.TrackerKCF_Params()
            params.detect_thresh = self.KCF_DETECT
            return cv2.TrackerKCF_create(params)
        return cv2.TrackerCSRT_create()

    def has_template(self) -> bool:
        return self.tracker is not None

    def set_reacquiring(self, reacquiring: bool) -> None:
        self.reacquiring = reacquiring

    def set_template(self, frame, box):
        x, y, w, h = intersect(box, (0, 0, frame.shape[1], frame.shape[0]))
        if w < 4 or h < 4:
            return
        self.original = to_gray(frame)[y:y + h, x:x + w].copy()
        self.working = self.original.copy()
        self.recent = None
        self.min_std = MIN_CONTRAST * float(self.original.std())
        self.tracker = self._make()
        self.tracker.init(frame, (x, y, w, h))

    def update_template(self, frame, box, alpha):
        # CSRT/KCF adapt their own model; this template only scores and re-centres.
        if self.working is None:
            return
        gray = to_gray(frame)
        x, y, w, h = intersect(box, (0, 0, gray.shape[1], gray.shape[0]))
        if w < 4 or h < 4:
            return
        patch = cv2.resize(gray[y:y + h, x:x + w], (self.working.shape[1], self.working.shape[0]))
        self.working = cv2.addWeighted(self.working, 1.0 - alpha, patch, alpha, 0.0)

    def use_original_template(self):
        if self.original is not None:
            self.working = self.original.copy()
        self.recent = None

    def observe(self, frame, box):
        p = gray_patch(to_gray(frame), box)
        if p is not None and self.original is not None:
            self.recent = p if float(p.std()) >= self.min_std else None

    def _verify(self, gray, box):
        """Best NCC match of the templates in a small window around `box`.

        Returns (refined_box, ncc) or (None, 0.0)."""
        x, y, w, h = (int(round(v)) for v in box)
        w, h = max(4, w), max(4, h)
        pad = max(6, int(round(0.35 * max(w, h))))
        wx, wy, ww, wh = intersect((x - pad, y - pad, w + 2 * pad, h + 2 * pad),
                                   (0, 0, gray.shape[1], gray.shape[0]))
        if ww <= w or wh <= h:
            return None, 0.0
        window = gray[wy:wy + wh, wx:wx + ww]
        best, best_loc = -1.0, None
        for tmpl in (self.original, self.working, self.recent):
            if tmpl is None:
                continue
            t = cv2.resize(tmpl, (w, h))
            _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(window, t, cv2.TM_CCOEFF_NORMED))
            if mx > best:
                best, best_loc = mx, loc
        return (float(wx + best_loc[0]), float(wy + best_loc[1]), float(w), float(h)), float(best)

    def _redetect(self, gray, region, expected_size, scales) -> MatchResult:
        """Search the widened region for the ORIGINAL target (multi-scale NCC)."""
        out = MatchResult()
        rx, ry, rw, rh = intersect(region, (0, 0, gray.shape[1], gray.shape[0]))
        roi = gray[ry:ry + rh, rx:rx + rw]
        best_val, best = -1.0, None
        for s in scales:
            tw = max(4, int(round(expected_size[0] * s)))
            th = max(4, int(round(expected_size[1] * s)))
            if tw >= roi.shape[1] or th >= roi.shape[0]:
                continue
            resp = cv2.matchTemplate(roi, cv2.resize(self.original, (tw, th)), cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(resp)
            if mx > best_val:
                best_val, best = mx, (rx + loc[0], ry + loc[1], tw, th, resp, loc)
        if best is None:
            return out
        bx, by, tw, th, resp, loc = best
        out.box = (float(bx), float(by), float(tw), float(th))
        out.ncc = float(best_val)
        out.psr = compute_psr(resp, loc)
        out.valid = True
        return out

    def match(self, frame, search_region, expected_size, scales):
        out = MatchResult()
        if self.tracker is None:
            return out
        gray = to_gray(frame)

        if self.reacquiring:
            # Lost: look for the original target; restart the tracker only on a real find.
            r = self._redetect(gray, search_region, expected_size, scales)
            if r.valid and r.ncc >= self.REDETECT_MIN:
                self.tracker = self._make()
                self.tracker.init(frame, tuple(int(round(v)) for v in r.box))
            return r

        ok, box = self.tracker.update(frame)
        if not ok or box[2] < 2 or box[3] < 2:
            return out  # invalid -> LOST -> re-detect next frame

        refined, q = self._verify(gray, box)
        if refined is None:
            refined, q = tuple(float(v) for v in box), 0.0
        q = clamp01(q)
        out.box = refined
        out.ncc = q
        out.psr = q * 12.0  # makes confidence ~= q under the default 0.5/0.5 fusion
        out.valid = True
        return out
