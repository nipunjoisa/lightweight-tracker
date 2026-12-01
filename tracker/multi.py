"""Multi-target tracking: one shared MOSSE heat map, one Kalman track per object.

Identity is carried by motion (the Kalman state), NOT appearance -- which is the
whole point for near-identical objects.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .components import (TrackerMetrics, center, clamp01, compute_search_region,
                         intersect, status_color, to_int_rect)
from .engine import VideoSource, open_writer, select_initial_roi
from .kalman import KalmanBoxTracker
from .mosse import MosseMatcher
from .types import Box, TrackerConfig, TrackStatus


@dataclass
class MtTrack:
    id: int
    kf: KalmanBoxTracker
    box: Box
    conf: float = 0.0
    missed: int = 0   # consecutive frames without a match
    hits: int = 0
    primary: bool = False  # the first user-marked target (owns the shared appearance model)
    user: bool = False     # marked by the user (never culled, unlike auto-spawned distractors)
    status: TrackStatus = TrackStatus.TRACKING


class MultiTargetTracker:
    def __init__(self, cfg: TrackerConfig, appearance: MosseMatcher) -> None:
        self.cfg = cfg
        self.app = appearance
        self.tracks: List[MtTrack] = []
        self.target_size = (0, 0)
        self.next_id = 0
        self.max_tracks = 12  # user-marked targets plus auto-detected look-alikes
        self.max_missed = 30  # cull a distractor after this
        self.scan_every = 5   # frames between full-frame scans for new objects
        self.min_contrast = 0.0  # a new detection must have at least this much texture
        self.frame_idx = 0

    def init(self, frame: np.ndarray, rois) -> None:
        """rois: one box, or a list of boxes. The first is the primary target and
        defines the shared appearance model; the rest are tracked from their boxes
        (so they should be the same kind of object as the first)."""
        if rois and isinstance(rois[0], (int, float)):
            rois = [rois]
        primary = rois[0]
        self.app.set_template(frame, primary)
        # plain sky or glare can light up the heat map; real look-alikes have
        # contrast comparable to the marked target
        self.min_contrast = 0.35 * self._contrast(frame, primary)
        self.target_size = (max(8, primary[2]), max(8, primary[3]))
        tw, th = self.target_size
        for i, roi in enumerate(rois):
            if i == 0:
                box = tuple(float(v) for v in roi)
            else:  # same size as the shared filter, centered on the user's box
                cx, cy = roi[0] + roi[2] * 0.5, roi[1] + roi[3] * 0.5
                box = (cx - tw * 0.5, cy - th * 0.5, float(tw), float(th))
            kf = KalmanBoxTracker()
            kf.init(box)
            self.tracks.append(MtTrack(self.next_id, kf, box, primary=(i == 0),
                                       user=True, hits=1))
            self.next_id += 1

    def primary(self) -> Optional[MtTrack]:
        for t in self.tracks:
            if t.primary:
                return t
        return self.tracks[0] if self.tracks else None

    def _region(self, frame_wh):
        """Union of all predicted boxes, padded, so the heat map covers every track."""
        x0 = min(t.box[0] for t in self.tracks)
        y0 = min(t.box[1] for t in self.tracks)
        x1 = max(t.box[0] + t.box[2] for t in self.tracks)
        y1 = max(t.box[1] + t.box[3] for t in self.tracks)
        pad_x, pad_y = self.target_size[0] * 2.0, self.target_size[1] * 2.0
        r = (int(round(x0 - pad_x)), int(round(y0 - pad_y)),
             int(round((x1 - x0) + 2 * pad_x)), int(round((y1 - y0) + 2 * pad_y)))
        return intersect(r, (0, 0, frame_wh[0], frame_wh[1]))

    def _spawn(self, box: Box) -> None:
        if len(self.tracks) >= self.max_tracks:
            return
        kf = KalmanBoxTracker()
        kf.init(box)
        self.tracks.append(MtTrack(self.next_id, kf, box, status=TrackStatus.REACQUIRING))
        self.next_id += 1

    @staticmethod
    def _contrast(frame: np.ndarray, box) -> float:
        x, y, w, h = intersect(to_int_rect(box), (0, 0, frame.shape[1], frame.shape[0]))
        if w < 2 or h < 2:
            return 0.0
        patch = frame[y:y + h, x:x + w]
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return float(patch.std())

    def _merge_duplicates(self) -> None:
        """Drop auto-detected tracks that overlap another track on the same object.

        The track that stays is the user-marked one, else the one matched more often."""
        tw, th = self.target_size
        near = 0.6 * max(tw, th)
        keep = sorted(self.tracks, key=lambda t: (not t.primary, not t.user, -t.hits, t.id))
        kept: List[MtTrack] = []
        for t in keep:
            c = center(t.box)
            if not t.user and any(math.hypot(center(k.box)[0] - c[0], center(k.box)[1] - c[1]) < near
                                  for k in kept):
                continue
            kept.append(t)
        ids = {t.id for t in kept}
        self.tracks = [t for t in self.tracks if t.id in ids]

    def step(self, frame: np.ndarray) -> None:
        if not self.tracks:
            return
        cfg = self.cfg
        tw, th = self.target_size

        # 1) Predict every track.
        for t in self.tracks:
            t.box = t.kf.predict()

        # 2) Read the shared heat map -> candidate detections (peaks). Usually only
        #    around the current tracks; every few frames over the whole frame, so
        #    look-alikes anywhere in view get picked up as new tracks.
        self.frame_idx += 1
        scan = self.frame_idx % self.scan_every == 1 and len(self.tracks) < self.max_tracks
        region = self._region((frame.shape[1], frame.shape[0]))
        dets = self.app.detect(frame, region, len(self.tracks) + 2, cfg.weak_threshold * 12.0)
        if scan:
            for d in self.app.scan(frame, self.max_tracks + 2, cfg.weak_threshold * 12.0):
                c = center(d.box)
                if all(math.hypot(center(e.box)[0] - c[0], center(e.box)[1] - c[1])
                       >= 0.5 * min(tw, th) for e in dets):
                    dets.append(d)

        # One peak per object: a large object can light up two nearby peaks, and a
        # track whose own object slipped away would otherwise grab the second one
        # and pile onto its neighbour. Keep the strongest peak within 0.4 box lengths.
        dets.sort(key=lambda d: -d.psr)
        nms = []
        for d in dets:
            c = center(d.box)
            if all(math.hypot(center(k.box)[0] - c[0], center(k.box)[1] - c[1]) >= 0.4 * max(tw, th)
                   for k in nms):
                nms.append(d)
        dets = nms

        # 3) Greedy association by motion: each track (primary first) claims its nearest
        #    unclaimed detection within a speed-scaled gate.
        claim = [-1] * len(dets)
        order = sorted(range(len(self.tracks)),
                       key=lambda i: (not self.tracks[i].primary, not self.tracks[i].user))
        track_det = [-1] * len(self.tracks)
        for ti in order:
            pc = center(self.tracks[ti].box)
            gate = cfg.max_speed * (1.0 + min(7, self.tracks[ti].missed))
            best, best_det = float("inf"), -1
            for di, d in enumerate(dets):
                if claim[di] >= 0:
                    continue
                dc = center(d.box)
                dist = math.hypot(dc[0] - pc[0], dc[1] - pc[1])
                if dist < best and dist <= gate:
                    best, best_det = dist, di
            if best_det >= 0:
                claim[best_det] = ti
                track_det[ti] = best_det

        # 4) Update matched, coast unmatched.
        for ti, t in enumerate(self.tracks):
            if track_det[ti] >= 0:
                d = dets[track_det[ti]]
                cx, cy = center(d.box)
                meas = (cx - tw * 0.5, cy - th * 0.5, float(tw), float(th))
                t.box = t.kf.correct(meas)
                t.conf = clamp01(d.psr / 12.0)
                t.missed = 0
                t.hits += 1
                t.status = TrackStatus.TRACKING if t.conf >= cfg.strong_threshold \
                    else TrackStatus.UNCERTAIN
                # Adapt the shared appearance only from the PRIMARY's confident match,
                # so a distractor can never drag the shared filter off the real target.
                if t.primary and t.status == TrackStatus.TRACKING and cfg.adapt:
                    self.app.update_template(frame, to_int_rect(t.box), cfg.template_learn_rate)
            else:
                t.box = t.kf.state_box()  # coast on prediction
                t.conf = 0.0
                t.missed += 1
                t.status = TrackStatus.REACQUIRING if t.missed > 1 else TrackStatus.LOST

        # 5) Merge duplicates: an auto-detected track sitting on the same object as
        #    another track (a large object lights up several heat-map peaks) is dropped.
        self._merge_duplicates()

        # 6) Spawn a track for any strong, unclaimed, well-separated detection.
        sep = max(tw, th)
        for di, d in enumerate(dets):
            if claim[di] >= 0 or d.psr < cfg.strong_threshold * 12.0:
                continue
            c = center(d.box)
            if any(math.hypot(center(t.box)[0] - c[0], center(t.box)[1] - c[1]) < sep
                   for t in self.tracks):
                continue
            if self._contrast(frame, d.box) < self.min_contrast:
                continue
            self._spawn((c[0] - tw * 0.5, c[1] - th * 0.5, float(tw), float(th)))

        # 7) Cull stale auto-spawned distractors (never user-marked targets -- they coast).
        self.tracks = [t for t in self.tracks if t.user or t.missed <= self.max_missed]


def select_initial_rois(frame: np.ndarray, cfg: TrackerConfig):
    """Preset --roi boxes, or interactive multi-box selection.

    Interactive: drag a box, press ENTER/SPACE to confirm it, repeat for each
    object, then press ESC (or q) to finish. The first box is the primary target.
    """
    bounds = (0, 0, frame.shape[1], frame.shape[0])
    if cfg.init_rois:
        rois = [intersect(r, bounds) for r in cfg.init_rois]
    else:
        win = ("Multi-select | drag a box + ENTER/SPACE to add it, repeat for each "
               "object, ESC when done (first box = primary)")
        picked = cv2.selectROIs(win, frame, False, False)
        cv2.destroyWindow(win)
        rois = [tuple(int(v) for v in r) for r in picked]
    rois = [r for r in rois if r[2] >= 4 and r[3] >= 4]
    if not rois:
        print("[multi] no valid boxes selected")
        return None
    for i, (x, y, w, h) in enumerate(rois):
        print(f"{'primary' if i == 0 else 'target '}{i}: {x},{y},{w},{h}  "
              f"(reuse with --roi {x},{y},{w},{h})")
    return rois


def track_label(t: MtTrack) -> str:
    """P = primary, T = other user-marked target, D = auto-detected distractor."""
    return f"{'P' if t.primary else ('T' if t.user else 'D')}{t.id}"


def draw_multi(frame: np.ndarray, mtt: "MultiTargetTracker", fps: float) -> np.ndarray:
    """Annotate a frame with every track (used by the CLI and the web export)."""
    vis = frame.copy()
    prim = mtt.primary()
    for t in mtt.tracks:
        col = status_color(t.status)
        x, y, w, h = to_int_rect(t.box)
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2 if t.primary else 1, cv2.LINE_AA)
        cx, cy = center(t.box)
        cv2.circle(vis, (int(cx), int(cy)), 5 if t.primary else 3, col, -1, cv2.LINE_AA)
        cv2.putText(vis, track_label(t), (x, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    hud = (f"MULTI  tracks:{len(mtt.tracks)}  "
           f"{prim.status.value if prim else '-'}  "
           f"conf:{prim.conf if prim else 0.0:.2f}  fps:{fps:.0f}")
    cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def run_multi_target(source: VideoSource, cfg: TrackerConfig) -> int:
    frame = source.read()
    if frame is None:
        print("[multi] cannot read first frame")
        return 3
    rois = select_initial_rois(frame, cfg)
    if rois is None:
        return 3

    mtt = MultiTargetTracker(cfg, MosseMatcher(2.0, 8, anchor=0.0, prior_frac=0.0,
                                               rot_enable=False))
    mtt.init(frame, rois)
    writer = open_writer(cfg.output_path, source.fps, source.size)
    metrics = TrackerMetrics()

    while True:
        frame = source.read()
        if frame is None:
            break
        t0 = time.perf_counter()
        mtt.step(frame)
        frame_ms = (time.perf_counter() - t0) * 1000.0

        vis = draw_multi(frame, mtt, 1000.0 / frame_ms if frame_ms > 0 else 0.0)
        prim = mtt.primary()
        if prim:
            metrics.record(prim.status, prim.conf, frame_ms)
        if writer is not None:
            writer.write(vis)
        if cfg.display:
            cv2.imshow("lightweight-tracker [multi]", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break

    metrics.print_summary(source.fps)
    if cfg.display:
        cv2.destroyAllWindows()
    if writer is not None:
        writer.release()
        print(f"saved output video to: {cfg.output_path}")
    return 0
