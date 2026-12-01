"""Video I/O and the single-target tracking loop."""
from __future__ import annotations

import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .components import (ConfidenceEvaluator, ReacquisitionManager, TrackerMetrics,
                         Visualizer, compute_search_region, intersect, to_int_rect)
from .kalman import KalmanBoxTracker
from .matchers import IMatcher
from .redetect import AppearanceMemory
from .types import MatchResult, TrackerConfig, TrackState, TrackStatus


class VideoSource:
    def __init__(self) -> None:
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 30.0
        self.size: Tuple[int, int] = (0, 0)  # (w, h)

    def open_file(self, path: str) -> bool:
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            return False
        f = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = f if 1.0 < f < 1000.0 else 30.0  # some files report 0 or nonsense
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return True

    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> Optional[np.ndarray]:
        ok, frame = self.cap.read()
        return frame if ok and frame is not None and frame.size else None


def open_writer(path: str, fps: float, size: Tuple[int, int]) -> Optional[cv2.VideoWriter]:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not w.isOpened():
        print(f"[engine] warning: could not open writer at {path}")
        return None
    return w


def select_initial_roi(frame: np.ndarray, cfg: TrackerConfig):
    """Preset ROI or interactive selection. Returns (x, y, w, h) or None."""
    bounds = (0, 0, frame.shape[1], frame.shape[0])
    if cfg.init_roi is not None:
        roi = intersect(cfg.init_roi, bounds)
    else:
        win = "Select target  |  drag a box, ENTER/SPACE to confirm, c to cancel"
        roi = tuple(int(v) for v in cv2.selectROI(win, frame, False, False))
        cv2.destroyWindow(win)
    if roi[2] < 4 or roi[3] < 4:
        print("[engine] invalid/empty ROI")
        return None
    x, y, w, h = roi
    print(f"init roi: {x},{y},{w},{h}  (reuse with --roi {x},{y},{w},{h})")
    return roi


class TrackerEngine:
    # Appearance-memory thresholds (normalized cross-correlation, -1..1). Tuned on
    # logged re-detections: real ones score ~0.98 and sit near the predicted
    # position; wrong ones score ~0.78 and sit far from it.
    RELOCK_MIN = 0.90    # a re-detection must look this much like a remembered view ...
    REACH_BASE = 3.0     # ... and lie within this many box sizes of the predicted position,
    REACH_GROW = 0.25    # ... a radius that grows by this many box sizes per lost frame
    DRIFT_MIN = 0.4      # below this the "locked" box no longer looks like the target ...
    DRIFT_FRAMES = 4     # ... and after this many frames in a row we call it lost
    HEALTHY_MIN = 0.70   # only frames this similar to the memory are added to it
    CONFIRM = 2          # a re-detection must turn up in the same place this many frames in a row
    PROBATION = 30       # after a re-lock: frames before new looks are trusted, during
                         # which a clearly better match near the last trusted sighting wins
    CHALLENGE = 0.05     # how much better that match must look than the current lock
    DRIFT_LAG = 30       # the drift check compares only with looks at least this old
    CUT_DIFF = 25.0      # mean grey-level change (0-255) that marks a cut to a new shot

    def __init__(self, cfg: TrackerConfig, matcher: IMatcher) -> None:
        self.cfg = cfg
        self.matcher = matcher
        self.memory = AppearanceMemory()
        self.kalman = KalmanBoxTracker()
        self.confidence = ConfidenceEvaluator(cfg)
        self.reacq = ReacquisitionManager(cfg)
        self.metrics = TrackerMetrics()
        self.viz = Visualizer()

    # ---- frame-by-frame API (used by the CLI loop below and by the web server) ----
    def begin(self, frame: np.ndarray, roi) -> None:
        """One-time setup on the first frame: template + Kalman seed."""
        self.matcher.set_template(frame, roi)
        roi_f = tuple(float(v) for v in roi)
        self.kalman.init(roi_f)
        self.reacq.reset()
        self.believed = roi_f        # current best estimate of the target box
        self.last_confident = roi_f  # last box we actually measured (re-detect anchor)
        self.expansion = self.cfg.search_expansion
        self.last_was_lost = False
        self.memory.reset(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame, roi_f)
        self.frame_idx = 0
        self.drift = 0          # consecutive frames the locked box failed the memory check
        self.pending = None     # (box, count): a re-detection waiting for confirmation
        self.probation = 0      # frames left before the memory trusts a new lock
        self.trusted = roi_f    # last sighting before the most recent loss
        self.since_loss = 0     # frames since that loss (while searching or on probation)
        self.prev_small = self._small(frame)

    @staticmethod
    def _small(frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        k = max(1, max(g.shape) // 160)
        return cv2.resize(g, (g.shape[1] // k, g.shape[0] // k), interpolation=cv2.INTER_AREA)

    def _scene_cut(self, frame: np.ndarray) -> bool:
        """A hard cut to a different shot: most of the picture changes at once."""
        small = self._small(frame)
        cut = (small.shape == self.prev_small.shape
               and float(np.mean(cv2.absdiff(small, self.prev_small))) > self.CUT_DIFF)
        self.prev_small = small
        return cut

    def _plausible(self, box, score, predicted) -> bool:
        """Re-lock test: looks enough like a remembered view, and lies within reach of
        where the motion model expects the target (a reach that grows while lost)."""
        size = max(self.last_confident[2], self.last_confident[3])
        d = np.hypot((box[0] + box[2] / 2) - (predicted[0] + predicted[2] / 2),
                     (box[1] + box[3] / 2) - (predicted[1] + predicted[3] / 2)) / size
        reach = self.REACH_BASE + self.REACH_GROW * self.reacq.lost_frames
        return score >= self.RELOCK_MIN and d <= reach

    @staticmethod
    def _near(a, b) -> bool:
        """Two re-detections agree if their centres are within about half a box."""
        d = np.hypot((a[0] + a[2] / 2) - (b[0] + b[2] / 2), (a[1] + a[3] / 2) - (b[1] + b[3] / 2))
        return d <= 0.5 * max(a[2], a[3], b[2], b[3]) + 4

    def _redetect_region(self, frame, center=None, age=None) -> tuple:
        """Re-detection area: grows around a sighting the longer the target is missing."""
        x, y, w, h = self.last_confident if center is None else center
        age = self.reacq.lost_frames if age is None else age
        half = 1.5 * max(w, h) + 20.0 * age
        cx, cy = x + w / 2, y + h / 2
        return intersect((int(cx - half), int(cy - half), int(2 * half), int(2 * half)),
                         (0, 0, frame.shape[1], frame.shape[0]))

    def process(self, frame: np.ndarray) -> TrackState:
        """Track one frame. Records metrics and returns the frame's TrackState."""
        cfg = self.cfg
        t0 = time.perf_counter()

        # 1) Predict where the target should be. After a cut to a new shot the
        #    matcher's short-term view of the target means nothing: it must find
        #    the target as originally marked.
        if self._scene_cut(frame):
            self.matcher.use_original_template()
        predicted = self.kalman.predict()
        self.matcher.set_motion_hint(self.kalman.velocity())

        # 2) Build the search ROI. While locked, center on the prediction; once
        #    lost, RE-DETECT around the last position actually measured.
        searching = self.reacq.lost_frames > 0
        self.matcher.set_reacquiring(searching)
        search_center = self.last_confident if searching else predicted
        roi_rect = compute_search_region(search_center, self.expansion,
                                         (frame.shape[1], frame.shape[0]))

        # 3) Multi-scale match inside the ROI. While lost, re-locking is decided by
        #    the appearance memory alone (step 5) and the matcher is restarted on
        #    whatever it finds, so the matcher's own wide search would be wasted work.
        expected = (max(4, int(round(predicted[2]))), max(4, int(round(predicted[3]))))
        m = MatchResult() if searching else self.matcher.match(frame, roi_rect, expected, cfg.scales)

        # 4) Fuse confidence + gating (reachable radius grows with time lost).
        speed_ref = self.last_confident if searching else predicted
        size_ref = self.last_confident if searching else self.believed
        slack = min(8.0, 1.0 + self.reacq.lost_frames) if searching else 1.0
        ev = self.confidence.evaluate(m, speed_ref, size_ref, slack)

        # 5) Accept/reject, checked against the appearance memory.
        self.frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        box, conf, reseed = m.box, ev.confidence, False
        if searching:
            # Every re-lock goes through the appearance memory: the best match in
            # the search area must look like the target, be reachable from where
            # the motion model expects it, and turn up in the same place on
            # consecutive frames. The matcher is then restarted there (its own
            # model may have drifted while lost).
            accept = False
            found, score, _ = self.memory.search(gray, self._redetect_region(frame))
            if found is not None and self._plausible(found, score, predicted):
                if self.pending is not None and self._near(self.pending[0], found):
                    self.pending = (found, self.pending[1] + 1)
                else:
                    self.pending = (found, 1)
                if self.pending[1] >= self.CONFIRM:
                    accept, box, conf, reseed = True, found, score, True
            else:
                self.pending = None
        else:
            accept = ev.status != TrackStatus.LOST
            if accept:
                # Drift check: a "locked" box that stops resembling the target
                # (sliding onto smoke, sky or background) is declared lost. It
                # needs the matcher's own match score to be weak as well: a target
                # that turns or changes pose stops resembling its old looks while
                # the matcher still has a clear lock on it.
                self.memory.now = self.frame_idx
                sim, old_sim = self.memory.similarities(gray, m.box, self.DRIFT_LAG)
                unsure = m.ncc < cfg.strong_threshold
                self.drift = self.drift + 1 if old_sim < self.DRIFT_MIN and unsure else 0
                if self.drift >= self.DRIFT_FRAMES:
                    accept, conf = False, min(conf, max(0.0, sim))
                elif self.probation > 0:
                    # Just re-locked: if a clearly better match turns up near the
                    # last trusted sighting (the real target coming back into view
                    # after we locked onto a look-alike), switch to it.
                    self.since_loss += 1
                    found, score, _ = self.memory.search(
                        gray, self._redetect_region(frame, self.trusted, self.since_loss))
                    if (found is not None and score >= self.RELOCK_MIN
                            and score >= sim + self.CHALLENGE and not self._near(found, m.box)):
                        if self.pending is not None and self._near(self.pending[0], found):
                            self.pending = (found, self.pending[1] + 1)
                        else:
                            self.pending = (found, 1)
                        if self.pending[1] >= self.CONFIRM:
                            box, conf, reseed = found, score, True
                    else:
                        self.pending = None
                elif sim >= self.HEALTHY_MIN:
                    self.memory.add(gray, m.box, self.frame_idx)
                self.probation = max(0, self.probation - 1)

        if accept:
            if reseed:
                # Restart the matcher and the motion model on the re-detected
                # target, at its current size and appearance.
                self.matcher.set_template(frame, to_int_rect(box))
                self.kalman.init(box)
                self.believed = box
                self.probation = self.PROBATION
                self.drift = 0
            else:
                self.believed = self.kalman.correct(box)
            self.matcher.observe(frame, to_int_rect(box))
            if reseed or not self.probation:
                self.pending = None
            self.last_confident = box
            reported = TrackStatus.TRACKING if conf >= cfg.strong_threshold \
                else TrackStatus.UNCERTAIN
            if reported == TrackStatus.TRACKING and cfg.adapt and not reseed:
                self.matcher.update_template(frame, to_int_rect(box), cfg.template_learn_rate)
        else:
            self.believed = predicted  # coast on prediction only
            if not self.last_was_lost:
                self.matcher.use_original_template()  # revert to pristine on first loss
                if not self.probation:     # a loss of a trusted lock: remember where
                    self.trusted = self.last_confident
                    self.since_loss = 0
            self.since_loss += 1
            self.drift = 0
            reported = TrackStatus.REACQUIRING if self.last_was_lost else TrackStatus.LOST

        # 6) Reacquisition policy decides NEXT frame's search expansion.
        self.expansion = self.reacq.on_status(reported)
        self.last_was_lost = not accept

        frame_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record(reported, conf, frame_ms)
        return TrackState(
            box=self.believed, predicted=predicted, search_roi=roi_rect,
            confidence=conf, status=reported,
            lost_frames=self.reacq.lost_frames,
            fps=1000.0 / frame_ms if frame_ms > 0 else 0.0)

    # ---- CLI loop ----
    def run(self, source: VideoSource) -> bool:
        cfg = self.cfg
        frame = source.read()
        if frame is None:
            print("[engine] could not read first frame")
            return False
        roi = select_initial_roi(frame, cfg)
        if roi is None:
            return False

        self.begin(frame, roi)
        writer = open_writer(cfg.output_path, source.fps, source.size)

        while True:
            frame = source.read()
            if frame is None:
                break
            vis = self.viz.draw(frame, self.process(frame))
            if writer is not None:
                writer.write(vis)
            if cfg.display:
                cv2.imshow("lightweight-tracker", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

        self.metrics.print_summary(source.fps)
        if cfg.display:
            cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
            print(f"saved output video to: {cfg.output_path}")
        return True
