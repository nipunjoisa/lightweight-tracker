"""Local web server for the workspace UI in ui/.

Serves the static page and a small JSON API that runs the real tracker:

  GET  /api/health                      backend check
  POST /api/upload        (raw body)    save a video; returns its metadata
  GET  /api/videos/<id>/first.jpg       first frame, for drawing boxes
  POST /api/runs          (JSON)        {video, mode: single|multi, matcher, rois}
  GET  /api/runs/<id>/events            Server-Sent Events, one per tracked frame
  GET  /api/runs/<id>/frames/<i>.jpg    the raw frame i (downscaled)
  POST /api/runs/<id>/stop              cancel a run
  GET  /api/runs/<id>/video             annotated MP4 (after the run finishes)

Standard library only (plus the tracker's NumPy/OpenCV). Binds to 127.0.0.1.
Run:  python serve.py   (or python -m tracker.server)
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from .components import TrackerMetrics, Visualizer, intersect
from .engine import TrackerEngine
from .matchers import CvTrackerMatcher, TemplateMatcher
from .mosse import MosseMatcher
from .multi import MultiTargetTracker, draw_multi, track_label
from .types import TrackerConfig, TrackStatus

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / "ui"
UPLOAD_DIR = ROOT / "outputs" / "uploads"
EXPORT_DIR = ROOT / "outputs" / "videos"

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
MAX_UPLOAD = 4 * 1024 ** 3          # 4 GB
STREAM_MAX_SIDE = 1280              # frames sent to the browser are downscaled to this
KEEP_RUNS = 3                       # older runs' frames are dropped from memory

VIDEOS: Dict[str, dict] = {}
RUNS: Dict[str, "Run"] = {}
LOCK = threading.Lock()


def _jpeg(img: np.ndarray, max_side: int = STREAM_MAX_SIDE, quality: int = 80) -> bytes:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _open_writer(path: Path, fps: float, size) -> Optional[cv2.VideoWriter]:
    """H.264 if this OpenCV build can write it (plays in browsers), else MPEG-4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            return w
    return None


class TimedWriter:
    """Writes frames at a constant rate following their timestamps.

    Screen recordings and phone clips are often variable frame rate: frames are not
    evenly spaced. A constant-rate MP4 written one frame per frame would play too
    fast or too slow, so each frame is held (repeated) until the next one is due."""

    def __init__(self, writer: cv2.VideoWriter, fps: float) -> None:
        self.writer, self.fps = writer, fps
        self.last: Optional[np.ndarray] = None
        self.written = 0

    def write(self, img: np.ndarray, t: float) -> None:
        if self.last is not None:
            due = max(self.written + 1, int(round(t * self.fps))) if self.written == 0 \
                else int(round(t * self.fps))
            while self.written < due:
                self.writer.write(self.last)
                self.written += 1
        self.last = img

    def release(self) -> None:
        if self.last is not None:
            self.writer.write(self.last)
        self.writer.release()


class Clock:
    """Per-frame timestamps in seconds from the first frame (falls back to i/fps)."""

    def __init__(self, cap: cv2.VideoCapture, fps: float) -> None:
        self.cap, self.fps = cap, fps
        self.t0: Optional[float] = None
        self.prev = -1.0
        self.i = -1

    def now(self) -> float:
        self.i += 1
        ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        if self.t0 is None:
            self.t0 = ms
        t = (ms - self.t0) / 1000.0 if ms >= self.t0 else self.i / self.fps
        if self.i > 0 and (t <= self.prev or t - self.prev > 5.0):
            t = self.prev + 1.0 / self.fps   # missing or broken timestamp
        self.prev = t
        return round(t, 4)


def _r(b) -> List[float]:
    return [round(float(v), 1) for v in b]


# --------------------------------------------------------------------------
class Run:
    """One tracking job, processed on a background thread."""

    def __init__(self, video: dict, mode: str, matcher: str, rois: List[tuple]) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.video = video
        self.mode = mode
        self.matcher = matcher if mode == "single" else "mosse"
        self.rois = rois
        self.events: List[dict] = []
        self.frames: List[bytes] = []
        self.done = False
        self.error: Optional[str] = None
        self.summary: dict = {}
        self.cancelled = False
        self.cond = threading.Condition()
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video["name"]).stem)[:40] or "video"
        self.export_name = f"{stem}_{self.mode}_{self.matcher}.mp4"
        self.export_path = EXPORT_DIR / f"{self.id}_{self.export_name}"
        self.thread = threading.Thread(target=self._work, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _push(self, event: dict, frame: np.ndarray) -> None:
        jpg = _jpeg(frame)
        with self.cond:
            self.frames.append(jpg)
            event["i"] = len(self.events)
            self.events.append(event)
            self.cond.notify_all()

    def _work(self) -> None:
        cap = None
        writer = None
        try:
            cap = cv2.VideoCapture(self.video["path"])
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("could not read the first frame")
            fps = self.video["fps"]
            size = (frame.shape[1], frame.shape[0])
            cfg = TrackerConfig(display=False, init_roi=self.rois[0], init_rois=list(self.rois))
            raw = _open_writer(self.export_path, fps, size)
            writer = TimedWriter(raw, fps) if raw is not None else None
            self.clock = Clock(cap, fps)
            t = self.clock.now()

            # frame 0: the boxes the user drew
            self._push({
                "t": t, "status": TrackStatus.TRACKING.value, "conf": 1.0, "lost": 0, "fps": 0.0,
                "reacq": 0, "pred": None, "search": None,
                "tracks": [{"id": k, "label": ("P" if k == 0 else "T") + str(k), "box": _r(r),
                            "status": TrackStatus.TRACKING.value, "conf": 1.0, "primary": k == 0}
                           for k, r in enumerate(self.rois)],
            }, frame)
            if writer is not None:
                writer.write(frame, t)

            if self.mode == "multi":
                self._run_multi(cap, frame, cfg, writer)
            else:
                self._run_single(cap, frame, cfg, writer)
        except Exception as e:  # report to the browser instead of dying silently
            self.error = str(e)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            with self.cond:
                self.done = True
                self.cond.notify_all()

    def _run_single(self, cap, frame, cfg, writer) -> None:
        if self.matcher == "ncc":
            m = TemplateMatcher()
        elif self.matcher in ("csrt", "kcf"):
            m = CvTrackerMatcher(self.matcher)
        else:
            m = MosseMatcher(2.0, 8, 0.0, 0.0, True)
        eng = TrackerEngine(cfg, m)
        eng.begin(frame, self.rois[0])
        viz = Visualizer()
        while not self.cancelled:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = self.clock.now()
            st = eng.process(frame)
            if writer is not None:
                writer.write(viz.draw(frame, st), t)
            self._push({
                "t": t, "status": st.status.value, "conf": round(st.confidence, 3),
                "lost": st.lost_frames, "fps": round(st.fps, 1),
                "reacq": eng.metrics.reacquisitions,
                "pred": _r(st.predicted), "search": _r(st.search_roi),
                "tracks": [{"id": 0, "label": "P0", "box": _r(st.box), "status": st.status.value,
                            "conf": round(st.confidence, 3), "primary": True}],
            }, frame)
        self.summary = eng.metrics.summary()

    def _run_multi(self, cap, frame, cfg, writer) -> None:
        mtt = MultiTargetTracker(cfg, MosseMatcher(2.0, 8, anchor=0.0, prior_frac=0.0,
                                                   rot_enable=False))
        mtt.init(frame, self.rois)
        metrics = TrackerMetrics()
        while not self.cancelled:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = self.clock.now()
            t0 = time.perf_counter()
            mtt.step(frame)
            ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / ms if ms > 0 else 0.0
            prim = mtt.primary()
            if prim:
                metrics.record(prim.status, prim.conf, ms)
            if writer is not None:
                writer.write(draw_multi(frame, mtt, fps), t)
            self._push({
                "t": t, "status": prim.status.value if prim else TrackStatus.LOST.value,
                "conf": round(prim.conf, 3) if prim else 0.0,
                "lost": prim.missed if prim else 0, "fps": round(fps, 1),
                "reacq": metrics.reacquisitions, "pred": None, "search": None,
                "tracks": [{"id": t.id, "label": track_label(t), "box": _r(t.box),
                            "status": t.status.value, "conf": round(t.conf, 3),
                            "primary": t.primary} for t in mtt.tracks],
            }, frame)
        self.summary = metrics.summary()


# --------------------------------------------------------------------------
class Handler(SimpleHTTPRequestHandler):
    server_version = "LightweightTracker/1.0"

    def log_request(self, code="-", size="-"):  # keep the terminal quiet; errors still print
        try:
            if int(code) >= 400:
                super().log_request(code, size)
        except (TypeError, ValueError):
            pass

    # ---- helpers ----
    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, data: bytes, ctype: str, extra: Optional[dict] = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _err(self, code: int, msg: str) -> None:
        self._json({"error": msg}, code)

    def _run(self, rid: str) -> Optional[Run]:
        with LOCK:
            return RUNS.get(rid)

    # ---- routing ----
    def do_GET(self):
        path = urlparse(self.path).path
        if not path.startswith("/api/"):
            return super().do_GET()
        try:
            if path == "/api/health":
                return self._json({"ok": True})
            m = re.fullmatch(r"/api/videos/([0-9a-f]+)/first\.jpg", path)
            if m:
                v = VIDEOS.get(m.group(1))
                if not v:
                    return self._err(404, "unknown video")
                return self._bytes(v["first"], "image/jpeg", {"Cache-Control": "max-age=3600"})
            m = re.fullmatch(r"/api/runs/([0-9a-f]+)/frames/(\d+)\.jpg", path)
            if m:
                run = self._run(m.group(1))
                i = int(m.group(2))
                if not run or i >= len(run.frames) or not run.frames[i]:
                    return self._err(404, "no such frame")
                return self._bytes(run.frames[i], "image/jpeg", {"Cache-Control": "max-age=3600"})
            m = re.fullmatch(r"/api/runs/([0-9a-f]+)/events", path)
            if m:
                return self._events(m.group(1))
            m = re.fullmatch(r"/api/runs/([0-9a-f]+)/video", path)
            if m:
                return self._export(m.group(1))
            return self._err(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/upload":
                return self._upload()
            if path == "/api/runs":
                return self._start_run()
            m = re.fullmatch(r"/api/runs/([0-9a-f]+)/stop", path)
            if m:
                run = self._run(m.group(1))
                if run:
                    run.cancelled = True
                return self._json({"ok": True})
            return self._err(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---- endpoints ----
    def _upload(self) -> None:
        name = unquote(self.headers.get("X-Filename", "video.mp4"))
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXTS:
            return self._err(415, f"{name}: choose an MP4, MOV, M4V, AVI, MKV or WEBM file")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD:
            return self._err(413, "the file is empty or larger than 4 GB")

        vid = uuid.uuid4().hex[:12]
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        dest = UPLOAD_DIR / f"{vid}{ext}"
        remaining = length
        with open(dest, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        if remaining:
            dest.unlink(missing_ok=True)
            return self._err(400, "the upload was interrupted")

        cap = cv2.VideoCapture(str(dest))
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if not ok or frame is None:
            dest.unlink(missing_ok=True)
            return self._err(415, f"OpenCV couldn't decode {name}. Try converting it to MP4 (H.264).")

        info = {
            "id": vid, "name": name, "path": str(dest),
            # size comes from the decoded frame, so phone rotation is already applied
            "width": int(frame.shape[1]), "height": int(frame.shape[0]),
            "fps": fps if 1.0 < fps < 1000.0 else 30.0, "frames": max(0, count),
            "first": _jpeg(frame, max_side=1920, quality=88),
        }
        VIDEOS[vid] = info
        self._json({k: v for k, v in info.items() if k not in ("path", "first")})

    def _start_run(self) -> None:
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        except json.JSONDecodeError:
            return self._err(400, "bad JSON")
        v = VIDEOS.get(str(body.get("video", "")))
        if not v:
            return self._err(404, "unknown video; upload it again")
        mode = body.get("mode", "single")
        matcher = body.get("matcher", "mosse")
        if mode not in ("single", "multi") or matcher not in ("mosse", "csrt", "kcf", "ncc"):
            return self._err(400, "bad mode or matcher")
        bounds = (0, 0, v["width"], v["height"])
        rois = []
        for r in body.get("rois", []):
            try:
                box = intersect(tuple(int(round(float(x))) for x in r[:4]), bounds)
            except (TypeError, ValueError):
                continue
            if box[2] >= 4 and box[3] >= 4:
                rois.append(box)
        if not rois:
            return self._err(400, "draw at least one box (4 px or larger)")
        if mode == "single":
            rois = rois[:1]

        run = Run(v, mode, matcher, rois)
        with LOCK:
            for old in list(RUNS.values())[:-KEEP_RUNS + 1] if len(RUNS) >= KEEP_RUNS else []:
                old.cancelled = True
                old.frames = []
                RUNS.pop(old.id, None)
            RUNS[run.id] = run
        run.start()
        self._json({"id": run.id, "mode": run.mode, "matcher": run.matcher,
                    "rois": [list(r) for r in rois]})

    def _events(self, rid: str) -> None:
        run = self._run(rid)
        if not run:
            return self._err(404, "unknown run")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        sent = 0
        while True:
            with run.cond:
                while sent >= len(run.events) and not run.done:
                    run.cond.wait(timeout=10)
                    if sent >= len(run.events) and not run.done:
                        break  # heartbeat below keeps the connection alive
                batch = run.events[sent:]
                finished = run.done and sent + len(batch) >= len(run.events)
            if batch:
                self.wfile.write("".join(f"data: {json.dumps(e)}\n\n" for e in batch).encode())
                sent += len(batch)
            elif not finished:
                self.wfile.write(b": ping\n\n")
            self.wfile.flush()
            if finished:
                payload = {"summary": run.summary, "error": run.error, "cancelled": run.cancelled,
                           "export": run.export_path.exists()}
                self.wfile.write(f"event: done\ndata: {json.dumps(payload)}\n\n".encode())
                self.wfile.flush()
                return

    def _export(self, rid: str) -> None:
        run = self._run(rid)
        if not run:
            return self._err(404, "unknown run")
        if not run.done:
            return self._err(409, "the run is still processing")
        if not run.export_path.exists():
            return self._err(404, "no video was written")
        size = run.export_path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", f'attachment; filename="{run.export_name}"')
        self.end_headers()
        with open(run.export_path, "rb") as f:
            while chunk := f.read(1 << 20):
                self.wfile.write(chunk)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Serve the Lightweight Tracker workspace UI.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args(argv)
    handler = partial(Handler, directory=str(UI_DIR))
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    httpd.daemon_threads = True
    print(f"Lightweight Tracker UI: http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
