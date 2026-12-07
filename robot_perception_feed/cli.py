"""Emit one JSON observation per image or video frame.

This is a perception feed. It does not plan motion or control a robot.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns
from typing import TextIO

import numpy as np

from .detector import DEFAULT_MODEL, Detection, PromptObjectDetector


SCHEMA = "cybersnd.robot-perception.v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _number(value: float, places: int = 3) -> float:
    """Keep the feed compact without losing useful pixel precision."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("A detection contained a non-finite number")
    return round(number, places)


def observation(
    *,
    frame_index: int,
    source_kind: str,
    width: int,
    height: int,
    descriptions: list[str],
    detections: list[Detection],
    frame_received_utc: str,
    source_read_ms: float,
    detection_ms: float,
    frame_age_ms: float,
    model_id: str,
) -> dict:
    """Build a frame observation without guessing depth or robot coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("Frame dimensions must be positive")
    matches = []
    for item in detections:
        cx, cy = item.center
        matches.append({
            "description": item.label,
            "confidence": _number(item.score, 4),
            "box_xyxy_px": [_number(v) for v in item.box],
            "center_xy_px": [_number(cx), _number(cy)],
            "center_xy_normalized": [_number(cx / width, 5), _number(cy / height, 5)],
        })
    return {
        "schema": SCHEMA,
        "source_kind": source_kind,
        "frame_index": frame_index,
        "frame_received_utc": frame_received_utc,
        "emitted_utc": _utc_now(),
        "width_px": width,
        "height_px": height,
        "descriptions": descriptions,
        "model": model_id,
        "status": "found" if matches else "not_found",
        "detections": matches,
        "timing_ms": {
            "source_read": _number(source_read_ms),
            "detection": _number(detection_ms),
            "frame_age_at_emit": _number(frame_age_ms),
        },
    }


def _annotate(cv2, bgr: np.ndarray, detections: list[Detection], path: Path) -> None:
    """Save a still-image inspection view; it is never part of the data feed."""
    preview = bgr.copy()
    for item in detections:
        x0, y0, x1, y1 = (int(round(v)) for v in item.box)
        cv2.rectangle(preview, (x0, y0), (x1, y1), (30, 210, 50), 2)
        caption = f"{item.label}  {item.score:.2f}"
        cv2.putText(preview, caption, (x0, max(18, y0 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 210, 50), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), preview):
        raise OSError(f"Could not write annotated image to {path}")


def _emit(
    *,
    cv2,
    bgr: np.ndarray,
    detector: PromptObjectDetector,
    descriptions: list[str],
    source_kind: str,
    frame_index: int,
    frame_received_utc: str,
    frame_ready_ns: int,
    source_read_ms: float,
    sink: TextIO,
) -> list[Detection]:
    start = perf_counter_ns()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    detections = detector.detect(rgb, descriptions)
    finished = perf_counter_ns()
    event = observation(
        frame_index=frame_index,
        source_kind=source_kind,
        width=bgr.shape[1],
        height=bgr.shape[0],
        descriptions=descriptions,
        detections=detections,
        frame_received_utc=frame_received_utc,
        source_read_ms=source_read_ms,
        detection_ms=(finished - start) / 1e6,
        frame_age_ms=(finished - frame_ready_ns) / 1e6,
        model_id=detector.model_id,
    )
    sink.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
    sink.flush()
    return detections


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Inspect one local image")
    source.add_argument("--video", type=Path, help="Inspect a local video")
    source.add_argument("--device", type=int, help="Camera number, usually 0")
    parser.add_argument("--target", action="append", required=True,
                        help="Object description to look for; repeat for several objects")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Hugging Face detector model")
    parser.add_argument("--model-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="Minimum model score from 0 to 1 (default: 0.2)")
    parser.add_argument("--frames", type=int, default=120,
                        help="Video/camera frames to process (default: 120; 0 means until stopped)")
    parser.add_argument("--out", type=Path, help="Write JSONL here instead of standard output")
    parser.add_argument("--annotated-out", type=Path,
                        help="Save boxes drawn on a still image (requires --image)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.device is not None and args.device < 0:
        parser.error("--device must be zero or greater")
    if args.frames < 0:
        parser.error("--frames cannot be negative")
    if not math.isfinite(args.confidence) or not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    descriptions = [text.strip() for text in args.target]
    if any(not text for text in descriptions) or len({s.casefold() for s in descriptions}) != len(descriptions):
        parser.error("Use distinct, nonempty --target descriptions")
    if args.annotated_out is not None and args.image is None:
        parser.error("--annotated-out works only with --image")
    for path in (args.out, args.annotated_out):
        if path is not None and path.exists():
            parser.error(f"Refusing to overwrite {path}")
    try:
        import cv2
    except ImportError:
        parser.exit(2, "Install the optional camera/object requirements first.\n")
    try:
        detector = PromptObjectDetector(model_id=args.model, device=args.model_device,
                                        threshold=args.confidence)
    except (ImportError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Could not start the object detector: {exc}\n")

    sink: TextIO = sys.stdout
    opened_sink: TextIO | None = None
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        opened_sink = args.out.open("x", encoding="utf-8")
        sink = opened_sink
    try:
        if args.image is not None:
            start = perf_counter_ns()
            bgr = cv2.imread(str(args.image))
            ready = perf_counter_ns()
            if bgr is None:
                parser.exit(2, f"Could not read image: {args.image}\n")
            matches = _emit(cv2=cv2, bgr=bgr, detector=detector,
                            descriptions=descriptions, source_kind="image", frame_index=0,
                            frame_received_utc=_utc_now(), frame_ready_ns=ready,
                            source_read_ms=(ready - start) / 1e6, sink=sink)
            if args.annotated_out is not None:
                _annotate(cv2, bgr, matches, args.annotated_out)
            return 0

        source = str(args.video) if args.video is not None else args.device
        source_kind = "video" if args.video is not None else "camera"
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            parser.exit(2, f"Could not open {source_kind}: {source}\n")
        processed = 0
        try:
            while args.frames == 0 or processed < args.frames:
                start = perf_counter_ns()
                ok, bgr = capture.read()
                ready = perf_counter_ns()
                if not ok:
                    if source_kind == "camera" or processed == 0:
                        parser.exit(2, f"{source_kind.title()} stopped after {processed} frames.\n")
                    break
                _emit(cv2=cv2, bgr=bgr, detector=detector,
                      descriptions=descriptions, source_kind=source_kind,
                      frame_index=processed, frame_received_utc=_utc_now(),
                      frame_ready_ns=ready, source_read_ms=(ready - start) / 1e6,
                      sink=sink)
                processed += 1
        except KeyboardInterrupt:
            print("Stopped by user.", file=sys.stderr)
        finally:
            capture.release()
        return 0
    finally:
        if opened_sink is not None:
            opened_sink.close()
