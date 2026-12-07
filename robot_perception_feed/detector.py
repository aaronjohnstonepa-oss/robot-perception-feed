"""Find objects described in words in an RGB camera frame.

The model is optional. Importing this module does not install or load model
weights, so callers can import the package without the optional model stack.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np


DEFAULT_MODEL = "google/owlv2-base-patch16"


@dataclass(frozen=True)
class Detection:
    """One object match in pixel coordinates, measured from the frame's top-left."""

    label: str
    score: float
    box: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax

    @property
    def center(self) -> tuple[float, float]:
        xmin, ymin, xmax, ymax = self.box
        return (xmin + xmax) / 2.0, (ymin + ymax) / 2.0


def _labels(description: str | Sequence[str]) -> list[str]:
    if isinstance(description, str):
        labels = [description]
    elif isinstance(description, Sequence) and not isinstance(description, bytes):
        labels = list(description)
    else:
        raise ValueError("Give an object description or a sequence of descriptions")
    if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Every object description must be nonempty text")
    labels = [label.strip() for label in labels]
    if len({label.casefold() for label in labels}) != len(labels):
        raise ValueError("Object descriptions must not be repeated")
    return labels


def _finite_number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


class PromptObjectDetector:
    """Wrap a local, text-prompted object detector; return no match as ``[]``.

    ``_pipeline`` is an injection point for tests. In normal use, the Hugging
    Face zero-shot-object-detection pipeline loads the model on first creation.
    No model weights are bundled with Robot Perception Feed.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "cpu",
        threshold: float = 0.2,
        *,
        _pipeline=None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be nonempty text")
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if isinstance(threshold, bool) or (value := _finite_number(threshold)) is None or not 0 <= value <= 1:
            raise ValueError("threshold must be a finite number from 0 to 1")
        self.model_id = model_id.strip()
        self.device = device
        self.threshold = value

        if device == "cuda":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("CUDA mode requires PyTorch with CUDA support") from exc
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but no usable CUDA device is available")

        if _pipeline is not None:
            self._pipeline = _pipeline
        else:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise RuntimeError("Install the optional object-detection dependencies first") from exc
            self._pipeline = pipeline(
                task="zero-shot-object-detection",
                model=self.model_id,
                device=-1 if device == "cpu" else 0,
                trust_remote_code=False,
            )

    def detect(self, frame_rgb: np.ndarray, description: str | Sequence[str]) -> list[Detection]:
        """Look for all requested objects in one frame and one model call.

        Boxes crossing an image edge are clipped. Invalid model outputs are
        ignored, and matches are ordered from highest to lowest confidence.
        """
        if not isinstance(frame_rgb, np.ndarray) or frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError("Expected an H x W x 3 uint8 RGB frame")
        height, width = frame_rgb.shape[:2]
        if not width or not height:
            raise ValueError("The RGB frame cannot be empty")
        labels = _labels(description)
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Install Pillow for object detection") from exc

        image = Image.fromarray(np.ascontiguousarray(frame_rgb))
        predictions = self._pipeline(image, candidate_labels=labels, threshold=self.threshold)
        if predictions is None:
            return []
        matches: list[Detection] = []
        for prediction in predictions:
            if not isinstance(prediction, Mapping):
                continue
            label = prediction.get("label")
            score = _finite_number(prediction.get("score"))
            box = prediction.get("box")
            if not isinstance(label, str) or not label.strip() or score is None or not self.threshold <= score <= 1:
                continue
            if not isinstance(box, Mapping):
                continue
            coords = [_finite_number(box.get(key)) for key in ("xmin", "ymin", "xmax", "ymax")]
            if any(value is None for value in coords):
                continue
            xmin, ymin, xmax, ymax = coords
            clipped = (max(0.0, min(float(width), xmin)), max(0.0, min(float(height), ymin)),
                       max(0.0, min(float(width), xmax)), max(0.0, min(float(height), ymax)))
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            matches.append(Detection(label.strip(), score, clipped))
        matches.sort(key=lambda item: item.score, reverse=True)
        return matches
