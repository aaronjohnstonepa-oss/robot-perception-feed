"""Check the public feed contract without downloading a detection model."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
import importlib.util
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from robot_perception_feed.cli import SCHEMA, main, observation
from robot_perception_feed.detector import Detection


class FakeDetector:
    def __init__(self, detections):
        self.model_id = "test-detector"
        self.detections = detections
        self.calls = []

    def detect(self, rgb_frame, descriptions):
        self.calls.append((rgb_frame.copy(), list(descriptions)))
        return self.detections


class ObservationTest(unittest.TestCase):
    def test_multiple_matches_keep_locations_and_timing_for_a_robot_consumer(self):
        detections = [
            Detection("a blue cup", 0.83251, (10, 20, 110, 120)),
            Detection("a screwdriver", 0.62512, (500, 100, 600, 200)),
        ]
        with patch("robot_perception_feed.cli._utc_now", return_value="2026-12-08T10:00:00.050+00:00"):
            event = observation(
                frame_index=7,
                source_kind="camera",
                width=640,
                height=480,
                descriptions=["a blue cup", "a screwdriver"],
                detections=detections,
                frame_received_utc="2026-12-08T10:00:00.000+00:00",
                source_read_ms=4.25,
                detection_ms=12.5,
                frame_age_ms=17.75,
                model_id="test-detector",
            )

        self.assertEqual(event["schema"], SCHEMA)
        self.assertEqual((event["source_kind"], event["frame_index"]), ("camera", 7))
        self.assertEqual((event["width_px"], event["height_px"]), (640, 480))
        self.assertEqual(event["descriptions"], ["a blue cup", "a screwdriver"])
        self.assertEqual(event["model"], "test-detector")
        self.assertEqual(event["status"], "found")
        self.assertEqual(event["frame_received_utc"], "2026-12-08T10:00:00.000+00:00")
        self.assertEqual(event["emitted_utc"], "2026-12-08T10:00:00.050+00:00")
        self.assertEqual(event["timing_ms"], {
            "source_read": 4.25, "detection": 12.5, "frame_age_at_emit": 17.75,
        })
        self.assertEqual(len(event["detections"]), 2)
        self.assertEqual(event["detections"][0], {
            "description": "a blue cup",
            "confidence": 0.8325,
            "box_xyxy_px": [10.0, 20.0, 110.0, 120.0],
            "center_xy_px": [60.0, 70.0],
            "center_xy_normalized": [0.09375, 0.14583],
        })
        self.assertEqual(event["detections"][1]["center_xy_px"], [550.0, 150.0])
        self.assertEqual(event["detections"][1]["center_xy_normalized"], [0.85938, 0.3125])
        self.assertNotIn("distance_m", event)
        json.dumps(event, allow_nan=False)

    def test_no_match_is_explicit_and_does_not_create_a_position(self):
        event = observation(
            frame_index=0, source_kind="image", width=80, height=40,
            descriptions=["a screwdriver"], detections=[],
            frame_received_utc="2026-12-08T10:00:00.000+00:00",
            source_read_ms=1, detection_ms=2, frame_age_ms=3,
            model_id="test-detector",
        )
        self.assertEqual(event["status"], "not_found")
        self.assertEqual(event["detections"], [])
        self.assertEqual(event["descriptions"], ["a screwdriver"])

    def test_invalid_frame_geometry_or_timing_cannot_enter_json_feed(self):
        base = dict(
            frame_index=0, source_kind="image", width=80, height=40,
            descriptions=["a cup"], detections=[],
            frame_received_utc="2026-12-08T10:00:00.000+00:00",
            source_read_ms=1, detection_ms=2, frame_age_ms=3,
            model_id="test-detector",
        )
        for replacement in ({"width": 0}, {"height": -1}, {"detection_ms": math.inf}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                observation(**(base | replacement))


@unittest.skipUnless(importlib.util.find_spec("cv2") is not None, "OpenCV is optional")
class StillImageCommandTest(unittest.TestCase):
    def setUp(self):
        import cv2

        self.cv2 = cv2
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.input_path = self.folder / "desk.png"
        self.bgr = np.zeros((40, 80, 3), dtype=np.uint8)
        self.bgr[10, 20] = (4, 8, 12)
        self.assertTrue(cv2.imwrite(str(self.input_path), self.bgr))

    def test_one_image_emits_one_json_line_with_both_requested_objects(self):
        fake = FakeDetector([
            Detection("a blue cup", 0.9, (8, 5, 24, 19)),
            Detection("a screwdriver", 0.7, (30, 10, 50, 30)),
        ])
        annotated = self.folder / "annotated.png"
        output = StringIO()
        with patch("robot_perception_feed.cli.PromptObjectDetector", return_value=fake):
            with redirect_stdout(output):
                result = main([
                    "--image", str(self.input_path),
                    "--target", "a blue cup", "--target", "a screwdriver",
                    "--annotated-out", str(annotated),
                ])

        self.assertEqual(result, 0)
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        event = json.loads(lines[0])
        self.assertEqual((event["schema"], event["source_kind"], event["frame_index"]),
                         (SCHEMA, "image", 0))
        self.assertEqual((event["width_px"], event["height_px"]), (80, 40))
        self.assertEqual(event["status"], "found")
        self.assertEqual([item["description"] for item in event["detections"]],
                         ["a blue cup", "a screwdriver"])
        self.assertEqual([item["center_xy_normalized"] for item in event["detections"]],
                         [[0.2, 0.3], [0.5, 0.5]])
        self.assertEqual([item["box_xyxy_px"] for item in event["detections"]],
                         [[8.0, 5.0, 24.0, 19.0], [30.0, 10.0, 50.0, 30.0]])
        for key in ("frame_received_utc", "emitted_utc"):
            timestamp = datetime.fromisoformat(event[key])
            self.assertEqual(timestamp.tzinfo, timezone.utc)
        self.assertLessEqual(event["timing_ms"]["detection"], event["timing_ms"]["frame_age_at_emit"])
        self.assertEqual(len(fake.calls), 1)
        rgb_frame, descriptions = fake.calls[0]
        self.assertEqual(descriptions, ["a blue cup", "a screwdriver"])
        self.assertEqual(rgb_frame[10, 20].tolist(), [12, 8, 4])
        marked = self.cv2.imread(str(annotated))
        self.assertIsNotNone(marked)
        self.assertEqual(marked.shape, self.bgr.shape)
        self.assertTrue(np.any(marked != self.bgr))

    def test_no_match_writes_an_explicit_empty_json_record(self):
        fake = FakeDetector([])
        feed_path = self.folder / "feed.jsonl"
        output = StringIO()
        with patch("robot_perception_feed.cli.PromptObjectDetector", return_value=fake):
            with redirect_stdout(output):
                result = main([
                    "--image", str(self.input_path), "--target", "a screwdriver",
                    "--out", str(feed_path),
                ])

        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue(), "")
        lines = feed_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        event = json.loads(lines[0])
        self.assertEqual(event["status"], "not_found")
        self.assertEqual(event["detections"], [])
        self.assertEqual(fake.calls[0][1], ["a screwdriver"])


if __name__ == "__main__":
    unittest.main()
