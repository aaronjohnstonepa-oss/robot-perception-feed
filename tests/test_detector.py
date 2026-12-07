import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from robot_perception_feed.detector import Detection, PromptObjectDetector


class FakePipeline:
    def __init__(self, predictions):
        self.predictions = predictions
        self.calls = []

    def __call__(self, image, *, candidate_labels, threshold):
        self.calls.append((image, candidate_labels, threshold))
        return self.predictions


def prediction(label, score, xmin, ymin, xmax, ymax):
    return {"label": label, "score": score,
            "box": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax}}


class PromptObjectDetectorTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((20, 30, 3), dtype=np.uint8)
        self.frame[5, 7] = (22, 44, 66)

    def test_multiple_descriptions_share_one_inference_call(self):
        fake = FakePipeline([
            prediction("a screwdriver", 0.60, 6, 4, 16, 14),
            prediction("a blue cup", 0.90, -5, 2, 12, 18),
            prediction("a blue cup", 0.10, 10, 5, 20, 15),
        ])
        detector = PromptObjectDetector(_pipeline=fake, threshold=0.2)
        matches = detector.detect(self.frame, ["  a blue cup ", "a screwdriver"])
        self.assertEqual(len(fake.calls), 1)
        image, labels, threshold = fake.calls[0]
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (30, 20))
        self.assertEqual(image.getpixel((7, 5)), (22, 44, 66))
        self.assertEqual(labels, ["a blue cup", "a screwdriver"])
        self.assertEqual(threshold, 0.2)
        self.assertEqual([match.label for match in matches], ["a blue cup", "a screwdriver"])
        self.assertEqual(matches[0].box, (0.0, 2.0, 12.0, 18.0))
        self.assertEqual(matches[0].center, (6.0, 10.0))
        self.assertEqual(matches[1].center, (11.0, 9.0))
        self.assertIsInstance(matches[0], Detection)
        with self.assertRaises(AttributeError):
            matches[0].score = 0.1

    def test_no_match_returns_empty_list(self):
        fake = FakePipeline([])
        self.assertEqual(PromptObjectDetector(_pipeline=fake).detect(self.frame, "a cup"), [])
        self.assertEqual(fake.calls[0][1], ["a cup"])

    def test_invalid_model_boxes_and_scores_are_ignored(self):
        fake = FakePipeline([
            prediction("cup", float("nan"), 0, 0, 10, 10),
            prediction("cup", 0.8, 15, 4, 10, 9),
            prediction("cup", 0.8, 35, 4, 45, 9),
            prediction("cup", 0.8, float("inf"), 4, 10, 9),
            prediction("cup", 0.8, 0, 0, 10, 0),
            prediction("cup", 1.3, 0, 0, 10, 10),
            {"label": "cup", "score": 0.8, "box": {"xmin": 0}},
            prediction("cup", 0.75, 22, 15, 40, 30),
        ])
        matches = PromptObjectDetector(_pipeline=fake).detect(self.frame, "cup")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].box, (22.0, 15.0, 30.0, 20.0))
        self.assertEqual(matches[0].center, (26.0, 17.5))

    def test_inputs_are_validated_before_inference(self):
        fake = FakePipeline([])
        detector = PromptObjectDetector(_pipeline=fake)
        for frame in (np.zeros((20, 30), dtype=np.uint8),
                      np.zeros((20, 30, 4), dtype=np.uint8),
                      np.zeros((20, 30, 3), dtype=np.float32),
                      np.zeros((0, 30, 3), dtype=np.uint8)):
            with self.subTest(shape=frame.shape, dtype=frame.dtype), self.assertRaises(ValueError):
                detector.detect(frame, "cup")
        for description in ("", "  ", [], ["cup", ""], ["cup", " CUP "], 123):
            with self.subTest(description=description), self.assertRaises(ValueError):
                detector.detect(self.frame, description)
        self.assertEqual(fake.calls, [])

    def test_constructor_validates_settings_and_unavailable_cuda(self):
        for threshold in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                PromptObjectDetector(threshold=threshold, _pipeline=FakePipeline([]))
        with self.assertRaises(ValueError):
            PromptObjectDetector(model_id=" ", _pipeline=FakePipeline([]))
        with self.assertRaises(ValueError):
            PromptObjectDetector(device="opencl", _pipeline=FakePipeline([]))
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                PromptObjectDetector(device="cuda", _pipeline=FakePipeline([]))


if __name__ == "__main__":
    unittest.main()
