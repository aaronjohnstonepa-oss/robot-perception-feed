# Robot Perception Feed

Describe something a robot should look for, such as `a blue cup` or `a screwdriver`, and get a time-stamped feed of possible matches from an image, video or camera. Each match includes an image location and a score. Another program can read this feed when deciding what to inspect or do next.

This is a perception prototype. It does not control a robot, estimate an object's physical distance or guarantee that every described object will be recognised. A future robot controller must check that detections are recent and reliable, calibrate image positions to its workspace, and enforce its own motion limits.

## How it works

The program uses [Google's OWLv2 base model](https://huggingface.co/google/owlv2-base-patch16) for text-guided object detection. The model card lists an Apache 2.0 licence. You can give it one or several `--target` descriptions; one loaded model searches each frame for those descriptions. Its first run downloads approximately 620 MB of model weights. The weights stay in a local cache and are not part of this repository.

The Robot Perception Feed code is released under the [MIT licence](LICENSE). The separately downloaded model retains its own licence.

Processing runs on your computer. Camera frames are not sent to a hosted inference service. Detection scores are model outputs, not promises that an object is present. Check results against the image, especially for small, hidden or unfamiliar objects.

## Install on Linux

Use Python 3.11 or later. Install a CPU-only build of PyTorch first, then the remaining dependencies. The [PyTorch installer](https://pytorch.org/get-started/locally/) has current instructions for other systems and for a compatible NVIDIA CUDA build.

```sh
git clone https://github.com/aaronjohnstonepa-oss/robot-perception-feed.git
cd robot-perception-feed
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv/bin/python -m pip install -r requirements.txt
export HF_HOME="$PWD/.hf-cache"
```

Keep `HF_HOME` set when running the program so the downloaded model stays in this project's ignored cache.

The model runs on the CPU by default. On a compatible NVIDIA system, install the matching CUDA-enabled PyTorch build using the PyTorch installer and add `--model-device cuda` to a command. CUDA has not been validated on the reference Intel laptop.

## Look for objects

Run these examples from the project directory using your own photo or recording. The still-image command can also save a copy with the detected boxes drawn on it.

```sh
.venv/bin/python -m robot_perception_feed --image photo.jpg --target 'a blue cup' --out local-runs/cup.jsonl --annotated-out local-runs/cup.png
.venv/bin/python -m robot_perception_feed --image photo.jpg --target 'a cup' --target 'a screwdriver' --out local-runs/two-objects.jsonl
.venv/bin/python -m robot_perception_feed --video recording.mp4 --target 'a screwdriver' --frames 120 --out local-runs/video.jsonl
.venv/bin/python -m robot_perception_feed --device 0 --target 'a blue cup' --frames 120 --out local-runs/camera.jsonl
```

`--image` processes one still image. `--video` reads a recording, while `--device 0` opens the first camera. For video and camera input, `--frames` sets how many frames to process; `--frames 0` keeps running until stopped. `--out` writes one JSON record per processed frame. Without `--out`, the records appear in the terminal. The output includes target descriptions, detected boxes, scores and timestamps so another program can read it as a feed.

Each JSON record includes the requested descriptions, source and frame number, `found` or `not_found` status, and a `detections` list. A detection has a matching description, confidence score, pixel box, pixel centre and centre scaled to the image width and height. `frame_received_utc` and `emitted_utc` mark when software received the frame and produced the record; `timing_ms` records source-reading, detection and frame-age measurements. These timestamps do not measure when light first reached the camera sensor.

For example, a record might look like this (illustrative values, not a measured result):

```json
{"schema":"cybersnd.robot-perception.v1","source_kind":"image","frame_index":0,"frame_received_utc":"2026-12-08T01:00:00.000+00:00","emitted_utc":"2026-12-08T01:00:00.350+00:00","width_px":640,"height_px":480,"descriptions":["a blue cup"],"model":"google/owlv2-base-patch16","status":"found","detections":[{"description":"a blue cup","confidence":0.83,"box_xyxy_px":[100,120,220,330],"center_xy_px":[160,225],"center_xy_normalized":[0.25,0.46875]}],"timing_ms":{"source_read":2.1,"detection":345.0,"frame_age_at_emit":347.1}}
```

A receiving program can read one line at a time, ignore frames without a match, and reject observations that have become too old for its task:

```python
import json
import sys

for line in sys.stdin:
    frame = json.loads(line)
    if frame["status"] == "found":
        print(frame["detections"], file=sys.stderr)
```

The example only demonstrates reading the feed. A physical robot needs its own freshness checks, camera calibration and motion controller before using a match to move.

## What the feed can and cannot tell a robot

The boxes describe positions in image pixels. A box does not tell a robot where an object is in three-dimensional space or whether it is safe to approach. The feed also does not identify a unique object over time yet. Before connecting a physical arm, we plan to add camera calibration, tracking, stale-frame checks and a separate safety controller.

Our first measurements will cover detection quality and time spent processing frames on the reference computer. Later we can compare the same inputs on CPU and NVIDIA GPU hardware. We will label software timing separately from the full delay between a real-world event and physical robot movement.

This release uses Google's existing OWLv2 model. If measurements reveal a useful gap for our robotics work, we may investigate developing and training a CyberS&D vision model locally for a later version.
