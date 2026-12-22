"""Causal RGB clip datasets for folder and continuous MP4 DAVIS data."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image


def _read_mp4(path: Path, start: int = 0, count: int | None = None) -> torch.Tensor:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    while count is None or len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(frame.copy()).permute(2, 0, 1))
    capture.release()
    if count is not None and len(frames) != count:
        raise RuntimeError(f"Short read in {path}: expected {count}, got {len(frames)}")
    if not frames:
        raise RuntimeError(f"No frames read from {path}")
    return torch.stack(frames).float().div_(255)


class FrameClips(Dataset):
    def __init__(self, root, sequences, frames=4, stride=1, crop=None):
        if min(frames, stride) < 1 or (crop is not None and crop < 1):
            raise ValueError("Invalid clip or crop size")
        self.clips = []
        self.crop = crop
        for sequence in sequences:
            folder = Path(root) / sequence
            paths = sorted(
                (path for path in folder.iterdir() if path.suffix.lower() in (".jpg", ".png")),
                key=lambda path: int(path.stem.removeprefix("im")),
            )
            numbers = [int(path.stem.removeprefix("im")) for path in paths]
            if any(right != left + 1 for left, right in zip(numbers, numbers[1:])):
                raise ValueError(f"Nonconsecutive frames in {folder}")
            self.clips.extend(paths[start:start + frames] for start in range(0, len(paths) - frames + 1, stride))
        if not self.clips:
            raise ValueError("No complete clips")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        video = torch.stack([decode_image(str(path), mode=ImageReadMode.RGB) for path in self.clips[index]])
        return _random_crop(video.float().div_(255), self.crop)


def _random_crop(video: torch.Tensor, crop: int | None) -> torch.Tensor:
    if crop is None:
        return video
    height, width = video.shape[-2:]
    if min(height, width) < crop:
        raise ValueError(f"Crop {crop} exceeds frame size {(height, width)}")
    top = torch.randint(height - crop + 1, ()).item()
    left = torch.randint(width - crop + 1, ()).item()
    return video[..., top:top + crop, left:left + crop]


class MP4Clips(Dataset):
    """Non-overlapping-video clips indexed from a manifest written by the downloader."""

    def __init__(self, manifest, split, frames=8, stride=1, crop=256, sequences=None):
        if min(frames, stride) < 1:
            raise ValueError("Invalid clip or stride")
        manifest = Path(manifest)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        records = [record for record in payload["records"] if record["split"] == split]
        if sequences is not None:
            wanted = set(sequences)
            records = [record for record in records if record["sequence"] in wanted]
        self.root = manifest.parent
        self.frames = frames
        self.crop = crop
        self.clips = []
        for record in records:
            if record["frames"] < frames:
                continue
            path = self.root / record["file"]
            for start in range(0, record["frames"] - frames + 1, stride):
                self.clips.append((path, start, record["sequence"]))
        if not self.clips:
            raise ValueError(f"No {frames}-frame clips for split={split}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        path, start, _ = self.clips[index]
        return _random_crop(_read_mp4(path, start, self.frames), self.crop)


class MP4Sequences(Dataset):
    """Full continuous sequences for video-level validation and recovery curves."""

    def __init__(self, manifest, split, sequences=None, max_frames=None):
        manifest = Path(manifest)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        records = [record for record in payload["records"] if record["split"] == split]
        if sequences is not None:
            wanted = set(sequences)
            records = [record for record in records if record["sequence"] in wanted]
        self.root = manifest.parent
        self.records = records
        self.max_frames = max_frames

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        count = min(record["frames"], self.max_frames) if self.max_frames else None
        return _read_mp4(self.root / record["file"], 0, count), record["sequence"]