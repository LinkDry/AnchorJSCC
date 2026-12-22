"""Causal RGB clips from sequence folders with integer frame IDs."""

from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image


class FrameClips(Dataset):
    def __init__(self, root, sequences, frames=4, stride=1, crop=None):
        if min(frames, stride) < 1 or (crop is not None and crop < 1):
            raise ValueError('Invalid clip or crop size')
        self.clips = []
        self.crop = crop
        for sequence in sequences:
            folder = Path(root) / sequence
            paths = sorted((path for path in folder.iterdir() if path.suffix.lower() in ('.jpg', '.png')),
                           key=lambda path: int(path.stem.removeprefix('im')))
            numbers = [int(path.stem.removeprefix('im')) for path in paths]
            if any(right != left + 1 for left, right in zip(numbers, numbers[1:])):
                raise ValueError(f'Nonconsecutive frames in {folder}')
            self.clips.extend(paths[start:start + frames] for start in range(0, len(paths) - frames + 1, stride))
        if not self.clips:
            raise ValueError('No complete clips')

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        video = torch.stack([decode_image(str(path), mode=ImageReadMode.RGB) for path in self.clips[index]])
        if self.crop is not None:
            height, width = video.shape[-2:]
            if min(height, width) < self.crop:
                raise ValueError('Crop exceeds image dimensions')
            top = torch.randint(height - self.crop + 1, ()).item()
            left = torch.randint(width - self.crop + 1, ()).item()
            video = video[..., top:top + self.crop, left:left + self.crop]
        return video.float().div_(255)
