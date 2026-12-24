"""Pinned, checksum-verified RGB96 input. Pass the external data directory explicitly."""
import hashlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REV = '9b20067ecc5aa517dceea51155ccbc0a3b0f14ac'
SOURCE = f'https://huggingface.co/datasets/Seadraco/video_testsets_rgb96/resolve/{REV}/'


def entries(root):
    result = {}
    for line in (root / 'checksums.sha256').read_text(encoding='utf8').splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})\s+\*?(?:\./)?(ffmpeg/UVG/([A-Za-z0-9_-]+)/im\d{5}\.png)', line)
        if match:
            checksum, path, name = match.groups()
            result.setdefault(name, {})[path] = checksum
    if len(result) != 7 or any(sorted(block) != [f'ffmpeg/UVG/{name}/im{index:05}.png' for index in range(1, 97)]
                               for name, block in result.items()):
        raise ValueError('Incomplete UVG manifest')
    return sorted(result.items())


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / 'checksums.sha256'
    if not manifest.exists():
        response = requests.get(SOURCE + manifest.name, timeout=60)
        response.raise_for_status()
        manifest.write_bytes(response.content)

    def download(item):
        relative, expected = item
        path = root / relative
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Existing file differs: {path}')
            return
        for attempt in range(5):
            try:
                response = requests.get(SOURCE + relative, timeout=60)
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != expected:
                    raise ValueError(relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(response.content)
                return
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(5) as pool:
        for name, block in entries(root):
            list(pool.map(download, block.items()))
            print(name, len(block), 'verified', flush=True)


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
