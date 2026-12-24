"""Strict-deadline IDR reference. All emitted access units include their headers."""
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import math
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

from anchorjscc.channel import uses
from experiments.time_round14 import REPORT, FPS, MANIFEST, MP4Sequences, digest, entries, verify_data

CACHE = REPORT.parents[1] / 'outputs/round14'


def videos(root, dataset):
    if dataset == 'DAVIS':
        yield from MP4Sequences(MANIFEST, 'val')
        return
    for name, block in entries(root):
        frames = []
        for relative, expected in sorted(block.items()):
            if digest(root / relative) != expected:
                raise ValueError(relative)
            with Image.open(root / relative) as image:
                assert image.size == (1920, 1080) and image.mode == 'RGB'
                frame = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
                if dataset == 'UVG':
                    frame = torch.nn.functional.avg_pool2d(frame, 2)
                frames.append(frame.div_(255))
        yield torch.stack(frames), name


def capacity(size, snr):
    return math.floor(uses(size, 128) * math.log2(1 + 10**(snr/10)))


def encode(frame, qp, fps):
    import av
    codec = av.CodecContext.create('libx265', 'w')
    codec.width, codec.height = frame.width, frame.height
    codec.time_base = Fraction(1, fps)
    codec.pix_fmt = 'yuv420p'
    codec.options = {'preset': 'veryfast', 'tune': 'zerolatency', 'x265-params':
                     f'qp={qp}:keyint=1:repeat-headers=1:info=0:log-level=error:pools=none:frame-threads=1'}
    packet, = codec.encode(frame)
    return packet


def compress(frames, fps):
    import av
    size = frames.shape[-2:]
    bits = uses(size, 128) * 3
    assert bits <= capacity(size, 10)
    rows, reconstruction = [], []
    start = 38
    for index, rgb in enumerate(frames):
        array = (rgb*255).round().byte().permute(1, 2, 0).contiguous().numpy()
        begin = perf_counter()
        frame = av.VideoFrame.from_ndarray(array, format='rgb24')
        qp, attempts = start, 0
        while True:
            packet = encode(frame, qp, fps)
            attempts += 1
            used = 16 + 8*packet.size
            if used <= bits or qp == 51:
                break
            qp = min(51, qp + max(1, round(3*math.log2(used/bits))))
        start = max(1, qp - int(used < .85*bits))
        reduced = used > bits
        if reduced:
            frame = frame.reformat(width=2*(size[1]//4), height=2*(size[0]//4), format='yuv420p')
            for qp in (44, 48, 51):
                packet = encode(frame, qp, fps)
                attempts += 1
                used = 16 + 8*packet.size
                if used <= bits:
                    break
        sent = used <= bits
        tx = perf_counter()
        if sent:
            decoder = av.CodecContext.create('hevc', 'r')
            decoder.thread_count = 1
            image, = decoder.decode(packet)
            if reduced:
                image = image.reformat(width=size[1],height=size[0],format='rgb24')
            reconstruction.append(image.to_ndarray(format='rgb24'))
        else:
            reconstruction.append(np.zeros_like(array))
        stop = perf_counter()
        rows.append(dict(index=index, uses=uses(size,128), capacity10=capacity(size,10), budget=bits,
                         used=used if sent else 16, sent=sent, reduced=reduced, qp=qp, attempts=attempts,
                         tx_ms=(tx-begin)*1000, rx_ms=(stop-tx)*1000))
    return np.stack(reconstruction), pd.DataFrame(rows)


if __name__ == '__main__':
    torch.set_num_threads(3)
    verify_data()
    CACHE.mkdir(exist_ok=True, parents=True)
    rows = []
    for group in ('DAVIS','UVG','HD'):
        for frames, sequence in videos(Path(sys.argv[1]), group):
            path = CACHE / f'{group}_{sequence}.npz'
            if not path.exists() or not pd.read_csv(path.with_suffix('.csv')).sent.all():
                pixels, table = compress(frames, FPS[group])
                np.savez(path, pixels=pixels, sent=table.sent.values)
                table.to_csv(path.with_suffix('.csv'), index=False)
            table = pd.read_csv(path.with_suffix('.csv'))
            if 'reduced' not in table:
                table['reduced'] = False
            print(group, sequence, len(table), table.sent.sum(), table.tx_ms.median(), flush=True)
            rows.append(table.assign(dataset=group, sequence=sequence))
    pd.concat(rows).to_csv(REPORT/'packets.csv', index=False, float_format='%.4f')
