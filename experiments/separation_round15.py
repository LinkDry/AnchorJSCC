"""Zero-lookahead HEVC, actual LDPC frames and conservative broken-chain PLC."""
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from anchorjscc.channel import draw_trace, transmit, uses
from anchorjscc.methods import freeze_received
from experiments.fec_round15 import WLAN, capacity, SYMBOLS, INFO
from experiments.ray_round15 import CACHE, REPORT, SEEDS, cases, measure, videos, verify_data
from experiments.x265_round14 import FPS


def encoder(size, fps, qp, inter):
    import av
    codec = av.CodecContext.create('libx265', 'w')
    codec.height, codec.width = size
    codec.time_base = Fraction(1, fps)
    codec.pix_fmt = 'yuv420p'
    options = (f'qp={qp}:keyint={16 if inter else 1}:ipratio=1:ref=1:bframes=0:rc-lookahead=0:'
               'scenecut=0:open-gop=0:repeat-headers=1:info=0:log-level=error:pools=none:frame-threads=1')
    codec.options = {'preset': 'veryfast', 'tune': 'zerolatency', 'x265-params': options}
    return codec


def compress(video, fps, inter):
    import av
    size = video.shape[-2:]
    limit = capacity(uses(size, 128))
    active, initial = False, 38
    for index, rgb in enumerate(video):
        frame = av.VideoFrame.from_ndarray((rgb*255).round().byte().permute(1, 2, 0).contiguous().numpy(),
                                           format='rgb24')
        retry = False
        if active and index % 16:
            packet, = codec.encode(frame)
            assert not packet.is_keyframe
            retry = packet.size > limit
        if not active or not index % 16 or retry:
            qp = initial
            while True:
                codec = encoder(size, fps, qp, inter)
                packet, = codec.encode(frame)
                assert packet.is_keyframe
                if packet.size <= limit or qp == 51:
                    break
                qp = min(51, qp+max(1, round(3*math.log2(packet.size/limit))))
            initial = max(1, qp-int(packet.size < .85*limit))
            active = inter and packet.size <= limit
            if packet.size > limit:
                reduced = (2*(size[0]//4), 2*(size[1]//4))
                small = frame.reformat(width=reduced[1], height=reduced[0], format='yuv420p')
                for qp in (44, 48, 51):
                    packet, = encoder(reduced, fps, qp, False).encode(small)
                    if packet.size <= limit:
                        break
            decoder = av.CodecContext.create('hevc', 'r')
            decoder.thread_count = 1
        if packet.size > limit:
            yield b'', np.zeros((*size, 3), dtype=np.uint8), True, qp, retry
            continue
        image, = decoder.decode(packet)
        pixels = image.reformat(width=size[1], height=size[0], format='rgb24').to_ndarray()
        yield bytes(packet), pixels, packet.is_keyframe, qp, retry


def chain(keys, accepted):
    good = False
    valid = []
    for key, ok in zip(keys, accepted, strict=True):
        good = bool(ok and (key or good))
        valid.append(good)
    return np.array(valid)


def link(codec, packets, size, seed):
    count = uses(size, 128)
    traces = {snr: draw_trace(1, len(packets), size, seed=seed, snr_db=snr, cbr_divisor=128,
                              device='cuda') for snr in (5, 10, 15)}
    for start in range(0, len(packets), 8):
        signal, data, whitening = codec.modulate(packets[start:start+8], count, start)
        for snr, trace in traces.items():
            part = slice(start, start+len(signal))
            draw = type(trace)(trace.erased[:, part], trace.fading[:, part], trace.noise[:, part])
            received = transmit(signal[None], size, draw, 128)[0]
            accepted, errors = codec.demodulate(received, snr, data, whitening)
            yield snr, start, accepted, errors, signal.square().sum((1, 2)).cpu().numpy()


@torch.inference_mode()
def run(root):
    torch.set_num_threads(3)
    verify_data()
    codec = WLAN(CACHE/'WiFiLDPC.h', 'cuda')
    for dataset in ('DAVIS', 'UVG'):
        for index, (frames, sequence) in enumerate(videos(root, dataset)):
            seed = SEEDS[0]+1000*index
            count = uses(frames.shape[-2:], 128)
            for inter in (False, True):
                name = 'x265-Inter' if inter else 'x265-IDR'
                key = dict(dataset=dataset, sequence=sequence, seed=seed, method=name)
                dest = CACHE/f'sep_{dataset}_{sequence}_{name}.csv'
                if dest.exists():
                    continue
                packets, pixels, keys, qps, retries = zip(*compress(frames, FPS[dataset], inter))
                source = frames.cuda()[None]
                images = torch.from_numpy(np.stack(pixels)).cuda().permute(0,3,1,2)[None].float()/255
                sent = np.array(list(map(bool, packets)))
                records, results = [], []
                for snr, start, accepted, errors, energy in link(codec, packets, frames.shape[-2:], seed):
                    for offset, ok in enumerate(accepted):
                        frame = start+offset
                        records.append(dict(**key, snr=snr, frame=frame, uses=count, energy=energy[offset],
                            blocks=count//SYMBOLS, info_bits=count//SYMBOLS*INFO, au_bytes=len(packets[frame]),
                            idr=keys[frame], qp=qps[frame], restart=retries[frame], crc=ok, bad_blocks=errors[offset]))
                log = pd.DataFrame(records).sort_values(['snr', 'frame'])
                for snr, group in log.groupby('snr'):
                    for case, mask in cases(source, seed, ('clean','ge20_len8')):
                        accepted = group.crc.to_numpy() & sent & ~mask[0].cpu().numpy()
                        delivered = chain(keys, accepted)
                        failed = torch.from_numpy(~delivered)[None].cuda()
                        result = freeze_received(images, failed)
                        results.append(dict(**key, snr=snr, case=case, frames=len(frames), ge=int(mask.sum()),
                            missing=int((~accepted).sum()), blocked=int((accepted & ~delivered).sum()),
                            **measure(source, result, mask)))
                log.to_csv(CACHE/('phy_'+dest.name), index=False)
                pd.DataFrame(results).to_csv(dest, index=False)
                print(sequence, name, sum(keys), sum(sent), flush=True)
                del result, source, images
    for pattern, label in [('sep_', 'separation'), ('phy_sep_', 'packets')]:
        pd.concat(pd.read_csv(file) for file in sorted(CACHE.glob(pattern+'*.csv'))).to_csv(
            REPORT/f'{label}.csv', index=False)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
