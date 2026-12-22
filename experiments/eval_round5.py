"""Full videos. Pair channel noise within each seed across masks and methods."""
import csv
import json

import numpy as np
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim
from torchvision.utils import save_image

from anchorjscc.channel import Trace, transmit
from anchorjscc.methods import _equalize, freeze_received, trace_for
from anchorjscc.temporal import Temporal, NAMES
from anchorjscc.video import MP4Sequences
from experiments.fit_temporal import STEPS, require_gate
from experiments.gate_round5 import REPORT, SEEDS, chunk_apply, digest, load_pool
from experiments.train_round5 import MANIFEST, OUT, psnr, verify_data


def cases(video, seed, controlled):
    clean = trace_for(video, seed, 10, 0, 1, 48)
    yield 'clean', clean
    for rate in (10,20):
        for length in (4,8):
            mask = trace_for(video, seed, 10, rate/100, length, 48).erased
            yield f'ge{rate}_{length}', Trace(mask,clean.fading,clean.noise)
    if controlled:
        if video.shape[1] < 27:
            raise ValueError('Incomplete controlled recovery')
        for length in (4,8):
            mask = torch.zeros_like(clean.erased)
            mask[:,11:11+length] = True
            yield f'probe{length}', Trace(mask,clean.fading,clean.noise)


def event_offsets(mask):
    offset = 0
    for index, missing in enumerate(mask):
        if missing:
            offset = 0
        elif index and (mask[index-1] or offset):
            offset += 1
        yield offset


def models():
    parent = require_gate()
    for index, name in enumerate(NAMES):
        model = Temporal(load_pool(), name)
        if index:
            state = torch.load(OUT/f'fit{index}.pt', map_location='cpu', weights_only=True)
            if (state['parent'],state['name'],state['steps']) != (parent,name,STEPS):
                raise ValueError('Mismatched checkpoint')
            model.load_state_dict(state['model'])
        yield model.cuda().eval()


def reconstruct(model, symbols, trace, size):
    received = transmit(symbols,size,trace,48)
    values = _equalize(received,trace.fading,trace.erased,10)
    with torch.autocast('cuda',torch.bfloat16):
        states,gate = model.receive(values,size,trace.erased)
        output = chunk_apply(lambda state: model.decode(state,size), states)
    if model.name == NAMES[0]:
        output = freeze_received(output,trace.erased)
    return output, gate


def evaluate(model, target, sequence, index, summary, events):
    size = target.shape[-2:]
    with torch.autocast('cuda',torch.bfloat16):
        latent = chunk_apply(model.backbone.encode_latent,target)
        symbols = model.encode_features(latent,size)
    for base in SEEDS:
        seed = base + 1000*index
        for case,trace in cases(target,seed,base==SEEDS[0]):
            decoded,gate = reconstruct(model,symbols,trace,size)
            scores = psnr(decoded,target)[0].cpu().numpy()
            similarity = torch.cat([ms_ssim(pred,ref,data_range=1.,reduction='none').reshape(-1)
                                    for pred,ref in zip(decoded[0].split(4),target[0].split(4),strict=True)]).cpu().numpy()
            if len(similarity)!=len(scores) or not np.isfinite(scores+similarity).all():
                raise ValueError((sequence,case,model.name))
            if case=='clean':
                reference = scores
            mask = trace.erased[0].cpu().numpy()
            key = [sequence,seed,case,model.name]
            weights = gate[0].tolist() if gate is not None else [None]*len(scores)
            offsets = list(event_offsets(mask))
            steady = [weights[frame] for frame in range(1,len(scores))
                      if gate is not None and not mask[frame] and not mask[frame-1]]
            summary.writerow(key+[len(scores),mask.sum(),scores.mean(),similarity.mean(),
                                  scores[mask].mean() if mask.any() else None,
                                  similarity[mask].mean() if mask.any() else None,
                                  np.mean(steady) if steady else None])
            for frame,offset in enumerate(offsets):
                if 1<=offset<=8:
                    events.writerow(key+[frame+1,offset,scores[frame],reference[frame]-scores[frame],
                                         similarity[frame],weights[frame]])
            if case=='probe8' and index==0:
                for label,source in [('Source',target),(model.name,decoded)]:
                    save_image(source[0,[10,18,19,20,22,26]],OUT/f'{label}.png',nrow=6,padding=0)
            del decoded


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    verify_data()
    videos = MP4Sequences(MANIFEST,'val')
    group = list(models())
    path = OUT/'evaluation'
    path.mkdir(exist_ok=True)
    identity = {file.name:digest(file) for file in [MANIFEST,OUT/'pool.pt',*sorted(OUT.glob('fit*.pt'))]}
    record = path/'weights.json'
    if record.exists() and json.loads(record.read_text()) != identity:
        raise RuntimeError('Different weights; archive previous evaluation first')
    record.write_text(json.dumps(identity,indent=2)+'\n')
    for index,(video,sequence) in enumerate(videos):
        done = path/f'{sequence}.done'
        if done.exists():
            continue
        if len(video)!=videos.records[index]['frames']:
            raise ValueError(sequence)
        target = video[None].cuda()
        with (path/f'{sequence}.csv').open('w', newline='') as metrics, (path/f'{sequence}.events').open('w',newline='') as events:
            for model in group:
                evaluate(model,target,sequence,index,csv.writer(metrics),csv.writer(events))
        done.touch()
        del target
        print(index+1, sequence, flush=True)


if __name__ == '__main__':
    main()
