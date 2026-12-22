"""Post-hoc controlled test: mask only the receiver's age, no retraining."""
import csv

import torch

from anchorjscc.channel import transmit
from anchorjscc.methods import _equalize
from anchorjscc.video import MP4Sequences
from experiments.eval_round5 import models, cases
from experiments.gate_round5 import REPORT, SEEDS, chunk_apply
from experiments.train_round5 import MANIFEST, psnr


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = list(models())[-1]
    with (REPORT/'age_ablation.csv').open('w',newline='') as handle:
        writer = csv.writer(handle,lineterminator='\n')
        writer.writerow(['video','case','age_on','age_off','k_on','k_off'])
        for index,(video,name) in enumerate(MP4Sequences(MANIFEST,'val')):
            target = video[None].cuda()
            size = target.shape[-2:]
            with torch.autocast('cuda',torch.bfloat16):
                latent = chunk_apply(model.backbone.encode_latent,target)
                symbols = model.encode_features(latent,size)
            for case,trace in cases(target,SEEDS[0]+1000*index,True):
                if not case.startswith('probe'):
                    continue
                received = transmit(symbols,size,trace,48)
                values = _equalize(received,trace.fading,trace.erased,10)
                frame = 11+int(case[-1])
                scores,weights = [],[]
                for masked in [False,True]:
                    with torch.autocast('cuda',torch.bfloat16):
                        states,gate = model.receive(values,size,trace.erased,mask_age=masked)
                        start = frame//4*4
                        decoded = model.decode(states[:,start:start+4],size)
                    scores.append(psnr(decoded,target[:,start:start+4])[0,frame-start].item())
                    weights.append(gate[0,frame].item())
                writer.writerow([name,case,*scores,*weights])


if __name__ == '__main__':
    main()
