"""Batch-one steady P-frame path, excluding input/output and the channel."""
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from anchorjscc.compensated import parse
from experiments.matrix_round14 import (REPORT, FRAME, RX, SOFT, FULL, ACK, REFRESH,
    DIGITAL, frozen, predictive_step, decode, draw_trace)


def measure(fn):
    with FlopCounterMode(display=False) as counter:
        fn()
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(31):
        begin = perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(1000*(perf_counter()-begin))
    return counter.get_total_flops()/1e9, np.median(samples)


def profile(model, name, size):
    video = torch.rand(1,2,3,*size,device='cuda')
    trace = draw_trace(1,1,size,seed=605,snr_db=10,device='cuda',cbr_divisor=128)
    previous = video[:,0]
    def tx():
        if name in (FRAME, RX):
            return model.emit(video[:,1:])
        if name != FULL:
            return predictive_step(model, video[:,1], previous)[0][:,None]
        return model.emit(video)

    values = tx()[:,-1:] + trace.noise
    def rx():
        decoded, anchor = decode(model, name, values, trace, size, 10)
        if name == FRAME:
            return decoded
        if name == RX:
            return model.update(decoded[:,0], previous, None)
        header = parse(values[:,0], size, 2)
        if name == FULL:
            return model.reconstruct(decoded[:,0],previous,header,anchor[:,0],values.new_ones(1,1,1,1))
        return model.update(decoded[:,0],previous,header)

    if name == FULL:
        from anchorjscc.compensated import allocation, control, estimate
        from anchorjscc.lowband import recover
        def tx():
            frame = video[:,1]
            count, side, payload, anchors = model.stream_layout(size)
            power = (count - 2*side)/(count-side)
            flow = estimate(frame,previous,2)
            signal = model.project(frame,anchors)*power**.5
            anchor = recover(signal,size)
            residual = frame-model.base(model.reference(previous,flow),anchor)
            rms = residual.square().mean((1,2,3)).sqrt().clamp_min(.01)
            scale = (32*torch.log2(.19/rms)).round().clamp(0,63)
            header = control(flow,scale,model.control_amplitude)
            gain = 2**(scale[:,None,None,None]/32)
            innovation = model.payload(.5+residual*gain,side,payload,power*payload)
            packet = torch.cat((header,innovation,signal),1)
            decoded = model.spatial(packet,size,side=side,payload_count=payload,payload_energy=power*payload)
            model.reconstruct(decoded,previous,parse(header,size,2),anchor)
            return packet[:,None]
        values = tx() + trace.noise
    tx_ops, tx_ms = measure(tx)
    rx_ops, rx_ms = measure(rx)
    return dict(height=size[0],width=size[1],method=name,params=sum(p.numel() for p in model.parameters()),
                tx_gflops=tx_ops,rx_gflops=rx_ops,tx_ms=tx_ms,rx_ms=rx_ms)


@torch.no_grad()
def run():
    torch.set_num_threads(4)
    torch.manual_seed(14)
    rows = []
    for size in ((480,854),(1080,1920)):
        for name in (FRAME,RX,SOFT,FULL,REFRESH,ACK):
            model = frozen(SOFT if name in (REFRESH,ACK) else name)
            with torch.autocast('cuda',torch.bfloat16):
                row = profile(model,name,size)
            print(row,flush=True)
            rows.append(row)
        table = pd.read_csv(REPORT/'packets.csv')
        subset = table[(table.dataset==('DAVIS' if size[0]==480 else 'HD')) &
                       (table.uses==(size[0]*size[1]*3+127)//128) & table.sent]
        assert len(subset)
        rows.append(dict(height=size[0],width=size[1],method=DIGITAL,tx_ms=subset.tx_ms.median(),
                         rx_ms=subset.rx_ms.median()))
    pd.DataFrame(rows).to_csv(REPORT/'profile.csv',index=False,float_format='%.5f')


if __name__ == '__main__':
    run()
