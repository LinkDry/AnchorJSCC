"""Reuse the locked Round 10 protocol, with independent output files."""
import sys

import torch

from experiments.eval_round10 import main
from experiments.train_round11 import OUT, RATES, REPORT, build

OFF = 'Reset1-Off'
LOW = 'Reset1-LowOnly'
NEW = (*RATES, OFF, LOW)


def restore11(name):
    key = 'Reset1' if name in (OFF, LOW) else name
    model, metadata = build(key)
    path = OUT / f'{key}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if any(saved[field] != value for field, value in metadata.items()):
        raise ValueError(name)
    model.load_state_dict(saved['state'])
    if name == OFF:
        model.adaptive = False
    if name == LOW:
        model.cut_history = False
    return model.cuda().eval(), path


if __name__ == '__main__':
    main(sys.argv[1:] or NEW, methods=NEW, restore_model=restore11, report=REPORT)
