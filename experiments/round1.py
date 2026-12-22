"""Reproducible paired GE sweep. Run from the repository root as a module."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from anchorjscc.toy import decode, encode, gilbert, observe, source

OUTPUT = Path('reports/01')
RHO = 0.99
SCALE = 8 / np.pi
WARMUP = 512
PERIODS = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
GAINS = np.arange(101) / 100
SETTINGS = [(0, 1)] + [(rate, length) for rate in (.01, .05, .1, .2, .35)
                       for length in (1, 2, 4, 8, 16, 32)]
NAMES = ('freeze', 'filtered', 'pure', 'periodic', 'soft', 'fixed', 'adaptive')
VALID = range(100, 108)
TEST = range(300, 316)
SNRS = (5, 10, 20)


def streams(seeds, samples, snr):
    frames = samples + WARMUP
    states, noises, uniforms = [], [], []
    for seed in seeds:
        signal_rng, noise_rng, ge_rng = np.random.default_rng(seed).spawn(3)
        states.append(source(signal_rng, frames, RHO))
        real, imag = noise_rng.normal(size=(2, frames, 2, 2))
        noises.append((real + 1j * imag) / np.sqrt(2 * snr))
        uniforms.append(ge_rng.random((frames, len(SETTINGS))))
    states = np.stack(states, axis=1)
    waves = encode(states, RHO, SCALE)
    for wave in waves:
        np.testing.assert_allclose(np.sum(abs(wave)**2, axis=(-2, -1)), 4., atol=1e-12, rtol=0)
    lost = gilbert(np.stack(uniforms, axis=-1), *zip(*SETTINGS))
    return states, observe(waves, np.stack(noises, axis=1), RHO, SCALE), lost


def evaluate(seeds, samples, db, choices=None):
    snr = 10**(db / 10)
    states, observations, lost = streams(seeds, samples, snr)
    candidates = PERIODS, PERIODS, GAINS
    if choices is None:
        params = [grid[:, None] for grid in candidates]
        totals = [np.zeros((len(grid), len(SETTINGS))) for grid in candidates]
    else:
        params = [choice[None] for choice in choices]
        errors = np.empty((samples, len(NAMES), len(SETTINGS), len(seeds)), dtype=np.float32)
    estimates = decode(observations, lost, RHO, SCALE**2 / (2 * snr), *params)
    for step, outputs in enumerate(estimates, start=1):
        if step < WARMUP:
            continue
        if choices is None:
            for total, prediction in zip(totals, outputs[3:6]):
                total += np.square(prediction - states[step]).mean(axis=(-2, -1))
        else:
            predictions = np.concatenate(outputs, axis=0)
            errors[step - WARMUP] = np.square(predictions - states[step]).mean(axis=-1)
    if choices is None:
        return [grid[total.argmin(axis=0)] for grid, total in zip(candidates, totals)]
    return errors, lost[WARMUP:]


def masks(erased):
    """Offset 1 = first successful frame after a burst; right-censor on loss or end."""
    first = np.zeros_like(erased)
    first[1:] = erased[:-1] & ~erased[1:]
    yield 'lost', erased
    surviving = first
    for offset in range(1, 17):
        yield f'r{offset}', surviving
        if offset == 8:
            for matched in range(1, 9):
                yield f'matched{matched}', np.roll(surviving, matched - 8, axis=0)
        surviving = np.roll(surviving, 1, axis=0) & ~erased
        surviving[0] = False
    time = np.arange(len(erased))[:, None]
    last_good = np.maximum.accumulate(np.where(erased, -1, time), axis=0)
    previous = np.roll(last_good, 1, axis=0)
    age = time - previous - 1
    for lower, upper in [(1, 1), (2, 3), (4, 7), (8, 15), (16, len(erased))]:
        yield f'first_age_{lower}', first & (previous >= 0) & (age >= lower) & (age <= upper)
    clean = np.zeros_like(erased)
    if len(erased) >= 17:
        clean[16:] = ~np.lib.stride_tricks.sliding_window_view(erased, 17, axis=0).any(-1)
    yield 'clean', clean


def write_csv(name, rows):
    with (OUTPUT / name).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(db, choices, errors, lost, per_seed, summary, events, trace, blocks):
    for index, (rate, length) in enumerate(SETTINGS):
        values = errors[:, :, index, :].astype(float)
        erased = lost[:, index, :]
        keys = dict(db=db, rate=rate, length=length)
        scores = values.mean(axis=0).T
        for seed, score in zip(TEST, scores):
            per_seed.append(dict(**keys, seed=seed, **dict(zip(NAMES, score))))
        differences = scores[:, :-1] - scores[:, -1:]
        margin = student.ppf(.975, len(TEST) - 1) * differences.std(axis=0, ddof=1) / np.sqrt(len(TEST))
        starts = (erased[1:] & ~erased[:-1]).sum() + erased[0].sum()
        summary.append(dict(**keys, actual_rate=erased.mean(),
                            actual_length=erased.sum() / starts if starts else '',
                            period=choices[0][index], soft_period=choices[1][index], gain=choices[2][index],
                            **dict(zip(NAMES, scores.mean(axis=0))),
                            **dict(zip([f'ci_{name}' for name in NAMES[:-1]], margin))))
        for label, mask in masks(erased):
            if mask.any():
                means = values.transpose(0, 2, 1)[mask].mean(axis=0)
                events.append(dict(**keys, event=label, count=mask.sum(), **dict(zip(NAMES, means))))
        if (db, rate, length) == (10, .1, 8):
            for step, row in enumerate(values[:500, :, 0]):
                trace.append(dict(frame=step, erased=int(erased[step, 0]), **dict(zip(NAMES, row))))
            for start in range(0, len(values), 500):
                scores = values[start:start + 500].mean(axis=(0, 2))
                blocks.append(dict(start=start, **dict(zip(NAMES, scores))))


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    per_seed, summary, events, trace, blocks = [], [], [], [], []
    for db in SNRS:
        print(f'{db} dB: validation', flush=True)
        choices = evaluate(VALID, 8000, db)
        print(f'{db} dB: paired test', flush=True)
        errors, lost = evaluate(TEST, 24000, db, choices)
        summarize(db, choices, errors, lost, per_seed, summary, events, trace, blocks)
        del errors, lost
    for name, rows in [('seeds', per_seed), ('summary', summary), ('events', events),
                       ('trace', trace), ('blocks', blocks)]:
        write_csv(name + '.csv', rows)
        print(name, len(rows))


if __name__ == '__main__':
    main()
