"""Compressed causal Gaussian experiment with time-shared, constant-envelope symbols."""

import csv
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard
from scipy.signal import lfilter
from scipy.stats import t as student

from anchorjscc.toy import gilbert, modulate


OUT = Path('reports/02')
DIM, USES, RHO, WARM = 32, 4, .99, 256
SPECTRUM = np.arange(1, DIM + 1, dtype=float) ** -1.6
SPECTRUM *= DIM / SPECTRUM.sum()
BASIS = hadamard(DIM) / np.sqrt(DIM)
ROTATION = np.linalg.qr(np.random.default_rng(27).normal(size=(DIM, DIM)))[0]
PROCESS = 1 - RHO**2
SETTINGS = [(0., 1), (.05, 4), (.1, 8), (.35, 2), (.35, 16)]
DB = (0, 5, 10, 20)
GRID = np.arange(17) / 16
VALID, TEST = range(410, 416), range(510, 522)
SCALE = 8 / np.pi


def schedule(share, frames, priority=False):
    boundaries = np.floor(np.arange(frames + 1) * USES * share).astype(int)
    counts = np.diff(boundaries)[:, None]
    slots = np.arange(USES)[None, :]
    absolute = slots < counts
    order = boundaries[:-1, None] + slots
    modes = order % DIM
    if priority:
        modes = np.where(order % 2 == 0, (order // 2) % USES,
                         USES + (order // 2) % (DIM - USES))
    return absolute, np.where(absolute, modes, slots - counts)


def population(seeds, frames):
    drive, noises, coins = [], [], []
    for seed in seeds:
        signal, noise, ge = np.random.default_rng(seed).spawn(3)
        drive.append(signal.normal(size=(frames, DIM)))
        real, imag = noise.normal(size=(2, frames, USES))
        noises.append((real + 1j * imag) / np.sqrt(2))
        coins.append(ge.random((frames, len(SETTINGS))))
    innovations = np.stack(drive, axis=1)
    inputs = innovations.copy()
    inputs[1:] *= np.sqrt(PROCESS)
    states = lfilter([1], [1, -RHO], inputs, axis=0)
    lost = gilbert(np.stack(coins, axis=-1), *zip(*SETTINGS))
    return states, innovations, np.stack(noises, axis=1), lost


def phase(samples):
    return SCALE * np.clip(np.angle(samples), -np.pi / 2, np.pi / 2)


def calibrate():
    rng = np.random.default_rng(91)
    values, real, imag = rng.normal(size=(3, 200000))
    noise = (real + 1j * imag) / np.sqrt(2)
    sigma = 10 ** (-np.array(DB) / 20)
    output = phase(modulate(values, SCALE) + sigma[:, None] * noise)
    slope = (values * output).mean(axis=1) / np.mean(values**2)
    residual = ((output / slope[:, None] - values)**2).mean(axis=1)
    return sigma, slope, residual


def encode(states, innovations, absolute, indices, transform):
    anchor_source = states @ transform.T if transform is not None else states
    anchors = np.take_along_axis(anchor_source, indices[:, None], axis=2)
    delta = np.take_along_axis(innovations, indices[:, None], axis=2)
    delta[0] = 0
    symbols = modulate(np.where(absolute[:, None], anchors, delta), SCALE)
    np.testing.assert_allclose((abs(symbols)**2).sum(-1), USES, rtol=0, atol=1e-12)
    return symbols


def simulate(streams, share, scheme, calibration):
    states, innovations, noise, lost = streams
    frames, seeds = states.shape[:2]
    absolute, indices = schedule(share, frames, scheme == 'priority')
    transform = None
    if scheme in ('local', 'fixed_local', 'dense'):
        transform = (ROTATION @ BASIS if scheme == 'dense' else BASIS) * np.sqrt(SPECTRUM)
        transform /= np.linalg.norm(transform, axis=1, keepdims=True)
        if scheme == 'fixed_local':
            indices[absolute] %= 2
    symbols = encode(states, innovations, absolute, indices, transform)
    sigma, slope, residual = calibration
    observations = phase(symbols[:, None] + noise[:, None] * sigma[None, :, None, None])
    observations /= slope[None, :, None, None]
    estimate = np.zeros((len(DB), len(SETTINGS), seeds, DIM))
    variance = np.ones_like(estimate)
    covariance = variance[..., None] * np.eye(DIM) if transform is not None else None
    errors = np.empty((frames - WARM, *estimate.shape[:-1]))
    for step in range(frames):
        arrived = ~lost[step]
        estimate *= RHO
        if covariance is not None:
            covariance *= RHO**2
            variance = np.einsum('...ii->...i', covariance)
            variance += PROCESS
        else:
            variance *= RHO**2
            variance += PROCESS
        for slot in reversed(range(USES)):
            index = indices[step, slot]
            observation = observations[step, :, None, :, slot]
            if not absolute[step, slot]:
                if step:
                    gain = arrived / (1 + residual[:, None, None])
                    estimate[..., index] += np.sqrt(PROCESS) * gain * observation
                    variance[..., index] -= PROCESS * gain
            elif transform is not None:
                direction = transform[index]
                cross = covariance @ direction
                gain = arrived / (cross @ direction + residual[:, None, None])
                correction = cross * gain[..., None]
                estimate += correction * (observation - estimate @ direction)[..., None]
                covariance -= correction[..., None] * cross[..., None, :]
            else:
                prior = variance[..., index]
                gain = arrived * prior / (prior + residual[:, None, None])
                estimate[..., index] += gain * (observation - estimate[..., index])
                prior *= 1 - gain
        if step >= WARM:
            errors[step - WARM] = np.square(estimate - states[step]) @ (SPECTRUM / DIM)
    return errors


def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def collect():
    calibration = calibrate()
    rows = []
    for split, seeds, samples in [('valid', VALID, 2048), ('test', TEST, 4096)]:
        streams = population(seeds, WARM + samples)
        lost = streams[-1]
        first = lost[WARM - 1:-1] & ~lost[WARM:]
        second = first[:-1] & ~lost[WARM + 1:]
        masks = [first, second, second]
        candidates = [(scheme, share) for scheme in ('uniform', 'priority', 'dense') for share in GRID]
        candidates.extend((scheme, .5) for scheme in ('local', 'fixed_local'))
        for scheme, share in candidates:
            if share == .5:
                print(split, scheme, flush=True)
            errors = simulate(streams, share, scheme, calibration)
            scores = errors.mean(axis=0)
            sums = [(values * mask[:, None]).sum(axis=0) for values, mask in
                    zip((errors, errors[:-1], errors[1:]), masks)]
            for level, db in enumerate(DB):
                for group, (rate, length) in enumerate(SETTINGS):
                    for run, seed in enumerate(seeds):
                        rows.append(dict(split=split, seed=seed, db=db, rate=rate, length=length,
                                         scheme=scheme, share=share, mse=scores[level, group, run],
                                         first_n=first[:, group, run].sum(), pair_n=second[:, group, run].sum(),
                                         first_sum=sums[0][level, group, run],
                                         pair1_sum=sums[1][level, group, run], pair2_sum=sums[2][level, group, run]))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ('db', 'rate', 'length', 'scheme', 'share', 'split'))
        groups.setdefault(key, []).append(row)
    curves, decisions = [], []
    for (db, rate, length, scheme, share, split), runs in groups.items():
        if split != 'test':
            continue
        valid = groups[db, rate, length, scheme, share, 'valid']
        total = lambda field: sum(run[field] for run in runs)
        event = lambda field, count: total(field) / total(count) if total(count) else ''
        curves.append(dict(db=db, rate=rate, length=length, scheme=scheme, share=share,
                           valid=np.mean([run['mse'] for run in valid]), test=total('mse') / len(runs),
                           first_n=total('first_n'), first=event('first_sum', 'first_n'),
                           pair_n=total('pair_n'), pair1=event('pair1_sum', 'pair_n'), pair2=event('pair2_sum', 'pair_n')))
    for db in DB:
        for rate, length in SETTINGS:
            channel = db, rate, length
            options = [row for row in curves if (row['db'], row['rate'], row['length']) == channel
                       and row['scheme'] in ('priority', 'uniform', 'dense')]
            chosen = min(options, key=lambda row: row['valid'])
            intra = min((row for row in options if row['share'] == 1), key=lambda row: row['valid'])
            def paired(row):
                data = groups[*channel, row['scheme'], row['share'], 'test']
                return np.array([item['mse'] for item in data])
            gaps = paired(intra) - paired(chosen)
            half = student.ppf(.975, len(TEST) - 1) * gaps.std(ddof=1) / np.sqrt(len(TEST))
            decisions.append(dict(**chosen, intra_scheme=intra['scheme'], intra=intra['test'],
                                  improvement=100 * gaps.mean() / intra['test'],
                                  lower=gaps.mean() - half, upper=gaps.mean() + half))
    write('curves.csv', curves)
    write('selection.csv', decisions)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    results = collect()
    write('runs.csv', results)
    summarize(results)
