"""Two-dimensional causal source, physical symbols and receiver-only state."""

import numpy as np
from scipy.signal import lfilter


def source(rng, frames, rho):
    drive = rng.normal(size=(frames, 2))
    drive[1:] *= np.sqrt(1 - rho**2)
    return lfilter([1], [1, -rho], drive, axis=0)


def gilbert(uniform, rate, length):
    """Stationary GE with deterministic emissions; axes: time, setting, seed."""
    rate, length = np.asarray(rate)[:, None], np.asarray(length)[:, None]
    if np.any((rate < 0) | (rate >= 1) | (length < 1)):
        raise ValueError('Invalid GE prior')
    leave = 1 / length
    enter = rate * leave / (1 - rate)
    if np.any(enter > 1):
        raise ValueError('Infeasible GE transition')
    lost = np.empty_like(uniform, dtype=bool)
    lost[0] = uniform[0] < rate
    for step in range(1, len(lost)):
        lost[step] = uniform[step] < np.where(lost[step - 1], 1 - leave, enter)
    return lost


def modulate(values, scale):
    return np.exp(1j * np.clip(values / scale, -np.pi / 2, np.pi / 2))


def encode(states, rho, scale):
    """Return three schedules of (time, seed, coordinate, repeat) unit phasors."""
    delta = states.copy()
    delta[1:] -= rho * states[:-1]
    absolute = modulate(states, scale)
    residual = modulate(delta, scale * np.sqrt(1 - rho**2))
    full = np.repeat(absolute[..., None], 2, axis=-1)
    innovation = np.repeat(residual[..., None], 2, axis=-1)
    dual = innovation.copy()
    for axis in (0, 1):
        dual[axis::2, :, axis, 1] = absolute[axis::2, :, axis]
    innovation[0] = dual[0] = full[0]
    return full, innovation, dual


def observe(waves, noise, rho, scale):
    """Potential observations. Only delivered samples are used by the receivers."""
    full, innovation, dual = waves
    delta_scale = scale * np.sqrt(1 - rho**2)

    def phase(samples):
        return np.clip(np.angle(samples), -np.pi / 2, np.pi / 2)

    absolute = scale * phase((full + noise).sum(-1))
    delta = delta_scale * phase((innovation + noise).sum(-1))
    hybrid = dual + noise
    mixed = delta.copy()
    anchor = np.empty(absolute.shape[:2])
    for axis in (0, 1):
        mixed[axis::2, :, axis] = delta_scale * phase(hybrid[axis::2, :, axis, 0])
        anchor[axis::2] = scale * phase(hybrid[axis::2, :, axis, 1])
    return absolute, delta, mixed, anchor


def decode(observations, lost, rho, variance, periods, soft_periods, gains):
    """Yield one frame of estimates. Candidate axis is first, then setting, seed, coordinate."""
    absolute, delta, mixed, anchor = observations
    periods = np.asarray(periods)[..., None, None]
    soft_periods = np.asarray(soft_periods)[..., None, None]
    gains = np.asarray(gains)[..., None]
    process = 1 - rho**2
    initial = np.where(lost[0, ..., None], 0, absolute[0])
    freeze = pure = filtered = adaptive = initial
    periodic = np.broadcast_to(initial, (len(periods), *initial.shape))
    soft = np.broadcast_to(initial, (len(soft_periods), *initial.shape))
    fixed = np.broadcast_to(initial, (len(gains), *initial.shape))
    prior = np.where(lost[0, ..., None], 1., variance / 2)
    soft_var = prior[None]
    uncertainty = np.broadcast_to(prior, initial.shape).copy()
    age = np.zeros_like(lost[0], dtype=int)
    for step in range(1, len(lost)):
        missing = lost[step, ..., None]
        received = ~missing[..., 0]
        update = np.where(missing, 0, delta[step])
        freeze = np.where(missing, freeze, absolute[step])
        pure = rho * pure + update
        periodic = np.where((step % periods == 0) & ~missing,
                            absolute[step], rho * periodic + update)

        prior = rho**2 * prior + process
        weight = np.where(missing, 0., prior / (prior + variance / 2))
        filtered = np.where(missing, rho * filtered,
                            (1 - weight) * rho * filtered + weight * absolute[step])
        prior = (1 - weight) * prior

        refresh = (step % soft_periods == 0) & ~missing
        forecast = rho**2 * soft_var + process
        blend = forecast / (forecast + variance / 2)
        soft = np.where(refresh, (1 - blend) * rho * soft + blend * absolute[step],
                        rho * soft + update)
        soft_var = np.where(refresh, (1 - blend) * forecast, rho**2 * soft_var
                            + np.where(missing, process, variance * process / 2))

        axis = step % 2
        change = np.where(missing, 0., mixed[step])
        fixed = rho * fixed + change
        adaptive = rho * adaptive + change
        fixed[..., axis] = np.where(received, (1 - gains) * fixed[..., axis]
                                    + gains * anchor[step], fixed[..., axis])

        retention = rho ** (2 * age[..., None])
        predicted = rho**2 * (retention * uncertainty + (1 - retention))
        predicted += variance * process / 2
        predicted[..., axis] += variance * process / 2
        gain = predicted[..., axis] / (predicted[..., axis] + variance)
        adaptive[..., axis] = np.where(received, (1 - gain) * adaptive[..., axis]
                                       + gain * anchor[step], adaptive[..., axis])
        predicted[..., axis] *= 1 - gain
        uncertainty = np.where(missing, uncertainty, predicted)
        age = np.where(received, 0, age + 1)
        yield freeze[None], filtered[None], pure[None], periodic, soft, fixed, adaptive[None]
