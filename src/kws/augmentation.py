"""Seeded waveform and spectrogram augmentation for training only."""

import numpy as np

from .audio import RATE


def waveform(audio, config, rng, noise_bank):
    augmented = audio * np.float32(10 ** (rng.uniform(-config['gain_db'], config['gain_db']) / 20))
    limit = round(config['shift_ms'] * RATE / 1000)
    shift = int(rng.integers(-limit, limit + 1))
    if shift:
        shifted = np.zeros_like(augmented)
        if shift > 0:
            shifted[shift:] = augmented[:-shift]
        else:
            shifted[:shift] = augmented[-shift:]
        augmented = shifted
    if config['snr_db'] is not None:
        noise = noise_bank[int(rng.integers(len(noise_bank)))] if len(noise_bank) else rng.standard_normal(RATE)
        noise = noise - noise.mean()
        noise_rms = np.sqrt(np.mean(noise ** 2))
        if noise_rms > 1e-7:
            signal_rms = max(np.sqrt(np.mean(augmented ** 2)), .001)
            snr = rng.uniform(*config['snr_db'])
            augmented += noise * (signal_rms / (noise_rms * 10 ** (snr / 20)))
    return np.clip(augmented, -1, 1)


def specaugment(normalized, config, rng):
    for axis, setting in enumerate(('freq_mask', 'time_mask')):
        width = int(rng.integers(0, min(config[setting], normalized.shape[axis]) + 1))
        start = int(rng.integers(0, normalized.shape[axis] - width + 1))
        if axis == 0:
            normalized[start:start + width, :] = 0
        else:
            normalized[:, start:start + width] = 0
    return normalized
