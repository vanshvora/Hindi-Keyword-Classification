import hashlib
import math
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

RATE = 16000
WINDOW = 400
HOP = 160
NFFT = 512
MELS = 40


class AudioRejected(ValueError):
    pass


def digest(audio):
    return hashlib.sha256(pcm(audio).tobytes()).hexdigest()


def pcm(audio):
    return np.rint(np.clip(audio, -1, 32767 / 32768) * 32768).astype('<i2')


def decode_audio(path, clipping_fraction=None):
    path = Path(path)
    try:
        if path.suffix.lower() == '.wav':
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter('always', wavfile.WavFileWarning)
                rate, audio = wavfile.read(path)
            if any('prematurely' in str(notice.message).lower() for notice in notices):
                raise AudioRejected('truncated_wav')
            canonical = rate == RATE and audio.ndim == 1 and audio.dtype.kind == 'i' and audio.dtype.itemsize == 2
        else:
            import soundfile

            audio, rate = soundfile.read(path, dtype='float32')
            canonical = False
    except AudioRejected:
        raise
    except (OSError, RuntimeError, ValueError, EOFError) as error:
        raise AudioRejected('unreadable_audio') from error
    if not audio.size or not 0 < rate <= 384000 or audio.ndim not in (1, 2):
        raise AudioRejected('invalid_audio_shape_or_rate')
    if audio.dtype.kind == 'i':
        audio = audio.astype(np.float32) / (1 << (audio.dtype.itemsize * 8 - 1))
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128) / 128
    elif audio.dtype.kind != 'f':
        raise AudioRejected('unsupported_encoding')
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1.001:
        raise AudioRejected('invalid_audio_values')
    if clipping_fraction is not None and np.mean(np.abs(audio) >= .999) > clipping_fraction:
        raise AudioRejected('clipping')
    return audio.astype(np.float32, copy=False), rate, canonical


def mono_resample(audio, rate):
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(RATE, rate)
        audio = signal.resample_poly(audio, RATE // divisor, rate // divisor)
    return audio.astype(np.float32, copy=False)


def read_audio(path, clipping_fraction=None):
    audio, rate, _ = decode_audio(path, clipping_fraction)
    return mono_resample(audio, rate)


def prepare(audio, silence=False, options=None, preserve=False):
    options = options or {}
    frame_size = RATE // 100
    remainder = (-len(audio)) % frame_size
    frames = np.pad(audio, (0, remainder)).reshape(-1, frame_size)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    floor = options.get('voice_rms', .008)
    if silence:
        start = max(0, (len(audio) - RATE) // 2)
        audio = audio[start:start + RATE]
        retained = np.pad(audio, (0, (-len(audio)) % frame_size)).reshape(-1, frame_size)
        retained_energy = np.sqrt(np.mean(retained ** 2, axis=1))
        if np.mean(retained_energy >= floor) > options.get('max_silence_active_fraction', .10):
            raise AudioRejected('silence_label_has_excess_energy')
    else:
        active = np.flatnonzero(energy >= max(floor, energy.max(initial=0) * options.get('relative_voice_rms', .10)))
        if len(active) * 10 < options.get('min_voice_ms', 100) or not len(active):
            raise AudioRejected('excessive_silence')
        if len(active) / (active[-1] - active[0] + 1) < options.get('min_voice_fraction', .12):
            raise AudioRejected('excessive_internal_silence')
        start = active[0] * frame_size
        end = min(len(audio), (active[-1] + 1) * frame_size)
        if end - start > RATE:
            raise AudioRejected('speech_exceeds_window')
        if preserve:
            if len(audio) != RATE:
                raise AudioRejected('expected_exactly_one_second')
            return audio
        margin = min(round(options.get('margin_ms', 20) * RATE / 1000), (RATE - end + start) // 2)
        audio = audio[max(0, start - margin):min(len(audio), end + margin)]
    if preserve:
        if len(audio) != RATE:
            raise AudioRejected('expected_exactly_one_second')
        return audio
    left = (RATE - len(audio)) // 2
    return np.pad(audio, (left, RATE - len(audio) - left)).astype(np.float32)


def inference_audio(audio, options):
    """Use the training trim for speech and the silence path for quiet audio."""
    try:
        return prepare(audio, options=options)
    except AudioRejected as error:
        if str(error) not in {'excessive_silence', 'excessive_internal_silence'} or len(audio) > RATE:
            raise
        left = (RATE - len(audio)) // 2
        return np.pad(audio, (left, RATE - len(audio) - left)).astype(np.float32)


@lru_cache(maxsize=1)
def mel_filters():
    frequencies = np.fft.rfftfreq(NFFT, 1 / RATE)
    mel_edge = 2595 * np.log10(1 + (RATE / 2) / 700)
    edges = 700 * (10 ** (np.linspace(0, mel_edge, MELS + 2) / 2595) - 1)
    rise = (frequencies - edges[:-2, None]) / np.diff(edges)[:-1, None]
    fall = (edges[2:, None] - frequencies) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rise, fall)).astype(np.float32)


def features(audio):
    if audio.shape != (RATE,):
        raise ValueError('Log-mel input must contain exactly 16,000 samples')
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    power = abs(fft.rfft(frames * np.hanning(WINDOW).astype(np.float32), n=NFFT, axis=1)) ** 2
    return np.log(np.maximum(mel_filters() @ power.T, 1e-8)).astype(np.float32)


def pooled(mels):
    return np.concatenate([mels.mean(axis=-1), mels.std(axis=-1)], axis=-1)
